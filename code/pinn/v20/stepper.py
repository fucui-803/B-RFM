"""Two-stage Radau PINN. Train radial output weights against weak stage equations."""

from dataclasses import dataclass

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.interpolate import BSpline
from scipy.linalg import cholesky, lstsq, solve_triangular

from v15.graded_physics import C_REF, H_M, H_T, KAPPA, LATENT, RHO_D0


RADAU = np.array([[5/12, -1/12], [3/4, 1/4]])
RADAU_NODES = np.array([1/3, 1.])


@dataclass(frozen=True)
class Settings:
    intervals: int = 23
    grade: float = 2.35
    radial_order: int = 6
    max_step_h: float = .25
    first_step_h: float = .01875
    restart_window_h: float = .30
    max_iterations: int = 12
    tolerance: float = 2e-8
    residual_limit: float = 5e-5


class RadialNetwork:
    """Fixed cubic spline activations in z=xi^2, with trainable output weights."""

    def __init__(self, settings):
        endpoints = 1-(1-np.linspace(0, 1, settings.intervals+1))**settings.grade
        knots = np.r_[np.zeros(3), endpoints, np.ones(3)]
        self.size = len(knots)-4
        self.basis = BSpline(knots, np.eye(self.size), 3, axis=0, extrapolate=False)
        self.gradient = self.basis.derivative()
        x, w = leggauss(settings.radial_order)
        z = (endpoints[:-1, None]+endpoints[1:, None])/2+np.diff(endpoints)[:, None]*x/2
        self.z = z.ravel()
        self.weight = (np.diff(endpoints)[:, None]*w/2).ravel()
        self.phi = self.basis(self.z)
        self.dphi = self.gradient(self.z)
        self.mean_w = self.weight@self.phi
        self.slope_factor = 2*self.gradient(1.)[-1]
        self.temperature_indices = np.r_[np.arange(self.size-2), self.size-1]
        self.moisture_indices = np.r_[np.arange(1, self.size-2), self.size-1]
        self.free_size = len(self.temperature_indices)+len(self.moisture_indices)
        # This interior direction leaves both the surface trace and derivative intact.
        recenter = np.r_[np.ones(self.size-2), 0., 0.]
        self.recenter = recenter/(recenter@self.mean_w)
        self.pair_t = self.weak_test(self.phi, self.dphi, self.basis(1.))
        zero_mean = self.phi[:, :-1]-self.mean_w[:-1]
        self.pair_c = self.weak_test(zero_mean, self.dphi[:, :-1],
                                     self.basis(1.)[:-1]-self.mean_w[:-1])
        self.offsets = np.eye(2*self.free_size).reshape(-1, 2, self.free_size)

    def weak_test(self, values, slopes, boundary):
        gram = values.T@(self.weight[:, None]*values)
        chol = cholesky(gram, lower=True)
        test = solve_triangular(chol, values.T, lower=True)
        dtest = solve_triangular(chol, slopes.T, lower=True)
        trace = solve_triangular(chol, boundary, lower=True)
        return test*self.weight, dtest*self.weight, trace

    def initial(self, temp, moisture):
        return np.stack((np.full(self.size, temp), np.full(self.size, moisture)))

    def guess(self, state, cscale):
        wt = state[0, self.temperature_indices]/20
        # Gauge-fixing the first C coefficient does not change the final trial space.
        c = state[1]-self.recenter*(state[1, 0]-state[1]@self.mean_w)/self.recenter[0]
        wc = c[self.moisture_indices]/cscale
        return np.tile(np.r_[wt, wc], (2, 1))

    def field(self, state, xi):
        return self.basis(np.square(xi))@state.T


def material(temp, moisture, beta_d):
    ratio = moisture/(1+moisture)
    cap = (760+90*moisture)*(1850+2150*ratio)
    k = .12+.20*ratio
    d = 4.2e-4*np.exp(-.30/moisture-3850/(temp+273.15)+beta_d)
    cap_c = 90*(1850+2150*ratio)+(760+90*moisture)*2150/(1+moisture)**2
    return cap, k, d, cap_c


class ImplicitStep:
    def __init__(self, net, case, beta, eq, previous, duration):
        self.net, self.case, self.beta, self.eq = net, case, beta, eq
        self.old, self.dt = previous, duration
        self.cscale = case["C0"]
        self.hm = H_M*np.exp(beta[1])
        self.refr = case["Rref"]
        self.old_mean = previous[1]@net.mean_w
        self.G0 = (1+KAPPA*self.old_mean)**1.5
        self.mass_rate = 1.5*KAPPA*7200*np.sqrt(1+KAPPA*C_REF)/self.refr*self.hm
        self.prev_values = previous@net.phi.T
        self.prev_t = self.prev_values[0]@net.pair_t[0].T
        self.prev_c = self.prev_values[1]@net.pair_c[0].T

    def shaped(self, w):
        n = self.net
        split = len(n.temperature_indices)
        ct = np.zeros(w.shape[:-1]+(n.size,), dtype=w.dtype)
        cc = np.zeros_like(ct)
        ct[..., n.temperature_indices] = 20*w[..., :split]
        cc[..., n.moisture_indices] = self.cscale*w[..., split:]
        cc[..., 0] = self.old_mean
        ts, cs = ct[..., -1], cc[..., -1]
        # The transform G=(1+KAPPA*mean_C)^(3/2) cancels the radius in G'.
        G = self.G0-self.dt*self.mass_rate*((cs-self.eq)@RADAU.T)
        mean = (G**(2/3)-1)/KAPPA
        radius = self.refr*np.sqrt((1+KAPPA*mean)/(1+KAPPA*C_REF))
        rho = RHO_D0*(self.refr/radius)**2
        fc = -radius*self.hm*(cs-self.eq)
        ft = -radius*(H_T*(ts-self.case["Ta"])+LATENT*rho*self.hm*(cs-self.eq))
        capacity, ks, ds, _ = material(ts, cs, self.beta[0])
        ct[..., -2] = ts-ft/ks/n.slope_factor
        cc[..., -2] = cs-fc/ds/n.slope_factor
        cc += (mean-cc@n.mean_w)[..., None]*n.recenter
        return ct, cc, radius, capacity, ft, fc, mean, G

    def evaluate(self, w, guard=False):
        n = self.net
        with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
            ct, cc, radius, cap_s, ft, fc, mean, G = self.shaped(w)
            t, c = ct@n.phi.T, cc@n.phi.T
            if guard and (not np.isfinite(c).all() or not np.isfinite(t).all()
                          or np.min(c) <= self.eq or np.min(cc[..., -1]) <= self.eq
                          or np.min(t) <= -60 or np.max(t) >= 150):
                return None
            tz, cz = ct@n.dphi.T, cc@n.dphi.T
            cap, k, d, cap_c = material(t, c, self.beta[0])
            mass_flux = 2*n.z*d*cz
            heat_flux = 2*n.z*k*tz
            invr2 = 7200/radius**2
            bt, dbt, at = n.pair_t
            bc, dbc, ac = n.pair_c
            rt = invr2[..., None]*((ft/cap_s)[..., None]*at-(heat_flux/cap)@dbt.T
                                   +(heat_flux*cap_c*cz/cap**2)@bt.T)
            rc = invr2[..., None]*(fc[..., None]*ac-mass_flux@dbc.T)
            residual_t = (t@bt.T-self.prev_t-self.dt*(RADAU@rt))/20
            residual_c = (c@bc.T-self.prev_c-self.dt*(RADAU@rc))/self.cscale
            residual = np.concatenate((residual_t, residual_c), axis=-1)
            return residual.reshape(residual.shape[:-2]+(-1,))

    def jacobian(self, weights):
        width = len(self.net.offsets)
        # Small batched blocks reduce working memory and reuse BLAS kernels.
        jac = []
        h = 1e-24
        for first in range(0, width, 32):
            offsets = self.net.offsets[first:first+32]
            residuals = self.evaluate(weights[None, :, :]+1j*h*offsets)
            jac.append(residuals.imag/h)
        return np.concatenate(jac).T

    def train(self, settings):
        weights = self.net.guess(self.old, self.cscale)
        residual = self.evaluate(weights, True)
        if residual is None:
            return None
        norm = np.linalg.norm(residual)
        iteration = 0
        for iteration in range(settings.max_iterations):
            if norm < settings.tolerance:
                break
            jac = self.jacobian(weights)
            if not np.isfinite(jac).all():
                return None
            delta = lstsq(jac, -residual, cond=1e-10, check_finite=False,
                          lapack_driver="gelsy")[0].reshape(weights.shape)
            improved = False
            for shrink in range(9):
                proposal = weights+(0.5**shrink)*delta
                r = self.evaluate(proposal, True)
                if r is None:
                    continue
                next_norm = np.linalg.norm(r)
                if next_norm < norm:
                    improved = True
                    break
            if not improved:
                break
            weights, residual = proposal, r
            decrease = norm-next_norm
            norm = next_norm
            if decrease < 2e-8*max(norm, 1e-3):
                break
        if norm > settings.residual_limit:
            return None
        ct, cc, radius, _, ft, fc, mean, G = self.shaped(weights)
        qgrad = self.net.gradient(1.)
        cs, ts = cc[:, -1], ct[:, -1]
        _, k, d, _ = material(ts, cs, self.beta[0])
        mass_gap = np.max(np.abs((1+KAPPA*(cc@self.net.mean_w))**1.5-G))
        bc_gap = max(np.max(np.abs(2*(ct@qgrad)*k-ft))/(self.refr*H_T*20),
                     np.max(np.abs(2*(cc@qgrad)*d-fc))/(self.refr*H_M*self.cscale))
        state = np.stack((ct[-1], cc[-1]))
        metrics = dict(niter=iteration+1, residual=float(norm), mass_gap=float(mass_gap),
                       bc_gap=float(bc_gap), min_c=float(np.min(cc@self.net.phi.T)),
                       min_mean=float(np.min(mean)))
        return state, metrics


def integrate(case, beta, times, settings, net=None, start=None, quiet=True):
    """Evaluate only requested times; no reference states enter the solver."""
    net = net or RadialNetwork(settings)
    start_t, state = (0., net.initial(case["T0"], case["C0"])) if start is None else start
    times = np.asarray(times, dtype=float)
    if times[0] < start_t-1e-12 or np.any(np.diff(times) <= 0):
        raise ValueError("times must be strictly increasing and no earlier than the initial state")
    sw = case["switch"]
    knots = np.unique(np.r_[times, sw if start_t < sw < max(times) else []])
    requested = set(times.tolist())
    results, audit = [], []
    point = start_t
    switch_epoch = start_t
    retries = 0
    for end in knots:
        while point < end-1e-12:
            if abs(point-sw) < 1e-12:
                switch_epoch = sw
            elapsed = max(0., point-switch_epoch)
            startup = min(settings.max_step_h, settings.first_step_h+.65*elapsed)
            dt = min(end-point, startup if elapsed < settings.restart_window_h else settings.max_step_h)
            eq = case["eq"][int(point >= sw-1e-12)]
            for _ in range(8):
                result = ImplicitStep(net, case, beta, eq, state, dt).train(settings)
                if result is not None:
                    break
                retries += 1
                dt /= 2
            if result is None:
                raise RuntimeError(f"Stage solve failed at t={point:g} h, dt={dt:g} h, beta={beta}")
            state, info = result
            point = min(point+dt, end)
            audit.append(dict(t=point, dt=dt, **info))
        if end in requested:
            results.append(state)
    if not quiet:
        print("steps", len(audit), "retries", retries, "max residual", max(x["residual"] for x in audit), flush=True)
    return np.stack(results), audit, retries
