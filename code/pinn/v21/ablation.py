"""Retain the weak Radau equations while relaxing a hard constraint into a loss."""

from dataclasses import dataclass

import numpy as np

from v15.graded_physics import C_REF, H_M, H_T, KAPPA, LATENT, RHO_D0
from v20.stepper import ImplicitStep, RADAU, RadialNetwork, Settings, material


@dataclass(frozen=True)
class Constraint:
    mass: bool = True
    robin: bool = True


MODES = {"full": Constraint(), "soft_mass": Constraint(mass=False),
         "soft_robin": Constraint(robin=False)}


class Network(RadialNetwork):
    def __init__(self, settings, constraint):
        super().__init__(settings)
        self.constraint = constraint
        available = np.arange(self.size) != self.size-2 if constraint.robin else np.ones(self.size, bool)
        self.temperature_indices = np.flatnonzero(available)
        available[0] = not constraint.mass
        self.moisture_indices = np.flatnonzero(available)
        self.free_size = len(self.temperature_indices)+len(self.moisture_indices)
        self.offsets = np.eye(2*self.free_size).reshape(-1, 2, self.free_size)

    def guess(self, state, cscale):
        if self.constraint.mass:
            return super().guess(state, cscale)
        wt = state[0, self.temperature_indices]/20
        wc = state[1, self.moisture_indices]/cscale
        return np.tile(np.r_[wt, wc], (2, 1))


class Step(ImplicitStep):
    def shaped(self, w):
        n = self.net
        c = n.constraint
        split = len(n.temperature_indices)
        ct = np.zeros(w.shape[:-1]+(n.size,), dtype=w.dtype)
        cc = np.zeros_like(ct)
        ct[..., n.temperature_indices] = 20*w[..., :split]
        cc[..., n.moisture_indices] = self.cscale*w[..., split:]
        if c.mass:
            cc[..., 0] = self.old_mean
        ts, cs = ct[..., -1], cc[..., -1]
        target = self.G0-self.dt*self.mass_rate*((cs-self.eq)@RADAU.T)
        capacity, ks, ds, _ = material(ts, cs, self.beta[0])
        if c.mass:
            mean = (target**(2/3)-1)/KAPPA
        else:
            # The reconstructed Robin coefficient contributes to the mean
            # that sets its own radius. Solve the resulting scalar quadratic.
            value = cc@n.mean_w+n.mean_w[-2]*cs
            gain = n.mean_w[-2]*self.refr*self.hm*(cs-self.eq)/(ds*n.slope_factor*np.sqrt(1+KAPPA*C_REF))
            center = .5*KAPPA*gain
            mean = value+gain*(center+np.sqrt(1+KAPPA*value+center**2))
        radius = self.refr*np.sqrt((1+KAPPA*mean)/(1+KAPPA*C_REF))
        rho = RHO_D0*(self.refr/radius)**2
        fc = -radius*self.hm*(cs-self.eq)
        ft = -radius*(H_T*(ts-self.case["Ta"])+LATENT*rho*self.hm*(cs-self.eq))
        if c.robin:
            ct[..., -2] = ts-ft/ks/n.slope_factor
            cc[..., -2] = cs-fc/ds/n.slope_factor
        if c.mass:
            cc += (mean-cc@n.mean_w)[..., None]*n.recenter
        return ct, cc, radius, capacity, ft, fc, mean, target

    def evaluate(self, w, guard=False):
        n = self.net
        equations = super().evaluate(w, guard)
        if equations is None:
            return None
        ct, cc, _, _, ft, fc, mean, target = self.shaped(w)
        extra = [equations]
        if not n.constraint.mass:
            scale = 1.5*KAPPA*np.sqrt(1+KAPPA*self.old_mean)*self.cscale
            extra.append(((1+KAPPA*mean)**1.5-target)/scale)
        if not n.constraint.robin:
            q = n.gradient(1.)
            _, k, d, _ = material(ct[..., -1], cc[..., -1], self.beta[0])
            extra.extend(((2*(ct@q)*k-ft)/(self.refr*H_T*20),
                          (2*(cc@q)*d-fc)/(self.refr*H_M*self.cscale)))
        return np.concatenate(extra, axis=-1)


def integrate(case, beta, times, settings, net, start=None):
    """Same implicit stepping and rejection policy as the frozen v20 solver."""
    from v20.stepper import integrate as full_integrate

    if net.constraint == MODES["full"]:
        return full_integrate(case, beta, times, settings, net, start)
    point, state = (0., net.initial(case["T0"], case["C0"])) if start is None else start
    sw = case["switch"]
    requested = set(times)
    knots = sorted(requested | ({sw} if point < sw < max(times) else set()))
    switch_epoch = point
    results, audit, retries = [], [], 0
    for end in knots:
        while point < end-1e-12:
            if abs(point-sw) < 1e-12:
                switch_epoch = sw
            elapsed = max(0., point-switch_epoch)
            startup = min(settings.max_step_h, settings.first_step_h+.65*elapsed)
            dt = min(end-point, startup if elapsed < settings.restart_window_h else settings.max_step_h)
            eq = case["eq"][int(point >= sw-1e-12)]
            for _ in range(8):
                result = Step(net, case, beta, eq, state, dt).train(settings)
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
    return np.stack(results), audit, retries
