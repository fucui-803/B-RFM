"""Differentiable segmented PINN with hard mass and optional hard Robin fluxes."""

from dataclasses import dataclass
from math import log
import os

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from numpy.polynomial.legendre import leggauss

from v15.graded_physics import C_REF, H_M, H_T, KAPPA, LATENT, RHO_D0, torch_properties


FUSED_ROOTS = os.environ.get("DRYING_V19_FUSED_ROOTS", "1") == "1"
if FUSED_ROOTS:
    try:
        from v19.cuda_roots import area_forward, mass_forward
    except ImportError:
        FUSED_ROOTS = False


def gauss(n, lo=0., hi=1.):
    x, w = leggauss(n)
    return (lo+hi)/2+(hi-lo)/2*x, (hi-lo)/2*w


class RadialRule:
    def __init__(self, device, radial_order=5, mass_order=12, time_order=3):
        self.device = device
        self.edges = self.tensor([0., .35, .65, .85, .95, .985, 1.])
        cells = [gauss(radial_order, a, b) for a, b in
                 zip([0., .35, .65, .85, .95, .985], [.35, .65, .85, .95, .985, 1.])]
        self.x = self.tensor(np.stack([p[0] for p in cells]))
        self.w = self.x*self.tensor(np.stack([p[1] for p in cells]))
        self.area = self.w.sum(-1)
        self.flat_x = self.x.flatten()
        self.log_mass_weight = (2*self.w.flatten()).log()
        self.trace_x = torch.cat((self.flat_x, self.edges[-1:]))
        self.full_x = torch.cat((self.flat_x, self.edges))
        self.ncells, self.radial_order = self.x.shape
        self.mass_nodes, self.mass_weights = map(self.tensor, gauss(mass_order))
        self.time_nodes, self.time_weights = map(self.tensor, gauss(time_order))

    def tensor(self, x):
        return torch.as_tensor(x, device=self.device, dtype=torch.float32)


class FieldNet(nn.Module):
    """An even radial parametrization, with analytic first spatial derivatives."""

    def __init__(self, width):
        super().__init__()
        self.hidden = nn.ModuleList([nn.Linear(5, width), nn.Linear(width, width),
                                     nn.Linear(width, width)])
        self.out = nn.Linear(width, 2)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, s, x, derivative):
        xx = x.square()[None, :].expand(s.numel(), -1)
        tt = s[:, None].expand(-1, x.numel())
        surface = torch.exp(-12*(1-xx))
        logtime = torch.log1p(24*tt)/log(25)
        v = torch.stack((xx, surface, tt, logtime, tt.sqrt()), -1)
        tangent = None
        if derivative:
            dx = 2*x[None, :].expand_as(xx)
            zero = torch.zeros_like(xx)
            tangent = torch.stack((dx, 12*surface*dx, zero, zero, zero), -1)
        for layer in self.hidden:
            v = layer(v).tanh()
            if derivative:
                tangent = (1-v.square())*F.linear(tangent, layer.weight)
        v = self.out(v)
        if derivative:
            tangent = F.linear(tangent, self.out.weight)
        return v, tangent


def moisture_primitive(x, ambient):
    """G(exp(x)), written without subtracting nearly equal square roots."""
    y = torch.sqrt(ambient+KAPPA*x.exp())
    root_a = ambient**.5
    return 2*y + root_a*(log(KAPPA)+x-2*(y+root_a).log()), y


def scalar_newton(f, lower, upper, start, iterations):
    """Evaluate a monotone solve off graph and restore its implicit derivative."""
    with torch.no_grad():
        x = start
        lo, hi = lower, upper
        for _ in range(iterations):
            resid, slope = f(x)
            lo = torch.where(resid < 0, x, lo)
            hi = torch.where(resid > 0, x, hi)
            candidate = x-resid/slope
            x = torch.where((candidate >= lo) & (candidate <= hi), candidate, (lo+hi)/2)
    resid, slope = f(x)
    return x-resid/slope.detach()


def mass_from_integral(start_m, removal, ambient):
    start = start_m.log()
    base, initial_y = moisture_primitive(start, ambient)
    value = base-removal

    def f(x):
        y, deriv = moisture_primitive(x, ambient)
        return y-value, deriv

    if removal.is_cuda and FUSED_ROOTS:
        x = mass_forward(start, removal, value, ambient, KAPPA)
        resid, slope = f(x)
        return (x-resid/slope.detach()).exp()
    delta = removal/(ambient**.5)
    return scalar_newton(f, start-delta, start+torch.zeros_like(delta),
                         start-removal/initial_y, 6).exp()


def area_multiplier(log_weighted, omega):
    """Unique multiplier restoring the unit quadrature-weighted radial mean."""
    w = omega[None, :]

    def f(x):
        a = log_weighted+x[:, None]*w
        value = a.logsumexp(-1)
        return value, ((a-value[:, None]).exp()*w).sum(-1)

    if log_weighted.is_cuda and FUSED_ROOTS:
        x = area_forward(log_weighted, omega)
        resid, slope = f(x)
        return x-resid/slope.detach()
    log0 = log_weighted.logsumexp(-1)
    bracket = -log0/omega.min()
    zero = torch.zeros_like(bracket)
    return scalar_newton(f, torch.minimum(zero, bracket), torch.maximum(zero, bracket),
                         zero, 8)


def localized_basis(x, eta):
    u = 1-x.square()
    spread = u[None, :]/eta[:, None]
    decay = (-spread).exp()
    return -.5*u*decay, x*decay*(1-spread)


@dataclass
class Descriptor:
    phase: object
    s: torch.Tensor
    log_norm: torch.Tensor
    mass: torch.Tensor
    radius: torch.Tensor
    temp_surface: torch.Tensor
    c_surface: torch.Tensor
    f_heat: torch.Tensor
    f_mass: torch.Tensor
    correction_c: torch.Tensor
    correction_t: torch.Tensor
    eta_c: torch.Tensor
    recenter: torch.Tensor


class Phase:
    def __init__(self, net, case, beta, left, right, eq, hard, rule, previous=None):
        self.net, self.case, self.beta, self.eq = net, case, beta, eq
        self.hard, self.rule, self.previous = hard, rule, previous
        self.left, self.duration = left, right-left
        self.cache = {}
        self.hm = H_M*beta[1].exp()
        self.ambient = 1+KAPPA*eq
        self.mass_rate = 7200*(1+KAPPA*C_REF)**.5/case["Rref"]*self.hm
        self.initial_mean = (previous.mass[0]+previous.phase.eq if previous is not None
                             else rule.tensor(case["C0"]))
        self.start_m = self.initial_mean-eq
        t0s, c0s, dts, dcs = self.initial(rule.edges[-1:])
        r = self.radius(self.initial_mean)
        _, k, d = torch_properties(t0s, c0s, beta[0])
        heat, _ = self.boundary(t0s, c0s, r)
        self.initial_t_correction = heat/k-dts
        self.initial_c_correction = -r*self.hm/d-dcs/(c0s-eq)

    def radius(self, c_mean):
        return self.case["Rref"]*torch.sqrt((1+KAPPA*c_mean)/(1+KAPPA*C_REF))

    def boundary(self, ts, cs, radius):
        rho = RHO_D0*(self.case["Rref"]/radius).square()
        j = self.hm*(cs-self.eq)
        return -radius*(H_T*(ts-self.case["Ta"])+LATENT*rho*j), -radius*j

    def initial(self, x):
        key = (x.data_ptr(), x.numel())
        if key not in self.cache:
            if self.previous is None:
                result = (torch.full_like(x, self.case["T0"]),
                          torch.full_like(x, self.case["C0"]),
                          torch.zeros_like(x), torch.zeros_like(x))
            else:
                result = tuple(v[0] for v in self.previous.phase.coord(self.previous, x))
            # Retain the actual tensor since a temporary slice may be freed.
            self.cache[key] = (x, result)
        return self.cache[key][1]

    def raw(self, s, x, derivative):
        t0, c0, dt0, dc0 = self.initial(x)
        c0 = c0-self.eq
        ell = .2*s.sqrt()
        decay = (-(1-x.square())[None, :]/ell[:, None].clamp_min(1e-10)).exp()
        time_gate = (1-s).square()[:, None]
        lift = .5*ell[:, None]*time_gate*decay
        n, dn = self.net(s, x, derivative)
        # Physical-hour gates are shared by both PINNs and vanish at the interface.
        hours = (self.duration*s)[:, None]
        gt, gc = -torch.expm1(-hours/.75), -torch.expm1(-hours/1.5)
        temp = t0[None, :]+self.initial_t_correction*lift+20*gt*n[..., 0]
        shape_log = c0.log()[None, :]+self.initial_c_correction*lift+gc*n[..., 1]
        if not derivative:
            return temp, shape_log
        lift_x = x*decay*time_gate*(s > 0)[:, None]
        dt = dt0[None, :]+self.initial_t_correction*lift_x+20*gt*dn[..., 0]
        dl = (dc0/c0)[None, :]+self.initial_c_correction*lift_x+gc*dn[..., 1]
        return temp, shape_log, dt, dl

    def mass_and_trace(self, s):
        # The transform tau=s*z^2 resolves the square-root onset.
        z, w = self.rule.mass_nodes, self.rule.mass_weights
        times = torch.cat((s, (s[:, None]*z.square()).flatten()))
        raw_t, raw_log = self.raw(times, self.rule.trace_x, False)
        log_norm = (raw_log[:, :-1]+self.rule.log_mass_weight).logsumexp(-1)
        trace = (raw_log[:, -1]-log_norm).exp()
        n = s.numel()
        integral = ((trace[n:].reshape(n, -1)*(2*w*z)).sum(-1)*s)*self.duration
        mass = mass_from_integral(self.start_m, self.mass_rate*integral, self.ambient)
        return mass, raw_t[:n, -1], self.eq+mass*trace[:n], raw_log[:n, :-1], log_norm[:n]

    def descriptor(self, s):
        mass, surface_t, surface_c, raw_log, log_norm = self.mass_and_trace(s)
        radius = self.radius(mass+self.eq)
        ft, fc = self.boundary(surface_t, surface_c, radius)
        zeros = torch.zeros_like(mass)
        dc, dt, eta, recenter = zeros, zeros, zeros+.16, zeros
        if self.hard:
            _, _, slope_t, slope_log = self.raw(s, self.rule.edges[-1:], True)
            _, k, d = torch_properties(surface_t, surface_c, self.beta[0])
            gate = (s > 0).to(s.dtype)
            dc = (-radius*self.hm/d-slope_log[:, 0])*gate
            dt = (ft/k-slope_t[:, 0])*gate
            # Keep large required slopes local to the surface while retaining chi'(1)=1.
            eta = .16/(1+.13*torch.sqrt(1+dc.square()))
            chi, _ = localized_basis(self.rule.flat_x, eta)
            omega = (1-self.rule.flat_x.square()).square()
            log_weighted = raw_log-log_norm[:, None]+dc[:, None]*chi
            recenter = area_multiplier(log_weighted+self.rule.log_mass_weight, omega)
        return Descriptor(self, s, log_norm, mass, radius, surface_t, surface_c,
                          ft, fc, dc, dt, eta, recenter)

    def coord(self, data, x):
        t, shape_log, dt, dl = self.raw(data.s, x, True)
        shape_log = shape_log-data.log_norm[:, None]
        if self.hard:
            chi, chi_x = localized_basis(x, data.eta_c)
            u = 1-x.square()
            omega, omega_x = u.square(), -4*x*u
            shape_log = shape_log+data.correction_c[:, None]*chi+data.recenter[:, None]*omega
            dl = dl+data.correction_c[:, None]*chi_x+data.recenter[:, None]*omega_x
            b, bx = localized_basis(x, torch.full_like(data.eta_c, .22))
            t = t+data.correction_t[:, None]*b
            dt = dt+data.correction_t[:, None]*bx
        excess = data.mass[:, None]*shape_log.exp()
        return t, self.eq+excess, dt, excess*dl

    def physical(self, start_s, end_s, heat_panels=2):
        rule = self.rule
        # Integrate in sqrt(s) near an initial or humidity-switch boundary layer.
        lo, hi = start_s.sqrt(), end_s.sqrt()
        q = lo[:, None]+(hi-lo)[:, None]*rule.time_nodes
        flux_s = q.square()
        flux_weights = (hi-lo)[:, None]*(2*q*rule.time_weights)
        heat_grid = torch.linspace(0., 1., heat_panels+1, device=rule.device)
        heat_q = lo[:, None]+(hi-lo)[:, None]*heat_grid
        heat_s = heat_q.square()
        heat_mid_s = ((heat_q[:, 1:]+heat_q[:, :-1])/2).square()
        joined = torch.cat((flux_s, heat_s, heat_mid_s), 1)
        desc = self.descriptor(joined.flatten())
        t, c, tx, cx = self.coord(desc, rule.full_x)
        nt = rule.time_nodes.numel()
        nw, ns = joined.shape
        nx = rule.full_x.numel()
        tv, cv = t.reshape(nw, ns, nx), c.reshape(nw, ns, nx)
        te, ce = tv[:, :nt, -rule.edges.numel():], cv[:, :nt, -rule.edges.numel():]
        _, k, d = torch_properties(te, ce, self.beta[0])
        tgrad = tx.reshape(nw, ns, nx)[:, :nt, -rule.edges.numel():]
        cgrad = cx.reshape(nw, ns, nx)[:, :nt, -rule.edges.numel():]
        tf, cf = desc.f_heat.reshape(nw, ns)[:, :nt], desc.f_mass.reshape(nw, ns)[:, :nt]
        # Both methods use the same physical boundary flux in the integral balance.
        ft = torch.cat((k[..., :-1]*tgrad[..., :-1]*rule.edges[:-1], tf[..., None]), -1)
        fc = torch.cat((d[..., :-1]*cgrad[..., :-1]*rule.edges[:-1], cf[..., None]), -1)
        rw = flux_weights*3600*self.duration/desc.radius.reshape(nw, ns)[:, :nt].square()
        flow_t = (rw[..., None]*ft.diff(dim=-1)).sum(1)
        flow_c = (rw[..., None]*fc.diff(dim=-1)).sum(1)
        cn, nr = rule.ncells, rule.radial_order
        t_end = tv[:, nt:nt+heat_panels+1, :cn*nr].reshape(nw, heat_panels+1, cn, nr)
        c_end = cv[:, nt:nt+heat_panels+1, :cn*nr].reshape_as(t_end)
        mt = tv[:, -heat_panels:, :cn*nr].reshape(nw, heat_panels, cn, nr)
        mc = cv[:, -heat_panels:, :cn*nr].reshape_as(mt)
        cap, _, _ = torch_properties(mt, mc, self.beta[0])
        change_t = (cap*t_end.diff(dim=1)*rule.w).sum((1, 3))
        change_c = ((c_end[:, -1]-c_end[:, 0])*rule.w).sum(-1)
        dt = ((end_s-start_s)*self.duration)[:, None]
        scale_c = self.case["C0"]
        a0, _, _ = torch_properties(rule.tensor(self.case["T0"]), rule.tensor(scale_c), self.beta[0])
        rt = (change_t-flow_t)/(rule.area*dt*a0*20)
        rc = (change_c-flow_c)/(rule.area*dt*scale_c)
        heat_global = ((change_t-flow_t).sum(-1)/(.5*dt[:, 0]*a0*20)).square().mean()
        # Blend area and equal-cell weighting to retain surface coverage without
        # letting the thinnest cells dominate the conditioning of the objective.
        cell_weight = .75*rule.area/rule.area.sum()+.25/rule.ncells
        local_t = (rt.square()*cell_weight).sum(-1).mean()
        local_c = (rc.square()*cell_weight).sum(-1).mean()
        local = (local_t+local_c+heat_global)/3
        sbt = (k[..., -1]*tgrad[..., -1]-tf)/(self.case["Rref"]*H_T*20)
        sbc = (d[..., -1]*cgrad[..., -1]-cf)/(self.case["Rref"]*H_M*scale_c)
        robin = (sbt.square().mean()+sbc.square().mean())/2
        return local, robin


def make_phases(case, beta, nets, ends, hard, rule, previous=None):
    phases = []
    for i, net in enumerate(nets):
        left, right = ends[i:i+2]
        eq = case["eq"][int(left >= case["switch"])]
        phase = Phase(net, case, beta, left, right, eq, hard, rule, previous)
        phases.append(phase)
        if i+1 < len(nets):
            previous = phase.descriptor(rule.tensor([1.]))
    return phases


def scalar_window_points(rng, rule, samples):
    span = rng.uniform(.035, .24, samples)
    anchors = rng.uniform(0, 1, samples)
    anchors[:samples//2] **= 2
    anchors[0] = 0.
    left = anchors*(1-span)
    return rule.tensor(left), rule.tensor(left+span)
