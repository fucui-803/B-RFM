"""Paired strong-form PINNs with a single time domain or sequential windows."""

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.interpolate import CubicSpline
import torch
from torch import nn

from v15.graded_physics import C_REF, H_M, H_T, KAPPA, LATENT, RHO_D0, grid, torch_properties
from v19.references import BETA_STARTS, CUTOFF, SEEDS, SIGMA, write_json
from v19.train import split_times
from v20.inverse import sha
from v21.graph import FixedObjective, adam_steps
from v21.protocol import INDEX, evaluation_times


@dataclass(frozen=True)
class Settings:
    width: int = 64
    radial_nodes: int = 36
    time_nodes: int = 14
    inverse_steps: int = 1800
    inverse_lbfgs: int = 170
    forecast_steps_per_hour: int = 220
    forecast_lbfgs_per_hour: int = 25
    max_window_h: float = 3.


class Grid:
    def __init__(self, device, size):
        self.device = device
        # Composite Gauss nodes in xi^2 resolve the surface layer and the mean.
        cut = np.array([0., .65, .92, .985, 1.])
        u, w = leggauss(size//(len(cut)-1))
        z = ((cut[:-1, None]+cut[1:, None])/2+np.diff(cut)[:, None]*u/2).ravel()
        weight = (np.diff(cut)[:, None]*w/2).ravel()
        self.x = self.tensor(np.r_[np.sqrt(z), 1.])
        self.w = self.tensor(weight)

    def tensor(self, data):
        return torch.as_tensor(data, dtype=torch.float32, device=self.device)


class Field(nn.Module):
    def __init__(self, context, left, right, width, incoming=None):
        super().__init__()
        self.context, self.left, self.right = context, left, right
        self.incoming = incoming
        self.net = nn.Sequential(nn.Linear(3, width), nn.Tanh(), nn.Linear(width, width),
                                 nn.Tanh(), nn.Linear(width, width), nn.Tanh(), nn.Linear(width, 2))
        nn.init.normal_(self.net[-1].weight, std=.01)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x, t):
        elapsed = t-self.left
        z = x.square()
        wall = torch.log1p(-z/1.002)/np.log(.002/1.002)
        features = torch.stack((2*z-1, 2*wall-1, 2*elapsed/(self.right-self.left)-1), -1)
        change = self.net(features)
        if self.incoming is None:
            initial_t, initial_c = self.context["T0"], self.context["C0"]
        else:
            initial_t, initial_c = self.incoming(x, torch.full_like(t, self.left))
        gate = -torch.expm1(-elapsed/.25)
        return (initial_t+20*gate*change[..., 0],
                initial_c*torch.exp((gate*change[..., 1]).clamp(-5., 1.)))

    def jet(self, x, t):
        elapsed = t-self.left
        width = self.right-self.left
        z = x.square()
        normalizer = np.log(.002/1.002)
        wall = torch.log1p(-z/1.002)/normalizer
        dz = 1.002-z
        zero = torch.zeros_like(x)
        # Propagate value, two radial derivatives, and one time derivative.
        f = torch.stack((2*z-1, 2*wall-1, 2*elapsed/width-1), -1)
        fx = torch.stack((4*x, -4*x/(normalizer*dz), zero), -1)
        fxx = torch.stack((zero+4, -4*(1.002+z)/(normalizer*dz.square()), zero), -1)
        ft = torch.stack((zero, zero, zero+2/width), -1)
        jet = torch.stack((f, fx, fxx, ft))
        for linear in self.net[::2]:
            f, fx, fxx, ft = torch.nn.functional.linear(jet, linear.weight.to(x.dtype)).unbind()
            f = f+linear.bias.to(x.dtype)
            if linear is not self.net[-1]:
                f = f.tanh()
                slope = 1-f.square()
                fxx = slope*(fxx-2*f*fx.square())
                fx, ft = slope*fx, slope*ft
                jet = torch.stack((f, fx, fxx, ft))

        if self.incoming is None:
            t0, c0 = self.context["T0"]+zero, self.context["C0"]+zero
            tx0 = cx0 = txx0 = cxx0 = zero
        else:
            t0, tx0, txx0, _, c0, cx0, cxx0, _ = self.incoming.jet(x, torch.full_like(t, self.left))
        gate = -torch.expm1(-elapsed/.25)
        gt = 4*torch.exp(-elapsed/.25)
        amp, ax, axx, at = (gate*y[..., 1] for y in (f, fx, fxx, ft))
        at = at+gt*f[..., 1]
        active = (amp >= -5.) & (amp <= 1.)
        ax, axx, at = ax*active, axx*active, at*active
        scale = amp.clamp(-5., 1.).exp()
        return (t0+20*gate*f[..., 0], tx0+20*gate*fx[..., 0], txx0+20*gate*fxx[..., 0],
                20*(gt*f[..., 0]+gate*ft[..., 0]), c0*scale, (cx0+c0*ax)*scale,
                (cxx0+2*cx0*ax+c0*(axx+ax.square()))*scale, c0*scale*at)


class FrozenTrace:
    def __init__(self, field, x, rule):
        # Interpolating float32 nodal values on the graded mesh can amplify
        # quantization by the inverse squared mesh width in the strong PDE.
        with torch.no_grad():
            nodes = torch.as_tensor(x, dtype=torch.float64, device=rule.device)
            temp, tx, _, _, c, cx, _, _ = field.jet(nodes, torch.full_like(nodes, field.right))
            values = torch.stack((temp, c), -1).cpu().numpy()
            slopes = torch.stack((tx[[0, -1]], cx[[0, -1]]), -1).cpu().numpy()
        spline = CubicSpline(x, values, bc_type=((1, slopes[0]), (1, slopes[1])))
        self.x = nodes
        self.coeff = torch.as_tensor(spline.c, dtype=torch.float64, device=rule.device)
        self.coeff = self.coeff.permute(1, 0, 2).contiguous()

    def jet(self, x, t):
        cell = torch.searchsorted(self.x, x.contiguous(), right=True).sub(1).clamp(0, len(self.x)-2)
        u = (x.to(self.x.dtype)-self.x[cell])[..., None]
        a, b, c, d = self.coeff[cell].unbind(-2)
        value = (((a*u+b)*u+c)*u+d).to(x.dtype)
        first = ((3*a*u+2*b)*u+c).to(x.dtype)
        second = (6*a*u+2*b).to(x.dtype)
        zero = torch.zeros_like(t)
        return value[..., 0], first[..., 0], second[..., 0], zero, value[..., 1], first[..., 1], second[..., 1], zero

    def __call__(self, x, t):
        temp, *_, c, _cx, _cxx, _ct = self.jet(x, t)
        return temp, c


def loss_at(field, time_samples, rule, beta):
    nt, nx = len(time_samples), len(rule.x)
    x = rule.x.expand(nt, nx)
    t = time_samples[:, None].expand_as(x)
    temp, temp_x, temp_xx, temp_t, moisture, c_x, c_xx, c_t = field.jet(x, t)
    cap, conductivity, diffusivity = torch_properties(temp, moisture, beta[0])
    heat_flux, water_flux = conductivity*temp_x, diffusivity*c_x
    source = field.context
    cscale, refr = source["C0"], source["Rref"]
    mean = moisture[:, :-1]@rule.w
    radius = refr*torch.sqrt((1+KAPPA*mean)/(1+KAPPA*C_REF))
    r = radius[:, None]
    safe_c = moisture.clamp(min=.005)
    material_cx = c_x*(moisture >= .005)
    conductivity_x = .20*material_cx/(1+safe_c).square()
    diffusivity_x = diffusivity*(.30*material_cx/safe_c.square()+3850*temp_x/(temp+273.15).square())
    r_t = 3600*(conductivity*temp_xx+conductivity_x*temp_x+heat_flux/x)/(cap*r.square())
    r_c = 3600*(diffusivity*c_xx+diffusivity_x*c_x+water_flux/x)/r.square()
    interior = ((temp_t-r_t)/20).square()+((c_t-r_c)/cscale).square()
    equation = (interior[:, :-1]@rule.w).mean()
    eq = torch.where(time_samples < source["switch"], source["eq"][0], source["eq"][1])
    hm = H_M*torch.exp(beta[1])
    surface = hm*(moisture[:, -1]-eq)
    heat = H_T*(temp[:, -1]-source["Ta"])+LATENT*RHO_D0*(refr/radius).square()*surface
    robin = (((water_flux[:, -1]+radius*surface)/(refr*H_M*cscale)).square()+
             ((heat_flux[:, -1]+radius*heat)/(refr*H_T*20)).square()).mean()
    mass = (((c_t[:, :-1]@rule.w)+7200*surface/radius)/cscale).square().mean()
    return equation, robin, mass


def time_points(field, rng, rule, count, fixed=False):
    left, right = field.left, field.right
    switch = field.context["switch"]
    cuts = [left, switch, right] if left < switch < right else [left, right]
    chunks = []
    for lo, hi in zip(cuts, cuts[1:]):
        size = max(3, round(count*(hi-lo)/(right-left)))
        shift = .5 if fixed else rng.uniform(.05, .95, size)
        fraction = (np.arange(size)+shift)/size
        chunks.append(lo+(hi-lo)*fraction**1.55)
    return np.concatenate(chunks)


def train(model, rule, settings, rng, steps, refine, callback, beta, observations=None):
    # Both controls use identical weighting, total step budget and seeds.
    # Sampling is stratified in time, with equal overall resolution per block.
    raw_beta = beta if observations is not None else None
    parameters = [p for field in model for p in field.net.parameters()]
    if raw_beta is not None:
        parameters.append(raw_beta)
    duration = sum(p.right-p.left for p in model)
    weights = [(p.right-p.left)/duration for p in model]

    def samples(fixed):
        return [time_points(p, rng, rule, round(settings.time_nodes*w)*(1+fixed), fixed)
                for p, w in zip(model, weights)]

    def objective(pts):
        physical_beta = .6*raw_beta.tanh() if raw_beta is not None else beta
        per_window = [loss_at(p, ts, rule, physical_beta) for p, ts in zip(model, pts)]
        interior, robin, balance = (sum(w*x for w, x in zip(weights, column))
                                    for column in zip(*per_window))
        observed = interior.new_zeros(()) if observations is None else observations(model)
        return interior+.30*robin+.20*balance+.012*observed

    schedule = [samples(False) for _ in range(steps)]
    timetables = [rule.tensor(np.stack(t)) for t in zip(*schedule)]
    adam_steps(parameters, objective, timetables, callback)

    fixed = [rule.tensor(t) for t in samples(True)]
    fixed_objective = FixedObjective(parameters, lambda: objective(fixed)) if refine else None
    calls = 0
    lbfgs = torch.optim.LBFGS(parameters, lr=.6, max_iter=refine, max_eval=2*refine,
                              tolerance_grad=1e-8, tolerance_change=5e-9,
                              history_size=20, line_search_fn="strong_wolfe")

    def closure():
        nonlocal calls
        calls += 1
        loss = fixed_objective()
        if calls == 1 or calls % 50 == 0:
            callback("lbfgs", calls, loss)
        return loss

    if refine:
        lbfgs.step(closure)
    callback("done", calls, objective(fixed))


def observation_loss(local, rule, phases):
    groups = []
    for key, sigma in zip(("mass", "temp"), SIGMA):
        time_values, targets = np.asarray(local[key+"_t"]), np.asarray(local[key+"_y"])
        for i, phase in enumerate(phases):
            lo = time_values >= phase.left if i == 0 else time_values > phase.left
            mask = lo & (time_values <= phase.right)
            if mask.any():
                groups.append((i, key, rule.tensor(time_values[mask]),
                               rule.tensor(targets[mask]), float(sigma)))

    def objective(model):
        residuals = []
        for i, key, t, target, sigma in groups:
            if key == "mass":
                x = rule.x[:-1].expand(len(t), -1)
                _, c = model[i](x, t[:, None].expand_as(x))
                value = c@rule.w
            else:
                value, _ = model[i](torch.ones_like(t), t)
            residuals.append(((value-target)/sigma).square())
        return torch.cat(residuals).mean()
    return objective


def save_run(local, public_file, output, method, seed, settings, device):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    rule = Grid(device, settings.radial_nodes)
    rng = np.random.default_rng(seed+72211)
    march = method == "march"
    began = time.monotonic()
    x = grid(513)[0]
    radius = rule.tensor(x)
    output.mkdir(parents=True, exist_ok=False)

    def build(case, ends, incoming=None):
        models = []
        for lo, hi in zip(ends, ends[1:]):
            incoming = Field(case, lo, hi, settings.width, incoming).to(device)
            models.append(incoming)
        return models

    def logger(stage):
        def log(optimizer, step, value):
            loss = float(value.detach().cpu())
            if not np.isfinite(loss):
                raise RuntimeError(f"Non-finite objective in {stage}")
            with (output/"training.jsonl").open("a", encoding="utf8") as stream:
                stream.write(json.dumps(dict(stage=stage, optimizer=optimizer, step=step,
                                             objective=loss, elapsed_s=time.monotonic()-began))+"\n")
        return log

    source, transfer = local["source"], local["transfer"]
    history_edges = [0., source["switch"], CUTOFF] if march else [0., CUTOFF]
    hist = build(source, history_edges)
    raw = nn.Parameter(rule.tensor(np.arctanh(BETA_STARTS[SEEDS.index(seed)]/.6)))
    obs_loss = observation_loss(local, rule, hist)
    train(hist, rule, settings, rng, settings.inverse_steps, settings.inverse_lbfgs,
          logger("inverse"), raw, obs_loss)
    beta = (.6*raw.tanh()).detach()
    with torch.no_grad():
        data_loss = float(obs_loss(hist).cpu())
    for phase in hist:
        phase.requires_grad_(False)
    inverse_s = time.monotonic()-began

    def forward(case, label, start, incoming=None):
        ends = [start, 18.]
        if march:
            if start < case["switch"]:
                ends.insert(1, case["switch"])
            ends = split_times(ends, settings.max_window_h)
        phases = []
        if incoming is not None:
            incoming = FrozenTrace(incoming, x, rule)
        # Difference of cumulative budgets preserves the total after rounding.
        for i, (lo, hi) in enumerate(zip(ends, ends[1:])):
            p = Field(case, lo, hi, settings.width, incoming).to(device)
            span = [p.left-start, p.right-start]
            adam = round(span[1]*settings.forecast_steps_per_hour)-round(span[0]*settings.forecast_steps_per_hour)
            refine = round(span[1]*settings.forecast_lbfgs_per_hour)-round(span[0]*settings.forecast_lbfgs_per_hour)
            train([p], rule, settings, rng, adam, refine, logger(f"{label}_{i+1}"), beta)
            p.requires_grad_(False)
            phases.append(p)
            incoming = FrozenTrace(p, x, rule)
        return phases

    def extract(phases, times):
        result = []
        with torch.no_grad():
            for t in times:
                field = next(p for p in phases if p.left <= t <= p.right)
                values = field(radius, torch.full_like(radius, t))
                result.append(torch.stack(values, -1).cpu().numpy())
        return np.stack(result)

    a = hist+forward(source, "A", CUTOFF, hist[-1])
    b = forward(transfer, "B", 0.)
    time_a, time_b = evaluation_times(source), evaluation_times(transfer)
    pa, pb = extract(a, time_a), extract(b, time_b)
    if not np.isfinite(pa).all() or not np.isfinite(pb).all():
        raise RuntimeError("Non-finite prediction")
    predictions = output/"predictions.npz"
    np.savez_compressed(predictions, xi=x, time_A=time_a, time_B=time_b,
                        A=pa, B=pb, beta=beta.cpu().numpy().astype(float))
    report = dict(method=method, seed=seed, index=local["index"], settings=asdict(settings),
                  inverse_s=inverse_s, total_s=time.monotonic()-began, data_objective=data_loss,
                  beta=beta.cpu().tolist(), public_sha256=sha(public_file),
                  prediction_sha256=sha(predictions))
    write_json(output/"complete.json", report)
    print(json.dumps(report), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--method", choices=("strong", "march"), required=True)
    p.add_argument("--seed", type=int, choices=SEEDS, required=True)
    p.add_argument("--index", type=int, required=True)
    p.add_argument("--smoke", action="store_true")
    arg = p.parse_args()
    public_file = arg.data/"public"/INDEX.format(arg.index, "json")
    local = json.loads(public_file.read_text(encoding="utf8"))
    settings = Settings()
    if arg.smoke:
        settings = Settings(inverse_steps=4, inverse_lbfgs=2,
                            forecast_steps_per_hour=2, forecast_lbfgs_per_hour=1)
    save_run(local, public_file, arg.output, arg.method, arg.seed, settings, torch.device("cuda"))


if __name__ == "__main__":
    main()
