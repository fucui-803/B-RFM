"""Inverse fit on source observations, then independent PINN prediction and transfer."""

import argparse
from dataclasses import dataclass, asdict
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from v15.graded_physics import grid, torch_properties, H_M, H_T
from v19.pinn import FieldNet, RadialRule, make_phases, scalar_window_points
from v19.references import BETA_STARTS, CUTOFF, END, SCORING_TIMES, SEEDS, SIGMA, write_json


@dataclass(frozen=True)
class Settings:
    width: int = 40
    windows: int = 5
    mass_order: int = 10
    radial_order: int = 4
    time_order: int = 3
    heat_panels: int = 2
    inverse_steps: int = 900
    future_steps: int = 180
    lbfgs: int = 65
    future_lbfgs: int = 52
    obs_weight: float = .012
    robin_weight: float = .30
    learning_rate: float = .002
    beta_adam_rate_scale: float = .25
    maximum_forecast_hours: float = 3.


def networks(n, settings, device):
    return nn.ModuleList([FieldNet(settings.width).to(device) for _ in range(n)])


def observation_groups(local, ends, rule):
    result = []
    for i, (left, right) in enumerate(zip(ends, ends[1:])):
        for kind, tkey, ykey, sigma in ((0, "mass_t", "mass_y", SIGMA[0]),
                                        (1, "temp_t", "temp_y", SIGMA[1])):
            t, y = np.array(local[tkey]), np.array(local[ykey])
            mask = (t >= left if i == 0 else t > left) & (t <= right)
            if mask.any():
                result.append((i, kind, rule.tensor((t[mask]-left)/(right-left)),
                               rule.tensor(y[mask]), sigma))
    return result


def observed_residual(phases, groups):
    squares = []
    for i, kind, t, target, scale in groups:
        if i >= len(phases):
            continue
        phase = phases[i]
        if kind == 0:
            mass, _, _, _, _ = phase.mass_and_trace(t)
            prediction = mass+phase.eq
        else:
            temp, _ = phase.raw(t, phase.rule.edges[-1:], False)
            prediction = temp[:, 0]
        squares.append(((prediction-target)/scale).square())
    return torch.cat(squares).mean()


def physical(phases, windows, heat_panels):
    losses = [phase.physical(a, b, heat_panels) for phase, (a, b) in zip(phases, windows)]
    return tuple(torch.stack(v).mean() for v in zip(*losses))


def fit_stage(variables, objective, steps, refine, settings, rng, rule, nphase, callback,
              beta_parameter=None):
    sizes = [settings.windows]*nphase
    groups = [dict(params=[p for p in variables if p is not beta_parameter])]
    if beta_parameter is not None:
        groups.append(dict(params=[beta_parameter], lr=settings.learning_rate*settings.beta_adam_rate_scale))
    opt = torch.optim.Adam(groups, lr=settings.learning_rate, foreach=True)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda step: .1+.9*(1+np.cos(np.pi*min(step/max(1, steps), 1.)))/2)

    def step_loss(windows):
        loss, detail = objective(windows)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(variables, 25.0)
        return loss, detail

    for step in range(1, steps+1):
        opt.zero_grad(set_to_none=True)
        windows = [scalar_window_points(rng, rule, n) for n in sizes]
        loss, detail = step_loss(windows)
        opt.step()
        schedule.step()
        if step == 1 or step % 50 == 0 or step == steps:
            callback("adam", step, loss, detail)

    if refine:
        # Deterministic objective of the same resolution across methods/seeds.
        fixed = [scalar_window_points(rng, rule, 2*n) for n in sizes]
        lbfgs = torch.optim.LBFGS(variables, lr=.6, max_iter=refine,
                                  max_eval=2*refine, history_size=18,
                                  tolerance_grad=1e-8, tolerance_change=5.e-9,
                                  line_search_fn="strong_wolfe")
        calls = 0

        def closure():
            nonlocal calls
            calls += 1
            lbfgs.zero_grad(set_to_none=True)
            loss, detail = objective(fixed)
            loss.backward()
            if calls in (1, 25) or calls % 50 == 0:
                callback("lbfgs", calls, loss, detail)
            return loss

        lbfgs.step(closure)
        with torch.no_grad():
            loss, detail = objective(fixed)
        callback("lbfgs_done", calls, loss, detail)


def extract(phases, times, x):
    answers = []
    for t in times:
        phase = next(p for p in phases if p.left <= t <= p.left+p.duration+1e-8)
        desc = phase.descriptor(phase.rule.tensor([(t-phase.left)/phase.duration]))
        temp, c, _, _ = phase.coord(desc, x)
        answers.append(torch.stack((temp[0], c[0]), -1))
    return torch.stack(answers)


def audit(phases, rule):
    """Evaluate Robin mismatch, state continuity, positivity and integrated balance."""
    rows = []
    for p in phases:
        s = rule.tensor(np.r_[0., .002, .01, np.linspace(.04, 1., 40)])
        desc = p.descriptor(s)
        t, c, tx, cx = p.coord(desc, rule.full_x)
        _, ks, ds = torch_properties(t[:, -1], c[:, -1], p.beta[0])
        area_mean = (c[:, :rule.flat_x.numel()]*rule.w.flatten()*2).sum(-1)
        err_c = (ds[1:]*cx[1:, -1]-desc.f_mass[1:]).abs().max()
        err_t = (ks[1:]*tx[1:, -1]-desc.f_heat[1:]).abs().max()
        t0, c0, _, _ = p.initial(rule.full_x)
        rows.append(dict(left=p.left, right=p.left+p.duration, min_c=float(c.min().cpu()),
                         max_area_relative_pct=float((area_mean-desc.mass-p.eq).abs().max().cpu())*100/p.case["C0"],
                         max_robin_c_scaled_pct=float(err_c.cpu())*100/(p.case["Rref"]*H_M*p.case["C0"]),
                         max_robin_t_scaled_pct=float(err_t.cpu())*100/(p.case["Rref"]*H_T*20),
                         max_interface_c_relative_pct=float(((c[0]-c0)/c0).abs().max().cpu())*100,
                         max_interface_t_relative_pct=float(((t[0]-t0)/(t0+273.15)).abs().max().cpu())*100))
    return rows


def split_times(major_boundaries, cap):
    knots = [major_boundaries[0]]
    for lo, hi in zip(major_boundaries, major_boundaries[1:]):
        pieces = int(np.ceil((hi-lo)/cap))
        knots.extend(np.linspace(lo, hi, pieces+1)[1:].tolist())
        knots[-1] = hi
    return knots


def train_case(local, output, variant, seed, settings, device, restored_history=None):
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.set_float32_matmul_precision("highest")
    rng = np.random.default_rng(seed*100+5000)
    hard = variant == "dual"
    rule = RadialRule(device, settings.radial_order, settings.mass_order, settings.time_order)
    source, transfer = local["source"], local["transfer"]
    hist_nets = networks(2, settings, device)
    ends_a = split_times([CUTOFF, END], settings.maximum_forecast_hours)
    ends_b = split_times([0., transfer["switch"], END], settings.maximum_forecast_hours)
    needs_a, needs_b = len(ends_a)-1, len(ends_b)-1
    future_nets = networks(needs_a+needs_b, settings, device)
    start_beta = BETA_STARTS[SEEDS.index(seed)]
    raw_beta = nn.Parameter(rule.tensor(np.arctanh(start_beta/.6)))
    boundaries = [0., source["switch"], CUTOFF]
    observations = observation_groups(local, boundaries, rule)
    start = time.monotonic()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    progress_file = output/"training.jsonl"

    def log_progress(stage):
        def callback(optimizer, step, loss, detail):
            vector = torch.stack((loss.detach(), *(v.detach() for v in detail),
                                  *(.6*raw_beta.detach().tanh()))).cpu().numpy()
            if not np.isfinite(vector).all():
                raise RuntimeError(f"Nonfinite loss in {stage} at {step}")
            row = dict(stage=stage, optimizer=optimizer, step=step, loss=float(vector[0]),
                       local=float(vector[1]), robin=float(vector[2]), observations=float(vector[3]),
                       beta=vector[4:].tolist(), elapsed_s=time.monotonic()-start)
            with progress_file.open("a", encoding="utf8") as f:
                f.write(json.dumps(row)+"\n")
            print(json.dumps(row), flush=True)
        return callback

    def objective(nphase):
        def eval_at(windows):
            phases = make_phases(source, .6*raw_beta.tanh(), hist_nets[:nphase],
                                 boundaries[:nphase+1], hard, rule)
            lp, lb = physical(phases, windows, settings.heat_panels)
            lo = observed_residual(phases, observations)
            loss = lp+settings.obs_weight*lo
            if not hard:
                loss = loss+settings.robin_weight*lb
            return loss, (lp, lb, lo)
        return eval_at

    if restored_history is None:
        warm = max(1, settings.inverse_steps//4)
        fit_stage(list(hist_nets[0].parameters())+[raw_beta],
                  objective(1), warm, 0, settings, rng, rule, 1,
                  log_progress("inverse_before_switch"), raw_beta)
        fit_stage(list(hist_nets.parameters())+[raw_beta], objective(2),
                  settings.inverse_steps-warm, settings.lbfgs, settings, rng, rule, 2,
                  log_progress("inverse_joint"), raw_beta)
        beta = (.6*raw_beta.tanh()).detach()
    else:
        assert local["split"] == "dev", "Development-only restoration"
        source_info = json.loads((restored_history.parent/"complete.json").read_text(encoding="utf8"))
        assert (local["index"], variant, seed) == (source_info["index"], source_info["variant"], source_info["seed"])
        saved = torch.load(restored_history, map_location=device, weights_only=True)
        hist_nets.load_state_dict(saved["historical"])
        beta = saved["beta"].detach()
        with torch.no_grad():
            raw_beta.copy_((beta/.6).clamp(-1+1e-7, 1-1e-7).atanh())

    with torch.no_grad():
        hist = make_phases(source, beta, hist_nets, boundaries, hard, rule)
        init = hist[-1].descriptor(rule.tensor([1.]))
        obs_training = float(observed_residual(hist, observations).cpu())
    hist_nets.requires_grad_(False)
    inverse_elapsed = time.monotonic()-start

    def march(case, nets, ends, incoming, name):
        phases = []
        for k, net in enumerate(nets):
            with torch.no_grad():
                phase = make_phases(case, beta, [net], ends[k:k+2], hard, rule, incoming)[0]

            def objective_forecast(windows):
                lp, lb = phase.physical(*windows[0], settings.heat_panels)
                return lp+(0 if hard else settings.robin_weight)*lb, (lp, lb, lp.new_zeros(()))

            fit_stage(list(net.parameters()), objective_forecast, settings.future_steps,
                      settings.future_lbfgs, settings, rng, rule, 1, log_progress(f"{name}_{k+1}"))
            net.requires_grad_(False)
            with torch.no_grad():
                incoming = phase.descriptor(rule.tensor([1.]))
            phases.append(phase)
        return phases

    a = march(source, future_nets[:needs_a], ends_a, init, "future_A")
    b = march(transfer, future_nets[needs_a:], ends_b, None, "transfer_B")

    with torch.no_grad():
        x = rule.tensor(grid(129)[0])
        p_a = extract(hist+a, SCORING_TIMES, x).cpu().numpy()
        p_b = extract(b, SCORING_TIMES, x).cpu().numpy()
        structural = audit(hist+a+b, rule)
        # Independent, finer quadrature and denser flux time points for audit.
        fine_rule = RadialRule(device, settings.radial_order+3, settings.mass_order+6,
                               settings.time_order+2)
        fine_hist = make_phases(source, beta, hist_nets, boundaries, hard, fine_rule)
        fine_a = make_phases(source, beta, future_nets[:needs_a], ends_a, hard, fine_rule,
                             fine_hist[-1].descriptor(fine_rule.tensor([1.])))
        fine_b = make_phases(transfer, beta, future_nets[needs_a:], ends_b, hard, fine_rule)
        fine_p_a = extract(fine_hist+fine_a, SCORING_TIMES, x).cpu().numpy()
        fine_p_b = extract(fine_b, SCORING_TIMES, x).cpu().numpy()
        audit_fine = audit(fine_hist+fine_a+fine_b, fine_rule)
    if not np.isfinite(np.r_[p_a.ravel(), p_b.ravel(), fine_p_a.ravel(), fine_p_b.ravel()]).all():
        raise RuntimeError("Nonfinite saved predictions")
    tmp = output/"predictions.tmp.npz"
    np.savez_compressed(tmp, A=p_a, B=p_b, A_high_quad=fine_p_a, B_high_quad=fine_p_b,
                        xi=grid(129)[0], times=SCORING_TIMES)
    tmp.replace(output/"predictions.npz")
    torch.save(dict(historical=hist_nets.state_dict(), future=future_nets.state_dict(),
                    beta=beta.cpu(), settings=asdict(settings)), output/"weights.pt")
    result = dict(variant=variant, seed=seed, index=local["index"], split=local["split"],
                  beta=beta.cpu().tolist(), observation_objective=obs_training,
                  future_knots_A=ends_a, future_knots_B=ends_b,
                  history_restored=str(restored_history) if restored_history else None,
                  settings=asdict(settings), audit=structural, audit_higher_quad=audit_fine,
                  inverse_s=inverse_elapsed, elapsed_s=time.monotonic()-start,
                  peak_cuda_mib=(torch.cuda.max_memory_reserved()/2**20 if device.type == "cuda" else 0))
    write_json(output/"complete.json", result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--public", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--variant", choices=("mass", "dual"), required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, default=SEEDS[0])
    parser.add_argument("--settings", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--history-from", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    local = json.loads(args.public.read_text(encoding="utf8"))
    settings = Settings(**json.loads(args.settings.read_text(encoding="utf8")))
    args.out.mkdir(parents=True, exist_ok=False)
    result = train_case(local, args.out, args.variant, args.seed, settings, torch.device(args.device),
                        args.history_from)
    print("completed", result["variant"], result["elapsed_s"], flush=True)


if __name__ == "__main__":
    main()
