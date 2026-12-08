"""Close each inverse trial with the selected implicit state solver."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
from scipy.optimize import least_squares

from v15.graded_physics import grid
from v19.references import BETA_STARTS, CUTOFF, SIGMA, obs, project, simulate, write_json
from v20.inverse import Profile, sha
from v21.ablation import MODES, Network, Settings, integrate
from v21.protocol import INDEX, evaluation_times


class NestedProfile(Profile):
    def __init__(self, public, settings, mode, times):
        super().__init__(public, settings)
        self.net = Network(settings, MODES[mode])
        self.times = np.unique(np.r_[self.mass_times, self.temp_times, times[times <= CUTOFF]])
        self.mass_rows = np.searchsorted(self.times, self.mass_times)
        self.temp_rows = np.searchsorted(self.times, self.temp_times)

    def state(self, beta):
        key = tuple(beta)
        if key not in self.cache:
            self.solves += 1
            coefficients, audit, retries = integrate(self.case, beta, self.times, self.settings, self.net)
            self.retries += retries
            self.cache[key] = (coefficients, audit)
        return self.cache[key]


def run_implicit(local, method, a_times, b_times, x):
    settings = Settings()
    fit = NestedProfile(local, settings, method, a_times)
    start = time.monotonic()
    trials = [least_squares(fit.residual, b, jac=fit.jacobian, bounds=(-.6, .6),
                            max_nfev=26, ftol=2e-7, gtol=1e-6, xtol=2e-7)
              for b in BETA_STARTS]
    if not all(r.success for r in trials):
        raise RuntimeError(f"Least squares incomplete: {[str(r.message) for r in trials]}")
    inverse_s = time.monotonic()-start
    beta = min(trials, key=lambda r: r.cost).x
    historical, audit = fit.state(beta)
    future, audit_a, retry_a = integrate(local["source"], beta, a_times[a_times > CUTOFF],
                                         settings, fit.net, (CUTOFF, historical[-1]))
    b, audit_b, retry_b = integrate(local["transfer"], beta, b_times, settings, fit.net)
    a = np.concatenate((historical[np.searchsorted(fit.times, a_times[a_times <= CUTOFF])], future))
    pa, pb = (np.stack([fit.net.field(state, x) for state in trajectory]) for trajectory in (a, b))
    audit += audit_a+audit_b
    details = dict(max_residual=max(r["residual"] for r in audit),
                   max_mass_gap=max(r["mass_gap"] for r in audit),
                   max_robin_gap=max(r["bc_gap"] for r in audit),
                   iterations=sum(r["niter"] for r in audit), steps=len(audit),
                   inverse_solves=fit.solves, retries=fit.retries+retry_a+retry_b)
    return beta, pa, pb, inverse_s, trials, details


def run_fv(local, a_times, b_times, x):
    start = time.monotonic()
    case, transfer = local["source"], local["transfer"]
    times = np.unique(np.r_[local["mass_t"], local["temp_t"]])
    mi = np.searchsorted(times, local["mass_t"])
    ti = np.searchsorted(times, local["temp_t"])
    n = 65

    def residual(beta):
        table = obs(simulate(case, beta, times, n), n)
        return np.r_[(table[mi, 0]-local["mass_y"])/SIGMA[0],
                     (table[ti, 1]-local["temp_y"])/SIGMA[1]]

    trials = [least_squares(residual, b, method="trf", bounds=(-.6, .6),
                            max_nfev=55, diff_step=1e-3, ftol=2e-8, xtol=2e-8)
              for b in BETA_STARTS]
    if not all(r.success for r in trials):
        raise RuntimeError(f"FV least squares incomplete: {[str(r.message) for r in trials]}")
    inverse_s = time.monotonic()-start
    beta = min(trials, key=lambda r: r.cost).x
    pa = project(simulate(case, beta, a_times, n), n, x)
    pb = project(simulate(transfer, beta, b_times, n), n, x)
    return beta, pa, pb, inverse_s, trials, {}


def run(public, output, method):
    started = time.monotonic()
    local = json.loads(public.read_text(encoding="utf8"))
    time_a, time_b = evaluation_times(local["source"]), evaluation_times(local["transfer"])
    # Score FV as directly as possible against the dense mesh.
    x = grid(513)[0]
    if method == "fv":
        outcome = run_fv(local, time_a, time_b, x)
    else:
        outcome = run_implicit(local, method, time_a, time_b, x)
    beta, pa, pb, inverse_s, trials, details = outcome
    output.mkdir(parents=True, exist_ok=True)
    predictions = output/"predictions.npz"
    np.savez_compressed(predictions, xi=x, time_A=time_a, time_B=time_b, A=pa, B=pb, beta=beta)
    fit = [dict(nfev=int(r.nfev), objective=float(2*r.cost), status=int(r.status),
                beta=r.x.tolist()) for r in trials]
    report = dict(index=local["index"], method=method, inverse_s=inverse_s,
                  total_s=time.monotonic()-started, restarts=fit,
                  beta=beta.tolist(), details=details, public_sha256=sha(public),
                  prediction_sha256=sha(predictions))
    write_json(output/"complete.json", report)
    print(json.dumps(report), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--index", type=int, required=True)
    p.add_argument("--method", choices=(*MODES, "fv"), required=True)
    args = p.parse_args()
    run(args.data/"public"/INDEX.format(args.index, "json"), args.output, args.method)


if __name__ == "__main__":
    main()
