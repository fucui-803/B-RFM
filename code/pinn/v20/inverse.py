"""Profile two physical multipliers through repeated physics-only PINN solves."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares

from v15.graded_physics import grid
from v19.references import BETA_STARTS, CUTOFF, SCORING_TIMES, SIGMA, relative, write_json
from v20.stepper import RadialNetwork, Settings, integrate


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Profile:
    def __init__(self, public, settings):
        self.public, self.settings = public, settings
        self.case = public["source"]
        self.net = RadialNetwork(settings)
        self.mass_times = np.asarray(public["mass_t"])
        self.temp_times = np.asarray(public["temp_t"])
        self.times = np.unique(np.r_[self.mass_times, self.temp_times,
                                   SCORING_TIMES[SCORING_TIMES <= CUTOFF]])
        self.mass_rows = np.searchsorted(self.times, self.mass_times)
        self.temp_rows = np.searchsorted(self.times, self.temp_times)
        self.mass_y = np.asarray(public["mass_y"])
        self.temp_y = np.asarray(public["temp_y"])
        self.cache = {}
        self.solves = 0
        self.retries = 0

    def state(self, beta):
        key = tuple(beta)
        if key not in self.cache:
            self.solves += 1
            coefficients, audit, retries = integrate(self.case, beta, self.times, self.settings, self.net)
            self.retries += retries
            self.cache[key] = (coefficients, audit)
        return self.cache[key]

    def residual(self, beta):
        coeff, _ = self.state(beta)
        mass = coeff[self.mass_rows, 1]@self.net.mean_w
        temp = coeff[self.temp_rows, 0, -1]
        return np.r_[(mass-self.mass_y)/SIGMA[0], (temp-self.temp_y)/SIGMA[1]]

    def jacobian(self, beta):
        base = self.residual(beta)
        columns = []
        for i in range(2):
            delta = 2e-4 if beta[i] <= .6-2e-4 else -2e-4
            move = np.eye(2)[i]*delta
            columns.append((self.residual(beta+move)-base)/delta)
        return np.column_stack(columns)


def fit_case(job):
    public_file, output, settings = job
    local = json.loads(public_file.read_text(encoding="utf8"))
    index = local["index"]
    group = output/f"case_{index:03d}"
    group.mkdir(exist_ok=False)
    start = time.monotonic()
    fit = Profile(local, settings)
    records, candidates = [], []
    for j, beta0 in enumerate(BETA_STARTS):
        attempt = least_squares(fit.residual, beta0, method="trf", jac=fit.jacobian,
                                bounds=(-.6, .6), max_nfev=26, ftol=2.e-7,
                                gtol=1.e-6, xtol=2.e-7)
        if not attempt.success or not np.isfinite(attempt.cost):
            raise RuntimeError(f"Start {j} optimization failed for case {index}: {attempt.message}")
        candidates.append(attempt)
        records.append(dict(start=j, beta0=beta0.tolist(), beta=attempt.x.tolist(),
                            objective=float(2*attempt.cost), nfev=int(attempt.nfev),
                            njev=int(attempt.njev), status=int(attempt.status),
                            elapsed_s=time.monotonic()-start))
        write_json(group/"starts.json", records)
    best = min(candidates, key=lambda r: r.cost)
    beta = best.x
    inverse_elapsed = time.monotonic()-start
    hist, audit = fit.state(beta)
    a_future, audit_a, retry_a = integrate(local["source"], beta, SCORING_TIMES[SCORING_TIMES > CUTOFF],
                                          settings, fit.net, start=(CUTOFF, hist[-1]))
    b, audit_b, retry_b = integrate(local["transfer"], beta, SCORING_TIMES, settings, fit.net)
    a_hist = hist[np.searchsorted(fit.times, SCORING_TIMES[SCORING_TIMES <= CUTOFF])]
    a = np.concatenate((a_hist, a_future))
    x = grid(513)[0]
    fields = {label: np.stack([fit.net.field(c, x) for c in coeff])
              for label, coeff in (("A", a), ("B", b))}
    all_audit = audit+audit_a+audit_b
    if not all(np.isfinite(y).all() for y in fields.values()):
        raise RuntimeError("Non-finite PINN predictions")
    tmp = group/"stage.tmp.npz"
    np.savez_compressed(tmp, xi=x, times=SCORING_TIMES, beta=beta, coeff_A=a, coeff_B=b, **fields)
    tmp.replace(group/"predictions.npz")
    report = dict(index=index, beta_hat=beta.tolist(), objective=float(2*best.cost),
                  inverse_s=inverse_elapsed, total_s=time.monotonic()-start,
                  forward_solves_for_inverse=fit.solves, inverse_retry_count=fit.retries,
                  forecast_retry_count=retry_a+retry_b, settings=asdict(settings), starts=records,
                  stage_checks=dict(max_residual=max(r["residual"] for r in all_audit),
                                    max_discrete_mass_residual=max(r["mass_gap"] for r in all_audit),
                                    max_robin_residual=max(r["bc_gap"] for r in all_audit),
                                    min_moisture=min(r["min_c"] for r in all_audit)),
                  public_sha256=sha(public_file), prediction_sha256=sha(group/"predictions.npz"))
    write_json(group/"complete.json", report)
    return index, report["total_s"]


def score(index, data, output):
    name = f"case_{index:03d}"
    group = output/name
    facts = json.loads((group/"complete.json").read_text(encoding="utf8"))
    source = data/"public"/f"{name}.json"
    assert facts["public_sha256"] == sha(source)
    assert facts["prediction_sha256"] == sha(group/"predictions.npz")
    fv = json.loads((data/"fv"/f"{name}.json").read_text(encoding="utf8"))
    with np.load(group/"predictions.npz") as pred, np.load(data/"private"/f"{name}.npz") as ref:
        assert np.array_equal(pred["times"], SCORING_TIMES)
        assert np.allclose(pred["beta"], facts["beta_hat"])
        result = dict(index=index,
                      parameter_pct=(100*np.abs(np.expm1(pred["beta"]-ref["beta"]))).tolist(),
                      fv_parameter_pct=(100*np.abs(np.expm1(np.asarray(fv["beta"])-ref["beta"]))).tolist())
        for label in ("A", "B"):
            x, w, truth = ref["x_"+label], ref["w_"+label], ref["truth_"+label]
            field = PchipInterpolator(pred["xi"], pred[label], axis=1)(x)
            result[f"eval_{label}"] = relative(field, truth, w).tolist()
            result[f"fv_eval_{label}"] = fv["eval_"+label]
            surface = x >= .85
            result[f"surface_{label}"] = relative(field[:, surface], truth[:, surface], w[surface]).tolist()
    result["passes_both_forecast_5pct"] = max(result["eval_A"][-1][1], result["eval_B"][-1][1]) < 5.
    result["inverse_s"] = facts["inverse_s"]
    result["total_s"] = facts["total_s"]
    result["audits"] = facts["stage_checks"]
    result["n_forward_solves"] = facts["forward_solves_for_inverse"]
    result["three_starts_parameter_spread_pct"] = (
        100*np.abs(np.expm1(np.ptp([r["beta"] for r in facts["starts"]], axis=0)))).tolist()
    return result


def summarize(rows, settings):
    summary = dict(rows=rows, settings=asdict(settings),
                   target="Both final moisture field relative errors strictly below 5% per case")
    for key, column in (("implicit_PINN", ""), ("FV65", "fv_")):
        values = np.asarray([r[column+"parameter_pct"] +
                             [r[column+"eval_A"][2][1], r[column+"eval_A"][3][1],
                              r[column+"eval_A"][4][1], r[column+"eval_B"][3][1], r[column+"eval_B"][4][1]]
                             for r in rows])
        summary[key] = dict(metric_order=["D", "hm", "A_cutoff", "A_plus6", "A_plus12", "B_12", "B_18"],
                            mean_pct=values.mean(0).tolist(), p90_pct=np.percentile(values, 90, axis=0).tolist(),
                            max_pct=values.max(0).tolist(),
                            both_below_5=int(((values[:, 4] < 5) & (values[:, 6] < 5)).sum()),
                            per_metric_below_5=(values < 5).sum(0).tolist())
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gate", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--indices", type=int, nargs="+", required=True)
    parser.add_argument("--max-step", type=float, default=.25)
    args = parser.parse_args()
    gate = json.loads(args.gate.read_text(encoding="utf8"))
    if not gate["passes"]:
        raise RuntimeError("Known-parameter development gate did not pass")
    if len(set(args.indices)) != len(args.indices):
        raise ValueError("Duplicate case identifiers")
    args.output.mkdir(parents=True, exist_ok=False)
    settings = Settings(max_step_h=args.max_step)
    public = [args.data/"public"/f"case_{i:03d}.json" for i in args.indices]
    source = Path(__file__).resolve().parents[1]
    dependencies = sorted((source/"v20").glob("*.py"))+[source/"v19/references.py", source/"v15/graded_physics.py"]
    hashes = {str(p.relative_to(source)): sha(p) for p in dependencies}
    write_json(args.output/"protocol.json", dict(indices=args.indices, settings=asdict(settings),
               SHA256=hashes, public_sha256={p.name: sha(p) for p in public},
               known_parameter_gate_sha256=sha(args.gate),
               physical_multistarts=BETA_STARTS.tolist(), reference_access="after all predictions saved"))
    jobs = [(p, args.output, settings) for p in public]
    started = time.monotonic()
    completed, failures = [], []

    def status(state):
        row = dict(state=state, completed=len(completed), total=len(jobs), failures=failures,
                   elapsed_s=time.monotonic()-started, workers=args.workers)
        write_json(args.output/"status.json", row)
        print(json.dumps(row), flush=True)

    status("inverse")
    with ProcessPoolExecutor(args.workers) as pool:
        running = {pool.submit(fit_case, item): i for i, item in zip(args.indices, jobs)}
        for future in as_completed(running):
            try:
                index, elapsed = future.result()
                completed.append(index)
                print("case", index, "seconds", elapsed, flush=True)
            except Exception as error:
                failures.append(dict(index=running[future], error=str(error)))
            status("inverse")
    if failures:
        status("failed")
        raise SystemExit(1)
    if any(sha(source/p) != h for p, h in hashes.items()):
        status("source_changed")
        raise SystemExit(1)
    rows = [score(i, args.data, args.output) for i in sorted(completed)]
    summary = summarize(rows, settings)
    write_json(args.output/"summary.json", summary)
    status("complete")


if __name__ == "__main__":
    main()
