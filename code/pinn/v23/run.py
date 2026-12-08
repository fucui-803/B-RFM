"""Run and score the matched constant-vs-switch humidity-history experiment."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import time

import numpy as np
from scipy.interpolate import PchipInterpolator

from v15.graded_physics import grid
from v19.references import relative, write_json
from v20.inverse import sha
from v21.implicit_runs import run_fv, run_implicit
from v21.protocol import CASES, INDEX
from v21.score import load, score
from v23.design import LEVELS, METHODS, METRICS, build


def solve(job):
    level, method, index, root = job
    public = root/"data"/level/"public"/INDEX.format(index, "json")
    local = load(public)
    ta, tb = (np.asarray(local[key]) for key in ("time_A", "time_B"))
    x = grid(513)[0]
    out = root/"runs"/level/method/f"case_{index:03d}"
    started = time.monotonic()
    outcome = run_fv(local, ta, tb, x) if method == "fv" else run_implicit(local, "full", ta, tb, x)
    beta, a, b, inv, trials, detail = outcome
    out.mkdir(parents=True)
    file = out/"predictions.npz"
    np.savez_compressed(file, xi=x, time_A=ta, time_B=tb, beta=beta, A=a, B=b)
    write_json(out/"complete.json", dict(public_sha256=sha(public), prediction_sha256=sha(file),
               beta=beta.tolist(), inverse_s=inv, total_s=time.monotonic()-started,
               trial_objective=[float(2*t.cost) for t in trials], details=detail))


def score_constant(root, level, method, i):
    out = root/"runs"/level/method/f"case_{i:03d}"
    public = root/"data"/level/"public"/INDEX.format(i, "json")
    file = out/"predictions.npz"
    saved = load(out/"complete.json")
    assert (sha(public), sha(file)) == (saved["public_sha256"], saved["prediction_sha256"])
    with np.load(file) as pred, np.load(root/"data"/"private"/INDEX.format(i, "npz")) as ref:
        err = dict(zip(("D", "hm"), (100*np.abs(np.expm1(pred["beta"]-ref["beta"]))).tolist()))
        for batch in ("A", "B"):
            np.testing.assert_array_equal(pred[f"time_{batch}"], ref[f"time_{batch}"])
            y = PchipInterpolator(pred["xi"], pred[batch][-1:], axis=1)(ref[f"x_{batch}"])
            err[f"{batch}18_C"] = float(relative(y, ref[f"truth_{batch}"][-1:], ref[f"w_{batch}"])[0, 1])
    return dict(index=i, relative_pct=err)


def summarize(rows):
    values = {m: np.array([r["relative_pct"][m] for r in rows]) for m in METRICS}
    stat = {m: dict(mean_pct=float(x.mean()), p90_pct=float(np.percentile(x, 90)),
                    max_pct=float(x.max()), below_5=int((x<5).sum())) for m, x in values.items()}
    return dict(metrics=stat, joint_forecast_below_5=int(((values["A18_C"]<5)&(values["B18_C"]<5)).sum()))


def publish(root, prior, audit):
    rng = np.random.default_rng(92123)
    boot = rng.integers(len(CASES), size=(20000, len(CASES)))
    outcomes = {}
    for level in LEVELS:
        outcomes[level] = {}
        for method in METHODS:
            sw = [score(prior, prior/"data", level, method, i, None) for i in CASES]
            cf = [score_constant(root, level, method, i) for i in CASES]
            comparisons = {}
            for k in METRICS:
                d = np.array([a["relative_pct"][k]-b["relative_pct"][k] for a, b in zip(sw, cf)])
                comparisons[k] = dict(mean_switch_minus_constant_pp=float(d.mean()),
                    bootstrap95_pp=np.percentile(d[boot].mean(axis=1), [2.5, 97.5]).tolist(),
                    count_switch_lower=int((d<0).sum()))
            outcomes[level][method] = dict(switch=summarize(sw), constant=summarize(cf),
                                         comparison=comparisons, rows_switch=sw, rows_constant=cf)
    rows = {key: [r["switch"][key]/r["constant"][key] for r in audit]
            for key in ("min_singular", "transfer_after_projecting_diffusion")}
    write_json(root/"summary.json", dict(cases=CASES, verification="passed", outcomes=outcomes,
               local_sensitivity_ratio_switch_to_constant={
                 k: dict(median=float(np.median(v)), minimum=float(min(v)), maximum=float(max(v)),
                         cases_above_one=sum(x>1 for x in v)) for k,v in rows.items()},
               design_audit=audit))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()
    root, prior = args.output.resolve(), args.prior.resolve()
    root.mkdir(parents=True, exist_ok=False)
    data = root/"data"
    for path in [data/"private", *(data/level/"public" for level in LEVELS)]:
        path.mkdir(parents=True)
    manifest = load(prior/"data"/"manifest.json")["sha256"]
    dependencies = [Path(__file__), Path(__file__).with_name("design.py")]
    deps = {str(p): sha(p) for p in dependencies}
    jobs = [(level, method, i, root) for i in CASES for level in LEVELS for method in METHODS]
    write_json(root/"protocol.json", dict(cases=CASES, jobs=len(jobs),
               primary="full noise_3x: mean paired switch minus constant hm relative percentage error",
               matching="A time-mean Ceq on [0,6]; common A input after 6 and same transfer batch",
               source_sha256=deps))
    finished, errors = 0, []
    begun = time.monotonic()

    def status(state):
        row = dict(state=state, total=len(jobs), completed=finished, failures=errors,
                   elapsed_s=round(time.monotonic()-begun, 1))
        write_json(root/"status.json", row)
        print(row, flush=True)

    status("references")
    with ProcessPoolExecutor(min(args.workers, 12)) as pool:
        audit = list(pool.map(build, [(i, prior/"data", data, manifest) for i in CASES]))
    reference_hash = {str(p): sha(p) for p in sorted(data.glob("**/case_*"))}
    write_json(root/"reference_audit.json", dict(rows=audit, sha256=reference_hash))
    status("running")
    with ProcessPoolExecutor(args.workers) as pool:
        pending = {pool.submit(solve, j): j[:3] for j in jobs}
        for future in as_completed(pending):
            try:
                future.result()
                finished += 1
            except Exception as err:
                errors.append(dict(job=pending[future], message=str(err)))
            status("running")
    if errors:
        status("failed")
        raise SystemExit(1)
    if any(sha(Path(p)) != v for p, v in {**deps, **reference_hash}.items()):
        raise RuntimeError("Input or source checksum changed")
    publish(root, prior, audit)
    status("complete")


if __name__ == "__main__":
    main()
