"""Verify the locked paired matrix before viewing aggregate scores."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator

from v19.references import SEEDS, relative, write_json
from v20.inverse import sha
from v21.protocol import CASES, EVENT_OFFSETS, INDEX, SCENARIOS, SHELL_RADIUS, evaluation_times
from v21.queue import job_path


METRICS = ("D", "hm", "A18_C", "B18_C", "A18_T", "B18_T",
           "A_event15_shell_C", "A_event30_shell_C", "B_event15_shell_C", "B_event30_shell_C")


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def score(root, data, scenario, method, index, seed):
    group = job_path(root, (scenario, method, index, seed))
    report = load(group/"complete.json")
    public = data/scenario/"public"/INDEX.format(index, "json")
    digest = sha(group/"predictions.npz")
    if (report["public_sha256"], report["prediction_sha256"]) != (sha(public), digest):
        raise RuntimeError(f"Input or output changed for {group}")
    case = load(public)
    values = {}
    with np.load(group/"predictions.npz") as pred, np.load(data/scenario/"private"/INDEX.format(index, "npz")) as ref:
        values["D"], values["hm"] = (100*np.abs(np.expm1(pred["beta"]-ref["beta"]))).tolist()
        if not np.allclose(pred["beta"], report["beta"], rtol=1e-8, atol=1e-9):
            raise RuntimeError(f"Parameter log disagrees with the saved prediction for {group}")
        for label, key in (("A", "source"), ("B", "transfer")):
            times, xi, weight = ref[f"time_{label}"], ref[f"x_{label}"], ref[f"w_{label}"]
            if not np.array_equal(times, pred[f"time_{label}"]) or not np.array_equal(times, evaluation_times(case[key])):
                raise RuntimeError(f"Time axis mismatch for {group}, {label}")
            exact = ref[f"truth_{label}"]
            field = PchipInterpolator(pred["xi"], pred[label], axis=1)(xi)
            if not np.isfinite(field).all():
                raise RuntimeError(f"Nonfinite scores for {group}")
            values[f"{label}18_T"], values[f"{label}18_C"] = relative(field, exact, weight)[-1].tolist()
            mask = xi >= SHELL_RADIUS
            event_indices = np.searchsorted(times, case[key]["switch"]+np.asarray(EVENT_OFFSETS))
            er = relative(field[event_indices][:, mask], exact[event_indices][:, mask], weight[mask])
            values[f"{label}_event15_shell_C"], values[f"{label}_event30_shell_C"] = er[:, 1].tolist()
    return dict(index=index, method=method, scenario=scenario, seed=seed,
                relative_pct=values, total_s=report["total_s"], inverse_s=report["inverse_s"],
                data_objective=report.get("data_objective"), diagnostics=report.get("details"))


def summarize(rows):
    data = np.asarray([[r["relative_pct"][k] for k in METRICS] for r in rows])
    metrics = {}
    for col, k in zip(data.T, METRICS):
        metrics[k] = dict(mean_pct=float(col.mean()), p90_pct=float(np.percentile(col, 90)),
                          max_pct=float(col.max()), below_5=int(np.sum(col < 5.)))
    columns = [METRICS.index(key) for key in ("A18_C", "B18_C")]
    dual_pass = np.all(data[:, columns] < 5., axis=1)
    timing = [r["total_s"] for r in rows]
    return dict(cases=len(rows), both_forecasts_below_5=int(dual_pass.sum()),
                forecast_gate_misses=[r["index"] for r, ok in zip(rows, dual_pass) if not ok],
                metrics=metrics, median_wall_s=float(np.median(timing)))


def paired(full, other, boots):
    if [r["index"] for r in full] != [r["index"] for r in other]:
        raise RuntimeError("Unpaired scores")
    d = np.asarray([[b["relative_pct"][key]-a["relative_pct"][key] for key in METRICS]
                    for a, b in zip(full, other)])
    bounds = np.percentile(d[boots].mean(axis=1), [2.5, 97.5], axis=0).T
    return {k: dict(mean_other_minus_full_percentage_points=float(d[:, i].mean()),
                    bootstrap95_percentage_points=bound.tolist(),
                    cases_full_lower=int((d[:, i] > 0).sum()))
            for i, (k, bound) in enumerate(zip(METRICS, bounds))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    args = p.parse_args()
    root, data = args.root, args.root/"data"
    for rel, digest in load(data/"manifest.json")["sha256"].items():
        if sha(data/rel) != digest:
            raise RuntimeError(f"Reference checksum mismatch: {rel}")
    for queue in ("cpu", "gpu"):
        status = load(root/f"{queue}_status.json")
        if status["state"] != "complete" or status["total"] != status["completed"]:
            raise RuntimeError(f"Unfinished {queue} matrix")
        protocol = load(root/f"{queue}_protocol.json")
        src = Path(__file__).resolve().parents[1]
        if any(sha(src/path) != digest for path, digest in protocol["source_sha256"].items()):
            raise RuntimeError(f"{queue} source hash changed")
    rng = np.random.default_rng(32214)
    bootstrap = rng.integers(len(CASES), size=(20000, len(CASES)))
    outcomes = {}
    for scenario in SCENARIOS:
        methods = (("full", "soft_mass", "soft_robin", "fv", "strong", "march")
                   if scenario == "nominal" else ("full", "fv"))
        per_case, seeds = {}, {}
        for method in methods:
            if method in ("strong", "march"):
                rows = [[score(root, data, scenario, method, idx, seed) for seed in SEEDS] for idx in CASES]
                # Select each MLP start using only its sparse historical observations.
                per_case[method] = [min(starts, key=lambda r: r["data_objective"]) for starts in rows]
                seeds[method] = rows
            else:
                per_case[method] = [score(root, data, scenario, method, idx, None) for idx in CASES]
        outcomes[scenario] = dict(summary={k: summarize(v) for k, v in per_case.items()},
                                  paired={k: paired(per_case["full"], v, bootstrap)
                                          for k, v in per_case.items() if k != "full"},
                                  case_rows=per_case, all_seed_rows=seeds)
    write_json(root/"study_summary.json", dict(cases=CASES, shell_radius=SHELL_RADIUS,
               event_offsets_h=EVENT_OFFSETS, verification="passed", outcomes=outcomes))
    print("Verified paired results", [len(outcomes[s]["summary"]) for s in SCENARIOS], flush=True)


if __name__ == "__main__":
    main()
