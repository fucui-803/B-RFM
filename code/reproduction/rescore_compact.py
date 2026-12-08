"""Reconstruct saved-output methods against the same reference as the field tests."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np

from build_reference_fields import CHECK_NODES, EXTENDED, NODES, RESULTS, read
import compare_compact_fields as compact
from v19.references import write_json


STUDY = RESULTS / "post_switch_gradient_20261206" / "method_diagnostic" / "compact_fields_robust.json"
FV_KEY = "fv129_compact_near_slope"


def worker(job):
    output, old = job
    index, batch = old["index"], old["batch"]
    token = f"case_{index:03d}"
    inputs = EXTENDED / "data" / "new_cases" / "public" / f"{token}.json"
    case = read(inputs)["source" if batch == "A" else "transfer"]
    with np.load(output / "reference" / "new_cases" / f"{token}_{batch}.npz") as ref:
        beta, times = ref["beta"], ref["early_times"]
        fine, _, _, _ = compact.fv_series(case, beta, ref["fine_early"], NODES, {})
        coarse, _, _, _ = compact.fv_series(case, beta, ref["coarse_early"], CHECK_NODES, {})
    np.testing.assert_array_equal(times, case["switch"] + compact.SECONDS / 3600)
    grid_gap = compact.relative([row[5] for row in coarse], [row[5] for row in fine])
    net = compact.model.RadialNetwork(compact.model.Settings())
    projection = {
        "l2": compact.CompactProjection(net, 0.),
        "slope": compact.CompactProjection(net, .01),
        "near_l2": compact.CompactProjection(net, 0., near_weight=30.),
        "near_slope": compact.CompactProjection(net, .001, near_weight=30.),
    }
    feature, _ = compact.feature_series(case, beta, times, net)
    fields = {"feature": feature}
    for nodes in (65, 97, 129, 257):
        states = compact.simulate(case, beta, times, nodes)
        native, _, compressed, _ = compact.fv_series(case, beta, states, nodes, projection)
        fields[f"fv{nodes}_native"] = native
        fields.update({f"fv{nodes}_compact_{name}": val for name, val in compressed.items()})
    scores = {}
    for name, field in fields.items():
        prior = old["metrics"][name]
        stats = compact.measure(field, fine)
        scores[name] = dict(stats, payload=prior["payload"], cpu_s=prior["cpu_s"])
    plot_arrays = dict(
        seconds=compact.SECONDS, index=index, depth_mm=compact.DENSE_DEPTH_MM,
        error_pct=[scores[key]["dense_gradient_pct"] for key in ("feature", FV_KEY)],
        gradient_ref=[rec[5] for rec in fine], gradient_feature=[rec[5] for rec in feature],
        gradient_fv129=[rec[5] for rec in fields[FV_KEY]],
    )
    row = dict(old, metrics=scores, dense_reference_grid_change_pct=grid_gap)
    return row, plot_arrays


def main(output):
    study = read(STUDY)
    jobs = [(output, row) for row in study["rows"]]
    with ProcessPoolExecutor(6) as pool:
        recalculated = list(pool.map(worker, jobs))
    rows = [row for row, _ in recalculated]
    stats = compact.aggregate(rows)
    record = dict(study, rows=rows, statistics=stats,
                  dense_reference_grid_change_max_pct=max(row["dense_reference_grid_change_pct"] for row in rows))
    eligible = [(row, arrays) for row, arrays in recalculated if row["batch"] == "B"
                and row["index"] not in (90, 94, 98)]
    eligible.sort(key=lambda item: (item[0]["metrics"]["feature"]["dense_gradient_pct"], item[0]["index"]))
    row, arrays = eligible[(len(eligible)-1)//2]
    np.savez_compressed(output / "near_surface_gradients.npz", **arrays)
    write_json(output / "compact_summary.json", record)
    print(f"Rescored {len(rows)} compact-output trajectories. Plot case: {row['index']} B.", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
