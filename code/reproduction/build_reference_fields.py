"""Generate 1025-node scoring fields and 513-node convergence checks."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from unified_fv_reference import simulate
from v15.graded_physics import grid
from v19.references import SCORING_TIMES, project, relative, write_json
from v21.protocol import BOUNDARY_OFFSETS, CASES
from v22.design import NEW_CASES


RESULTS = Path("results")
OLD = RESULTS / "v21_paired_20261119"
EXTENDED = RESULTS / "v22_extended_20261119"
HUMIDITY = RESULTS / "v23_humidity_pair_20261122"
DEV = RESULTS / "v20_implicit_pinn_20261119" / "forward_tight"
NODES = 1025
CHECK_NODES = 513
PRECISION = (3e-10, 5)
SECONDS = np.array([15, 30, 60, 120, 300])


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def configuration(group, index, label):
    token = f"case_{index:03d}"
    setup = "source" if label == "A" else "transfer"
    if group == "new_cases":
        data = EXTENDED / "data" / group
        baseline = data / "private" / f"{token}.npz"
        public = data / "public" / f"{token}.json"
    elif group == "constant":
        data = HUMIDITY / "data"
        baseline = data / "private" / f"{token}.npz"
        public = data / "nominal" / "public" / f"{token}.json"
    elif group == "dev":
        from v19.references import config
        _, case_a, case_b, beta = config(index, "dev")
        return (case_a if label == "A" else case_b), beta, SCORING_TIMES, np.array([])
    else:
        data = OLD / "data" / group
        baseline = data / "private" / f"{token}.npz"
        public = data / "public" / f"{token}.json"
    case = read(public)[setup]
    if group == "boundary_bias":
        case = dict(case, eq=(np.asarray(case["eq"]) + BOUNDARY_OFFSETS).tolist())
    with np.load(baseline) as archive:
        beta, times = archive["beta"], archive[f"time_{label}"]
    early = case["switch"] + SECONDS / 3600 if group == "new_cases" else np.array([])
    return case, beta, times, early


def one(job):
    group, index, label, output = job
    case, beta, times, early = configuration(group, index, label)
    requested = np.unique(np.r_[times, early])
    fine, finer_gap = simulate(case, beta, requested, NODES, PRECISION)
    coarse, coarse_gap = simulate(case, beta, requested, CHECK_NODES, PRECISION)
    xi, _, weight = grid(NODES)
    truth = np.stack((fine[:, :NODES], fine[:, NODES:]), axis=-1)
    regrid = project(coarse, CHECK_NODES, xi)
    outer = xi >= .85
    full_gap = relative(regrid, truth, weight)
    shell_gap = relative(regrid[:, outer], truth[:, outer], weight[outer])
    assert max(finer_gap, coarse_gap) < 1e-8
    assert max(full_gap[:, 1]) < .01, (group, index, label, full_gap)
    group_path = output / "reference" / group
    positions = np.searchsorted(requested, times)
    early_positions = np.searchsorted(requested, early)
    np.savez_compressed(
        group_path / f"case_{index:03d}_{label}.npz", beta=beta, xi=xi, weight=weight,
        times=times, truth=truth[positions], early_times=early,
        fine_early=fine[early_positions], coarse_early=coarse[early_positions],
        full_grid_check_pct=full_gap[positions], outer_grid_check_pct=shell_gap[positions],
    )
    return dict(group=group, index=index, label=label, mass_gap=max(finer_gap, coarse_gap),
                full_grid_change_pct=float(full_gap[:, 1].max()),
                outer_grid_change_pct=float(shell_gap[:, 1].max()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    groups = [
        ("nominal", CASES, "AB"), ("boundary_bias", CASES, "AB"),
        ("new_cases", NEW_CASES, "AB"), ("constant", CASES, "A"), ("dev", range(4), "AB"),
    ]
    jobs = []
    for name, cases, labels in groups:
        (args.output / "reference" / name).mkdir(parents=True, exist_ok=True)
        jobs.extend((name, case, label, args.output) for case in cases for label in labels)
    with ProcessPoolExecutor(args.workers) as workers:
        rows = []
        for count, row in enumerate(workers.map(one, jobs), 1):
            rows.append(row)
            if count % 12 == 0 or count == len(jobs):
                print(f"Reference trajectories: {count}/{len(jobs)}", flush=True)
    write_json(args.output / "mesh_audit.json", dict(nodes=NODES, coarse_nodes=CHECK_NODES,
               rtol=PRECISION[0], atol=PRECISION[0]/100, early_step_s=PRECISION[1], rows=rows))


if __name__ == "__main__":
    main()
