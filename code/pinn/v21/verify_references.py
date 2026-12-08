"""Check grid convergence in the scored outer shell of each reference."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from v19.references import config, project, relative, simulate, write_json
from v21.protocol import BOUNDARY_OFFSETS, CASES, INDEX, SHELL_RADIUS


def check(job):
    data, scenario, index = job
    _, case_a, case_b, beta = config(index, "test")
    rows = {}
    with np.load(data/scenario/"private"/INDEX.format(index, "npz")) as ref:
        for label, case in (("A", case_a), ("B", case_b)):
            if scenario == "boundary_bias":
                case = dict(case, eq=(np.asarray(case["eq"])+BOUNDARY_OFFSETS).tolist())
            t, x, w = ref[f"time_{label}"], ref[f"x_{label}"], ref[f"w_{label}"]
            mask = x >= SHELL_RADIUS
            n = (len(x)+1)//2
            coarse = project(simulate(case, beta, t, n), n, x)
            rows[label] = float(np.max(relative(coarse[:, mask], ref[f"truth_{label}"][:, mask], w[mask])[:, 1]))
    return dict(scenario=scenario, index=index, shell_grid_change_pct=rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    matrix = [(args.root/"data", s, i) for s in ("nominal", "boundary_bias") for i in CASES]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(check, matrix))
    maximum = max(max(r["shell_grid_change_pct"].values()) for r in rows)
    write_json(args.root/"shell_reference_audit.json",
               dict(cases=len(rows), maximum_pct=maximum, acceptance_pct=.35,
                    passed=maximum < .35, rows=rows))
    print(f"Maximum shell relative grid change {maximum:.8g}%", flush=True)
    if maximum >= .35:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
