"""Freeze the larger training budget and new held-out case design."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from v15.graded_physics import grid
from v19.references import MASS_TIMES, SIGMA, TEMP_TIMES, config, inner_reference, obs, project, write_json
from v20.inverse import sha
from v21.protocol import INDEX, evaluation_times


NEW_CASES = tuple(range(88, 100))
WINDOWS = {"early": (1.5, 2.), "middle": (2.75, 3.25), "late": (4.25, 4.75)}
DROPS = {"small": (.025, .040), "large": (.090, .120)}
DOUBLE_BUDGET = dict(inverse_steps=3600, inverse_lbfgs=340,
                     forecast_steps_per_hour=440, forecast_lbfgs_per_hour=50)


def case_design(index):
    seed, a, b, beta = config(index, "test")
    order = NEW_CASES.index(index)
    timing, strength, replicate = order//4, order//2 % 2, order % 2 + 1
    time_a, time_b = list(WINDOWS)[timing], list(WINDOWS)[(timing+1) % 3]
    drop_a, drop_b = list(DROPS)[strength], list(DROPS)[1-strength]
    rng = np.random.default_rng(seed+6210)

    def change(case, window, drop):
        equilibrium = case["eq"][1]
        jump = rng.uniform(*DROPS[drop])
        return dict(case, switch=float(rng.uniform(*WINDOWS[window])),
                    eq=[float(equilibrium+jump), equilibrium])

    strata = dict(time_A=time_a, drop_A=drop_a, time_B=time_b, drop_B=drop_b, replicate=replicate)
    return seed, change(a, time_a, drop_a), change(b, time_b, drop_b), beta, strata


def reference(job):
    index, out = job
    seed, a, b, beta, strata = case_design(index)
    time_a, time_b = evaluation_times(a), evaluation_times(b)
    hist = np.unique(np.r_[MASS_TIMES, TEMP_TIMES, time_a])
    states_a, na, da = inner_reference(a, beta, hist)
    states_b, nb, db = inner_reference(b, beta, time_b)
    xa, _, wa = grid(na)
    xb, _, wb = grid(nb)
    rng = np.random.default_rng(seed+710)
    measurements = obs(states_a, na)
    mass = measurements[np.searchsorted(hist, MASS_TIMES), 0]
    temp = measurements[np.searchsorted(hist, TEMP_TIMES), 1]
    local = dict(index=index, split="test", source=a, transfer=b, strata=strata,
                 mass_t=MASS_TIMES.tolist(), temp_t=TEMP_TIMES.tolist(),
                 mass_y=(mass+rng.normal(0., SIGMA[0], len(mass))).tolist(),
                 temp_y=(temp+rng.normal(0., SIGMA[1], len(temp))).tolist())
    private_file = out/"private"/INDEX.format(index, "npz")
    tmp = private_file.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, beta=beta, time_A=time_a, time_B=time_b,
                        x_A=xa, x_B=xb, w_A=wa, w_B=wb,
                        truth_A=project(states_a[np.searchsorted(hist, time_a)], na, xa),
                        truth_B=project(states_b, nb, xb), resolution_pct=np.array([da, db]))
    tmp.replace(private_file)
    write_json(out/"public"/INDEX.format(index, "json"), local)
    return index


def generate(root, workers):
    manifest = root/"reference_manifest.json"
    if manifest.is_file():
        previous = json.loads(manifest.read_text(encoding="utf8"))
        if any(sha(root/f) != digest for f, digest in previous["files"].items()):
            raise RuntimeError("New reference data changed")
        return
    for part in ("public", "private"):
        (root/part).mkdir(parents=True, exist_ok=True)
    work = [(index, root) for index in NEW_CASES]
    with ProcessPoolExecutor(workers) as pool:
        for i in pool.map(reference, work):
            print("reference_ready", i, flush=True)
    paths = sorted(root.glob("*/*"))
    write_json(manifest, dict(indices=NEW_CASES,
                             files={str(p.relative_to(root)): sha(p) for p in paths}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, required=True)
    args = parser.parse_args()
    generate(args.root, args.workers)
