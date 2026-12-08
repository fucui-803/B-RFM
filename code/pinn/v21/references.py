"""Build scoring-only augmented states and controlled out-of-model boundary tests."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from v15.graded_physics import grid
from v19.references import SIGMA, config, inner_reference, obs, project, write_json
from v20.inverse import sha
from v21.protocol import BOUNDARY_OFFSETS, CASES, INDEX, SCENARIOS, evaluation_times


def build(job):
    index, frozen, output = job
    name = INDEX.format(index, "json")
    seed, source, transfer, beta = config(index, "test")
    original = json.loads((frozen/"public"/name).read_text(encoding="utf8"))
    if (source, transfer) != (original["source"], original["transfer"]):
        raise RuntimeError(f"Case {index} does not match the frozen inputs")
    a_times = evaluation_times(source)
    b_times = evaluation_times(transfer)
    mt, tt = np.array(original["mass_t"]), np.array(original["temp_t"])
    joint = np.unique(np.r_[mt, tt, a_times])
    draw = np.random.default_rng(seed+710)
    mass_noise = draw.normal(0, SIGMA[0], len(mt))
    temp_noise = draw.normal(0, SIGMA[1], len(tt))

    def solutions(actual_a, actual_b):
        result_a, n_a, resolution_a = inner_reference(actual_a, beta, joint)
        result_b, n_b, resolution_b = inner_reference(actual_b, beta, b_times)
        x_a, _, w_a = grid(n_a)
        x_b, _, w_b = grid(n_b)
        truth = dict(beta=beta, time_A=a_times, time_B=b_times,
                     truth_A=project(result_a[np.searchsorted(joint, a_times)], n_a, x_a),
                     truth_B=project(result_b, n_b, x_b),
                     x_A=x_a, x_B=x_b, w_A=w_a, w_B=w_b,
                     resolution_pct=np.array([resolution_a, resolution_b]))
        measurements = obs(result_a, n_a)
        return truth, measurements[np.searchsorted(joint, mt), 0], measurements[np.searchsorted(joint, tt), 1]

    def save(scenario, truth, public):
        base = output/scenario
        np.savez_compressed(base/"private"/INDEX.format(index, "npz"), **truth)
        write_json(base/"public"/name, public)

    nominal, clean_c, clean_t = solutions(source, transfer)
    if max(np.max(np.abs(clean_c+mass_noise-original["mass_y"])),
           np.max(np.abs(clean_t+temp_noise-original["temp_y"]))) > .00005:
        raise RuntimeError(f"Original observation regeneration failed for case {index}")
    save("nominal", nominal, original)
    save("noise_3x", nominal, dict(original, mass_y=(clean_c+3*mass_noise).tolist(),
                                   temp_y=(clean_t+3*temp_noise).tolist()))
    actual = [dict(a, eq=(np.asarray(a["eq"])+BOUNDARY_OFFSETS).tolist())
              for a in (source, transfer)]
    shift, c, t = solutions(*actual)
    save("boundary_bias", shift, dict(original, mass_y=(c+mass_noise).tolist(),
                                      temp_y=(t+temp_noise).tolist()))
    return index


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    for scenario in SCENARIOS:
        for group in ("private", "public"):
            (args.output/scenario/group).mkdir(parents=True, exist_ok=False)
    jobs = [(index, args.frozen, args.output) for index in CASES]
    with ProcessPoolExecutor(args.workers) as pool:
        for index in pool.map(build, jobs):
            print("reference", index, flush=True)
    files = sorted(args.output.glob("*/*/case_*"))
    write_json(args.output/"manifest.json", dict(indices=CASES, boundary_offsets=BOUNDARY_OFFSETS,
               sha256={str(p.relative_to(args.output)): sha(p) for p in files}))


if __name__ == "__main__":
    main()
