"""Known-parameter development gate, using saved independent FV references."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
import json
from pathlib import Path
import time

import numpy as np

from v19.references import SCORING_TIMES, relative, write_json
from v20.stepper import RadialNetwork, Settings, integrate


def dev_case(arguments):
    directory, output, index, label, settings = arguments
    filename = f"case_{index:03d}"
    public = json.loads((directory/"public"/f"{filename}.json").read_text(encoding="utf8"))
    case = public["source" if label == "A" else "transfer"]
    reference = directory/"private"/f"{filename}.npz"
    with np.load(reference) as payload:
        beta = payload["beta"].copy()
    began = time.monotonic()
    net = RadialNetwork(settings)
    coarse, au, retries = integrate(case, beta, SCORING_TIMES, settings, net)
    fine_settings = replace(settings, max_step_h=settings.max_step_h/2,
                            first_step_h=settings.first_step_h/2)
    fine, fine_au, fine_retries = integrate(case, beta, SCORING_TIMES, fine_settings, net)
    with np.load(reference) as payload:
        x, w, target = (payload["x_"+label], payload["w_"+label], payload["truth_"+label])
        lower = np.stack([net.field(s, x) for s in coarse])
        upper = np.stack([net.field(s, x) for s in fine])
        coarse_error = relative(lower, target, w)
        fine_error = relative(upper, target, w)
        step_error = relative(lower, upper, w)
    np.savez_compressed(output/f"{filename}_{label}.npz", times=SCORING_TIMES, xi=x,
                        dt_field=lower, half_dt_field=upper)
    row = dict(index=index, label=label, dt=asdict(settings), half_dt=asdict(fine_settings),
               errors_pct=coarse_error.tolist(), half_errors_pct=fine_error.tolist(),
               step_change_pct=step_error.tolist(), steps=[len(au), len(fine_au)],
               retries=[retries, fine_retries], elapsed_s=time.monotonic()-began,
               audit=dict(max_robin_residual=max(v["bc_gap"] for v in au+fine_au),
                          max_discrete_mass_residual=max(v["mass_gap"] for v in au+fine_au),
                          max_stage_loss_norm=max(v["residual"] for v in au+fine_au),
                          min_moisture=min(v["min_c"] for v in au+fine_au)),
               passes=bool(max(coarse_error[-1, 1], fine_error[-1, 1]) < 2. and step_error[-1, 1] < .45))
    write_json(output/f"{filename}_{label}.json", row)
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", type=int, default=4)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--intervals", type=int, default=23)
    parser.add_argument("--max-step", type=float, default=.25)
    args = parser.parse_args()
    if args.data.name != "dev":
        raise ValueError("Oracle parameters are allowed only in the development split")
    args.output.mkdir(parents=True, exist_ok=False)
    settings = Settings(intervals=args.intervals, max_step_h=args.max_step)
    tasks = [(args.data, args.output, i, label, settings)
             for i in range(args.cases) for label in ("A", "B")]
    rows, failed = [], []
    began = time.monotonic()
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = {pool.submit(dev_case, task): task[2:4] for task in tasks}
        for job in as_completed(jobs):
            index, label = jobs[job]
            try:
                row = job.result()
            except Exception as error:
                failed.append(dict(index=index, label=label, error=str(error)))
                print("failed", index, label, str(error), flush=True)
                continue
            rows.append(row)
            print("forward", index, label, "C18 error/half-step change",
                  row["half_errors_pct"][-1][1], row["step_change_pct"][-1][1], flush=True)
    summary = dict(criterion=dict(error_pct_lt=2., step_change_pct_lt=.45),
                   groups=len(tasks), failures=failed, rows=rows,
                   passes=len(rows) == len(tasks) and all(x["passes"] for x in rows),
                   elapsed_s=time.monotonic()-began)
    write_json(args.output/"summary.json", summary)
    print("gate", summary["passes"], "wall", summary["elapsed_s"], flush=True)


if __name__ == "__main__":
    main()
