"""Resume an experiment matrix, logging failures and each completed fit."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import subprocess
import sys
import time

from v19.references import SEEDS, write_json
from v20.inverse import sha
from v21.protocol import CASES, INDEX, SCENARIOS


def jobs(args):
    for index in CASES:
        if args.queue == "gpu":
            for seed in SEEDS:
                for method in ("strong", "march"):
                    yield ("nominal", method, index, seed)
        else:
            for scenario in SCENARIOS:
                for method in (("full", "soft_mass", "soft_robin", "fv")
                               if scenario == "nominal" else ("full", "fv")):
                    yield (scenario, method, index, None)


def run(args, job):
    scenario, method, index, seed = job
    dest = job_path(args.output, job)
    src = args.data if seed is not None else args.data/scenario
    public = src/"public"/INDEX.format(index, "json")
    metadata = dest/"complete.json"
    if metadata.exists():
        row = json.loads(metadata.read_text(encoding="utf8"))
        if row["public_sha256"] == sha(public) and row["prediction_sha256"] == sha(dest/"predictions.npz"):
            return "cached"
        raise RuntimeError(f"Completed job failed checksum verification: {dest}")
    stream = dest.with_suffix(".log")
    stream.parent.mkdir(parents=True, exist_ok=True)
    # Preserve any incomplete GPU attempt for diagnosis. New trials use the same frozen settings.
    if dest.exists():
        dest.rename(dest.with_name(dest.name+f".incomplete_{time.time_ns()}"))
    module = "v21.baselines" if seed is not None else "v21.implicit_runs"
    command = [sys.executable, "-m", module, "--data", str(src), "--output", str(dest),
               "--method", method, "--index", str(index)]
    if seed is not None:
        command.extend(("--seed", str(seed)))
    with stream.open("a", encoding="utf8") as log:
        code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT).returncode
    if code != 0 or not metadata.is_file():
        raise RuntimeError(f"Worker exit {code}, see {stream}")
    return "complete"


def job_path(root, job):
    scenario, method, index, seed = job
    output = root/"runs"/scenario/method/f"case_{index:03d}"
    return output if seed is None else output/f"seed_{seed}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--queue", choices=("cpu", "gpu"), required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    matrix = list(jobs(args))
    case_hashes = {}
    for scenario in (("nominal",) if args.queue == "gpu" else SCENARIOS):
        folder = args.data if args.queue == "gpu" else args.data/scenario
        case_hashes[scenario] = {INDEX.format(i, "json"): sha(folder/"public"/INDEX.format(i, "json"))
                                 for i in CASES}
    files = ["v21/queue.py", "v21/protocol.py", "v20/inverse.py", "v19/references.py", "v15/graded_physics.py"]
    files.extend(["v21/baselines.py", "v19/train.py"] if args.queue == "gpu" else
                 ["v21/implicit_runs.py", "v21/ablation.py", "v21/references.py", "v20/stepper.py"])
    root = Path(__file__).resolve().parents[1]
    source = {name: sha(root/name) for name in files}
    protocol_path = args.output/f"{args.queue}_protocol.json"
    proposal = dict(jobs=[list(j) for j in matrix], public_sha256=case_hashes, source_sha256=source)
    if protocol_path.exists():
        with protocol_path.open(encoding="utf8") as f:
            if json.load(f) != proposal:
                raise RuntimeError("Protocol changed since the previous run")
    else:
        write_json(protocol_path, proposal)
    completed, failures = [], []
    began = time.monotonic()

    def status(state):
        payload = dict(queue=args.queue, state=state, workers=args.workers, total=len(matrix),
                       completed=len(completed), failed=len(failures), failures=failures,
                       elapsed_s=round(time.monotonic()-began, 1))
        write_json(args.output/f"{args.queue}_status.json", payload)
        print(json.dumps(payload), flush=True)

    status("running")
    with ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(run, args, job): job for job in matrix}
        for future in as_completed(futures):
            try:
                future.result()
                completed.append(futures[future])
            except Exception as error:
                failures.append(dict(job=futures[future], error=str(error)))
            status("running")
    if any(sha(root/name) != checksum for name, checksum in source.items()):
        status("source_changed")
        raise SystemExit(1)
    status("failed" if failures else "complete")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
