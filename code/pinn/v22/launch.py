"""Submit the whole experiment, dispatch CPU/GPU jobs, and score automatically."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from v19.references import SEEDS, write_json
from v20.inverse import sha
from v21.protocol import CASES, INDEX
from v21.queue import job_path
from v21.score import load
from v22.design import DOUBLE_BUDGET, DROPS, NEW_CASES, WINDOWS
from v22.report import result


def matrix():
    gpu = [(group, method, i, s)
           for group, indices in (("budget_2x", CASES), ("new_cases", NEW_CASES))
           for i in indices for s in SEEDS for method in ("strong", "march")]
    cpu = [("new_cases", method, i, None) for i in NEW_CASES for method in ("full", "fv")]
    return gpu, cpu


def calculate(root, job):
    group, method, index, seed = job
    folder = job_path(root, job)
    folder.parent.mkdir(parents=True, exist_ok=True)
    public = root/"data"/group
    metadata = folder/"complete.json"
    runner = "v21.implicit_runs" if seed is None else "v22.worker"
    argv = [sys.executable, "-m", runner, "--data", str(public), "--output", str(folder),
            "--method", method, "--index", str(index)]
    if seed is not None:
        argv += ["--seed", str(seed)]
    log = folder.with_suffix(".log")
    with log.open("a", encoding="utf8") as stream:
        for attempt in (1, 2):
            if folder.exists():
                folder.rename(folder.with_name(folder.name+f".incomplete_{time.time_ns()}"))
            stream.write(f"attempt={attempt}\n")
            stream.flush()
            if subprocess.run(argv, stdout=stream, stderr=subprocess.STDOUT).returncode == 0 and metadata.exists():
                record = load(metadata)
                if record["public_sha256"] != sha(public/"public"/INDEX.format(index, "json")):
                    raise RuntimeError(f"Observation checksum mismatch: {log}")
                if record["prediction_sha256"] != sha(folder/"predictions.npz"):
                    raise RuntimeError(f"Prediction checksum mismatch: {log}")
                if seed is not None and any(record["settings"][k] != v for k, v in DOUBLE_BUDGET.items()):
                    raise RuntimeError(f"Training budget mismatch: {log}")
                return
    raise RuntimeError(f"Both attempts failed: {log}")


def run_queue(root, name, jobs, workers, references_ready):
    completed, failures = [], []
    began = time.monotonic()

    def status(state):
        write_json(root/f"{name}_status.json", dict(state=state, workers=workers,
                   submitted=len(jobs), completed=len(completed), failed=len(failures),
                   failures=failures, elapsed_s=round(time.monotonic()-began, 1)))

    def dispatch(job):
        if job[0] == "new_cases":
            references_ready.result()
        calculate(root, job)

    status("running" if name == "gpu" else "waiting_for_references")
    if name == "cpu":
        try:
            references_ready.result()
        except Exception as error:
            failures.append(dict(error=str(error)))
            status("failed")
            return False
        status("running")
    with ThreadPoolExecutor(workers) as pool:
        futures = {pool.submit(dispatch, job): job for job in jobs}
        for future in as_completed(futures):
            job = futures[future]
            try:
                future.result()
                completed.append(job)
            except Exception as error:
                failures.append(dict(job=job, error=str(error)))
            status("running")
    status("complete" if not failures else "failed")
    return not failures


def prepare_references(root, workers):
    with (root/"references.log").open("w", encoding="utf8") as log:
        completed = subprocess.run([sys.executable, "-m", "v22.design", str(root/"data"/"new_cases"),
                                    "--workers", str(workers)], stdout=log, stderr=subprocess.STDOUT)
    if completed.returncode != 0:
        raise RuntimeError("New reference generation failed. See references.log.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prior", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--gpu-workers", type=int, default=6)
    p.add_argument("--cpu-workers", type=int, default=12)
    p.add_argument("--reference-workers", type=int, default=8)
    args = p.parse_args()
    root, prior = args.output.resolve(), args.prior.resolve()
    if load(prior/"study_summary.json")["verification"] != "passed":
        raise RuntimeError("Prior paired results are unverified")
    root.mkdir(parents=True, exist_ok=False)
    gpu, cpu = matrix()
    source = Path(__file__).resolve().parents[1]
    tracked = [p.relative_to(source).as_posix() for p in Path(__file__).parent.glob("*.py")]
    tracked += ["v19/references.py", "v15/graded_physics.py", "v20/stepper.py", "v20/inverse.py",
                "v21/protocol.py", "v21/graph.py", "v21/baselines.py", "v21/implicit_runs.py",
                "v21/ablation.py", "v21/score.py", "v21/queue.py"]
    source_hash = {f: sha(source/f) for f in sorted(tracked)}
    old_data = root/"data"/"budget_2x"
    shutil.copytree(prior/"data"/"nominal", old_data)
    old_hash = {str(f.relative_to(old_data)): sha(f) for f in old_data.glob("*/*")}
    prior_manifest = load(prior/"data"/"manifest.json")["sha256"]
    if any(prior_manifest.get("nominal/"+rel) != digest for rel, digest in old_hash.items()):
        raise RuntimeError("Frozen nominal data checksum mismatch")
    write_json(root/"submission.json", dict(state="submitted", pid=os.getpid(), source_sha256=source_hash,
               prior_summary_sha256=sha(prior/"study_summary.json"), prior_data_sha256=old_hash,
               gpu_workers=args.gpu_workers, cpu_workers=args.cpu_workers,
               reference_workers=args.reference_workers, gpu_jobs=gpu, cpu_jobs=cpu,
               reference_jobs=NEW_CASES, baseline_budget_2x=DOUBLE_BUDGET,
               humidity_switch_windows_h=WINDOWS, equilibrium_moisture_drops=DROPS))
    with ThreadPoolExecutor(3) as pool:
        references = pool.submit(prepare_references, root, args.reference_workers)
        g = pool.submit(run_queue, root, "gpu", gpu, args.gpu_workers, references)
        c = pool.submit(run_queue, root, "cpu", cpu, args.cpu_workers, references)
        finished = [g.result(), c.result()]
    if not all(finished):
        write_json(root/"final_status.json", dict(state="failed", queues=finished))
        raise SystemExit(1)
    manifest = load(root/"data"/"new_cases"/"reference_manifest.json")["files"]
    old_intact = all(sha(old_data/f) == h for f, h in old_hash.items())
    source_intact = all(sha(source/f) == digest for f, digest in source_hash.items())
    new_intact = all(sha(root/"data"/"new_cases"/f) == h for f, h in manifest.items())
    prior_intact = sha(prior/"study_summary.json") == load(root/"submission.json")["prior_summary_sha256"]
    if not all((source_intact, old_intact, new_intact, prior_intact)):
        raise RuntimeError("Code, input, or previous-result checksum changed")
    write_json(root/"summary.json", result(root, prior))
    write_json(root/"final_status.json", dict(state="complete", summary="summary.json"))


if __name__ == "__main__":
    main()
