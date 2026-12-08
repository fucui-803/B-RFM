"""Generate disjoint frozen test cases with the same distribution as v19."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from pathlib import Path

from v19.references import make_case, SCORING_TIMES, write_json


TEST_INDICES = tuple(range(64, 76))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    for dimension in ("public", "private", "fv"):
        (args.output/"test"/dimension).mkdir(parents=True)
    tasks = [(args.output, "test", i) for i in TEST_INDICES]
    with ProcessPoolExecutor(args.workers) as workers:
        for split, i, status in workers.map(make_case, tasks, chunksize=1):
            print(split, i, status, flush=True)
    hashes = {str(p.relative_to(args.output)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(args.output.glob("test/*/case_*"))}
    write_json(args.output/"manifest.json", dict(indices=list(TEST_INDICES), assets=hashes,
               convention="v19 test seed formula evaluated at disjoint indices 64 through 75",
               scoring_times=SCORING_TIMES.tolist()))


if __name__ == "__main__":
    main()
