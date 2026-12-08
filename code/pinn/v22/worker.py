"""Run the unchanged strong-form baseline with twice its iteration caps."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

from v19.references import SEEDS
from v21.protocol import INDEX
from v22.design import DOUBLE_BUDGET


def main():
    import torch
    from v21.baselines import Settings, save_run

    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--index", type=int, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--method", choices=("strong", "march"), required=True)
    args = parser.parse_args()
    path = args.data/"public"/INDEX.format(args.index, "json")
    local = json.loads(path.read_text(encoding="utf8"))
    save_run(local, path, args.output, args.method, args.seed,
             replace(Settings(), **DOUBLE_BUDGET), torch.device("cuda"))


if __name__ == "__main__":
    main()
