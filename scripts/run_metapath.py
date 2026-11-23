"""Prepare, train/resume, or evaluate one controlled meta-path experiment."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from debias.io import DATASETS
from metapath_graph import ARMS
from metapath_graph.experiment import DEFAULT_RUN, run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--stage", choices=("prepare", "run", "evaluate"), default="run")
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--neighbors", type=int, default=10)
    parser.add_argument("--run-id", default=DEFAULT_RUN)
    args = parser.parse_args()
    run(args.dataset, args.arm, seed=args.seed, device_name=args.device, run_id=args.run_id,
        neighbors=args.neighbors, stage=args.stage)


if __name__ == "__main__":
    main()
