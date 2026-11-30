"""Run the five MAED + MP2 arms on one or more official datasets."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from debias.io import DATASETS
from maed_full import ARMS, DEFAULT_RUN, ORDER
from maed_full.experiment import Experiment, dataset_lock, run_root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, nargs="+", default=DATASETS)
    parser.add_argument("--arm", choices=ARMS, nargs="+", default=ORDER)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--run-id", default=DEFAULT_RUN)
    parser.add_argument("--stage", choices=("prepare", "run"), default="run")
    args = parser.parse_args()
    root = run_root(args.run_id)
    for dataset in DATASETS:
        if dataset not in args.dataset:
            continue
        with dataset_lock(root, dataset):
            experiment = Experiment(root, dataset, args.device)
            if args.stage == "prepare":
                experiment.prepare()
            else:
                for arm in ORDER:
                    if arm in args.arm:
                        experiment.run(arm)


if __name__ == "__main__":
    main()
