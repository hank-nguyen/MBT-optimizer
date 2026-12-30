"""Table 3: MBT-GD, MBT-MMT and MBT-NAG on different models and datasets.

Accompanies "Backtracking gradient descent method for general C1 functions, with applications to Deep Learning",
https://arxiv.org/abs/1808.05160. Forked from https://github.com/kuangliu/pytorch-cifar
"""

import argparse

import torch

from models import MODELS, build_model
from train import fit
from utils import add_common_args, add_training_args, get_device, get_loaders, run_config


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    add_common_args(parser)
    add_training_args(parser)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=["LeNet"])
    parser.add_argument("--optimizers", nargs="+", choices=["SGD", "MMT", "NAG"], default=["SGD", "MMT", "NAG"])
    parser.add_argument("--lr-start", type=float, default=100, help="where the first search starts")
    args = parser.parse_args()

    device = get_device(args.device)
    out = args.out_dir / "models"
    loaders = get_loaders(args.dataset, args.batch_size, args.data_dir, args.num_workers, args.val_size)

    best = {}
    for name in args.models:
        for op_name in args.optimizers:
            print(f"\n== {name} MBT-{op_name} on {device}")
            torch.manual_seed(args.seed)  # same initial weights for every optimizer
            net = build_model(name, args.dataset, args.bn_init).to(device)
            run_dir = out / f"{name}_cifar{args.dataset}_MBT-{op_name}_bn-{args.bn_init}_seed{args.seed}"
            config = run_config(args, model=name, optimizer=op_name, lr=args.lr_start, mbt=True)
            history = fit(net, loaders, op_name, args.lr_start, run_dir, device, mbt=True, epochs=args.epochs,
                          patience=args.patience, resume=args.resume, config=config)  # fmt: skip
            best[f"{name} MBT-{op_name}"] = max(history["acc_valid"])

    print("\nBest valid accuracy")
    for run, acc in best.items():
        print(f"{run:26s} {acc:.2f}%")


if __name__ == "__main__":
    main()
