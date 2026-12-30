"""Table 2: standard optimizers at fixed learning rates.

Accompanies "Backtracking gradient descent method for general C1 functions, with applications to Deep Learning",
https://arxiv.org/abs/1808.05160. Forked from https://github.com/kuangliu/pytorch-cifar
"""

import argparse

import torch

from models import MODELS, build_model
from train import OPTIMIZERS, fit
from utils import add_common_args, add_training_args, get_device, get_loaders, run_config


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    add_common_args(parser)
    add_training_args(parser)
    parser.add_argument("--model", choices=MODELS, default="ResNet18")
    parser.add_argument("--optimizers", nargs="+", choices=OPTIMIZERS, default=list(OPTIMIZERS))
    parser.add_argument("--lrs", type=float, nargs="+", default=[100, 10, 1, 0.1, 0.01, 1e-3, 1e-4, 1e-5, 1e-6])
    args = parser.parse_args()

    device = get_device(args.device)
    out = args.out_dir / "optimizers"
    loaders = get_loaders(args.dataset, args.batch_size, args.data_dir, args.num_workers, args.val_size)

    best = {}
    for lr in args.lrs:
        for op_name in args.optimizers:
            print(f"\n== {args.model} {op_name} lr={lr:g} on {device}")
            torch.manual_seed(args.seed)  # same initial weights for every run
            net = build_model(args.model, args.dataset, args.bn_init).to(device)
            run_dir = out / f"{args.model}_cifar{args.dataset}_{op_name}_lr{lr:g}_bn-{args.bn_init}_seed{args.seed}"
            config = run_config(args, model=args.model, optimizer=op_name, lr=lr, mbt=False)
            history = fit(net, loaders, op_name, lr, run_dir, device, epochs=args.epochs,
                          patience=args.patience, resume=args.resume, config=config)  # fmt: skip
            best[f"{op_name} lr={lr:g}"] = max(history["acc_valid"])

    print("\nBest valid accuracy")
    for run, acc in best.items():
        print(f"{run:20s} {acc:.2f}%")


if __name__ == "__main__":
    main()
