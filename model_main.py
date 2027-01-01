"""Train models on CIFAR with scaled MBT, or with the published MBT-GD, MBT-MMT and MBT-NAG (Table 3, --nonscaled).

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
    parser.add_argument("--optimizers", nargs="+", choices=["SGD", "MMT", "NAG"],
                        help="only with --nonscaled; all if not set")  # fmt: skip
    parser.add_argument("--lr-start", type=float,
                        help="where the first search starts; only with --nonscaled, 100 if not set")  # fmt: skip
    parser.add_argument("--nonscaled", action="store_true", help="use the published method instead of scaled MBT")
    parser.add_argument("--safeguard", action="store_true",
                        help="hold the rate, undo epochs that raise the loss; only with --nonscaled")  # fmt: skip
    args = parser.parse_args()
    if not args.nonscaled and (args.optimizers or args.lr_start is not None or args.safeguard):
        parser.error("--optimizers, --lr-start and --safeguard need --nonscaled")
    op_names = (args.optimizers or ["SGD", "MMT", "NAG"]) if args.nonscaled else ["NAG"]  # scaled MBT ignores it
    lr_start = 100 if args.lr_start is None else args.lr_start

    device = get_device(args.device)
    out = args.out_dir / "models"
    loaders = get_loaders(args.dataset, args.batch_size, args.data_dir, args.num_workers, args.val_size)

    best = {}
    for name in args.models:
        for op_name in op_names:
            method = f"MBT-{op_name}" if args.nonscaled else "ScaledMBT"
            print(f"\n== {name} {method} on {device}")
            torch.manual_seed(args.seed)  # same initial weights for every optimizer
            net = build_model(name, args.dataset, args.bn_init).to(device)
            run_dir = out / f"{name}_cifar{args.dataset}_{method}_bn-{args.bn_init}_seed{args.seed}"
            run_dir = run_dir.with_name(run_dir.name + "_safeguard" * args.safeguard)
            extra = {"safeguard": True} if args.safeguard else {}  # published runs keep their old config
            extra |= {"optimizer": op_name, "lr": lr_start, "mbt": True} if args.nonscaled else {"scaled": True}
            config = run_config(args, model=name, **extra)
            history = fit(net, loaders, op_name, lr_start, run_dir, device, mbt=True, scaled=not args.nonscaled,
                          epochs=args.epochs, safeguard=args.safeguard, patience=args.patience, resume=args.resume,
                          config=config)  # fmt: skip
            best[f"{name} {method}"] = max(history["acc_valid"])

    print("\nBest valid accuracy")
    for run, acc in best.items():
        print(f"{run:26s} {acc:.2f}%")


if __name__ == "__main__":
    main()
