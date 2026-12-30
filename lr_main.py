"""Table 1: stability of the learning rate found by backtracking, across starting rates and batch sizes.

Accompanies "Backtracking gradient descent method for general C1 functions, with applications to Deep Learning",
https://arxiv.org/abs/1808.05160. Forked from https://github.com/kuangliu/pytorch-cifar
"""

import argparse

import torch
from torch import nn

from lr_backtrack import LRFinder
from models import MODELS, build_model
from utils import add_common_args, count_parameters, get_device, get_loaders, save_json


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    add_common_args(parser)
    parser.add_argument("--model", choices=MODELS, default="ResNet18")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[12, 25, 50, 100, 200, 400, 800])
    parser.add_argument("--lr-starts", type=float, nargs="+", default=[100, 10, 1, 0.1, 0.01, 1e-3, 1e-4, 1e-5, 1e-6])
    parser.add_argument("--alpha", type=float, default=1e-4)
    parser.add_argument("--beta", type=float, default=0.5)
    parser.add_argument("--num-iter", type=int, default=20, help="mini-batches per search")
    args = parser.parse_args()

    out = args.out_dir / "lr" / f"{args.model}_cifar{args.dataset}_bn-{args.bn_init}_seed{args.seed}.json"
    if out.exists():
        parser.error(f"{out} already exists: use another --out-dir or --seed")
    device = get_device(args.device)
    torch.manual_seed(args.seed)
    net = build_model(args.model, args.dataset, args.bn_init).to(device)
    print(f"{args.model}: {count_parameters(net):,} parameters on {device}")
    config = {**vars(args), "torch": torch.__version__}

    results = {}
    for batch_size in args.batch_sizes:
        loader, _, _ = get_loaders(args.dataset, batch_size, args.data_dir, args.num_workers)
        results[batch_size] = {}
        for lr_start in args.lr_starts:
            optimizer = torch.optim.SGD(net.parameters(), lr=lr_start)
            finder = LRFinder(net, optimizer, nn.CrossEntropyLoss(), device)
            lr = finder.backtrack(loader, alpha=args.alpha, beta=args.beta, num_iter=args.num_iter)
            results[batch_size][lr_start] = lr
            print(f"batch size {batch_size:4d} | start {lr_start:<8g} | found {lr:.5f}", flush=True)
            save_json({"config": config, "results": results}, out)


if __name__ == "__main__":
    main()
