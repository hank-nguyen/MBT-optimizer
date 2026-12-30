"""Data loading, seeding and command line options shared by the experiment scripts."""

import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets
from torchvision.transforms import v2

CIFAR = {10: datasets.CIFAR10, 100: datasets.CIFAR100}
# CIFAR-10 statistics, used for CIFAR-100 too, as in the paper's experiments.
MEAN, STD = (0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_transforms():
    to_tensor = [v2.ToImage(), v2.ToDtype(torch.float32, scale=True), v2.Normalize(MEAN, STD)]
    augment = [
        v2.RandomCrop(32, padding=4),
        v2.RandomHorizontalFlip(),
        v2.RandomAffine(10),
        v2.RandomRotation(20),
        v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.1),
    ]
    return v2.Compose(augment + to_tensor), v2.Compose(to_tensor)


def get_loaders(dataset, batch_size, data_dir="./data", num_workers=8, val_size=0, split_seed=0):
    """Return (train, valid, test) loaders for CIFAR-10 or CIFAR-100.

    val_size=0 is the paper's protocol: `valid` is the test set and `test` is None, so model selection sees
    test data. With val_size > 0, that many training images are held out as `valid`, without augmentation.
    """
    train_tf, eval_tf = get_transforms()
    cifar = CIFAR[dataset]
    train = cifar(data_dir, train=True, download=True, transform=train_tf)
    test = cifar(data_dir, train=False, download=True, transform=eval_tf)

    def loader(data, shuffle=False):
        pin = torch.cuda.is_available()
        return DataLoader(data, batch_size, shuffle=shuffle, num_workers=num_workers, pin_memory=pin)

    if val_size == 0:
        return loader(train, shuffle=True), loader(test), None
    order = torch.randperm(len(train), generator=torch.Generator().manual_seed(split_seed)).tolist()
    valid = Subset(cifar(data_dir, train=True, transform=eval_tf), order[:val_size])
    return loader(Subset(train, order[val_size:]), shuffle=True), loader(valid), loader(test)


def get_device(name="auto"):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    torch.backends.cudnn.benchmark = True  # only affects CUDA
    return torch.device(name)


def add_common_args(parser):
    parser.add_argument("--dataset", type=int, choices=CIFAR, default=10, help="CIFAR-10 or CIFAR-100")
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--out-dir", type=Path, default=Path("history"))
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--device", default="auto", help="auto, cuda, mps or cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--bn-init", choices=["ones", "uniform"], default="ones",
                        help="uniform: BatchNorm init of PyTorch < 1.2, needed to reproduce the paper")  # fmt: skip


def add_training_args(parser):
    parser.add_argument("--batch-size", type=int, default=200)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=50, help="stop after this many epochs without improvement")
    parser.add_argument("--val-size", type=int, default=0,
                        help="training images held out for selection; 0: select on the test set")  # fmt: skip
    parser.add_argument("--resume", action="store_true", help="continue unfinished runs from their last epoch")


def run_config(args, **extra):
    """The settings that define a training run; --resume refuses to continue a run when they differ."""
    return {k: getattr(args, k) for k in ("dataset", "batch_size", "val_size", "bn_init", "seed", "patience")} | extra


def save_json(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str))
