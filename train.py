"""Training loop shared by the optimizer and model comparisons, with optional MBT learning rates."""

import time

import torch
from torch import nn, optim
from tqdm import tqdm  # not tqdm.auto: it calls iter() on a DataLoader twice, starting its workers twice

from lr_backtrack import LRFinder
from utils import save_json

MOMENTUM = 0.9
OPTIMIZERS = {
    "SGD": optim.SGD,
    "MMT": lambda params, lr: optim.SGD(params, lr=lr, momentum=MOMENTUM),
    "NAG": lambda params, lr: optim.SGD(params, lr=lr, momentum=MOMENTUM, nesterov=True),
    "Adagrad": optim.Adagrad,
    "Adadelta": optim.Adadelta,
    "RMSprop": optim.RMSprop,
    "Adam": optim.Adam,
    "Adamax": optim.Adamax,
}
HISTORY_KEYS = ("lr", "acc_train", "acc_valid", "loss_train", "loss_valid")


def run_epoch(net, loader, criterion, device, optimizer=None):
    """Train for one epoch, or evaluate when `optimizer` is None. Return (mean batch loss, accuracy in %)."""
    training = optimizer is not None
    net.train(training)
    losses, correct, total = [], 0, 0
    with torch.set_grad_enabled(training):
        for inputs, targets in tqdm(loader, desc="train" if training else "eval", leave=False, disable=None):
            inputs, targets = inputs.to(device, non_blocking=True), targets.to(device, non_blocking=True)
            outputs = net(inputs)
            loss = criterion(outputs, targets)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            losses.append(loss.detach())
            correct += (outputs.argmax(1) == targets).sum()
            total += len(targets)
    return sum(torch.stack(losses).tolist()) / len(losses), 100.0 * int(correct) / total


def _save(state, path):
    """Write a checkpoint so that an interruption never leaves a truncated file."""
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def fit(net, loaders, op_name, lr, run_dir, device, *, mbt=False, alpha=1e-4, beta=0.5, num_iter=20,
        epochs=200, patience=50, stall_epochs=5, resume=False, config=None):  # fmt: skip
    """Train `net` and return its history. Writes config.json, history.json, best.pt and last.pt to `run_dir`.

    mbt=True finds the learning rate by backtracking, starting from `lr`: once for SGD, every epoch for the
    momentum methods. When neither training loss nor `valid` accuracy has improved for more than
    `stall_epochs` epochs, it switches for good to plain SGD with alpha=0.5 (Section 4.1.2 of the paper).
    Training stops after more than `patience` such epochs, or when the weights are no longer finite.

    Existing results are never overwritten: pass resume=True to continue them, which requires the same `config`.
    """
    train_loader, valid_loader, test_loader = loaders
    config = config or {}
    has_results = (run_dir / "last.pt").exists()
    if has_results and not resume:
        raise FileExistsError(f"{run_dir} already has results: use --resume to continue, or another --out-dir")
    criterion = nn.CrossEntropyLoss()
    optimizer = OPTIMIZERS[op_name](net.parameters(), lr=lr)
    finder = LRFinder(net, optim.SGD(net.parameters(), lr=lr), criterion, device) if mbt else None
    history = {k: [] for k in HISTORY_KEYS}
    # Everything besides weights, optimizer and RNG that the next epoch depends on.
    s = {"op": op_name, "alpha": alpha, "best_loss": 1e10, "best_acc": -1.0, "stale_loss": 0, "stale_acc": 0,
         "diverged": False}  # fmt: skip

    if has_results:
        ckpt = torch.load(run_dir / "last.pt", map_location="cpu")
        if ckpt["config"] != config:
            raise ValueError(f"{run_dir} was run with {ckpt['config']}, not {config}: use another --out-dir")
        s, history = ckpt["state"], ckpt["history"]
        net.load_state_dict(ckpt["net"])
        optimizer = OPTIMIZERS[s["op"]](net.parameters(), lr=lr)
        optimizer.load_state_dict(ckpt["optimizer"])
        if mbt:
            finder.lr_current = ckpt["finder_lr"]
        torch.set_rng_state(ckpt["rng"])
        print(f"Resuming {run_dir} after epoch {len(history['lr']) - 1}")

    else:
        save_json({**config, "torch": torch.__version__}, run_dir / "config.json")

    for epoch in range(len(history["lr"]), epochs):
        start = time.time()
        stalled = min(s["stale_loss"], s["stale_acc"])
        if s["diverged"] or stalled > patience:
            break
        if mbt:
            if stalled > stall_epochs:
                s["op"], s["alpha"] = "SGD", 0.5
            if epoch == 0 or op_name != "SGD" or stalled > stall_epochs:
                found = finder.backtrack(train_loader, alpha=s["alpha"], beta=beta, num_iter=num_iter)
                optimizer = OPTIMIZERS[s["op"]](net.parameters(), lr=found)  # momentum restarts too

        loss_train, acc_train = run_epoch(net, train_loader, criterion, device, optimizer)
        loss_valid, acc_valid = run_epoch(net, valid_loader, criterion, device)
        lr_now = optimizer.param_groups[0]["lr"]
        for key, value in zip(HISTORY_KEYS, (lr_now, acc_train, acc_valid, loss_train, loss_valid), strict=True):
            history[key].append(value)

        improved = loss_train <= s["best_loss"]  # False for NaN and inf
        s["stale_loss"] = 0 if improved else s["stale_loss"] + 1
        s["best_loss"] = loss_train if improved else s["best_loss"]
        improved = acc_valid > s["best_acc"]
        s["stale_acc"] = 0 if improved else s["stale_acc"] + 1
        if improved:
            s["best_acc"] = acc_valid
            _save({"net": net.state_dict(), "acc": acc_valid, "epoch": epoch}, run_dir / "best.pt")

        s["diverged"] = not all(p.isfinite().all() for p in net.parameters())

        save_json(history, run_dir / "history.json")
        _save({"config": config, "net": net.state_dict(), "optimizer": optimizer.state_dict(),
               "state": s, "history": history, "rng": torch.get_rng_state(),
               "finder_lr": float(finder.lr_current) if mbt else None},
              run_dir / "last.pt")  # fmt: skip
        print(f"epoch {epoch:3d} | lr {lr_now:.6f} | train loss {loss_train:.4f} acc {acc_train:.2f}% | "
              f"valid loss {loss_valid:.4f} acc {acc_valid:.2f}% (best {s['best_acc']:.2f}%) | "
              f"{time.time() - start:.0f}s", flush=True)  # fmt: skip
        if s["diverged"]:
            print("Weights are not finite, stopping: this run cannot recover.")

    if test_loader is not None:  # held-out split: the test set is used once, on the selected weights
        net.load_state_dict(torch.load(run_dir / "best.pt", map_location="cpu")["net"])
        history["loss_test"], history["acc_test"] = run_epoch(net, test_loader, criterion, device)
        save_json(history, run_dir / "history.json")
        print(f"test acc {history['acc_test']:.2f}% at the best validation epoch")
    return history
