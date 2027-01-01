"""Training loop for any model, dataset and loss, with optional MBT learning rates."""

import copy
import time

import torch
from torch import nn, optim
from tqdm import tqdm  # not tqdm.auto: it calls iter() on a DataLoader twice, starting its workers twice

from lr_backtrack import LRFinder, to_device
from scaled_mbt import ScaledMBT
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


def classification(criterion=None):
    """The default `loss_fn`: (inputs, targets) batches, scored by accuracy in % (per pixel for segmentation)."""
    criterion = criterion or nn.CrossEntropyLoss()

    def loss_fn(net, batch):
        inputs, targets = batch
        outputs = net(inputs)
        return criterion(outputs, targets), 100 * (outputs.argmax(1) == targets).sum(), targets.numel()

    return loss_fn


def run_epoch(net, loader, loss_fn, device, optimizer=None):
    """Train for one epoch, or evaluate when `optimizer` is None. Return (mean batch loss, mean score or None)."""
    training = optimizer is not None
    net.train(training)
    losses, score, total = [], 0, 0
    with torch.set_grad_enabled(training):
        for batch in tqdm(loader, desc="train" if training else "eval", leave=False, disable=None):
            out = loss_fn(net, to_device(batch, device))
            loss, *scored = out if isinstance(out, tuple) else (out,)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            losses.append(loss.detach())
            if scored:
                score = score + torch.as_tensor(scored[0]).detach()
                total += scored[1]
    return sum(torch.stack(losses).tolist()) / len(losses), float(score) / total if total else None


def _save(state, path):
    """Write a checkpoint so that an interruption never leaves a truncated file."""
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def fit(net, loaders, op_name, lr, run_dir, device, *, loss_fn=None, mbt=False, scaled=True, alpha=1e-4, beta=0.5,
        num_iter=20, lr_max=100, safeguard=False, epochs=200, patience=50, stall_epochs=5, resume=False,
        config=None):  # fmt: skip
    """Train `net` and return its history. Writes config.json, history.json, best.pt and last.pt to `run_dir`.

    loaders: (train, valid, test); test may be None.
    loss_fn(net, batch) returns the scalar loss, or (loss, sum of scores, number of scores) where a higher score
    is better; scores may be left out in training mode. The mean score is stored as `acc_*` and selects the best
    epoch; without one, the lowest valid loss does. The default is `classification()`.

    mbt=True trains with scaled MBT (see scaled_mbt.py) for all `epochs`. It has its own update and schedule, so
    `op_name`, `lr`, `alpha`, `beta`, `lr_max`, `stall_epochs` and `patience` are not used.
    mbt=True, scaled=False is the published method. It finds the learning rate by backtracking, starting from `lr`:
    once for SGD, every epoch for the momentum methods. When neither training loss nor the `valid` score has
    improved for more than `stall_epochs` epochs, it switches for good to plain SGD with alpha=0.5 (Section 4.1.2
    of the paper).
    safeguard=True adds two rules to the published method for problems other than the paper's.
    1. While momentum is on, keep the previous rate if it lies between the new rescaled rate and Armijo's rate
       before rescaling. Theorem 3.8 of the journal version allows reusing a rate between searches.
    2. The same theorem assumes a loss that never increases. Undo an epoch whose training loss exceeds the
       previous one by more than 10% of the initial loss, and repeat it with rates limited to beta * rate.
    Training stops after more than `patience` such epochs, or when the weights are no longer finite.

    Existing results are never overwritten: pass resume=True to continue them, which requires the same `config`.
    """
    scaled = mbt and scaled
    if safeguard and (scaled or not mbt):
        raise ValueError("safeguard only applies to the published method: use mbt=True, scaled=False")
    train_loader, valid_loader, test_loader = loaders
    config = config or {}
    has_results = (run_dir / "last.pt").exists()
    if has_results and not resume:
        raise FileExistsError(f"{run_dir} already has results: use --resume to continue, or another --out-dir")
    loss_fn = loss_fn or classification()

    def search_loss(net, batch):
        out = loss_fn(net, to_device(batch, device))
        return out[0] if isinstance(out, tuple) else out

    if scaled:
        optimizer, finder = ScaledMBT(net, epochs * len(train_loader)), None
    else:
        optimizer = OPTIMIZERS[op_name](net.parameters(), lr=lr)
        sgd = optim.SGD(net.parameters(), lr=lr)
        finder = LRFinder(net, sgd, None, device, loss_fn=loss_fn, lr_max=lr_max) if mbt else None
    history = {k: [] for k in HISTORY_KEYS}
    # Everything besides weights, optimizer and RNG that the next epoch depends on.
    s = {"op": op_name, "alpha": alpha, "best_loss": 1e10, "best_acc": -float("inf"), "stale_loss": 0, "stale_acc": 0,
         "diverged": False, "lr_limit": float("inf"), "start_loss": None, "scaled": scaled}  # fmt: skip

    if has_results:
        ckpt = torch.load(run_dir / "last.pt", map_location="cpu")
        if ckpt["config"] != config:
            raise ValueError(f"{run_dir} was run with {ckpt['config']}, not {config}: use another --out-dir")
        if ckpt["state"].get("scaled", False) != scaled:
            raise ValueError(f"{run_dir} was run with scaled={not scaled}")
        s, history = s | ckpt["state"], ckpt["history"]
        net.load_state_dict(ckpt["net"])
        if not scaled:
            optimizer = OPTIMIZERS[s["op"]](net.parameters(), lr=lr)
        optimizer.load_state_dict(ckpt["optimizer"])
        if finder:
            finder.lr_current = ckpt["finder_lr"]
        torch.set_rng_state(ckpt["rng"])
        print(f"Resuming {run_dir} after epoch {len(history['lr']) - 1}")

    else:
        save_json({**config, "torch": torch.__version__}, run_dir / "config.json")

    for epoch in range(len(history["lr"]), epochs):
        start = time.time()
        stalled = min(s["stale_loss"], s["stale_acc"])
        if s["diverged"] or (stalled > patience and not scaled):
            break
        if scaled:
            net.train()
            optimizer.search(train_loader, search_loss, num_iter)
        elif mbt:
            if stalled > stall_epochs:
                s["op"], s["alpha"] = "SGD", 0.5
            if epoch == 0 or op_name != "SGD" or stalled > stall_epochs:
                found = finder.backtrack(train_loader, alpha=s["alpha"], beta=beta, num_iter=num_iter)
                if safeguard and s["op"] != "SGD" and history["lr"]:
                    found = min(max(found, history["lr"][-1]), finder.lr_armijo)
                found = min(found, s["lr_limit"])
                optimizer = OPTIMIZERS[s["op"]](net.parameters(), lr=found)  # momentum restarts too

        before = copy.deepcopy(net.state_dict()) if safeguard else None
        loss_train, acc_train = run_epoch(net, train_loader, loss_fn, device, optimizer)
        if safeguard:
            s["start_loss"] = finder.start_loss if epoch == 0 else s["start_loss"]
            limit = (history["loss_train"][-1] if history["lr"] else s["start_loss"]) + 0.1 * abs(s["start_loss"])
            while not loss_train <= limit and optimizer.param_groups[0]["lr"] > finder.LR_MIN:  # also catches NaN
                s["lr_limit"] = beta * optimizer.param_groups[0]["lr"]
                print(f"epoch {epoch:3d} | train loss {loss_train:.4g}: undone, repeated with lr {s['lr_limit']:.6f}")
                net.load_state_dict(before)
                optimizer = OPTIMIZERS[s["op"]](net.parameters(), lr=s["lr_limit"])
                loss_train, acc_train = run_epoch(net, train_loader, loss_fn, device, optimizer)
        loss_valid, acc_valid = run_epoch(net, valid_loader, loss_fn, device)
        lr_now = optimizer.lr if scaled else optimizer.param_groups[0]["lr"]
        for key, value in zip(HISTORY_KEYS, (lr_now, acc_train, acc_valid, loss_train, loss_valid), strict=True):
            history[key].append(value)

        improved = loss_train <= s["best_loss"]  # False for NaN and inf
        s["stale_loss"] = 0 if improved else s["stale_loss"] + 1
        s["best_loss"] = loss_train if improved else s["best_loss"]
        score = -loss_valid if acc_valid is None else acc_valid
        improved = score > s["best_acc"]
        s["stale_acc"] = 0 if improved else s["stale_acc"] + 1
        if improved:
            s["best_acc"] = score
            _save({"net": net.state_dict(), "acc": acc_valid, "epoch": epoch}, run_dir / "best.pt")

        s["diverged"] = not all(p.isfinite().all() for p in net.parameters())

        save_json(history, run_dir / "history.json")
        _save({"config": config, "net": net.state_dict(), "optimizer": optimizer.state_dict(),
               "state": s, "history": history, "rng": torch.get_rng_state(),
               "finder_lr": float(finder.lr_current) if finder else None},
              run_dir / "last.pt")  # fmt: skip
        train_acc = "" if acc_train is None else f" acc {acc_train:.2f}"
        valid_acc = "" if acc_valid is None else f" acc {acc_valid:.2f}"
        valid_acc += f" (best {abs(s['best_acc']):.4g})"
        print(f"epoch {epoch:3d} | lr {lr_now:.6f} | train loss {loss_train:.4f}{train_acc} | "
              f"valid loss {loss_valid:.4f}{valid_acc} | {time.time() - start:.0f}s", flush=True)  # fmt: skip
        if s["diverged"]:
            print("Weights are not finite, stopping: this run cannot recover.")

    if (
        test_loader is not None and (run_dir / "best.pt").exists()
    ):  # held-out split: the test set is used once, on the selected weights
        net.load_state_dict(torch.load(run_dir / "best.pt", map_location="cpu")["net"])
        history["loss_test"], history["acc_test"] = run_epoch(net, test_loader, loss_fn, device)
        save_json(history, run_dir / "history.json")
        name = "loss" if history["acc_test"] is None else "acc"
        print(f"test {name} {history[f'{name}_test']:.4g} at the best validation epoch")
    return history
