"""Learning rate search by two-way backtracking line search, the "MBT" in MBT-GD, MBT-MMT and MBT-NAG.

Paper: https://arxiv.org/abs/1808.05160, Sections 2.5 and 4.1.
Interface inspired by https://github.com/davidtvs/pytorch-lr-finder
"""

import copy

import numpy as np
import torch
from tqdm import tqdm


def change_lr(optimizer, lr):
    for group in optimizer.param_groups:
        group["lr"] = lr


def to_device(batch, device):
    """Move a batch to `device`: a tensor, any nesting of dicts, lists and tuples, or an object with `.to`."""
    if isinstance(batch, torch.Tensor):
        return batch.to(device, non_blocking=True)
    if hasattr(batch, "to"):
        return batch.to(device)
    if isinstance(batch, dict):
        return {k: to_device(v, device) for k, v in batch.items()}
    if isinstance(batch, (list, tuple)):
        moved = [to_device(v, device) for v in batch]
        return type(batch)(*moved) if hasattr(batch, "_fields") else type(batch)(moved)  # _fields: namedtuple
    return batch


def _cycle(loader):
    while True:
        batch = None
        for batch in loader:
            yield batch
        if batch is None:
            raise ValueError("the loader has no batches left: it must be re-iterable and not empty")


def _batches_per_epoch(loader):
    """Dataset size / batch size, or the number of batches when the loader has no fixed batch size."""
    try:
        if getattr(loader, "batch_size", None) and hasattr(loader, "sampler"):
            return len(loader.sampler) / loader.batch_size
        return len(loader)
    except TypeError:
        raise ValueError("the loader has no length: pass num_batches, the mini-batches per epoch") from None


class LRFinder:
    """Find a learning rate that satisfies Armijo's condition on average over a few mini-batches.

    `optimizer` must be plain SGD (no momentum or weight decay): each trial step has to be x - lr * grad(x).
    Pass it the parameters you train; frozen and unused ones are ignored.
    The model is restored after every search. The last learning rate is the starting point of the next search.

    For batches of (inputs, targets), give a `criterion(outputs, targets)`:

    >>> finder = LRFinder(model, torch.optim.SGD(model.parameters(), lr=100), criterion)
    >>> lr = finder.backtrack(trainloader, alpha=1e-4, beta=0.5, num_iter=20)

    For anything else, give a `loss_fn(model, batch)` that returns the scalar loss, or a tuple that starts with it:

    >>> finder = LRFinder(model, optimizer, loss_fn=lambda model, batch: model(**batch).loss)

    Random layers such as dropout behave the same in every trial on a mini-batch (CPU and CUDA), so that the
    losses compared differ only by the step. No search returns more than `lr_max`, before rescaling.
    """

    LR_MIN = 1e-6 - 1e-8
    MIN_DECREASE = 1e-7  # stop searching once lr * |grad|^2 is below this

    def __init__(self, model, optimizer, criterion=None, device=None, *, loss_fn=None, lr_max=100):
        if (criterion is None) == (loss_fn is None):
            raise ValueError("give either criterion or loss_fn")
        groups = optimizer.param_groups
        if not isinstance(optimizer, torch.optim.SGD) or any(g["momentum"] or g["weight_decay"] for g in groups):
            raise ValueError("the search needs plain torch.optim.SGD, without momentum or weight decay")
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn or (lambda model, batch: criterion(model(batch[0]), batch[1]))
        self.params = [p for group in groups for p in group["params"]]
        self.device = torch.device(device or self.params[0].device)
        self.LR_MAX = lr_max + 1e-8
        self.lr_current = min(optimizer.param_groups[0]["lr"], lr_max)
        self.lr_BT = None

    def backtrack(self, trainloader, alpha=0.5, beta=0.5, num_iter=20, lr_justified=True, num_batches=None):
        """Return the mean learning rate over `num_iter` mini-batches.

        trainloader: any re-iterable of batches.
        lr_justified: rescale by sqrt(batch size / dataset size), Section 4.1.1 of the paper.
        num_batches: dataset size / batch size, only needed when `trainloader` has no length (streaming data).
        """
        ratio = 1 / np.sqrt(num_batches or _batches_per_epoch(trainloader)) if lr_justified else 1
        initial_state = copy.deepcopy(self.model.state_dict())
        self.model.train()

        found = []
        batches = _cycle(trainloader)
        for _ in tqdm(range(num_iter), desc="LR search", leave=False, disable=None):
            batch = to_device(next(batches), self.device)
            if found:
                self.lr_current = max(self.LR_MIN, np.mean(found))
            state = copy.deepcopy(self.model.state_dict())
            found.append(self._search(batch, state, alpha, beta))
            if len(found) == 1:
                self.start_loss = self._batch_loss
            # Move on with the rescaled step, so the next mini-batch is searched from a new point.
            self.lr_current = found[-1] * ratio
            self._step(state, self.lr_current)

        self.model.load_state_dict(initial_state)
        self.model.zero_grad()
        self.lr_armijo = float(np.mean(found))  # before rescaling
        self.lr_BT = float(np.mean(found) * ratio)
        return self.lr_BT

    def _step(self, state, lr):
        self.model.load_state_dict(state)
        change_lr(self.optimizer, lr)
        self.optimizer.step()

    def _loss(self, batch):
        out = self.loss_fn(self.model, batch)
        return out[0] if isinstance(out, tuple) else out

    def _search(self, batch, state, alpha, beta):
        """Two-way backtracking on one mini-batch: shrink lr until Armijo holds, or grow it while it holds."""
        self.model.zero_grad()
        on_cuda = self.device.type == "cuda"
        rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state(self.device) if on_cuda else None
        loss = self._loss(batch)
        loss.backward()
        self._batch_loss = loss = loss.item()
        grad_norm2 = np.sum([p.grad.norm().item() ** 2 for p in self.params if p.grad is not None])

        def attempt(lr):
            """Return Armijo's excess (<= 0 when the condition holds) and whether to keep searching."""
            self._step(state, lr)
            torch.set_rng_state(rng)
            if on_cuda:
                torch.cuda.set_rng_state(cuda_rng, self.device)
            with torch.no_grad():
                new_loss = self._loss(batch).item()
            keep_searching = lr * grad_norm2 > self.MIN_DECREASE and self.LR_MIN <= lr <= self.LR_MAX
            return new_loss - loss + alpha * lr * grad_norm2, keep_searching

        lr = self.lr_current
        excess, keep_searching = attempt(lr)
        if keep_searching and excess < 0:
            while keep_searching and excess < 0:
                lr = lr / beta
                excess, keep_searching = attempt(lr)
            return lr * beta
        while keep_searching and not excess <= 0:  # "not <=" also catches NaN
            lr = lr * beta
            excess, keep_searching = attempt(lr)
        return lr
