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


def _cycle(loader):
    while True:
        yield from loader


class LRFinder:
    """Find a learning rate that satisfies Armijo's condition on average over a few mini-batches.

    `optimizer` must be plain SGD (no momentum or weight decay): each trial step has to be x - lr * grad(x).
    The model is restored after every search. The last learning rate is the starting point of the next search.

    >>> finder = LRFinder(model, torch.optim.SGD(model.parameters(), lr=100), criterion)
    >>> lr = finder.backtrack(trainloader, alpha=1e-4, beta=0.5, num_iter=20)
    """

    LR_MIN = 1e-6 - 1e-8
    LR_MAX = 100 + 1e-8
    MIN_DECREASE = 1e-7  # stop searching once lr * |grad|^2 is below this

    def __init__(self, model, optimizer, criterion, device=None):
        self.model = model
        self.optimizer = optimizer
        self.criterion = criterion
        self.params = list(model.parameters())
        self.device = device or self.params[0].device
        self.lr_current = optimizer.param_groups[0]["lr"]
        self.lr_BT = None

    def backtrack(self, trainloader, alpha=0.5, beta=0.5, num_iter=20, lr_justified=True):
        """Return the mean learning rate over `num_iter` mini-batches.

        lr_justified: rescale by sqrt(batch size / dataset size), Section 4.1.1 of the paper.
        """
        ratio = 1 / np.sqrt(len(trainloader.dataset) / trainloader.batch_size) if lr_justified else 1
        initial_state = copy.deepcopy(self.model.state_dict())
        self.model.train()

        found = []
        batches = _cycle(trainloader)
        for _ in tqdm(range(num_iter), desc="LR search", leave=False, disable=None):
            inputs, labels = next(batches)
            if found:
                self.lr_current = max(self.LR_MIN, np.mean(found))
            state = copy.deepcopy(self.model.state_dict())
            found.append(self._search(inputs.to(self.device), labels.to(self.device), state, alpha, beta))
            # Move on with the rescaled step, so the next mini-batch is searched from a new point.
            self.lr_current = found[-1] * ratio
            self._step(state, self.lr_current)

        self.model.load_state_dict(initial_state)
        self.lr_BT = float(np.mean(found) * ratio)
        return self.lr_BT

    def _step(self, state, lr):
        self.model.load_state_dict(state)
        change_lr(self.optimizer, lr)
        self.optimizer.step()

    def _search(self, inputs, labels, state, alpha, beta):
        """Two-way backtracking on one mini-batch: shrink lr until Armijo holds, or grow it while it holds."""
        self.optimizer.zero_grad()
        loss = self.criterion(self.model(inputs), labels)
        loss.backward()
        loss = loss.item()
        grad_norm2 = np.sum([p.grad.norm().item() ** 2 for p in self.params])

        def attempt(lr):
            """Return Armijo's excess (<= 0 when the condition holds) and whether to keep searching."""
            self._step(state, lr)
            with torch.no_grad():
                new_loss = self.criterion(self.model(inputs), labels).item()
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
