"""Scaled MBT: an extension of Mini-batch Two-way Backtracking, not the published method.

1. Direction. The momentum gradient is scaled: hidden weight matrices by (V V^T)^(-1/2) V, all other weights as in Adam.
2. Rate. Every epoch, Armijo's condition (alpha = beta = 0.5) on 20 mini-batches, averaged. The rate never goes up.
3. Schedule. Warm-up, then cosine decay to 1%. Weights shrink by exp(-shrink) in total: 3 with BatchNorm, 1.5 without.
"""

import math

import torch
from torch import nn

ALPHA, BETA, MOMENTUM, SQUARES, EPS = 0.5, 0.5, 0.9, 0.999, 1e-8


def matrix_scale(x):
    """(x x^T)^(-1/2) x for a batch of matrices, by Newton-Schulz iterations with the coefficients of Muon."""
    tall = x.shape[-2] > x.shape[-1]
    x = x.mT if tall else x
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    gram = x @ x.mT
    eye = torch.eye(gram.shape[-1], device=x.device)
    root = eye
    for i in range(6):
        step = 1.5 * eye - 0.5 * gram if i == 5 else 3.4445 * eye - 4.7750 * gram + 2.0315 * gram @ gram
        root = step @ root
        gram = step @ gram @ step
    return (root @ x).mT if tall else root @ x


class ScaledMBT:
    """Call `search` at the start of every epoch and `step` after every `backward`."""

    def __init__(self, model, total_steps, shrink=None):
        self.model, self.total = model, total_steps
        self.params = [p for p in model.parameters() if p.requires_grad]
        if shrink is None:
            shrink = 3.0 if any(isinstance(m, nn.modules.batchnorm._BatchNorm) for m in model.modules()) else 1.5
        self.shrink = shrink / sum(self._schedule(t) for t in range(1, total_steps + 1))
        weights = [i for i, p in enumerate(self.params) if p.ndim >= 2 and p.shape[0] > 1]  # not position embeddings
        self.shapes = {}  # hidden matrices of one shape are scaled together
        for i in weights[1:-1]:
            shape = (self.params[i].shape[0], self.params[i][0].numel())
            if min(shape) > 1:
                self.shapes.setdefault(shape, []).append(i)
        self.momentum = [torch.zeros_like(p) for p in self.params]
        self.squares = [torch.zeros_like(p) for p in self.params]
        self.seen = self.steps = 0
        self.lr, self.armijo = None, 1e-2

    def _schedule(self, t):
        return (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * t / self.total))) * min(1, 15 * t / self.total)

    def _observe(self, grads):
        self.seen += 1
        torch._foreach_mul_(self.squares, SQUARES)
        torch._foreach_addcmul_(self.squares, grads, grads, 1 - SQUARES)

    def _direction(self, vectors):
        scale = torch._foreach_sqrt(self.squares)
        torch._foreach_div_(scale, math.sqrt(1 - SQUARES**self.seen))
        torch._foreach_add_(scale, EPS)
        out = list(torch._foreach_div(vectors, scale))
        for ids in self.shapes.values():
            scaled = matrix_scale(torch.stack([vectors[i].flatten(1) for i in ids]))
            for x, n, i in zip(scaled, scaled.norm(dim=(-2, -1)), ids, strict=True):
                out[i] = (x * (out[i].norm() / (n + 1e-9))).view_as(out[i])  # as long as Adam's step
        return out

    @torch.no_grad()
    def _decreases(self, s, start, loss_fn, batch, loss, direction, slope, rng):
        """Armijo's condition for the step `s`, with the same random numbers (dropout, sampling) as for `loss`."""
        for p, x, d in zip(self.params, start, direction, strict=True):
            p.copy_(x - s * d)
        torch.set_rng_state(rng[0])
        if rng[1] is not None:
            torch.cuda.set_rng_state(rng[1])
        return loss_fn(self.model, batch).item() - loss <= -ALPHA * s * slope

    def search(self, loader, loss_fn, num_batches=20):
        """Average Armijo rate over mini-batches from the current weights. `loss_fn(model, batch)` returns the loss."""
        start = [p.detach().clone() for p in self.params]
        buffers = [b.clone() for b in self.model.buffers()]
        found, rate = [], self.armijo
        for _, batch in zip(range(num_batches), loader, strict=False):
            rng = torch.get_rng_state(), torch.cuda.get_rng_state() if torch.cuda.is_available() else None
            loss = loss_fn(self.model, batch)
            grads = torch.autograd.grad(loss, self.params, allow_unused=True)
            grads = [torch.zeros_like(p) if g is None else g for p, g in zip(self.params, grads, strict=True)]
            if self.lr is None:
                self._observe(grads)
            kept, seen = self.squares, self.seen
            self.squares = [s.clone() for s in kept]
            self._observe(grads)  # as in a training step, so the scaling is bounded
            direction = self._direction(grads)
            self.squares, self.seen = kept, seen
            slope = sum((g * d).sum() for g, d in zip(grads, direction, strict=True)).item()

            trial = batch, loss.item(), direction, slope, rng

            def armijo(s, trial=trial):
                return self._decreases(s, start, loss_fn, *trial)

            if armijo(rate):
                while rate < 10 and armijo(rate / BETA):
                    rate /= BETA
            else:
                while rate > 1e-7 and not armijo(rate):
                    rate *= BETA
            found.append(rate)
            rate = sum(found) / len(found)
            with torch.no_grad():
                for p, x in zip(self.params, start, strict=True):
                    p.copy_(x)
        with torch.no_grad():
            for b, x in zip(self.model.buffers(), buffers, strict=True):
                b.copy_(x)
        self.armijo = rate
        self.lr = rate if self.lr is None else min(self.lr, rate)
        return self.lr

    def zero_grad(self):
        self.model.zero_grad()

    def state_dict(self):
        return {k: getattr(self, k) for k in ("total", "momentum", "squares", "seen", "steps", "lr", "armijo")}

    def load_state_dict(self, state):
        if state["total"] != self.total:
            raise ValueError(f"the schedule was planned for {state['total']} steps, not {self.total}")
        vars(self).update(state)
        for name in ("momentum", "squares"):
            setattr(self, name, [x.to(p.device) for x, p in zip(state[name], self.params, strict=True)])

    @torch.no_grad()
    def step(self, grads=None):
        grads = grads or [torch.zeros_like(p) if p.grad is None else p.grad for p in self.params]
        self._observe(grads)
        self.steps += 1
        torch._foreach_mul_(self.momentum, MOMENTUM)
        torch._foreach_add_(self.momentum, grads, alpha=1 - MOMENTUM)
        nesterov = torch._foreach_mul(self.momentum, MOMENTUM)
        torch._foreach_add_(nesterov, grads, alpha=1 - MOMENTUM)
        torch._foreach_div_(nesterov, 1 - MOMENTUM**self.steps)
        now = self._schedule(self.steps)
        torch._foreach_mul_(self.params, 1 - self.shrink * now)
        # the paper's NAG sums past gradients; `momentum` averages them, hence 1 / (1 - MOMENTUM)
        torch._foreach_add_(self.params, self._direction(nesterov), alpha=-self.lr * now / (1 - MOMENTUM))
