"""Local training for one bank: plain SGD or DP-SGD on identical Poisson batches.

Privacy accounting and noise calibration use Opacus. Per-record clipping uses the closed form for
fully connected layers: record i has gradient b_i a_i^T, so its norm is |b_i| |a_i| and the clipped sum is
B^T diag(c) A. This gives the same result as Opacus' DPOptimizer (tests/test_privacy.py) without storing
one gradient per record, which makes the sweep feasible on a laptop CPU."""
import warnings
import numpy as np
import torch
from opacus.accountants import RDPAccountant
from opacus.accountants.utils import get_noise_multiplier
from .model import get_vec, set_vec

warnings.filterwarnings("ignore")
BCE = torch.nn.BCEWithLogitsLoss(reduction="none")
_CACHE = {}


def noise_multiplier(eps, delta, q, steps):
    k = (eps, delta, q, steps)
    if k not in _CACHE:
        _CACHE[k] = get_noise_multiplier(target_epsilon=eps, target_delta=delta, sample_rate=q, steps=steps,
                                         accountant="rdp", epsilon_tolerance=0.001)
    return _CACHE[k]


def epsilon_spent(sigma, q, steps, delta):
    a = RDPAccountant()
    a.history = [(sigma, q, steps)]
    return float(a.get_epsilon(delta))


def clipped_grad_sum(net, x, y, clip):
    """Sum over the batch of per-record gradients, each clipped to L2 norm `clip`. Also returns raw norms."""
    lin = [m for m in net if isinstance(m, torch.nn.Linear)]
    with torch.no_grad():
        acts, h = [], x
        for i, m in enumerate(lin):
            acts.append(h)
            z = m(h)
            h = torch.relu(z) if i < len(lin) - 1 else z
        back = [(torch.sigmoid(z.squeeze(1)) - y).unsqueeze(1)]          # d loss_i / d logit_i
        for i in range(len(lin) - 1, 0, -1):
            back.insert(0, (back[0] @ lin[i].weight) * (acts[i] > 0))
        sq = sum((b ** 2).sum(1) * ((a ** 2).sum(1) + 1) for a, b in zip(acts, back))   # +1 is the bias term
        norm = sq.sqrt()
        c = (clip / (norm + 1e-6)).clamp(max=1.0).unsqueeze(1)
        grads = []
        for a, b in zip(acts, back):
            grads += [(b * c).T @ a, (b * c).sum(0)]
    return grads, norm


class LocalTrainer:
    """Holds one bank's private tensors. Only the weight delta leaves this object."""

    def __init__(self, bank, model, X, y, tcfg, total_epochs, seed, eps=None, delta_rule=0.1):
        self.bank, self.net = bank, model
        self.X, self.y = torch.from_numpy(X), torch.from_numpy(y.astype(np.float32))
        self.n = len(y)
        dp = eps is not None
        bs = tcfg["dp_batch_size"] if dp else tcfg["batch_size"]
        self.q = min(1.0, bs / self.n)
        self.steps_per_epoch = max(1, int(round(1 / self.q)))
        self.total_steps = self.steps_per_epoch * total_epochs
        self.lr, self.mom = (tcfg["dp_lr"] if dp else tcfg["lr"]), tcfg["momentum"]
        self.clip, self.gen = tcfg["clip_norm"], torch.Generator().manual_seed(seed)
        self.eps, self.delta, self.sigma, self.steps_done = eps, delta_rule / self.n, None, 0
        if dp:
            self.sigma = 0.0 if eps == "clip_only" else noise_multiplier(eps, self.delta, self.q, self.total_steps)
        self.noise_gen = torch.Generator().manual_seed(seed + 1)

    def run(self, weights, epochs):
        set_vec(self.net, weights)
        opt = torch.optim.SGD(self.net.parameters(), lr=self.lr, momentum=self.mom)
        for _ in range(epochs * self.steps_per_epoch):
            idx = torch.nonzero(torch.rand(self.n, generator=self.gen) < self.q).squeeze(1)
            self.steps_done += 1           # an empty Poisson draw still counts against the budget
            if self.eps is None:
                if len(idx) == 0:
                    continue
                opt.zero_grad(set_to_none=True)
                BCE(self.net(self.X[idx]).squeeze(1), self.y[idx]).mean().backward()
            else:
                grads, _ = clipped_grad_sum(self.net, self.X[idx], self.y[idx], self.clip)
                for p, g in zip(self.net.parameters(), grads):
                    noise = torch.normal(0.0, self.sigma * self.clip, g.shape, generator=self.noise_gen)
                    p.grad = (g + noise) / (self.q * self.n)
            opt.step()
        return get_vec(self.net) - weights

    def spent(self):
        return None if self.eps in (None, "clip_only") else epsilon_spent(self.sigma, self.q, self.steps_done, self.delta)
