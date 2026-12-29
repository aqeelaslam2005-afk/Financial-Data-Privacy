"""Attacks run against our own models."""
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from .metrics import attack
from .model import losses
from .training import clipped_grad_sum


def loss_mia(model, members, nonmembers):
    """Loss-threshold membership inference: lower loss suggests a training record."""
    lm, ln = losses(model, *members), losses(model, *nonmembers)
    flag = np.r_[np.ones(len(lm)), np.zeros(len(ln))]
    out = attack(flag, -np.r_[lm, ln])
    fm, fn = members[1] == 1, nonmembers[1] == 1
    if fm.sum() >= 10 and fn.sum() >= 10:
        f = np.r_[np.ones(fm.sum()), np.zeros(fn.sum())]
        out["fraud_auc"] = attack(f, -np.r_[lm[fm], ln[fn]])["auc"]
    return out


def lira_scores(conf, inside, target):
    """Likelihood-ratio attack (Carlini et al., 2022) with per-record means and pooled variances.

    conf[m, i] is the signed logit of record i under model m; inside[m, i] is its membership."""
    sh = [m for m in range(len(conf)) if m != target]
    c, z = conf[sh], inside[sh]
    n_in, n_out = z.sum(0), (~z).sum(0)
    ok = (n_in >= 2) & (n_out >= 2)
    mu_in = np.where(z, c, 0).sum(0) / np.maximum(n_in, 1)
    mu_out = np.where(~z, c, 0).sum(0) / np.maximum(n_out, 1)
    v_in = (np.where(z, c - mu_in, 0) ** 2).sum() / max(1, (n_in - 1).clip(0).sum())
    v_out = (np.where(~z, c - mu_out, 0) ** 2).sum() / max(1, (n_out - 1).clip(0).sum())
    x = conf[target]
    llr = -(x - mu_in) ** 2 / (2 * v_in) + (x - mu_out) ** 2 / (2 * v_out) - .5 * np.log(v_in / v_out)
    return llr[ok], inside[target][ok]


def groups(width):
    """Column ranges of the one-hot categorical blocks at the end of the encoded record."""
    from .data import CATEGORIES
    sizes = [len(c) for c in CATEGORIES.values()]
    out, i = [], width - sum(sizes)
    for n in sizes:
        out.append((i, i + n))
        i += n
    return out


def one_step_update(model, X, y, clip=None, sigma=0.0, seed=0):
    """Gradient of one batch, optionally privatised exactly as in DP-SGD."""
    xb, yb = torch.from_numpy(X), torch.from_numpy(y.astype(np.float32))
    if clip is None:
        g = torch.autograd.grad(torch.nn.functional.binary_cross_entropy_with_logits(model(xb).squeeze(1), yb), list(model.parameters()))
        return [t.detach() for t in g]
    gen = torch.Generator().manual_seed(seed)
    g, _ = clipped_grad_sum(model, xb, yb, clip)
    return [(t + torch.normal(0.0, sigma * clip, t.shape, generator=gen)) / len(y) for t in g]


def tableak(model, observed, y, width, steps, seed):
    """TabLeak-style inversion (Vero et al., 2023): optimise a dummy batch so that its gradient matches the
    observed update, with a softmax relaxation for every categorical block. Labels are given to the attacker."""
    gen = torch.Generator().manual_seed(seed)
    z = torch.randn((len(y), width), generator=gen) * .1
    z.requires_grad_(True)
    yb, gr = torch.from_numpy(y.astype(np.float32)), groups(width)
    opt = torch.optim.Adam([z], lr=.06)
    params = list(model.parameters())
    start = gr[0][0]

    def relax(z):
        return torch.cat([torch.tanh(z[:, :start])] + [torch.softmax(z[:, a:b], 1) for a, b in gr], 1)
    tn = torch.sqrt(sum((t ** 2).sum() for t in observed)) + 1e-12
    for _ in range(steps):
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model(relax(z)).squeeze(1), yb)
        g = torch.autograd.grad(loss, params, create_graph=True)
        num = sum((a * b).sum() for a, b in zip(g, observed))
        obj = 1 - num / (tn * torch.sqrt(sum((a ** 2).sum() for a in g)) + 1e-12)
        obj.backward()
        opt.step()
    return relax(z).detach().numpy()


def categorical_recovery(rec, X, y):
    """Share of categorical values recovered exactly after optimal matching of records with the same label."""
    gr = groups(X.shape[1])
    A = np.stack([rec[:, a:b].argmax(1) for a, b in gr], 1)
    B = np.stack([X[:, a:b].argmax(1) for a, b in gr], 1)
    hit = (A[:, None, :] == B[None, :, :]).mean(2) - 10.0 * (y[:, None] != y[None, :])
    i, j = linear_sum_assignment(-hit)
    return float((A[i] == B[j]).mean())


def prior_guess(X_ref, X, y, seed):
    """No-leakage floor: guess records drawn at random from the population, then match in the same way."""
    r = np.random.default_rng(seed)
    return categorical_recovery(X_ref[r.choice(len(X_ref), len(X), replace=False)], X, y)
