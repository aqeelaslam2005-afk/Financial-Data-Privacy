"""Shared experiment code: data world, one training run, and its evaluation."""
import time
import numpy as np
import torch
from . import config, data
from .attacks import loss_mia
from .federation import MessageBus, federate, train_single
from .metrics import cost, cost_threshold, fairness, utility
from .model import scores


class World:
    """Encoded BAF arrays held once per worker process."""

    def __init__(self, cfg):
        torch.set_num_threads(1)
        d, self.prov = data.load_source(cfg)
        self.X, self.y = data.encode(d), d[data.LABEL].to_numpy()
        self.month, self.older = d.month.to_numpy(), d.customer_age.to_numpy() >= 50
        self.meta = d[["payment_type", "source", "month", data.LABEL]]
        dc = cfg["data"]
        self.tr, self.va, self.te = (np.isin(self.month, dc[k]) for k in ("train_months", "val_months", "test_months"))

    def split(self, cfg, seed, banks=None, fraction=1.0):
        """Per bank: member rows, audit hold-out rows (same months, never trained on), and the owner of every row."""
        p = cfg["partition"]
        own = data.partition(self.meta, banks or cfg["banks"], p["dirichlet_alpha"], seed, p["min_rows"], p["min_frauds"])
        r = np.random.default_rng([seed, 11])
        hold = r.random(len(own)) < p["audit_holdout"]
        use = r.random(len(own)) < fraction
        k = banks or cfg["banks"]
        mem = [np.where(self.tr & use & ~hold & (own == b))[0] for b in range(k)]
        out = [np.where(self.tr & hold & (own == b))[0] for b in range(k)]
        return mem, out, own


def fit(W, cfg, kind, seed, eps=None, secure=None, evaluate="test", banks=None, fraction=1.0, want_model=False):
    mem, out, own = W.split(cfg, seed, banks, fraction)
    parts = [(W.X[m], W.y[m]) for m in mem]
    bus = MessageBus()
    t0 = time.perf_counter()
    trainers = []
    if kind == "C0":
        a = np.concatenate(mem)
        models = [train_single(W.X[a], W.y[a], cfg, seed)]
    elif kind == "C1":
        models = [train_single(X, y, cfg, seed * 10 + i) for i, (X, y) in enumerate(parts)]
    else:
        g, trainers = federate(parts, cfg, seed, eps=eps, secure=(kind == "C3") if secure is None else secure, bus=bus)
        models = [g]
    sec = time.perf_counter() - t0
    ev = W.te if evaluate == "test" else W.va
    zs, vs = [scores(m, W.X[ev]) for m in models], [scores(m, W.X[W.va]) for m in models]
    y, res = W.y[ev], []
    for z, v in zip(zs, vs):
        res.append({**utility(y, z), "cost_per_1000": cost(y, z, cost_threshold(W.y[W.va], v)), **fairness(y, z, W.older[ev])})
    row = {k: float(np.mean([r[k] for r in res])) for k in res[0]}        # C1 averages the banks' own models
    row.update(config=kind, seed=seed, eps=eps, seconds=sec, bytes=bus.bytes, banks=len(mem), alpha=cfg["partition"]["dirichlet_alpha"],
               fraction=fraction, n_train=int(sum(map(len, mem))))
    if trainers and eps not in (None, "clip_only"):
        row.update(eps_spent=max(t.spent() for t in trainers), sigma_min=min(t.sigma for t in trainers),
                   sigma_max=max(t.sigma for t in trainers))
    per_bank = []
    for b in range(len(mem)):
        own_te = own[ev] == b
        z = zs[b if kind == "C1" else 0]
        m = models[b if kind == "C1" else 0]
        a = loss_mia(m, (W.X[mem[b]], W.y[mem[b]]), (W.X[out[b]], W.y[out[b]]))
        per_bank.append({"config": kind, "seed": seed, "eps": eps, "alpha": row["alpha"], "fraction": fraction, "bank": b, "n_train": len(mem[b]),
                         "n_fraud": int(W.y[mem[b]].sum()), "n_holdout": len(out[b]), "own_pr_auc": utility(y[own_te], z[own_te])["pr_auc"],
                         **{f"mia_{k}": v for k, v in a.items()}})
    row.update(mia_auc_max=max(p["mia_auc"] for p in per_bank), mia_auc=float(np.mean([p["mia_auc"] for p in per_bank])),
               mia_fraud_auc=float(np.nanmean([p.get("mia_fraud_auc", np.nan) for p in per_bank])),
               mia_tpr_max=max(p["mia_tpr_0p1fpr"] for p in per_bank), mia_tpr=float(np.mean([p["mia_tpr_0p1fpr"] for p in per_bank])))
    row["per_bank"] = per_bank
    if want_model:
        row["models"], row["split"], row["trainers"] = models, (mem, out, own), trainers
    return row
