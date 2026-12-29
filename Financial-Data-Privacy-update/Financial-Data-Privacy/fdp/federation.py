"""Coordinator, message bus and the four training configurations."""
import hashlib
import time
import numpy as np
from . import secagg
from .model import build, get_vec, set_vec
from .training import LocalTrainer


class EgressBlocked(PermissionError):
    pass


class MessageBus:
    """The only route out of a bank. Destinations and payload types are allow-listed; everything is logged."""
    ALLOWED = {("coordinator", "key_advert"), ("coordinator", "update"), ("coordinator", "masked_update"),
               ("coordinator", "gate_decision"), ("banks", "global_model")}

    def __init__(self, keep=False):
        self.log, self.keep, self.payloads, self.bytes = [], keep, [], 0

    def send(self, src, dst, kind, payload, rnd=None):
        raw = payload if isinstance(payload, bytes) else np.asarray(payload).tobytes()
        ok = (dst, kind) in self.ALLOWED
        self.log.append({"src": src, "dst": dst, "kind": kind, "round": rnd, "bytes": len(raw),
                         "sha256": hashlib.sha256(raw).hexdigest(), "allowed": ok})
        if not ok:
            raise EgressBlocked(f"{src} -> {dst} ({kind}) is not an approved transfer")
        self.bytes += len(raw)
        if self.keep:
            self.payloads.append((src, kind, rnd, raw))
        return payload


def federate(parts, cfg, seed, eps=None, secure=False, bus=None, names=None, timing=None):
    """parts: list of (X, y), one per bank. Returns (model, trainers)."""
    t, d = cfg["training"], parts[0][0].shape[1]
    names = names or [f"bank_{i}" for i in range(len(parts))]
    bus = bus or MessageBus()
    glob = build(d, cfg["model"]["hidden"], seed)
    w = get_vec(glob)
    total = t["rounds"] * t["local_epochs"]
    trainers = [LocalTrainer(b, build(d, cfg["model"]["hidden"], seed), X, y, t, total, seed * 1000 + i, eps,
                             cfg["privacy"]["delta_rule"]) for i, (b, (X, y)) in enumerate(zip(names, parts))]
    share = np.array([tr.n for tr in trainers], dtype=float)
    share /= share.sum()
    people = {b: secagg.Participant(b) for b in names} if secure else {}
    ident = {b: p.identity for b, p in people.items()}
    for rnd in range(t["rounds"]):
        t0 = time.perf_counter()
        bus.send("coordinator", "banks", "global_model", w.astype(np.float32), rnd)
        local = [share[i] * tr.run(w, t["local_epochs"]) for i, tr in enumerate(trainers)]
        if secure:
            adv = {b: people[b].advertise(rnd) for b in names}
            for b in names:
                bus.send(b, "coordinator", "key_advert", adv[b]["pub"] + adv[b]["sig"], rnd)
            masked = {b: bus.send(b, "coordinator", "masked_update", people[b].mask(v, rnd, adv, ident), rnd)
                      for b, v in zip(names, local)}
            w = w + secagg.aggregate(masked, names)
        else:
            for b, v in zip(names, local):
                bus.send(b, "coordinator", "update", v.astype(np.float32), rnd)
            w = w + np.sum(local, 0)
        if timing is not None:
            timing.append(time.perf_counter() - t0)
    set_vec(glob, w)
    return glob, trainers


def train_single(X, y, cfg, seed):
    """Non-private training on one data holder: C0 on pooled data, C1 on one bank."""
    t = cfg["training"]
    net = build(X.shape[1], cfg["model"]["hidden"], seed)
    total = t["rounds"] * t["local_epochs"]
    tr = LocalTrainer("single", net, X, y, t, total, seed * 1000 + 500)
    w0 = get_vec(net)
    set_vec(net, w0 + tr.run(w0, total))
    return net
