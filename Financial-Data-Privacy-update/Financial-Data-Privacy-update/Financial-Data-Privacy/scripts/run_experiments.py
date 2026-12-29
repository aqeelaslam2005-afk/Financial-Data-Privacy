"""Runs every experiment. One JSON file per run in results/raw; finished runs are skipped unless --fresh."""
import _boot  # noqa: F401
import argparse
import json
import shutil
import time
from multiprocessing import Pool
import numpy as np
import torch
from fdp import attacks, config, secagg
from fdp.experiment import World, fit
from fdp.federation import federate
from fdp.metrics import attack, cost, cost_threshold, fairness, utility
from fdp.model import build, get_vec, scores

cfg = config.load()
RAW = config.ROOT / "results" / "raw"
E = cfg["experiment"]
W = None


def init():
    global W
    W = World(cfg)


def train_job(j):
    c = config.override(cfg, partition={"dirichlet_alpha": j.get("alpha", cfg["partition"]["dirichlet_alpha"])},
                        training=j.get("training", {}))
    return fit(W, c, j["kind"], j["seed"], j.get("eps"), secure=j.get("secure"), fraction=j.get("fraction", 1.0))


def tree_job(j):
    """Conventional baseline: gradient-boosted trees on the pooled data."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    mem, _, _ = W.split(cfg, j["seed"])
    a = np.concatenate(mem)
    t = time.perf_counter()
    m = HistGradientBoostingClassifier(max_iter=200, learning_rate=.05, random_state=j["seed"]).fit(W.X[a], W.y[a])
    sec = time.perf_counter() - t
    z, v = (m.decision_function(W.X[k]) for k in (W.te, W.va))
    return {"config": "GBT", "seed": j["seed"], "eps": None, "seconds": sec, **utility(W.y[W.te], z),
            "cost_per_1000": cost(W.y[W.te], z, cost_threshold(W.y[W.va], v)), **fairness(W.y[W.te], z, W.older[W.te])}


def make_canaries(X, r, n):
    """Out-of-distribution records: random categories and flags, all labelled fraud."""
    c = X[r.choice(len(X), n, replace=False)].copy()
    first = attacks.groups(X.shape[1])[0][0]
    c[:, first - 6:first] = r.integers(0, 2, (n, 6))
    for a, b in attacks.groups(X.shape[1]):
        c[:, a:b] = np.eye(b - a, dtype=np.float32)[r.integers(0, b - a, n)]
    return c, np.ones(n, dtype=np.int64)


def lira_job(j):
    """One of the LiRA models: a random half of the audited records is included, the rest of the data is fixed."""
    s, m, eps = j["seed"], j["model"], j["eps"]
    mem, _, _ = W.split(cfg, s)
    r = np.random.default_rng([s, 5])
    pools, parts, inside, cins = [], [], [], []
    rm = np.random.default_rng([s, 6, m])
    for b, idx in enumerate(mem):
        fr, ok = idx[W.y[idx] == 1], idx[W.y[idx] == 0]
        nf = min(len(fr), E["lira_records_per_bank"] // 5)
        pool = np.r_[r.choice(fr, nf, replace=False), r.choice(ok, E["lira_records_per_bank"] - nf, replace=False)]
        can = make_canaries(W.X[idx], r, E["canaries_per_bank"])
        z, zc = rm.random(len(pool)) < .5, rm.random(E["canaries_per_bank"]) < .5
        rest = np.setdiff1d(idx, pool)
        keep = np.r_[rest, pool[z]]
        parts.append((np.r_[W.X[keep], can[0][zc]].astype(np.float32), np.r_[W.y[keep], can[1][zc]]))
        pools.append((np.r_[W.X[pool], can[0]].astype(np.float32), np.r_[W.y[pool], can[1]]))
        inside.append(np.r_[z, zc])
    g, _ = federate(parts, cfg, s * 100 + m + 7000, eps=eps, secure=False)      # masking does not change the model
    conf = [((2 * y - 1) * scores(g, X)).round(5).tolist() for X, y in pools]
    return {"seed": s, "model": m, "eps": eps, "conf": conf, "inside": [[int(v) for v in z] for z in inside],
            "fraud": [[int(v) for v in y] for _, y in pools], "n_canary": E["canaries_per_bank"]}


def recon_job(j):
    """Categorical recovery from one exposed 128-record update under each protection."""
    s, n = j["seed"], E["reconstruction_batch"]
    mem, _, _ = W.split(cfg, s)
    r = np.random.default_rng([s, 9])
    sizes = [len(m) for m in mem]
    b = int(np.argmax(sizes))
    idx = r.choice(mem[b], n, replace=False)
    X, y = W.X[idx], W.y[idx]
    net = build(X.shape[1], cfg["model"]["hidden"], s)
    from fdp.training import noise_multiplier
    t, eps = cfg["training"], cfg["privacy"]["primary_epsilon"]
    q = min(1., t["dp_batch_size"] / sizes[b])
    sigma = noise_multiplier(eps, cfg["privacy"]["delta_rule"] / sizes[b], q, max(1, round(1 / q)) * t["rounds"])
    plain = attacks.one_step_update(net, X, y)
    dp = attacks.one_step_update(net, X, y, clip=t["clip_norm"], sigma=sigma, seed=s)
    # the masked message the coordinator really receives in round 0
    names = [f"b{i}" for i in range(cfg["banks"])]
    P = {k: secagg.Participant(k) for k in names}
    adv = {k: p.advertise(0) for k, p in P.items()}
    flat = np.concatenate([g.double().numpy().ravel() for g in plain])
    msg = secagg.decode(P["b0"].mask(flat, 0, adv, {k: p.identity for k, p in P.items()}))
    msg = msg / np.abs(msg).max()
    masked, i = [], 0
    for g in plain:
        masked.append(torch.from_numpy(msg[i:i + g.numel()].astype(np.float32)).view_as(g))
        i += g.numel()
    out = {"seed": s, "sigma": sigma, "prior": attacks.prior_guess(W.X[W.tr], X, y, s)}
    for name, obs in (("plain", plain), ("dp", dp), ("masked", masked)):
        rec = attacks.tableak(net, obs, y, X.shape[1], E["reconstruction_steps"], s)
        out[name] = attacks.categorical_recovery(rec, X, y)
    return out


KINDS = {"train": train_job, "tree": tree_job, "lira": lira_job, "recon": recon_job}


def jobs():
    S, SS, J = E["seeds"], E["sensitivity_seeds"], []
    pe = cfg["privacy"]["primary_epsilon"]
    for s in S:
        for k in ("C0", "C1", "C2"):
            J.append((f"main_{k}_s{s}", "train", dict(kind=k, seed=s)))
        for e in cfg["privacy"]["epsilons"]:
            J.append((f"main_C3_e{e}_s{s}", "train", dict(kind="C3", seed=s, eps=e)))
        J.append((f"abl_secagg_s{s}", "train", dict(kind="C2", seed=s, secure=True)))
        J.append((f"abl_dp_s{s}", "train", dict(kind="C3", seed=s, eps=pe, secure=False)))
        J.append((f"base_gbt_s{s}", "tree", dict(seed=s)))
        J.append((f"recon_s{s}", "recon", dict(seed=s)))
        # exploratory: which part of DP-SGD costs the utility? (added after the main results were seen)
        big = {"batch_size": cfg["training"]["dp_batch_size"], "lr": cfg["training"]["dp_lr"]}
        J.append((f"xpl_bigbatch_s{s}", "train", dict(kind="C2", seed=s, training=big)))
        J.append((f"xpl_cliponly_s{s}", "train", dict(kind="C3", seed=s, eps="clip_only", secure=False)))
    for s in SS:
        for k, e in (("C2", None), ("C3", pe)):
            for a in E["alphas"]:
                J.append((f"alpha{a}_{k}_s{s}", "train", dict(kind=k, seed=s, eps=e, alpha=a)))
            for f in E["row_fractions"]:
                J.append((f"rows{f}_{k}_s{s}", "train", dict(kind=k, seed=s, eps=e, fraction=f)))
    for s in E["lira_seeds"]:
        for e in (None, pe, 8):
            for m in range(E["lira_models"]):
                J.append((f"lira_{'C2' if e is None else f'C3e{e}'}_s{s}_m{m}", "lira", dict(seed=s, model=m, eps=e)))
    return J


def work(j):
    name, kind, args = j
    t = time.perf_counter()
    res = KINDS[kind](args)
    (RAW / f"{name}.json").write_text(json.dumps(res))
    return name, time.perf_counter() - t


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    if a.fresh and RAW.exists():
        shutil.rmtree(RAW)
    RAW.mkdir(parents=True, exist_ok=True)
    todo = [j for j in jobs() if j[0].startswith(a.only) and not (RAW / f"{j[0]}.json").exists()]
    print(len(todo), "runs to do", flush=True)
    t0 = time.perf_counter()
    if todo:
        with Pool(E["workers"], init) as p:
            for i, (n, s) in enumerate(p.imap_unordered(work, todo), 1):
                print(f"[{i}/{len(todo)}] {n} {s:.0f}s  elapsed {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
