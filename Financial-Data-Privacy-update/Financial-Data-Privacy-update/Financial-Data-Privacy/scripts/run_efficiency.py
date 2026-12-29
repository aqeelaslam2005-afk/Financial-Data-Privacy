"""Efficiency and scalability. Runs one job at a time so that parallel work does not distort the timings."""
import _boot  # noqa: F401
import json
import platform
import statistics as st
import time
import numpy as np
import psutil
import torch
from fdp import config, store
from fdp.attacks import loss_mia
from fdp.experiment import World
from fdp.federation import MessageBus, federate

cfg = config.load()
REPS = 5


def main():
    W = World(cfg)
    dpb = {"batch_size": cfg["training"]["dp_batch_size"], "lr": cfg["training"]["dp_lr"]}
    matched = config.override(cfg, training=dpb)
    eps = cfg["privacy"]["primary_epsilon"]
    variants = {"C2 (tuned batch 512)": (cfg, None, False), "C2 (batch matched to C3)": (matched, None, False),
                "C2 + masking": (matched, None, True), "C2 + DP": (cfg, eps, False), "C3": (cfg, eps, True)}
    rows = []
    for rep in range(REPS):
        mem, out, _ = W.split(cfg, rep)
        parts = [(W.X[m], W.y[m]) for m in mem]
        for name, (c, e, sec) in variants.items():
            c5, bus, t = config.override(c, training={"rounds": 5}), MessageBus(), []
            g, _ = federate(parts, c5, rep, eps=e, secure=sec, bus=bus, timing=t)
            up = sum(m["bytes"] for m in bus.log if m["dst"] == "coordinator") / (5 * len(parts))
            down = sum(m["bytes"] for m in bus.log if m["dst"] == "banks") / 5
            t0 = time.perf_counter()
            for m, o in zip(mem, out):
                loss_mia(g, (W.X[m], W.y[m]), (W.X[o], W.y[o]))
            rows.append({"variant": name, "rep": rep, "round_s": st.mean(t), "kb_up": up / 1024, "kb_down": down / 1024, "audit_s": time.perf_counter() - t0})
        print("rep", rep, {r["variant"]: round(r["round_s"], 2) for r in rows[-5:]}, flush=True)
    scale = []
    for k in (3, 5, 10):
        for rep in range(3):
            c = config.override(cfg, training={"rounds": 5}, partition={"dirichlet_alpha": 100})
            mem, _, _ = W.split(c, rep, banks=k)
            for name, e, sec in (("C2", None, False), ("C3", eps, True)):
                bus, t = MessageBus(), []
                federate([(W.X[m], W.y[m]) for m in mem], c, rep, eps=e, secure=sec, bus=bus, timing=t)
                scale.append({"banks": k, "rep": rep, "config": name, "round_s": st.mean(t), "mb_round": bus.bytes / 5e6})
        print("banks", k, flush=True)
    peak = psutil.Process().memory_info().rss / 2**30
    # NFR1: six months, at least 200,000 rows, ten timed builds at the largest bank
    n, bank = max((store.connect(f"{b}_svc").execute(f"SELECT count(*) FROM {b}.application WHERE month<=5").fetchone()[0], b) for b in config.BANKS[:cfg["banks"]])
    s, snaps = store.BankStore(bank), []
    for _ in range(10):
        t0 = time.perf_counter()
        sid, _, rows_n = s.snapshot(0, 5)
        snaps.append(time.perf_counter() - t0)
        size = (store.SNAP / f"{sid}.enc").stat().st_size
        s.drop_snapshot(sid, "timing")
        s.db.execute(f"DELETE FROM {bank}.snapshot WHERE snapshot_id=%s", (sid,))
    db = store.admin().execute("SELECT pg_database_size(current_database())").fetchone()[0]
    ident = store.admin().execute(f"SELECT sum(pg_total_relation_size(b||'.customer_identity')) FROM unnest(%s::text[]) b", (config.BANKS[:cfg['banks']],)).fetchone()[0]
    res = {"rounds": rows, "scale": scale, "snapshot": {"bank": bank, "rows": rows_n, "seconds": snaps, "mb": size / 1e6},
           "db_mb": db / 1e6, "identity_mb": int(ident) / 1e6, "rss_gb": peak,
           "hardware": {"cpu": platform.processor() or platform.machine(), "logical_cpus": psutil.cpu_count(), "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
                        "os": platform.platform(), "python": platform.python_version(), "torch": torch.__version__}}
    (config.ROOT / "results" / "efficiency.json").write_text(json.dumps(res, indent=1))
    print("snapshot", rows_n, "rows, max", round(max(snaps), 1), "s")


if __name__ == "__main__":
    main()
