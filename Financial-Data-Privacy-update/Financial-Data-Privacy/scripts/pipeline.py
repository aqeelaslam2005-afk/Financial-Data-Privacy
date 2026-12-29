"""End-to-end run: ingest -> store -> snapshot -> private federated training -> audit -> gate -> release."""
import _boot  # noqa: F401
import json
import time
import numpy as np
import torch
from fdp import config, data, gate, ledger, store
from fdp.federation import MessageBus, federate
from fdp.metrics import fairness, utility
from fdp.model import get_vec, scores

cfg = config.load()
OUT = config.ROOT / "results"


def split(d, cfg, seed=0):
    """Members and audit hold-out inside the training window (seeded, by position in the snapshot)."""
    r = np.random.default_rng([seed, 11])
    hold = r.random(len(d)) < cfg["partition"]["audit_holdout"]
    X, y = data.encode(d), d[data.LABEL].to_numpy()
    return (X[~hold], y[~hold]), (X[hold], y[hold])


def ingest_all(banks):
    d, prov = data.load_source(cfg)
    owner = data.partition(d, len(banks), cfg["partition"]["dirichlet_alpha"], 0, cfg["partition"]["min_rows"],
                           cfg["partition"]["min_frauds"])
    d.insert(0, "app_id", np.arange(1, len(d) + 1))
    print("Source:", prov["dataset"], prov["rows_used"], "rows, SHA-256", prov["sha256"][:16])
    store.reset(banks)
    stores, log = {}, []
    for i, b in enumerate(banks):
        mine = d[owner == i]
        s = stores[b] = store.BankStore(b)
        lab = mine[["app_id", data.LABEL]].assign(label_month=mine.month + 1)
        r = s.ingest(mine.drop(columns=data.LABEL), store.fake_identities(mine.app_id.to_numpy()), lab)
        log.append({"bank": b, **r})
        print(f"  {b}: {r}")
    return stores, log, prov


def release(rid, stores, snaps, eps, test, coord, gcfg=cfg):
    names, tr_parts, holds = list(stores), [], []
    for b, s in stores.items():
        m, h = split(s.load_snapshot(snaps[b]), cfg)
        tr_parts.append(m)
        holds.append(h)
    bus = MessageBus()
    t0 = time.perf_counter()
    model, trainers = federate(tr_parts, cfg, 0, eps=eps, secure=True, bus=bus, names=names)
    train_s = time.perf_counter() - t0
    audits = {}
    for b, tr, m, h in zip(names, trainers, tr_parts, holds):
        row = ledger.entry(rid, tr, cfg["privacy"]["epsilon_cap"])
        ledger.append(coord, row)
        audits[b] = a = gate.audit(model, m, h, row, gcfg)
        bus.send(b, "coordinator", "gate_decision", json.dumps(a).encode())
        coord.execute("INSERT INTO consortium.gate_decision VALUES (%s,%s,%s,%s,%s,%s,%s,%s,now())",
                      (rid, b, a["mia_auc"], a["tpr_0p1fpr"], a["seconds"], a["ledger_ok"], a["passed"], a["reasons"]))
    status = gate.decide(audits)
    X, y = data.encode(test), test[data.LABEL].to_numpy()
    z = scores(model, X)
    card = {"release_id": rid, "purpose": "Triage of account applications for human fraud review. Not for credit, marketing or automatic refusal.",
            "epsilon": eps, "test_months": cfg["data"]["test_months"], "test_fraud_rate": float(y.mean()), **utility(y, z),
            **fairness(y, z, test.customer_age.to_numpy() >= 50)}
    with coord.cursor().copy("COPY consortium.message_log(release_id,src,dst,kind,round,bytes,sha256,allowed) FROM STDIN") as cp:
        for r in bus.log:
            cp.write_row((rid, r["src"], r["dst"], r["kind"], r["round"], r["bytes"], r["sha256"], r["allowed"]))
    coord.execute("INSERT INTO consortium.model_release(release_id,status,weights,report_card) VALUES (%s,%s,%s,%s)",
                  (rid, status, get_vec(model).astype(np.float32).tobytes(), json.dumps(card)))
    return status, audits, card, train_s, bus


def main():
    torch.set_num_threads(2)
    banks = config.BANKS[:cfg["banks"]]
    t0 = time.perf_counter()
    stores, log, prov = ingest_all(banks)
    ingest_s = time.perf_counter() - t0
    a, b = min(cfg["data"]["train_months"]), max(cfg["data"]["train_months"])
    snaps, snap_log = {}, []
    for n, s in stores.items():
        t = time.perf_counter()
        sid, h, rows = s.snapshot(a, b)
        snaps[n] = sid
        snap_log.append({"bank": n, "snapshot": sid, "rows": rows, "sha256": h, "seconds": time.perf_counter() - t})
        print(f"  snapshot {sid}  rows={rows}  sha256={h[:16]}...")
    import pandas as pd
    lo, hi = min(cfg["data"]["test_months"]), max(cfg["data"]["test_months"])
    test = pd.concat([s.read(lo, hi) for s in stores.values()])
    coord = store.connect("coordinator_svc")
    out = {"provenance": prov, "ingest": log, "ingest_seconds": ingest_s, "snapshots": snap_log, "releases": []}
    for rid, eps in (("REL-001", cfg["privacy"]["primary_epsilon"]), ("REL-002-overbudget", 8)):
        status, audits, card, sec, bus = release(rid, stores, snaps, eps, test, coord)
        print(f"\n{rid} (epsilon={eps}): {status.upper()}  trained in {sec:.1f}s, {bus.bytes / 1e6:.1f} MB exchanged")
        for n, x in audits.items():
            print(f"  {n}: MIA AUC {x['mia_auc']:.3f}  TPR@0.1%FPR {x['tpr_0p1fpr']:.4f}  {'PASS' if x['passed'] else 'BLOCK: ' + x['reasons']}")
        print(f"  report card: PR-AUC {card['pr_auc']:.4f}, recall at 5% FPR {card['recall_5fpr']:.3f}")
        out["releases"].append({"id": rid, "status": status, "audits": audits, "card": card, "train_seconds": sec, "bytes": bus.bytes})
    print("\nLedger hash chain intact:", ledger.verify_chain(coord))
    OUT.mkdir(exist_ok=True)
    (OUT / "pipeline.json").write_text(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
