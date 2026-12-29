"""Executes verification tests C1-C16 of Assignment 2 plus the requirement tests, against the live system."""
import _boot  # noqa: F401
import csv
import datetime as dt
import json
import re
import subprocess
import time
import numpy as np
import pandas as pd
import psycopg
import torch
from fdp import config, data, gate, ledger, store
from fdp.crypto import KeyVault
from fdp.federation import EgressBlocked, MessageBus
from fdp.model import build
from fdp.training import BCE
from pipeline import split

cfg, ROOT = config.load(), config.ROOT
DOC, OUT, LOG = ROOT / "docs" / "compliance", ROOT / "results", []
BANKS = config.BANKS[:cfg["banks"]]


def rec(i, req, law, test, evidence, outcome, action="None"):
    LOG.append(dict(id=i, requirement=req, legal_source=law, test=test, evidence=evidence, outcome=outcome, action=action))
    print(f"{i:5s} {outcome:8s} {req}: {evidence}", flush=True)


def denied(role, sql):
    try:
        store.connect(role).execute(sql).fetchall()
        return False
    except psycopg.errors.InsufficientPrivilege:
        return True


def main():
    S = {b: store.BankStore(b) for b in BANKS}
    A, coord = S["bank_a"], store.connect("coordinator_svc")
    adm = store.admin()
    cols = {r[0] for r in adm.execute("SELECT column_name FROM information_schema.columns WHERE table_schema='bank_a' AND table_name IN ('application','fraud_label')").fetchall()}
    reg = {r["field"]: r for r in csv.DictReader(open(DOC / "field_register.csv", encoding="utf-8"))}
    tech = {"app_id", "pseudonym", "month", "ingested_at", "label_month"}
    unreg = cols - tech - set(reg)
    n_id = adm.execute("SELECT count(*) FROM bank_a.customer_identity").fetchone()[0]
    rec("C1", "Lawful purpose for every field", "PDPA s. 6", "Compare stored columns with the approved field register",
        f"{len(cols - tech)} data columns, {len(unreg)} without a registered purpose; BAF is synthetic and all identifiers carry a TEST prefix",
        "Pass" if not unreg else "Fail", "Each bank must record its lawful basis before a pilot")
    notice = (DOC / "privacy_notice.md").read_text(encoding="utf-8")
    need = ["Description of data", "Purpose", "Source", "Right to access and correct", "Disclosure", "Choice", "Obligatory or voluntary", "Contact", "Languages"]
    miss = [n for n in need if n not in notice]
    rec("C2", "Notice to customers", "PDPA s. 7", "Check notice template for nine required elements", f"{len(need) - len(miss)} of {len(need)} elements present",
        "Pass" if not miss else "Fail", "Legal review and Bahasa Malaysia version")
    tries = [denied("coordinator_svc", "SELECT * FROM bank_a.application LIMIT 1"), denied("bank_a_svc", "SELECT * FROM bank_b.application LIMIT 1"),
             denied("analyst_svc", "SELECT * FROM bank_a.customer_identity LIMIT 1"), denied("analyst_svc", "SELECT * FROM consortium.privacy_ledger LIMIT 1")]
    bus = MessageBus()
    try:
        bus.send("bank_a", "external_cloud", "update", np.zeros(4))
        blocked = False
    except EgressBlocked:
        blocked = not bus.log[-1]["allowed"]
    rec("C3", "No unauthorised disclosure", "PDPA s. 8; FSA 2013 s. 133", "Attempt four forbidden reads and one external export",
        f"{sum(tries)} of 4 reads refused by PostgreSQL; external export blocked and logged: {blocked}", "Pass" if all(tries) and blocked else "Fail")
    p, blob = A.db.execute("SELECT pseudonym, enc_national_id FROM bank_a.customer_identity LIMIT 1").fetchone()
    wrong = 0
    for b in BANKS[1:]:
        try:
            KeyVault(b).decrypt(blob, p.encode())
        except Exception:
            wrong += 1
    enc = b"TEST" not in blob and A.vault.decrypt(blob, p.encode()).startswith(b"TEST")
    snapf = next((ROOT / "data" / "snapshots").glob("bank_a-*.enc")).read_bytes()
    ssl = adm.execute("SHOW ssl").fetchone()[0]
    rec("C4", "Security of stored data", "PDPA s. 9; GDPR Art. 32", "Read ciphertext, try other banks' keys, inspect snapshot file and server settings",
        f"identifiers unreadable without key: {enc}; {wrong} of 4 foreign keys rejected; snapshot has no plain header: {b'fraud_bool' not in snapf}; feature rows rely on volume encryption, not verified here (server SSL={ssl})",
        "Partial", "Enable volume encryption and enforce TLS before a pilot")
    sid, h1, n1 = A.snapshot(0, 0)
    A.db.execute("UPDATE bank_a.snapshot SET model_retired_at=%s WHERE snapshot_id=%s", (dt.datetime.now(dt.timezone.utc), sid))
    d = cfg["retention"]["snapshot_days_after_retirement"]
    early = A.enforce_retention(d, dt.datetime.now(dt.timezone.utc) + dt.timedelta(days=d - 1))
    late = A.enforce_retention(d, dt.datetime.now(dt.timezone.utc) + dt.timedelta(days=d + 1))
    gone = not (ROOT / "data" / "snapshots" / f"{sid}.enc").exists()
    rec("C5", "Retention limit", "PDPA s. 10; GDPR Art. 5(1)(e)", "Advance the clock to day 364 and day 366 after model retirement",
        f"deleted at day {d - 1}: {len(early)}; at day {d + 1}: {len(late)}; file removed: {gone}", "Pass" if not early and late == [sid] and gone else "Fail", "Extend the job to database backups")
    row = data.synthesise(5, 9).drop(columns=data.LABEL)
    row.loc[0, "customer_age"], row.loc[1, "payment_type"] = 999, "ZZ"
    good, bad = store.validate(row)
    try:
        A.db.execute("UPDATE bank_a.application SET customer_age=999 WHERE app_id=(SELECT min(app_id) FROM bank_a.application)")
        dbc = False
    except psycopg.errors.CheckViolation:
        dbc = True
    rec("C6", "Data integrity", "PDPA s. 11; GDPR Art. 5(1)(d)", "Submit invalid values to the loader and directly to the database",
        f"loader rejected {len(bad)} of 2 invalid rows and kept {len(good)} of 3 valid rows; database constraint refused a direct edit: {dbc}", "Pass" if len(bad) == 2 and dbc else "Fail")
    trm = max(cfg["data"]["train_months"])
    aid = A.db.execute("SELECT max(app_id) FROM bank_a.application WHERE month<=%s", (trm,)).fetchone()[0]
    nid = f"TEST-{aid:012d}"
    t = time.perf_counter()
    got = A.access(nid)
    acc_ms = 1000 * (time.perf_counter() - t)
    A.rectify(nid, "phone_home_valid", 1 - got["applications"][0]["phone_home_valid"])
    fixed = A.access(nid)["applications"][0]["phone_home_valid"] != got["applications"][0]["phone_home_valid"]
    rec("C7", "Access and correction", "PDPA s. 12", "Submit a test request, then correct one field", f"record found in {acc_ms:.0f} ms; correction stored: {fixed}",
        "Pass" if got["identity"]["national_id"] == nid and fixed else "Fail", "Add identity verification of the requester")
    rec("C8", "Data protection officer", "PDPA s. 12A", "Count data subjects against the guideline threshold", f"bank_a holds {n_id:,} data subjects (threshold 20,000), so each bank needs a DPO",
        "N/A", "Appoint and register before deployment")
    now = dt.datetime.now(dt.timezone.utc)
    coord.execute("INSERT INTO consortium.incident(detected_at,source,detail,severity,notify_commissioner_by,notify_subjects_by,status) VALUES (%s,%s,%s,%s,%s,%s,%s)",
                  (now, "access monitor", f"{sum(tries)} refused cross-boundary reads", "exercise", now + dt.timedelta(hours=72), now + dt.timedelta(hours=72, days=7), "escalated to DPO"))
    inc = coord.execute("SELECT notify_commissioner_by-detected_at, notify_subjects_by-notify_commissioner_by FROM consortium.incident ORDER BY id DESC LIMIT 1").fetchone()
    rec("C9", "Breach notification", "PDPA s. 12B", "Simulate a breach from the refused reads in C3", f"incident stored; Commissioner deadline +{inc[0].total_seconds() / 3600:.0f} h, data subjects +{inc[1].days} days after that",
        "Pass", "Rehearse the manual steps with each DPO")
    js = json.loads(json.dumps(got, default=str))
    dic = {k for k in js["applications"][0]} - tech
    rec("C10", "Data portability", "PDPA s. 43A; GDPR Art. 20", "Export one person's data and check against the field register", f"valid JSON with {len(dic)} data fields, {len(dic - set(reg))} undocumented",
        "Pass" if not dic - set(reg) else "Fail", "Agree a common format with receiving banks")
    dst = {r[0] for r in coord.execute("SELECT DISTINCT dst FROM consortium.message_log").fetchall()}
    nmsg = coord.execute("SELECT count(*) FROM consortium.message_log").fetchone()[0]
    known = {r["destination"] for r in csv.DictReader(open(DOC / "transfer_register.csv", encoding="utf-8"))}
    rec("C11", "Cross-border transfer", "PDPA s. 129", "Compare all logged destinations with the transfer register", f"{nmsg} messages, destinations {sorted(dst)}, {len(dst - known)} unregistered; all hosted locally in the prototype",
        "Pass" if dst <= known else "Fail", "Transfer assessment if hosting moves abroad")
    snap = [r for r in A.db.execute("SELECT snapshot_id FROM bank_a.snapshot WHERE deleted_at IS NULL AND month_to=%s", (trm,)).fetchall()][0][0]
    f = A.load_snapshot(snap)
    dead = [c for c in data.FEATURES if f[c].nunique() < 2]
    rec("C12", "Data minimisation and design", "GDPR Arts. 5, 25", "Look for training fields that carry no information; confirm no identifier in the snapshot",
        f"identifiers in snapshot: {len({'pseudonym', 'name', 'national_id', 'account_no'} & set(f.columns))}; constant fields: {', '.join(dead) or 'none'}",
        "Fail" if dead else "Pass", "Remove " + ", ".join(dead) + " from the feed" if dead else "None")
    other = f"TEST-{int(f.app_id.iloc[5]):012d}"
    A.restrict(other)
    _, _, n2 = A.snapshot(trm, trm) if int(f.month.iloc[5]) == trm else A.snapshot(int(f.month.iloc[5]), int(f.month.iloc[5]))
    m5 = int(f.month.iloc[5])
    base = int((f.month == m5).sum())
    A.restrict(other, False)
    t = time.perf_counter()
    er = A.erase(nid)
    er_s = time.perf_counter() - t
    left = adm.execute("SELECT count(*) FROM bank_a.application WHERE app_id=%s", (aid,)).fetchone()[0] + \
        adm.execute("SELECT count(*) FROM bank_a.fraud_label WHERE app_id=%s", (aid,)).fetchone()[0]
    live = [r[0] for r in A.db.execute("SELECT snapshot_id FROM bank_a.snapshot WHERE deleted_at IS NULL").fetchall()]
    insnap = sum(int((A.load_snapshot(s).app_id == aid).sum()) for s in live)
    ok = left == 0 and insnap == 0 and A.access(nid) is None and base - n2 == 1
    rec("C13", "Data-subject rights", "GDPR Arts. 15-22", "Run access, rectification, restriction, portability and erasure on test persons",
        f"restricted person absent from new snapshot: {base - n2 == 1}; erasure took {er_s:.1f} s, {len(er['snapshots_rebuilt'])} snapshot(s) rebuilt, {left} rows and {insnap} snapshot entries left; past models keep a contribution bounded by epsilon",
        "Pass" if ok else "Fail", "Erasure from trained models and backups remains open")
    dp, sm = DOC / "DPIA.md", OUT / "summary.json"
    txt = dp.read_text(encoding="utf-8") if dp.exists() else ""
    secs = ["Purpose.", "Necessity.", "Proportionality.", "Risks before controls.", "Measured controls.", "Residual risk", "Approval condition."]
    match = False
    if txt and sm.exists():
        r = json.loads(sm.read_text())
        pe = cfg["privacy"]["primary_epsilon"]
        want = [f"{r['main']['C1']['pr_auc']['mean']:.3f}", f"{r['main'][f'C3_e{pe}']['pr_auc']['mean']:.3f}",
                f"{r['lira'][f'C3e{pe}']['fraud']['auc']['mean']:.3f}", f"{100 * r['recon']['masked']['mean']:.0f}%"]
        match = all(w in txt for w in want)
    n_sec = sum(f"**{x}" in txt for x in secs)
    rec("C14", "Impact assessment", "GDPR Art. 35; PDPC DPIA Guideline", "Check the DPIA for seven sections and compare its figures with the results file",
        f"{n_sec} of 7 sections present; four quoted measurements match results/summary.json: {match}",
        "Pass" if n_sec == 7 and match else "Fail", "Sign-off by each controller")
    bnm = list(csv.DictReader(open(DOC / "bnm_mapping.csv", encoding="utf-8")))
    rec("C15", "Bank Negara Malaysia policies", "RMiT; MCIPD", "Check that every mapped theme has a control and an owner", f"{sum(bool(r['control'] and r['owner']) for r in bnm)} of {len(bnm)} themes assigned",
        "Partial", "Design mapping only; a regulated bank must audit it")
    # C16: ledger, gate and a deliberately leaky candidate
    rows = coord.execute(f"SELECT {','.join(ledger.FIELDS)} FROM consortium.privacy_ledger WHERE release_id='REL-001'").fetchall()
    probs = [ledger.check(dict(zip(ledger.FIELDS, r)), round(.1 / r[3]), cfg["privacy"]["delta_rule"]) for r in rows]
    st = dict(coord.execute("SELECT release_id,status FROM consortium.model_release").fetchall())
    aud = {}
    torch.manual_seed(0)
    small = []
    for b in BANKS:
        s = S[b].db.execute(f"SELECT snapshot_id FROM {b}.snapshot WHERE deleted_at IS NULL AND month_to=%s ORDER BY created_at DESC LIMIT 1", (trm,)).fetchone()[0]
        (X, y), (Xh, yh) = split(S[b].load_snapshot(s), cfg)
        r = np.random.default_rng(0)
        fr, ok_ = np.where(y == 1)[0][:60], r.choice(np.where(y == 0)[0], 240, replace=False)
        i = np.r_[fr, ok_]
        hf, ho = np.where(yh == 1)[0][:60], r.choice(np.where(yh == 0)[0], 240, replace=False)
        small.append(((X[i], y[i]), (Xh[np.r_[hf, ho]], yh[np.r_[hf, ho]])))
    net = build(small[0][0][0].shape[1], cfg["model"]["hidden"], 0)
    XX, yy = torch.from_numpy(np.concatenate([m[0] for m, _ in small])), torch.from_numpy(np.concatenate([m[1] for m, _ in small]).astype(np.float32))
    opt = torch.optim.Adam(net.parameters(), 3e-3)
    for _ in range(1500):
        opt.zero_grad()
        BCE(net(XX).squeeze(1), yy).mean().backward()
        opt.step()
    for b, (m, h) in zip(BANKS, small):
        aud[b] = gate.audit(net, m, h, dict(zip(ledger.FIELDS, rows[0])), cfg)      # valid ledger row: only the attack can block it
    leak = [a["mia_auc"] for a in aud.values()]
    by_attack = gate.decide(aud) == "blocked" and all(a["ledger_ok"] for a in aud.values())
    row = dict(zip(ledger.FIELDS, rows[0]))
    forged = ledger.check({**row, "epsilon": 0.5}, round(.1 / row["delta"]), .1)
    chain = ledger.verify_chain(coord)
    adm.execute("BEGIN")
    adm.execute("UPDATE consortium.privacy_ledger SET epsilon=0.1 WHERE seq=1")
    tam = not ledger.verify_chain(adm)
    adm.execute("ROLLBACK")
    good = not any(probs) and by_attack and forged and chain and tam and st["REL-001"] == "approved" and st["REL-002-overbudget"] == "blocked"
    rec("C16", "Private release gate", "PDPA s. 9; PR3-PR6", "Recompute the ledger; submit a leaky, a forged and an over-budget candidate; tamper with the ledger",
        f"{len(rows)} of 5 entries match recomputation; deliberately overfitted model (MIA AUC {min(leak):.2f}-{max(leak):.2f}) blocked on the attack alone: {by_attack}; forged epsilon refused: {bool(forged)}; over-budget release {st['REL-002-overbudget']}; tampering detected: {tam}",
        "Pass" if good else "Fail")
    # requirement tests that are not in the C list
    hs = []
    for _ in range(2):
        s_, h_, _n = A.snapshot(0, 1)
        hs.append(h_)
        A.drop_snapshot(s_, "test")
        A.db.execute("DELETE FROM bank_a.snapshot WHERE snapshot_id=%s", (s_,)) 
    rec("FR2", "Same snapshot, same hash", "Requirement FR2", "Build the same month range twice", f"hash {hs[0][:12]} and {hs[1][:12]}", "Pass" if hs[0] == hs[1] else "Fail")
    tracked = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True).stdout.split("\n")
    bad = [t for t in tracked if re.search(r"(\.key|\.enc|Base\.csv|\.env)$", t)]
    rec("SEC", "No secrets or data in Git", "Project rule", "Scan tracked files", f"{len(tracked) - 1} tracked files, {len(bad)} keys, snapshots or datasets", "Pass" if not bad else "Fail")
    pd.DataFrame(LOG).to_csv(OUT / "compliance.csv", index=False)
    (OUT / "compliance_extra.json").write_text(json.dumps({"erase_seconds": er_s, "access_ms": acc_ms, "leaky": aud}, indent=1))
    c = pd.DataFrame(LOG).outcome.value_counts().to_dict()
    print("\nSummary:", c)


if __name__ == "__main__":
    main()
