"""Append-only, hash-chained privacy ledger."""
import hashlib
import json
from .training import epsilon_spent

FIELDS = ["release_id", "bank", "epsilon", "delta", "accountant", "privacy_unit", "clip_norm", "noise_multiplier",
          "sample_rate", "steps", "epsilon_cap"]


def _hash(prev, row):
    return hashlib.sha256((prev + json.dumps(row, sort_keys=True)).encode()).hexdigest()


def entry(release_id, tr, cap):
    return dict(zip(FIELDS, [release_id, tr.bank, tr.spent(), float(tr.delta), "RDP (Opacus)", "one application record",
                             float(tr.clip), float(tr.sigma), float(tr.q), int(tr.steps_done), float(cap)]))


def append(db, row):
    r = db.execute("SELECT entry_hash FROM consortium.privacy_ledger ORDER BY seq DESC LIMIT 1").fetchone()
    prev = r[0] if r else "0" * 64
    db.execute(f"INSERT INTO consortium.privacy_ledger({','.join(FIELDS)},prev_hash,entry_hash) VALUES ({','.join(['%s'] * 13)})",
               [row[k] for k in FIELDS] + [prev, _hash(prev, row)])


def verify_chain(db):
    prev = "0" * 64
    for r in db.execute(f"SELECT {','.join(FIELDS)},prev_hash,entry_hash FROM consortium.privacy_ledger ORDER BY seq").fetchall():
        if r[-2] != prev or _hash(prev, dict(zip(FIELDS, r))) != r[-1]:
            return False
        prev = r[-1]
    return True


def check(row, n_records, delta_rule):
    """Completeness, recomputation and cap. Returns a list of reasons for refusal."""
    miss = [k for k in FIELDS if row.get(k) is None]
    if miss:
        return ["missing " + ",".join(miss)]
    out = []
    again = epsilon_spent(row["noise_multiplier"], row["sample_rate"], row["steps"], row["delta"])
    if abs(again - row["epsilon"]) > 1e-6:
        out.append(f"recomputed epsilon {again:.3f} does not match ledger")
    if row["epsilon"] > row["epsilon_cap"] + 1e-6:
        out.append(f"epsilon {row['epsilon']:.3f} exceeds cap {row['epsilon_cap']}")
    if row["delta"] > delta_rule / n_records * (1 + 1e-9):
        out.append("delta too large")
    return out
