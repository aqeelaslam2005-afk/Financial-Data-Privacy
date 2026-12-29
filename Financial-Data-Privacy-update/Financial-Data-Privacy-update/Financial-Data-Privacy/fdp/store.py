"""Bank data store: ingestion, integration, snapshots, retention and data-subject requests."""
import datetime as dt
import hashlib
import io
import json
import os
import numpy as np
import pandas as pd
import psycopg
from .config import ROOT
from .crypto import KeyVault
from .data import BOUNDS, CATEGORIES, BINARY, FEATURES, LABEL
from .schema import CONSORTIUM, INTS, bank_ddl

DB = "fdp_consortium"
SNAP = ROOT / "data" / "snapshots"


def _params(db, user=None, password=None):
    return dict(host=os.environ.get("FDP_PG_HOST", "localhost"), port=os.environ.get("FDP_PG_PORT", "5432"), dbname=db,
                user=user or os.environ.get("FDP_PG_ADMIN", "postgres"), password=password or os.environ.get("PGPASSWORD"))


def admin(db=DB):
    return psycopg.connect(**_params(db), autocommit=True)


def role_password():
    """One random password for the prototype's service roles, kept with the keys outside Git."""
    return KeyVault("consortium").key("db_roles").hex()


def connect(role):
    return psycopg.connect(**_params(DB, role, role_password()), autocommit=True)


def reset(banks):
    with admin("postgres") as c:
        c.execute(f"DROP DATABASE IF EXISTS {DB} WITH (FORCE)")
        for r in [f"{b}_svc" for b in banks] + ["coordinator_svc", "analyst_svc"]:
            c.execute(f"DROP ROLE IF EXISTS {r}")
        c.execute(f"CREATE DATABASE {DB}")
    with admin() as c:
        c.execute("REVOKE ALL ON SCHEMA public FROM PUBLIC")
        for b in banks:
            c.execute(bank_ddl(b).replace("{pw}", role_password()))
        c.execute(CONSORTIUM.replace("{pw}", role_password()))


def fake_identities(app_ids):
    """Fictional direct identifiers. The TEST prefix makes them unusable as real Malaysian identifiers."""
    return pd.DataFrame({"app_id": app_ids, "name": [f"Test Person {i}" for i in app_ids],
                         "national_id": [f"TEST-{i:012d}" for i in app_ids],
                         "account_no": [f"TESTACC{i:010d}" for i in app_ids]})


def validate(d):
    """Split a feed into valid rows and rejects, using the same public ranges as the database checks."""
    bad = pd.Series("", index=d.index)
    for c, (lo, hi) in BOUNDS.items():
        bad[~d[c].between(lo, hi)] += c + ";"
    for c in BINARY:
        bad[~d[c].isin([0, 1])] += c + ";"
    for c, cats in CATEGORIES.items():
        bad[~d[c].isin(cats)] += c + ";"
    bad[~d["month"].between(0, 7)] += "month;"
    bad[d.isna().any(axis=1)] += "missing;"
    if "label_month" in d:
        bad[d["label_month"] < d["month"]] += "label_before_event;"
    return d[bad == ""], d[bad != ""].assign(reject_reason=bad[bad != ""])


class BankStore:
    def __init__(self, bank):
        self.bank, self.vault = bank, KeyVault(bank)
        self.db = connect(f"{bank}_svc")

    def log(self, action, **detail):
        self.db.execute(f"INSERT INTO {self.bank}.audit_log(action, detail) VALUES (%s,%s)", (action, json.dumps(detail)))

    def ingest(self, applications, identities, labels):
        """Integrate three feeds: applications, the customer master and later fraud labels."""
        b = self.bank
        good, bad = validate(applications.merge(labels, on="app_id", how="left"))
        m = good.merge(identities, on="app_id", how="inner", validate="one_to_one")
        clash = m.national_id.duplicated(keep=False)          # one identifier claimed by several records
        m = m[~clash]
        ps = [self.vault.pseudonym(x) for x in m.national_id]
        with self.db.transaction():
            with self.db.cursor().copy(f"COPY {b}.customer_identity(pseudonym,enc_name,enc_national_id,enc_account_no) FROM STDIN") as cp:
                for p, n, i, a in zip(ps, m.name, m.national_id, m.account_no):
                    aad = p.encode()
                    cp.write_row((p, *(self.vault.encrypt(v.encode(), aad) for v in (n, i, a))))
            cols = ["app_id", "month"] + FEATURES
            frame = m[cols].copy()
            for c in INTS:
                frame[c] = frame[c].astype(int)
            frame.insert(1, "pseudonym", ps)
            buf = io.StringIO()
            frame.to_csv(buf, index=False, header=False)
            with self.db.cursor().copy(f"COPY {b}.application({','.join(frame.columns)}) FROM STDIN WITH (FORMAT csv)") as cp:
                cp.write(buf.getvalue())
            buf = io.StringIO()
            m[["app_id", "month", LABEL, "label_month"]].astype(int).to_csv(buf, index=False, header=False)
            with self.db.cursor().copy(f"COPY {b}.fraud_label(app_id,month,fraud_bool,label_month) FROM STDIN WITH (FORMAT csv)") as cp:
                cp.write(buf.getvalue())
        res = {"received": len(applications), "rejected": len(bad) + int(clash.sum()), "loaded": len(m), "fraud": int(m[LABEL].sum())}
        self.log("ingest", **res)
        return res

    def read(self, m0, m1):
        cols = ["app_id", "month"] + FEATURES
        q = (f"SELECT {','.join('a.' + c for c in cols)}, l.fraud_bool FROM {self.bank}.application a "
             f"JOIN {self.bank}.fraud_label l USING (app_id, month) "
             f"JOIN {self.bank}.customer_identity c USING (pseudonym) "
             f"WHERE NOT c.restricted AND a.month BETWEEN {int(m0)} AND {int(m1)} ORDER BY a.app_id")
        cur = self.db.execute(q)
        return pd.DataFrame(cur.fetchall(), columns=cols + [LABEL])

    def snapshot(self, m0, m1, supersedes=None):
        """Freeze a month range: canonical bytes, SHA-256, AES-256-GCM file, manifest row."""
        d = self.read(m0, m1)
        raw = d.to_csv(index=False, float_format="%.10g", lineterminator="\n").encode()
        h = hashlib.sha256(raw).hexdigest()
        sid = f"{self.bank}-m{m0}{m1}-{h[:12]}"
        SNAP.mkdir(parents=True, exist_ok=True)
        path = SNAP / f"{sid}.enc"
        path.write_bytes(self.vault.encrypt(raw, sid.encode()))
        self.db.execute(f"""INSERT INTO {self.bank}.snapshot(snapshot_id,month_from,month_to,n_rows,n_fraud,sha256,path)
            VALUES (%s,%s,%s,%s,%s,%s,%s) ON CONFLICT (snapshot_id) DO NOTHING""",
                        (sid, m0, m1, len(d), int(d[LABEL].sum()), h, str(path.relative_to(ROOT))))
        if supersedes:
            self.db.execute(f"UPDATE {self.bank}.snapshot SET superseded_by=%s WHERE snapshot_id=%s", (sid, supersedes))
        self.log("snapshot", id=sid, rows=len(d))
        return sid, h, len(d)

    def load_snapshot(self, sid):
        path, h = self.db.execute(f"SELECT path, sha256 FROM {self.bank}.snapshot WHERE snapshot_id=%s AND deleted_at IS NULL", (sid,)).fetchone()
        raw = self.vault.decrypt((ROOT / path).read_bytes(), sid.encode())
        if hashlib.sha256(raw).hexdigest() != h:
            raise ValueError("snapshot hash mismatch")
        return pd.read_csv(io.BytesIO(raw))

    def drop_snapshot(self, sid, reason):
        path, = self.db.execute(f"SELECT path FROM {self.bank}.snapshot WHERE snapshot_id=%s", (sid,)).fetchone()
        (ROOT / path).unlink(missing_ok=True)
        self.db.execute(f"UPDATE {self.bank}.snapshot SET deleted_at=now() WHERE snapshot_id=%s", (sid,))
        self.log("snapshot_deleted", id=sid, reason=reason)

    def enforce_retention(self, days, now=None):
        now = now or dt.datetime.now(dt.timezone.utc)
        rows = self.db.execute(f"SELECT snapshot_id FROM {self.bank}.snapshot WHERE deleted_at IS NULL AND model_retired_at < %s",
                               (now - dt.timedelta(days=days),)).fetchall()
        for (s,) in rows:
            self.drop_snapshot(s, "retention period expired")
        return [s for (s,) in rows]

    # ---- data-subject requests ------------------------------------------------------------
    def locate(self, national_id):
        p = self.vault.pseudonym(national_id)
        return p, [r[0] for r in self.db.execute(f"SELECT app_id FROM {self.bank}.application WHERE pseudonym=%s", (p,)).fetchall()]

    def access(self, national_id):
        """Access and portability: everything held on one person as machine-readable JSON."""
        p, ids = self.locate(national_id)
        r = self.db.execute(f"SELECT enc_name,enc_national_id,enc_account_no FROM {self.bank}.customer_identity WHERE pseudonym=%s", (p,)).fetchone()
        if r is None:
            return None
        who = dict(zip(("name", "national_id", "account_no"), (self.vault.decrypt(x, p.encode()).decode() for x in r)))
        cur = self.db.execute(f"SELECT a.*, l.fraud_bool, l.label_month FROM {self.bank}.application a LEFT JOIN {self.bank}.fraud_label l USING(app_id,month) WHERE pseudonym=%s", (p,))
        names = [c.name for c in cur.description]
        apps = [{k: v for k, v in zip(names, row) if k != "pseudonym"} for row in cur.fetchall()]
        self.log("dsr_access", pseudonym=p[:12])
        return {"identity": who, "applications": apps}

    def rectify(self, national_id, column, value):
        if column not in FEATURES:
            raise ValueError("unknown field")
        p, _ = self.locate(national_id)
        n = self.db.execute(f"UPDATE {self.bank}.application SET {column}=%s WHERE pseudonym=%s", (value, p)).rowcount
        self.log("dsr_rectify", pseudonym=p[:12], column=column)
        return n

    def restrict(self, national_id, on=True):
        """Restriction or objection: the record stays stored but no later snapshot will contain it."""
        p, _ = self.locate(national_id)
        n = self.db.execute(f"UPDATE {self.bank}.customer_identity SET restricted=%s WHERE pseudonym=%s", (on, p)).rowcount
        self.log("dsr_restrict", pseudonym=p[:12], on=on)
        return n

    def erase(self, national_id):
        """Erase one person from the store, then rebuild every live snapshot that contained them."""
        p, ids = self.locate(national_id)
        live = self.db.execute(f"SELECT snapshot_id,month_from,month_to FROM {self.bank}.snapshot WHERE deleted_at IS NULL").fetchall()
        hit = [s for s in live if np.isin(ids, self.load_snapshot(s[0]).app_id).any()]
        n = self.db.execute(f"DELETE FROM {self.bank}.customer_identity WHERE pseudonym=%s", (p,)).rowcount
        rebuilt = []
        for sid, a, b in hit:
            new, _, rows = self.snapshot(a, b, supersedes=sid)
            self.drop_snapshot(sid, "erasure request")
            rebuilt.append((sid, new, rows))
        self.log("dsr_erase", pseudonym=p[:12], snapshots=len(rebuilt))
        return {"identities_deleted": n, "applications": ids, "snapshots_rebuilt": rebuilt}
