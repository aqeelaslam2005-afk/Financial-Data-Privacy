"""Source data: the BAF Base variant when present, otherwise a seeded generator with the BAF schema."""
import hashlib
import numpy as np
import pandas as pd
from .config import ROOT

# Public ranges from the BAF datasheet (Feedzai, 2022). They are not computed from the data,
# so scaling with them spends no privacy budget. (prev_address_months_count is widened from 380 to a round
# 400 and proposed_credit_limit to 190-2100 because the released file slightly exceeds the datasheet.)
BOUNDS = {
    "income": (0.1, 0.9), "name_email_similarity": (0, 1), "prev_address_months_count": (-1, 400),
    "current_address_months_count": (-1, 429), "customer_age": (10, 90), "days_since_request": (0, 79),
    "intended_balcon_amount": (-16, 114), "zip_count_4w": (1, 6830), "velocity_6h": (-175, 16818),
    "velocity_24h": (1297, 9586), "velocity_4w": (2825, 7020), "bank_branch_count_8w": (0, 2404),
    "date_of_birth_distinct_emails_4w": (0, 39), "credit_risk_score": (-191, 389),
    "bank_months_count": (-1, 32), "proposed_credit_limit": (190, 2100),
    "session_length_in_minutes": (-1, 107), "device_distinct_emails_8w": (-1, 2), "device_fraud_count": (0, 1),
}
BINARY = ["email_is_free", "phone_home_valid", "phone_mobile_valid", "has_other_cards", "foreign_request", "keep_alive_session"]
CATEGORIES = {
    "payment_type": ["AA", "AB", "AC", "AD", "AE"],
    "employment_status": ["CA", "CB", "CC", "CD", "CE", "CF", "CG"],
    "housing_status": ["BA", "BB", "BC", "BD", "BE", "BF", "BG"],
    "source": ["INTERNET", "TELEAPP"],
    "device_os": ["windows", "macintosh", "linux", "x11", "other"],
}
MISSING_NEG = ["prev_address_months_count", "current_address_months_count", "intended_balcon_amount",
               "bank_months_count", "session_length_in_minutes", "device_distinct_emails_8w"]
FEATURES = list(BOUNDS) + BINARY + list(CATEGORIES)
LABEL = "fraud_bool"


def synthesise(n, seed):
    """Seeded generator with the BAF columns, ranges, about 1.1% fraud and drift in later months.

    Fraud depends on a nonlinear score plus unobserved noise, so the task cannot be solved perfectly.
    The generator contains no information about real people."""
    r = np.random.default_rng(seed)
    d = pd.DataFrame(index=range(n))
    d["month"] = r.integers(0, 8, n)
    d["income"] = r.choice(np.arange(1, 10) / 10, n, p=np.array([15, 7, 7, 8, 7, 11, 10, 14, 21]) / 100)
    d["name_email_similarity"] = r.beta(1.0, 1.0, n)
    d["prev_address_months_count"] = np.where(r.random(n) < .71, -1, np.clip(r.gamma(1.5, 40, n), 5, 380)).astype(int)
    d["current_address_months_count"] = np.clip(r.gamma(1.0, 87, n), -1, 429).astype(int)
    d["customer_age"] = r.choice(np.arange(10, 100, 10), n, p=[.02, .24, .31, .24, .14, .035, .01, .004, .001])
    d["days_since_request"] = np.where(r.random(n) < .92, r.random(n) * .1, np.clip(r.gamma(1, 12, n), 0, 78))
    d["intended_balcon_amount"] = np.where(r.random(n) < .74, -r.random(n) * 2 - .01, np.clip(r.normal(40, 22, n), 0, 113))
    d["zip_count_4w"] = np.clip(r.gamma(2.4, 655, n), 1, 6700).astype(int)
    d["velocity_6h"] = np.clip(r.gamma(3.5, 1620, n), -170, 16715)
    d["velocity_24h"] = np.clip(r.normal(4770, 1480, n), 1300, 9506)
    d["velocity_4w"] = np.clip(r.normal(5300 - 180 * d.month, 400, n), 2826, 6994)
    d["bank_branch_count_8w"] = np.clip(r.gamma(.4, 460, n), 0, 2385).astype(int)
    d["date_of_birth_distinct_emails_4w"] = np.clip(r.normal(9.5, 5, n), 0, 39).astype(int)
    d["credit_risk_score"] = np.clip(r.normal(131, 69, n) + 40 * (d.income - .56), -170, 389).astype(int)
    d["bank_months_count"] = np.where(r.random(n) < .25, -1, r.integers(1, 32, n))
    d["proposed_credit_limit"] = r.choice([200, 500, 1000, 1500, 2000], n, p=[.49, .14, .1, .18, .09])
    d["session_length_in_minutes"] = np.clip(r.gamma(1.1, 6.9, n), 0, 85)
    d["device_distinct_emails_8w"] = r.choice([-1, 0, 1, 2], n, p=[.001, .006, .968, .025])
    d["device_fraud_count"] = 0
    for c, p in zip(BINARY, [.53, .42, .89, .22, .025, .58]):
        d[c] = (r.random(n) < p).astype(int)
    for c, p in {"payment_type": [.26, .37, .25, .119, .001], "employment_status": [.73, .138, .038, .026, .023, .044, .001],
                 "housing_status": [.17, .26, .372, .026, .169, .002, .001], "source": [.993, .007],
                 "device_os": [.263, .054, .333, .007, .343]}.items():
        d[c] = r.choice(CATEGORIES[c], n, p=p)
    s = (1.0 * (d.housing_status == "BA") + .8 * (d.device_os == "windows") + .9 * (d.has_other_cards == 0)
         + .011 * (d.credit_risk_score - 131) + 1.1 * (d.income - .56) + .75 * (d.customer_age >= 50)
         - .9 * (d.phone_home_valid == 1) - .8 * (d.keep_alive_session == 1) - 1.2 * (d.name_email_similarity - .5)
         + 1.6 * (d.device_distinct_emails_8w == 2) + .7 * (d.email_is_free == 1) + .5 * (d.payment_type == "AC")
         + 1.3 * ((d.proposed_credit_limit >= 1500) & (d.name_email_similarity < .3))
         + 1.0 * ((d.session_length_in_minutes < 2) & (d.housing_status == "BA"))
         - .45 * (d.prev_address_months_count > 0) - .5 * (d.date_of_birth_distinct_emails_4w > 12)
         + .05 * d.month + r.normal(0, .9, n))
    lo, hi = -20.0, 5.0                       # calibrate the intercept to 1.1% expected fraud
    for _ in range(60):
        b = (lo + hi) / 2
        lo, hi = (b, hi) if (1 / (1 + np.exp(-(s + b)))).mean() < .011 else (lo, b)
    d[LABEL] = (r.random(n) < 1 / (1 + np.exp(-(s + b)))).astype(int)
    return d


def load_source(cfg):
    """Return (frame, provenance). Sampling from BAF is seeded so every machine uses the same rows."""
    p = ROOT / cfg["data"]["baf_csv"]
    if p.exists():
        d = pd.read_csv(p)
        d = d[[c for c in d.columns if not c.startswith("Unnamed")]]
        prov = {"dataset": "BAF Base", "licence": "CC BY-NC-SA 4.0", "rows_source": len(d),
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "fraud_rate_source": float(d[LABEL].mean())}
        n = cfg["data"]["experiment_rows"]
        if len(d) > n:
            d = d.sample(n, random_state=cfg["data"]["synthetic_seed"])
    else:
        d = synthesise(cfg["data"]["synthetic_rows"], cfg["data"]["synthetic_seed"])
        prov = {"dataset": "Synthetic, BAF schema", "licence": "Generated by project code", "rows_source": len(d),
                "sha256": hashlib.sha256(pd.util.hash_pandas_object(d, index=False).values.tobytes()).hexdigest(),
                "fraud_rate_source": float(d[LABEL].mean())}
    d = d.reset_index(drop=True)
    prov.update(rows_used=len(d), fraud_rate_used=float(d[LABEL].mean()), seed=cfg["data"]["synthetic_seed"])
    return d[FEATURES + ["month", LABEL]], prov


def encode(d):
    """Bounded features built only from public ranges and public category lists (no fitted statistics)."""
    out = []
    for c, (lo, hi) in BOUNDS.items():
        v = d[c].to_numpy(dtype=np.float64)
        u = np.clip((v - lo) / (hi - lo), 0, 1)
        if c in ("zip_count_4w", "bank_branch_count_8w", "session_length_in_minutes", "days_since_request",
                 "current_address_months_count", "prev_address_months_count", "velocity_6h"):
            u = np.sqrt(u)
        out.append(2 * u - 1)
        if c in MISSING_NEG:
            out.append((v < 0).astype(float))
    for c in BINARY:
        out.append(d[c].to_numpy(dtype=np.float64))
    for c, cats in CATEGORIES.items():
        v = d[c].astype(str).to_numpy()
        out += [(v == k).astype(float) for k in cats]
    return np.stack(out, 1).astype(np.float32)


def partition(d, k, alpha, seed, min_rows, min_frauds):
    """Dirichlet split over payment type x application source (Assignment 1, Table 7).

    Each of the ten cells is shared among k banks with its own Dirichlet draw, so banks differ in size,
    product mix and fraud rate. Redraws until every bank is large enough to audit."""
    y = d[LABEL].to_numpy()
    cell = d["payment_type"].astype(str).str.cat(d["source"].astype(str)).to_numpy()
    r = np.random.default_rng([seed, 77])
    groups = [np.where(cell == c)[0] for c in np.unique(cell)]
    train = d["month"].to_numpy() <= 4
    for _ in range(5000):
        owner = np.empty(len(d), dtype=np.int64)
        for idx in groups:
            owner[idx] = r.choice(k, len(idx), p=r.dirichlet([alpha] * k))
        n = np.bincount(owner[train], minlength=k)
        f = np.bincount(owner[train & (y == 1)], minlength=k)
        if n.min() >= min_rows and f.min() >= min_frauds:
            return owner
    raise RuntimeError("no admissible partition")
