"""PostgreSQL schema: one schema and one service role per bank, one for the consortium."""
from .data import BINARY, BOUNDS, CATEGORIES

INTS = {"prev_address_months_count", "current_address_months_count", "customer_age", "zip_count_4w",
        "bank_branch_count_8w", "date_of_birth_distinct_emails_4w", "credit_risk_score", "bank_months_count",
        "device_distinct_emails_8w", "device_fraud_count"}


def feature_ddl():
    rows = []
    for c, (lo, hi) in BOUNDS.items():
        t = "integer" if c in INTS else "double precision"
        rows.append(f"{c} {t} NOT NULL CHECK ({c} BETWEEN {lo} AND {hi})")
    rows += [f"{c} smallint NOT NULL CHECK ({c} IN (0,1))" for c in BINARY]
    for c, cats in CATEGORIES.items():
        rows.append(f"{c} varchar(12) NOT NULL CHECK ({c} IN ({','.join(repr(x) for x in cats)}))")
    return ",\n  ".join(rows)


def bank_ddl(b):
    partitions = "\n".join(f"CREATE TABLE {b}.application_m{m} PARTITION OF {b}.application FOR VALUES IN ({m});" for m in range(8))
    return f"""
CREATE SCHEMA {b};
CREATE TABLE {b}.customer_identity (           -- direct identifiers, AES-256-GCM under the bank's key
  pseudonym char(64) PRIMARY KEY, enc_name bytea NOT NULL, enc_national_id bytea NOT NULL,
  enc_account_no bytea NOT NULL,
  restricted boolean NOT NULL DEFAULT false, created_at timestamptz NOT NULL DEFAULT now());
CREATE TABLE {b}.application (
  app_id bigint NOT NULL, pseudonym char(64) NOT NULL REFERENCES {b}.customer_identity ON DELETE CASCADE,
  month smallint NOT NULL CHECK (month BETWEEN 0 AND 7),
  {feature_ddl()},
  ingested_at timestamptz NOT NULL DEFAULT now(), PRIMARY KEY (app_id, month)) PARTITION BY LIST (month);
{partitions}
CREATE INDEX ON {b}.application (pseudonym, month);
CREATE TABLE {b}.fraud_label (                 -- arrives later from the investigations system
  app_id bigint NOT NULL, month smallint NOT NULL, fraud_bool smallint NOT NULL CHECK (fraud_bool IN (0,1)),
  label_month smallint NOT NULL CHECK (label_month >= month), PRIMARY KEY (app_id, month),
  FOREIGN KEY (app_id, month) REFERENCES {b}.application ON DELETE CASCADE);
CREATE INDEX ON {b}.fraud_label (month, fraud_bool);
CREATE TABLE {b}.snapshot (
  snapshot_id text PRIMARY KEY, month_from smallint, month_to smallint, n_rows integer, n_fraud integer,
  sha256 char(64), path text, created_at timestamptz NOT NULL DEFAULT now(), model_retired_at timestamptz,
  superseded_by text, deleted_at timestamptz);
CREATE TABLE {b}.audit_log (
  id bigserial PRIMARY KEY, at timestamptz NOT NULL DEFAULT now(), actor text NOT NULL DEFAULT session_user,
  action text NOT NULL, detail jsonb NOT NULL DEFAULT '{{}}');
CREATE ROLE {b}_svc LOGIN PASSWORD '{{pw}}';
GRANT USAGE ON SCHEMA {b} TO {b}_svc;
GRANT SELECT, INSERT, UPDATE, DELETE ON {b}.customer_identity, {b}.application, {b}.fraud_label, {b}.snapshot TO {b}_svc;
GRANT SELECT, INSERT ON {b}.audit_log TO {b}_svc;
GRANT USAGE ON ALL SEQUENCES IN SCHEMA {b} TO {b}_svc;
"""


CONSORTIUM = """
CREATE SCHEMA consortium;
CREATE TABLE consortium.privacy_ledger (       -- append-only, hash-chained
  seq serial PRIMARY KEY, release_id text NOT NULL, bank text NOT NULL, epsilon double precision, delta double precision,
  accountant text, privacy_unit text, clip_norm double precision, noise_multiplier double precision,
  sample_rate double precision, steps integer, epsilon_cap double precision, prev_hash char(64), entry_hash char(64));
CREATE TABLE consortium.gate_decision (
  release_id text, bank text, mia_auc double precision, tpr_0p1fpr double precision, audit_seconds double precision,
  ledger_ok boolean, passed boolean, reasons text, decided_at timestamptz DEFAULT now(), PRIMARY KEY (release_id, bank));
CREATE TABLE consortium.model_release (
  release_id text PRIMARY KEY, status text CHECK (status IN ('approved','blocked','retired','withdrawn')),
  weights bytea, report_card jsonb, released_at timestamptz DEFAULT now());
CREATE TABLE consortium.message_log (
  id bigserial PRIMARY KEY, release_id text, src text, dst text, kind text, round integer, bytes bigint,
  sha256 char(64), allowed boolean);
CREATE TABLE consortium.incident (
  id serial PRIMARY KEY, detected_at timestamptz, source text, detail text, severity text,
  notify_commissioner_by timestamptz, notify_subjects_by timestamptz, status text);
CREATE ROLE coordinator_svc LOGIN PASSWORD '{pw}';
CREATE ROLE analyst_svc LOGIN PASSWORD '{pw}';
GRANT USAGE ON SCHEMA consortium TO coordinator_svc, analyst_svc;
GRANT SELECT, INSERT ON consortium.privacy_ledger, consortium.gate_decision, consortium.message_log TO coordinator_svc;
GRANT SELECT, INSERT, UPDATE ON consortium.model_release, consortium.incident TO coordinator_svc;
GRANT USAGE ON ALL SEQUENCES IN SCHEMA consortium TO coordinator_svc;
CREATE VIEW consortium.approved_model AS SELECT release_id, weights, report_card FROM consortium.model_release WHERE status='approved';
GRANT SELECT ON consortium.approved_model TO analyst_svc;
"""
