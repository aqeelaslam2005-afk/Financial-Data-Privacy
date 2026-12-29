# Audit-Gated Federated Data Management for Cross-Bank Fraud Detection

MAC5043 Data Management and Privacy Engineering, Case Study Report. Aqeel Aslam (26109637), Sunway University.

Five simulated banks train one fraud model without sharing records. Each bank keeps pseudonymised, encrypted and versioned data in PostgreSQL, trains with record-level DP-SGD, and sends only masked updates. Every bank attacks the candidate model before a release gate approves or blocks it.

## Setup

1. Install Python 3.12 (or 3.13) and PostgreSQL 16 or later.
2. Run `setup.bat` (Windows), or `python -m venv .venv` and `pip install -r requirements.txt` (Linux, macOS). Activate the environment.
3. Download **Base.csv** from https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022 and place it in `data/raw/`. The licence (CC BY-NC-ND 4.0) does not allow sharing modified copies, so the data are not in this repository. Check the file with `python scripts/check_data.py`.
4. Set the password of the PostgreSQL `postgres` user: `set PGPASSWORD=...` (Windows) or `export PGPASSWORD=...`. The scripts create and own a database called `fdp_consortium`. It is **dropped and rebuilt** by the pipeline.

## Reproduce everything (one command)

```
python scripts/reproduce_all.py
```

Finished runs are kept in `results/raw`, so the command resumes after an interruption. Because the raw results are committed, a normal run repeats the tests, pipeline, timings, figures and compliance checks but not the 261 training runs. Add `--fresh` to delete them and repeat all 261 runs (several hours on a laptop), or `--from-raw` to rebuild only the tables, statistics and figures (about a minute). Timings depend on the machine. Other results can differ in the last digits between CPU types. The masked-update reconstruction score changes from run to run (roughly 25 to 50%), because the masking keys are fresh random values every time; it always stays far below the 83% guess baseline.

## Layout

| Path | Content |
|---|---|
| `config/default.yaml` | Every parameter and seed |
| `fdp/data.py`, `store.py`, `schema.py`, `crypto.py` | Loading, validation, database, snapshots, pseudonyms, encryption, data-subject requests |
| `fdp/training.py`, `secagg.py`, `federation.py` | DP-SGD, masking, message bus, training configurations |
| `fdp/ledger.py`, `gate.py`, `attacks.py` | Privacy ledger, release gate, loss attack, LiRA, reconstruction |
| `scripts/` | Pipeline, experiments, efficiency, analysis, compliance tests, demo |
| `tests/` | Unit tests for the privacy controls |
| `docs/compliance/` | Notice, processing record, DPIA, registers |
| `results/` | Raw results, tables, figures, compliance log |
| `assignment2/` | The earlier prototype, kept for reference and not used here |

## Limitations

This is a single-machine simulation with synthetic public data. The coordinator is assumed to follow the protocol, all five banks must be present in every round, and the noise generator is not cryptographically secure. It is not ready for real customer data.

## Generative AI declaration

Claude (Anthropic, Opus 5.6) wrote most of the code in `fdp/`, `scripts/` and `tests/` for the Case Study Report, ran the experiments in a cloud workspace, and drafted the documentation. ChatGPT (GPT-6) and Claude Opus 5.5 assisted with the Assignment 2 prototype. The author reviewed the code and is responsible for it.
