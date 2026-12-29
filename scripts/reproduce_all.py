"""One command that regenerates every table and figure in the report.

  python scripts/reproduce_all.py              full run (several hours on a laptop; finished runs are kept, so it can resume)
  python scripts/reproduce_all.py --from-raw   rebuild tables, figures and statistics from the committed raw results (about a minute)
"""
import argparse
import os
import pathlib
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent


def step(name, *args):
    print(f"\n=== {name} ===", flush=True)
    t = time.time()
    subprocess.run([sys.executable, *args], check=True, cwd=HERE.parent)
    print(f"--- {name}: {(time.time() - t) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-raw", action="store_true")
    ap.add_argument("--fresh", action="store_true", help="delete the committed raw results first")
    ap.add_argument("--tune", action="store_true", help="also repeat the hyperparameter search")
    a = ap.parse_args()
    if not a.from_raw:
        if not (HERE.parent / "data" / "raw" / "Base.csv").exists():
            sys.exit("Put Base.csv from the BAF Kaggle page in data/raw/ first (see README).")
        if not os.environ.get("PGPASSWORD"):
            sys.exit("Set PGPASSWORD to the password of the PostgreSQL 'postgres' user first (see README).")
        step("Unit tests", "-m", "pytest", "-q", "tests")
        if a.tune:
            step("Hyperparameter search", "scripts/tune.py")
        step("Experiments", "scripts/run_experiments.py", *(["--fresh"] if a.fresh else []))
        step("End-to-end pipeline", "scripts/pipeline.py")
        step("Efficiency", "scripts/run_efficiency.py")
    step("Tables, statistics and figures", "scripts/analyse.py")
    step("Diagrams", "scripts/diagrams.py")
    if not a.from_raw:
        step("Compliance tests", "scripts/run_compliance.py")
    print("\nDone. See results/tables, results/figures, results/summary.json and results/compliance.csv")
