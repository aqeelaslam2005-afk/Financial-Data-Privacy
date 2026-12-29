"""Checks that data/raw/Base.csv is the file used for the reported results."""
import _boot  # noqa: F401
import hashlib
import sys
from fdp.config import ROOT

EXPECTED = "7bf10a37ce07e72e14c1b09e5efee3d27261baff4facc7da767b0474dcf9b809"
p = ROOT / "data" / "raw" / "Base.csv"
if not p.exists():
    sys.exit("data/raw/Base.csv not found. Download it from the Kaggle page named in README.md.")
h = hashlib.sha256(p.read_bytes()).hexdigest()
print("SHA-256:", h, "- matches" if h == EXPECTED else "- DIFFERENT FILE")
