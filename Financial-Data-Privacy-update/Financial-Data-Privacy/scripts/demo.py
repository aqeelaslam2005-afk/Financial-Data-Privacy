"""Short live runs for the demonstration video.   python scripts/demo.py experiment | attack"""
import _boot  # noqa: F401
import sys
from fdp import config
import run_experiments as rx
from fdp.experiment import fit

cfg = config.load()
what = sys.argv[1] if len(sys.argv) > 1 else "experiment"
print("Loading data ...")
rx.init()
if what == "experiment":
    for kind, eps in (("C2", None), ("C3", cfg["privacy"]["primary_epsilon"])):
        r = fit(rx.W, cfg, kind, 0, eps)
        print(f"{kind}  epsilon={eps}  PR-AUC={r['pr_auc']:.4f}  recall@5%FPR={r['recall_5fpr']:.3f}  accuracy={r['accuracy']:.4f}  time={r['seconds']:.0f}s")
else:
    r = rx.recon_job({"seed": 0})
    print("Share of categorical values recovered from one 128-record update")
    for k, n in (("prior", "guess without any update"), ("plain", "plain FedAvg update"), ("dp", "DP-noised update"), ("masked", "masked update (what the coordinator sees)")):
        print(f"  {n:45s} {100 * r[k]:5.1f}%")
