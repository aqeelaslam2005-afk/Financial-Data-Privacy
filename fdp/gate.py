"""Bank-side audit and the consortium release gate."""
import time
from .attacks import loss_mia
from .ledger import check


def audit(model, members, holdout, ledger_row, cfg):
    g, t0 = cfg["gate"], time.perf_counter()
    a = loss_mia(model, members, holdout)
    why = check(ledger_row, len(members[1]), cfg["privacy"]["delta_rule"]) if ledger_row else ["no ledger entry"]
    ledger_ok = not why
    if a["auc"] > g["mia_auc_max"]:
        why.append(f"MIA AUC {a['auc']:.3f} > {g['mia_auc_max']}")
    if a["tpr_0p1fpr"] > g["tpr_at_0p1_fpr_max"]:
        why.append(f"TPR at 0.1% FPR {a['tpr_0p1fpr']:.4f} > {g['tpr_at_0p1_fpr_max']}")
    sec = time.perf_counter() - t0
    if sec > g["audit_minutes_max"] * 60:
        why.append("audit exceeded time limit")
    return {"mia_auc": a["auc"], "tpr_0p1fpr": a["tpr_0p1fpr"], "seconds": sec, "ledger_ok": ledger_ok,
            "passed": not why, "reasons": "; ".join(why)}


def decide(audits):
    """Unanimous rule: one failing bank blocks the release."""
    return "approved" if audits and all(a["passed"] for a in audits.values()) else "blocked"
