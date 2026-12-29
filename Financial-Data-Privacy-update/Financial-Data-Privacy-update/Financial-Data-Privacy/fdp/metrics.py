import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def tpr_at(y, s, fpr):
    """TPR at the largest threshold whose false-positive rate does not exceed fpr."""
    neg = np.sort(s[y == 0])[::-1]
    k = int(np.floor(fpr * len(neg)))
    return float((s[y == 1] > neg[k]).mean()) if k < len(neg) else 1.0


def cost_threshold(y, s, ratio=20):
    """Score threshold with the lowest cost on validation data; a missed fraud costs `ratio` false alarms."""
    o = np.argsort(-s)
    tp, fp = np.cumsum(y[o]), np.cumsum(1 - y[o])
    cost = np.r_[ratio * y.sum(), ratio * (y.sum() - tp) + fp]
    k = int(cost.argmin())
    return float("inf") if k == 0 else float(s[o][k - 1])


def cost(y, s, thr, ratio=20):
    """Cost per 1,000 applications at a fixed threshold."""
    return float(1000 * (ratio * ((y == 1) & (s < thr)).sum() + ((y == 0) & (s >= thr)).sum()) / len(y))


def utility(y, s):
    return {"accuracy": float(((s > 0) == y).mean()), "pr_auc": float(average_precision_score(y, s)), "roc_auc": float(roc_auc_score(y, s)),
            "recall_1fpr": tpr_at(y, s, .01), "recall_5fpr": tpr_at(y, s, .05)}


def attack(member, score):
    return {"auc": float(roc_auc_score(member, score)), "tpr_1fpr": tpr_at(member, score, .01),
            "tpr_0p1fpr": tpr_at(member, score, .001)}


def fairness(y, s, older, fpr=.05):
    """False-positive rate per age group at one common threshold; ratio 1.0 means predictive equality."""
    thr = np.sort(s[y == 0])[::-1][int(fpr * (y == 0).sum())]
    f = {g: float((s[(y == 0) & (older == v)] > thr).mean()) for g, v in (("under50", False), ("over50", True))}
    r = {g: float((s[(y == 1) & (older == v)] > thr).mean()) for g, v in (("under50", False), ("over50", True))}
    lo, hi = min(f.values()), max(f.values())
    return {"fpr_under50": f["under50"], "fpr_over50": f["over50"], "fpr_ratio": lo / hi if hi else 1.0,
            "recall_under50": r["under50"], "recall_over50": r["over50"]}
