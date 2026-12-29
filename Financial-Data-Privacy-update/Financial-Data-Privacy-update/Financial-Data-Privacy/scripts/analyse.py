"""Builds every table, statistic and figure in the report from the raw result files."""
import _boot  # noqa: F401
import glob
import json
import re
import warnings
import matplotlib
matplotlib.use("Agg")
import logging
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon
from fdp import attacks, config

warnings.filterwarnings("ignore")
cfg, ROOT = config.load(), config.ROOT
R, T, F = ROOT / "results", ROOT / "results" / "tables", ROOT / "results" / "figures"
T.mkdir(parents=True, exist_ok=True)
F.mkdir(parents=True, exist_ok=True)
S, PE, EPS = {}, cfg["privacy"]["primary_epsilon"], cfg["privacy"]["epsilons"]
C = {"C2": "#257de0", "C3": "#f47230", "C1": "#00b894", "C0": "#191919", "mut": "#666666", "grid": "#e4e4e4"}
plt.rcParams.update({"font.family": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#999999",
                     "axes.labelcolor": "#191919", "xtick.color": "#666666", "ytick.color": "#666666", "axes.grid": True, "grid.color": C["grid"],
                     "grid.linewidth": .6, "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight", "lines.linewidth": 2})


def load(prefix):
    return [json.loads(open(p).read()) for p in sorted(glob.glob(str(R / "raw" / f"{prefix}*.json")))]


def run_name(path):
    """File name without folder or .json, for Windows and POSIX paths alike."""
    return re.split(r"[\\/]", path)[-1][:-5]


def ci(x):
    r = np.random.default_rng(0)
    x = np.asarray(x, float)
    b = r.choice(x, (cfg["experiment"]["bootstrap"], len(x))).mean(1)
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def wil(a, b=0.0, alt="two-sided"):
    d = np.asarray(a, float) - np.asarray(b, float)
    if np.allclose(d, 0):
        return {"W": 0.0, "p": 1.0, "median_diff": 0.0, "n": len(d)}
    w = wilcoxon(d, alternative=alt)
    return {"W": float(w.statistic), "p": float(w.pvalue), "median_diff": float(np.median(d)), "n": len(d)}


def ms(x):
    return {"mean": float(np.mean(x)), "sd": float(np.std(x, ddof=1)), "ci": ci(x), "n": len(x)}


main = load("main_") + load("abl_") + load("base_") + load("xpl_")
names = [run_name(p) for k in ("main_", "abl_", "base_", "xpl_") for p in sorted(glob.glob(str(R / "raw" / f"{k}*.json")))]
D = pd.DataFrame([{k: v for k, v in r.items() if k != "per_bank"} | {"run": n.rsplit("_s", 1)[0].replace("main_", "")} for r, n in zip(main, names)])
D = D.sort_values(["run", "seed"]).reset_index(drop=True)
get = lambda run, m: D[D.run == run].sort_values("seed")[m].to_numpy()      # noqa: E731
order = ["base_gbt", "C0", "C1", "C2", "abl_secagg", "abl_dp", "xpl_bigbatch", "xpl_cliponly"] + [f"C3_e{e}" for e in EPS[::-1]]
label = {"xpl_bigbatch": "C2, batch 4096", "xpl_cliponly": "C2, batch 4096 + clipping", "base_gbt": "GBT, pooled", "C0": "C0 pooled", "C1": "C1 isolated", "C2": "C2 FedAvg", "abl_secagg": "C2 + masking only", "abl_dp": f"C2 + DP only (ε={PE})",
         **{f"C3_e{e}": f"C3 gated, ε={e}" for e in EPS}}
rows = []
for run in order:
    for m in ("pr_auc", "roc_auc", "recall_1fpr", "recall_5fpr", "accuracy", "cost_per_1000", "mia_auc", "mia_auc_max", "mia_tpr", "mia_tpr_max", "mia_fraud_auc", "fpr_ratio", "fpr_under50", "fpr_over50", "seconds"):
        x = get(run, m)
        if len(x) and not np.isnan(x).all():
            rows.append({"run": run, "label": label[run], "metric": m, **ms(x)})
M = pd.DataFrame(rows)
M.to_csv(T / "main_results.csv", index=False)
S["main"] = {r: {m: g.drop(columns=["run", "label", "metric"]).iloc[0].to_dict() for m, g in q.groupby("metric")} for r, q in M.groupby("run")}
S["sigma"] = {e: [float(get(f"C3_e{e}", "sigma_min").min()), float(get(f"C3_e{e}", "sigma_max").max())] for e in EPS}
S["eps_spent"] = {e: float(get(f"C3_e{e}", "eps_spent").max()) for e in EPS}

# RQ1
c2, c3 = get("C2", "pr_auc"), get(f"C3_e{PE}", "pr_auc")
S["rq1"] = {"ratio": {e: float(get(f"C3_e{e}", "pr_auc").mean() / c2.mean()) for e in EPS},
            "ratio_ci": {e: ci(get(f"C3_e{e}", "pr_auc") / c2) for e in EPS},
            "vs_c2": {e: wil(get(f"C3_e{e}", "pr_auc"), c2) for e in EPS},
            "vs_90pct": {e: wil(get(f"C3_e{e}", "pr_auc"), .9 * c2) for e in EPS},
            "recall5_vs_c2": {e: wil(get(f"C3_e{e}", "recall_5fpr"), get("C2", "recall_5fpr")) for e in EPS},
            "c0_vs_c2": wil(get("C0", "pr_auc"), c2), "c1_vs_c2": wil(get("C1", "pr_auc"), c2), "adjacent": {}}
for a, b in zip(EPS[1:], EPS[:-1]):
    S["rq1"]["adjacent"][f"{a} vs {b}"] = wil(get(f"C3_e{a}", "pr_auc"), get(f"C3_e{b}", "pr_auc"))
PB = pd.DataFrame([{**p, "run": n.rsplit("_s", 1)[0].replace("main_", "")} for r, n in zip(main, names) for p in r.get("per_bank", [])])
PB["rank"] = PB.groupby(["run", "seed"]).n_train.rank(ascending=False).astype(int)
PB.to_csv(T / "per_bank.csv", index=False)
W1, W3, W2 = (PB[PB.run == k].sort_values(["seed", "rank"]).reset_index(drop=True) for k in ("C1", f"C3_e{PE}", "C2"))
S["banks"] = {"wins_c3_over_c1": int((W3.own_pr_auc > W1.own_pr_auc).sum()), "wins_c2_over_c1": int((W2.own_pr_auc > W1.own_pr_auc).sum()), "pairs": len(W3),
              "by_rank": {int(k): {"n_train": float(W3[W3["rank"] == k].n_train.mean()), "c1": ms(W1[W1["rank"] == k].own_pr_auc), "c2": ms(W2[W2["rank"] == k].own_pr_auc), "c3": ms(W3[W3["rank"] == k].own_pr_auc),
                                   **wil(W3[W3["rank"] == k].own_pr_auc.to_numpy(), W1[W1["rank"] == k].own_pr_auc.to_numpy())} for k in range(1, 6)},
              "all_banks_seeds": int(((W3.own_pr_auc > W1.own_pr_auc).groupby(W3.seed).all()).sum()),
              "size_range": [int(PB[PB.run == "C2"].n_train.min()), int(PB[PB.run == "C2"].n_train.max())]}
nn = D[~D.run.str.startswith(("xpl", "base"))]
sp = spearmanr(nn.accuracy, nn.pr_auc)
S["spearman_acc_pr"] = {"rho": float(sp.statistic), "p": float(sp.pvalue), "n": len(nn), "acc_min": float(nn.accuracy.min()), "acc_max": float(nn.accuracy.max()), "pr_min": float(nn.pr_auc.min()), "pr_max": float(nn.pr_auc.max())}
S["fair"] = {m: wil(get(f"C3_e{PE}", m), get("C2", m)) for m in ("fpr_ratio", "fpr_over50", "fpr_under50")}
S["cost"] = wil(get(f"C3_e{PE}", "cost_per_1000"), get("C2", "cost_per_1000"))
if len(D[D.run == "xpl_bigbatch"]) and len(D[D.run == "xpl_cliponly"]):
    a, b, c, d = get("C2", "pr_auc"), get("xpl_bigbatch", "pr_auc"), get("xpl_cliponly", "pr_auc"), get(f"C3_e{PE}", "pr_auc")
    S["decomp"] = {"batch": wil(b, a), "clip": wil(c, b), "noise": wil(d, c)}

# RQ2: loss attack and gate pass rate
g = cfg["gate"]
PB["gate_ok"] = (PB.mia_auc <= g["mia_auc_max"]) & (PB.mia_tpr_0p1fpr <= g["tpr_at_0p1_fpr_max"])
S["gate"] = {r: {"banks_ok": int(q.gate_ok.sum()), "banks": len(q), "models_ok": int(q.groupby("seed").gate_ok.all().sum()), "models": int(q.seed.nunique()),
                 "max_auc": float(q.mia_auc.max()), "max_tpr": float(q.mia_tpr_0p1fpr.max())} for r, q in PB.groupby("run")}
S["mia_vs_c2"] = {e: wil(get(f"C3_e{e}", "mia_auc"), get("C2", "mia_auc")) for e in EPS}

# RQ2: LiRA
lira = []
for tag, eps in (("C2", None), (f"C3e{PE}", PE), ("C3e8", 8)):
    for s in cfg["experiment"]["lira_seeds"]:
        run = sorted(load(f"lira_{tag}_s{s}_"), key=lambda r: r["model"])
        if len(run) < cfg["experiment"]["lira_models"]:
            continue
        nc = run[0]["n_canary"]
        for b in range(cfg["banks"]):
            conf, ins = np.array([r["conf"][b] for r in run]), np.array([r["inside"][b] for r in run], bool)
            fr = np.array(run[0]["fraud"][b], bool)
            sel = {"ordinary": np.r_[np.ones(len(fr) - nc, bool), np.zeros(nc, bool)], "canary": np.r_[np.zeros(len(fr) - nc, bool), np.ones(nc, bool)]}
            sel["fraud"] = sel["ordinary"] & fr
            for kind, k in sel.items():
                sc, mb = zip(*[attacks.lira_scores(conf[:, k], ins[:, k], t) for t in range(len(run))])
                a = attacks.attack(np.concatenate(mb).astype(int), np.concatenate(sc))
                lira.append({"config": tag, "seed": s, "bank": b, "kind": kind, "n": int(sum(map(len, mb))), **a})
L = pd.DataFrame(lira)
if len(L):
    L.to_csv(T / "lira.csv", index=False)
    S["lira"] = {t: {k: {"auc": ms(q.auc), "auc_max": float(q.auc.max()), "tpr01": ms(q.tpr_0p1fpr), "tpr1": ms(q.tpr_1fpr), "tpr01_max": float(q.tpr_0p1fpr.max())} for k, q in w.groupby("kind")} for t, w in L.groupby("config")}
    key = ["seed", "bank"]
    S["lira_tests"] = {k: {m: wil(L[(L.config == f"C3e{PE}") & (L.kind == k)].sort_values(key)[m].to_numpy(), L[(L.config == "C2") & (L.kind == k)].sort_values(key)[m].to_numpy()) for m in ("auc", "tpr_0p1fpr")} for k in ("ordinary", "fraud", "canary")}

# RQ2: reconstruction
Q = pd.DataFrame(load("recon_")).sort_values("seed")
Q.to_csv(T / "reconstruction.csv", index=False)
S["recon"] = {k: ms(Q[k]) for k in ("prior", "plain", "dp", "masked")}
S["recon_tests"] = {"plain_vs_prior": wil(Q.plain, Q.prior), "dp_vs_prior": wil(Q.dp, Q.prior), "masked_vs_prior": wil(Q.masked, Q.prior)}

# Sensitivity
sens = []
for pre in ("alpha", "rows"):
    for p in sorted(glob.glob(str(R / "raw" / f"{pre}*.json"))):
        r = json.loads(open(p).read())
        sens.append({"study": pre, "config": r["config"], "alpha": r["alpha"], "fraction": r["fraction"], "seed": r["seed"], "pr_auc": r["pr_auc"], "n_train": r["n_train"], "recall_5fpr": r["recall_5fpr"], "mia_auc": r["mia_auc"], "sigma_max": r.get("sigma_max")})
for s in cfg["experiment"]["sensitivity_seeds"]:
    for run, cc in (("C2", "C2"), (f"C3_e{PE}", "C3")):
        q = D[(D.run == run) & (D.seed == s)].iloc[0]
        for study in ("alpha", "rows"):
            sens.append({"study": study, "config": cc, "alpha": q.alpha, "fraction": q.fraction, "seed": s, "pr_auc": q.pr_auc, "n_train": q.n_train, "recall_5fpr": q.recall_5fpr, "mia_auc": q.mia_auc, "sigma_max": q.sigma_max if cc == "C3" else None})
N = pd.DataFrame(sens)
N.to_csv(T / "sensitivity.csv", index=False)
S["sens"] = {st: {f"{c}|{k}": {**ms(q.pr_auc), "n_train": float(q.n_train.mean())} for (c, k), q in N[N.study == st].groupby(["config", "alpha" if st == "alpha" else "fraction"])} for st in ("alpha", "rows")}
S["tuning"] = pd.read_csv(R / "tuning.csv").to_dict("records")

# RQ3
eff = json.loads((R / "efficiency.json").read_text()) if (R / "efficiency.json").exists() else None
if eff:
    e = pd.DataFrame(eff["rounds"])
    S["eff"] = {v: {k: ms(q[k]) for k in ("round_s", "kb_up", "kb_down", "audit_s")} for v, q in e.groupby("variant")}
    p = e.pivot(index="rep", columns="variant", values="round_s")
    S["eff_ratio"] = {"tuned": ms(p["C3"] / p["C2 (tuned batch 512)"]), "matched": ms(p["C3"] / p["C2 (batch matched to C3)"])}
    S["eff_scale"] = {f"{c}|{b}": {"round_s": ms(q.round_s), "mb": float(q.mb_round.mean())} for (c, b), q in pd.DataFrame(eff["scale"]).groupby(["config", "banks"])}
    S["snapshot"] = {**{k: eff["snapshot"][k] for k in ("rows", "mb", "bank")}, **ms(eff["snapshot"]["seconds"]), "max": max(eff["snapshot"]["seconds"])}
    S["storage"] = {k: eff[k] for k in ("db_mb", "identity_mb", "rss_gb", "hardware")}
(R / "summary.json").write_text(json.dumps(S, indent=1, default=float))

# ---------------- figures ----------------
fig, ax = plt.subplots(1, 2, figsize=(6.9, 2.55))
for a, m, t in ((ax[0], "pr_auc", "(a) Fraud-class PR-AUC"), (ax[1], "accuracy", "(b) Accuracy hides the loss")):
    y = [S["main"][f"C3_e{e}"][m] for e in EPS]
    a.errorbar(EPS, [v["mean"] for v in y], yerr=[v["sd"] for v in y], color=C["C3"], marker="o", ms=5, capsize=3, label="C3 gated")
    for run, ls, dy in (("C0", "-", 0), ("C2", "--", 0), ("C1", ":", 0)):
        v = S["main"][run][m]["mean"]
        a.axhline(v, color=C[run], ls=ls, lw=1.5, label={"C0": "C0 pooled", "C2": "C2 plain FedAvg", "C1": "C1 isolated (mean)"}[run])
    if m == "pr_auc":
        a.axhline(.9 * S["main"]["C2"][m]["mean"], color=C["mut"], ls=(0, (1, 3)), lw=1.2, label="0.90 × C2 (H1 threshold)")
        a.set_ylim(.10, .19)
    else:
        a.set_ylim(.95, 1.0)
    a.set_xscale("log", base=2)
    a.set_xticks(EPS, [str(e) for e in EPS])
    a.set_xlabel("Privacy budget ε per bank (log scale)")
    a.set_title(t, fontsize=8, loc="left")
fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=5, fontsize=7, bbox_to_anchor=(.5, -.09))
fig.tight_layout()
fig.savefig(F / "tradeoff.png")
plt.close()

if len(L):
    fig, ax = plt.subplots(1, 2, figsize=(6.9, 2.4), gridspec_kw={"width_ratios": [1.25, 1]})
    tags = [("C2", "C2 FedAvg", C["C2"]), ("C3e8", "C3 ε=8", "#f9b591"), (f"C3e{PE}", f"C3 ε={PE}", C["C3"])]
    for i, (t, n, col) in enumerate(tags):
        for j, k in enumerate(("ordinary", "fraud", "canary")):
            v = S["lira"][t][k]["auc"]
            ax[0].errorbar(j + (i - 1) * .2, v["mean"], yerr=v["sd"], fmt="o", ms=6, color=col, capsize=3, label=n if j == 0 else None)
    ax[0].axhline(.5, color=C["mut"], lw=1)
    ax[0].axhline(g["mia_auc_max"], color=C["mut"], lw=1, ls="--")
    ax[0].text(2.42, g["mia_auc_max"], "gate 0.55", fontsize=6.5, va="bottom", ha="right", color=C["mut"])
    ax[0].text(2.42, .5, "chance", fontsize=6.5, va="top", ha="right", color=C["mut"])
    ax[0].set_xticks(range(3), ["All sampled records", "Fraud records", "Canaries"])
    ax[0].set_ylabel("LiRA attack AUC")
    ax[0].set_title("(a) Membership inference", fontsize=8, loc="left")
    ax[0].legend(fontsize=7, loc="upper left")
    ks = [("plain", "Plain update", C["C2"]), ("dp", "DP only", C["C3"]), ("masked", "Masked", C["C1"])]
    for i, (k, n, col) in enumerate(ks):
        v = S["recon"][k]
        ax[1].bar(i, 100 * v["mean"], width=.55, color=col, yerr=100 * v["sd"], capsize=3, ecolor="#191919", error_kw={"lw": 1})
        ax[1].text(i, 12, f"{100 * v['mean']:.0f}%", ha="center", fontsize=8, color="white", weight="bold")
    pr = 100 * S["recon"]["prior"]["mean"]
    ax[1].axhline(pr, color="#191919", ls="--", lw=1.2)
    ax[1].text(2.4, pr + 1.5, "guess without the update", ha="right", fontsize=6.5)
    ax[1].set_xticks(range(3), [n for _, n, _ in ks])
    ax[1].set_ylim(0, 112)
    ax[1].grid(axis="x", visible=False)
    ax[1].set_ylabel("Categorical values recovered (%)")
    ax[1].set_title("(b) Reconstruction from one update", fontsize=8, loc="left")
    fig.tight_layout()
    fig.savefig(F / "attacks.png")
    plt.close()

fig, ax = plt.subplots(figsize=(3.35, 2.3))
for i, (k, n) in enumerate((("c1", "C1 isolated"), ("c2", "C2 FedAvg"), ("c3", f"C3 ε={PE}"))):
    v = [S["banks"]["by_rank"][r][k] for r in range(1, 6)]
    ax.errorbar(np.arange(1, 6) + (i - 1) * .17, [x["mean"] for x in v], yerr=[x["sd"] for x in v], fmt="os^"[i], ms=5, capsize=2, lw=1.2, color=C[k.upper()], label=n)
ax.set_xticks(range(1, 6), [f"{r}\n{S['banks']['by_rank'][r]['n_train'] / 1000:.0f}k" for r in range(1, 6)])
ax.set_xlabel("Bank by size rank (mean training rows)")
ax.set_ylabel("PR-AUC on own customers")
ax.set_ylim(0, ax.get_ylim()[1] * 1.22)
ax.legend(fontsize=6.5, ncol=3, loc="upper center", columnspacing=.8, handletextpad=.2)
fig.savefig(F / "banks.png")
plt.close()

fig, ax = plt.subplots(1, 2, figsize=(6.9, 2.2), sharey=True)
for a, st, col, xs, xl in ((ax[0], "rows", "fraction", cfg["experiment"]["row_fractions"] + [1.0], "Mean training rows per bank"), (ax[1], "alpha", "alpha", sorted(cfg["experiment"]["alphas"] + [cfg["partition"]["dirichlet_alpha"]]), "Dirichlet α (higher = more similar banks)")):
    for c, n in (("C2", "C2 plain FedAvg"), ("C3", f"C3 gated, ε={PE}")):
        v = [S["sens"][st][f"{c}|{float(x)}"] for x in xs]
        a.errorbar(range(len(xs)), [q["mean"] for q in v], yerr=[q["sd"] for q in v], marker="o", ms=5, capsize=3, color=C[c], label=n)
    a.set_xticks(range(len(xs)), [f"{S['sens'][st][f'C2|{float(x)}']['n_train'] / 5000:.0f}k" for x in xs] if st == "rows" else [str(x) for x in xs])
    a.set_xlabel(xl)
ax[0].set_ylabel("PR-AUC")
ax[0].set_ylim(0)
ax[0].set_title("(a) Data volume", fontsize=8, loc="left")
ax[1].set_title("(b) Difference between banks", fontsize=8, loc="left")
ax[1].legend(fontsize=7, loc="lower right")
fig.tight_layout()
fig.savefig(F / "sensitivity.png")
plt.close()

if eff:
    fig, ax = plt.subplots(1, 2, figsize=(6.9, 2.1), gridspec_kw={"width_ratios": [1.3, 1]})
    vs = ["C2 (tuned batch 512)", "C2 (batch matched to C3)", "C2 + masking", "C2 + DP", "C3"]
    cl = [C["C2"], C["C2"], "#9dc8f7", "#f9b591", C["C3"]]
    for i, v in enumerate(vs):
        q = S["eff"][v]["round_s"]
        ax[0].barh(i, q["mean"], xerr=q["sd"], height=.6, color=cl[i], capsize=2, error_kw={"lw": 1})
        ax[0].text(q["mean"] + q["sd"] + .04, i, f"{q['mean']:.2f}", va="center", fontsize=7.5)
    ax[0].set_yticks(range(5), ["C2, batch 512 (tuned)", "C2, batch 4096", "+ masking", "+ DP-SGD", "C3 (both)"])
    ax[0].invert_yaxis()
    ax[0].grid(axis="y", visible=False)
    ax[0].set_xlabel("Seconds per round, five banks trained in sequence")
    ax[0].set_title("(a) Cost of each control", fontsize=8, loc="left")
    for c in ("C2", "C3"):
        ks = [3, 5, 10]
        ax[1].plot(ks, [S["eff_scale"][f"{c}|{k}"]["mb"] for k in ks], marker="o", ms=5, color=C[c], label=c)
    ax[1].set_xticks([3, 5, 10])
    ax[1].set_ylim(0)
    ax[1].set_xlabel("Number of banks")
    ax[1].set_ylabel("MB per round")
    ax[1].set_title("(b) Traffic", fontsize=8, loc="left")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(F / "efficiency.png")
    plt.close()

# DPIA with measured values
m, k = S["main"], f"C3_e{PE}"
if len(L) and eff:
    (ROOT / "docs" / "compliance" / "DPIA.md").write_text(f"""# Data protection impact assessment (final)

**Purpose.** Joint training of a fraud model for account-opening applications by five fictional Malaysian banks.
**Necessity.** Isolated models reach PR-AUC {m['C1']['pr_auc']['mean']:.3f} on the shared test months; the gated model reaches {m[k]['pr_auc']['mean']:.3f}. On each bank's own customers the gated model wins only {S['banks']['wins_c3_over_c1']} of {S['banks']['pairs']} comparisons, so necessity is shown for small banks at most, not for large ones.
**Proportionality.** No record or label leaves a bank. Direct identifiers are replaced at ingestion. One field (device_fraud_count) proved uninformative and is to be removed.
**Risks before controls.** Membership disclosure, reconstruction from updates, wrongful suspicion, unequal false alarms by age, unauthorised access.
**Measured controls.** epsilon = {PE} per bank and release, delta = 1/(10N). LiRA AUC on fraud records {S['lira'][f'C3e{PE}']['fraud']['auc']['mean']:.3f} against {S['lira']['C2']['fraud']['auc']['mean']:.3f} without DP. Reconstruction from a masked update {100 * S['recon']['masked']['mean']:.0f}% against {100 * S['recon']['prior']['mean']:.0f}% by guessing.
**Residual risk: medium.** Customers aged 50 or over are flagged {m[k]['fpr_over50']['mean'] / m[k]['fpr_under50']['mean']:.1f} times as often in error. Volume encryption, TLS and erasure from trained models are open. Colluding or malicious banks are out of scope.
**Approval condition.** No pilot with real data until each controller signs this assessment, confirms its lawful basis and closes the open items.
""", encoding="utf-8")
print("tables, figures and summary written")
