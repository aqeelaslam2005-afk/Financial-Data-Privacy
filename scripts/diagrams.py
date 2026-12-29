"""Draws the as-built architecture, data-flow and data-model figures."""
import _boot  # noqa: F401
import matplotlib
matplotlib.use("Agg")
import logging
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from fdp.config import ROOT

plt.rcParams["font.family"] = ["Arial", "Liberation Sans", "DejaVu Sans"]
F = ROOT / "results" / "figures"
F.mkdir(parents=True, exist_ok=True)
INK, MUT, BLUE, ORG, GRN = "#191919", "#666666", "#257de0", "#f47230", "#00916f"


def canvas(w, h, W=100, H=60):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, title, body="", edge=INK, face="white", fs=7):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=.8", ec=edge, fc=face, lw=1))
    if body:
        ax.text(x + w / 2, y + h - 1.1, title, ha="center", va="top", fontsize=fs, weight="bold", color=INK)
        ax.text(x + w / 2, y + h - 4.1, body, ha="center", va="top", fontsize=fs - .9, color=INK, linespacing=1.25)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=fs, weight="bold", color=INK)


def arrow(ax, a, b, text="", dx=0, dy=1, color=INK, ls="-", ha="center", fs=6.1):
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", color=color, lw=1.1, ls=ls, shrinkA=0, shrinkB=0, mutation_scale=8))
    if text:
        ax.text((a[0] + b[0]) / 2 + dx, (a[1] + b[1]) / 2 + dy, text, fontsize=fs, ha=ha, va="center", color=color, linespacing=1.15)


def zone(ax, x, y, w, h, text, color):
    ax.add_patch(Rectangle((x, y), w, h, fill=False, ec=color, ls="--", lw=1.3))
    ax.text(x + 1, y + h - 1.6, text, fontsize=6.8, color=color, weight="bold", va="center")


# Architecture
fig, ax = canvas(6.9, 3.95)
zone(ax, 1, 1, 60, 57, "Trust boundary 1: bank node (one copy at each of banks A-E)", BLUE)
zone(ax, 66, 13, 33, 45, "Trust boundary 2: consortium", ORG)
box(ax, 3, 42, 17, 12, "Loader", "validate, join 3 feeds,\nHMAC-SHA-256\npseudonyms")
box(ax, 24, 42, 17, 12, "PostgreSQL store", "8 monthly partitions;\nidentifiers encrypted;\nown service role")
box(ax, 43.5, 42, 16, 12, "Snapshot builder", "SHA-256 manifest,\nAES-256-GCM file")
box(ax, 3, 24, 17, 12, "Key vault", "HMAC and AES keys,\nkept outside the\ndatabase and Git")
box(ax, 24, 24, 17, 12, "Rights, retention", "access, correct, erase,\nrestrict, export;\n12-month deletion")
box(ax, 43.5, 24, 16, 12, "DP-SGD trainer", "clip C = 1, noise σ\nfrom RDP accountant,\n10,273 weights")
box(ax, 24, 5, 17, 12, "Audit agent", "loss attack, members\nvs hold-out; ledger\nrecomputation")
box(ax, 43.5, 5, 16, 12, "Masking", "X25519 + ChaCha20\npairwise masks\nmodulo 2^64")
box(ax, 68, 40, 13.5, 14, "Coordinator", "sums masked\nupdates only", edge=ORG)
box(ax, 84, 40, 13.5, 14, "Privacy ledger", "hash-chained;\nε, δ, σ, C, q,\nsteps, cap", edge=ORG)
box(ax, 68, 17, 13.5, 14, "Release gate", "unanimous:\nAUC ≤ 0.55,\nTPR ≤ 0.5%,\nε ≤ cap", edge=ORG)
box(ax, 84, 17, 13.5, 14, "Model registry", "status, weights,\nreport card", edge=ORG)
box(ax, 80, 1.5, 18, 8, "Fraud analysts", "approved models only", edge=GRN)
arrow(ax, (20, 48), (24, 48))
arrow(ax, (41, 48), (43.5, 48))
arrow(ax, (51.5, 42), (51.5, 36))
arrow(ax, (51.5, 24), (51.5, 17))
arrow(ax, (11.5, 36), (11.5, 42))
arrow(ax, (32.5, 36), (32.5, 42))
ax.plot([59.5, 63.5, 63.5], [11, 11, 47], color=INK, lw=1.1)
arrow(ax, (63.5, 47), (68, 47))
ax.text(62.6, 33, "masked update", rotation=90, fontsize=6.1, va="center", ha="center", color=INK)
arrow(ax, (74.7, 40), (74.7, 31), "candidate", dx=-.6, dy=0, ha="right")
ax.plot([90.7, 90.7, 79.5], [40, 34.5, 34.5], color=INK, lw=1.1)
arrow(ax, (79.5, 34.5), (79.5, 31))
arrow(ax, (81.5, 24), (84, 24))
arrow(ax, (90.7, 17), (90.7, 9.5))
ax.plot([32.5, 32.5, 72], [5, 3, 3], color=INK, lw=1.1)
arrow(ax, (72, 3), (72, 17))
ax.text(66.5, 5.6, "decision and\n2 scores", fontsize=6.1, ha="center")
fig.savefig(F / "architecture.png", dpi=300, bbox_inches="tight")
plt.close()

# DFD
fig, ax = canvas(6.9, 3.3, 100, 48)
zone(ax, 16, 1, 55, 46, "Bank boundary: records and labels stay inside", BLUE)
zone(ax, 74, 9, 25, 38, "Consortium boundary", ORG)


def ext(x, y, w, h, t):
    ax.add_patch(Rectangle((x, y), w, h, fc="#f4f4f4", ec=INK, lw=1))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=6.6)


def proc(x, y, n, t, w=12.5, h=8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.5", fc="white", ec=INK, lw=1))
    ax.text(x + w / 2, y + h - 1.6, n, ha="center", va="center", fontsize=6.4, weight="bold")
    ax.text(x + w / 2, y + (h - 2.2) / 2, t, ha="center", va="center", fontsize=6.2, linespacing=1.15)


def store_(x, y, n, t, w=13):
    ax.plot([x + w, x, x, x + w], [y + 4.4, y + 4.4, y, y], color=INK, lw=1)
    ax.plot([x + 3, x + 3], [y, y + 4.4], color=INK, lw=1)
    ax.text(x + 1.5, y + 2.2, n, fontsize=5.8, ha="center", va="center", weight="bold")
    ax.text(x + 3.5, y + 2.2, t, fontsize=5.8, va="center")


ext(0, 34, 12, 8, "Application,\ncustomer and\nlabel feeds")
ext(0, 7, 12, 6.5, "Customer\n(data subject)")
ext(80, 1, 13, 5.5, "Fraud analyst")
proc(18.5, 34, "P1 Ingest", "validate and\npseudonymise")
store_(18.5, 24.5, "D2", "Keys", w=8.5)
store_(35.5, 35.8, "D1", "Bank store")
proc(18.5, 6, "P7 Rights", "access, erase,\nretain")
proc(53, 34, "P2 Snapshot", "freeze months,\nhash, encrypt")
store_(53, 25.5, "D3", "Snapshots", w=11.5)
proc(53, 13, "P3 Train", "DP-SGD and\nmasking")
proc(35.5, 13, "P5 Audit", "attack the\ncandidate")
proc(76, 33, "P4 Sum", "add masked\nupdates", w=11)
store_(88, 34.8, "D4", "Ledger", w=10.5)
proc(76, 14, "P6 Gate", "approve or\nblock", w=11)
store_(88, 15.8, "D5", "Registry", w=10.5)
arrow(ax, (12, 38), (18.5, 38))
arrow(ax, (31, 38), (35.5, 38))
arrow(ax, (23, 28.9), (23, 34))
arrow(ax, (48.5, 38), (53, 38))
arrow(ax, (59, 34), (59, 29.9))
arrow(ax, (59, 25.5), (59, 21))
arrow(ax, (53, 25.5), (45, 21))
arrow(ax, (12, 10.2), (18.5, 10.2), "request", dy=1.1)
ax.plot([29, 29, 42], [14, 31.5, 31.5], color=INK, lw=1.1)
arrow(ax, (42, 31.5), (42, 35.8))
ax.text(29.7, 24, "delete,\ncorrect", fontsize=6.1)
arrow(ax, (65.5, 17), (76, 34.5), "masked\nupdate", dx=-3.9, dy=3.4, color=ORG)
arrow(ax, (87, 37), (88, 37))
arrow(ax, (81.5, 33), (81.5, 22), "candidate", dx=.6, dy=0, ha="left")
ax.plot([42, 42, 78], [13, 11, 11], color=ORG, lw=1.1)
arrow(ax, (78, 11), (78, 14), color=ORG)
arrow(ax, (42, 11), (42, 13), color=ORG)
ax.text(55, 9.6, "candidate in; scores and decision out", fontsize=6.1, color=ORG, ha="center")
arrow(ax, (87, 18), (88, 18))
ax.plot([93, 93], [15.8, 8], color=INK, lw=1.1)
arrow(ax, (93, 8), (90, 6.5))
fig.savefig(F / "dfd.png", dpi=300, bbox_inches="tight")
plt.close()

# Data model
fig, ax = canvas(6.9, 2.7, 100, 40)


def ent(x, y, w, name, fields, color):
    h = 3.4 + 2.55 * len(fields)
    ax.add_patch(Rectangle((x, y - h), w, h, fc="white", ec=color, lw=1))
    ax.add_patch(Rectangle((x, y - 3.2), w, 3.2, fc=color, ec=color))
    ax.text(x + w / 2, y - 1.6, name, color="white", fontsize=6.4, weight="bold", ha="center", va="center")
    for i, f in enumerate(fields):
        ax.text(x + .8, y - 4.6 - 2.55 * i, f, fontsize=5.8, va="center")
    return h


ent(1, 39, 22, "customer_identity", ["PK pseudonym", "enc_name (AES-GCM)", "enc_national_id (AES-GCM)", "enc_account_no (AES-GCM)", "restricted"], BLUE)
ent(29, 39, 21, "application (8 partitions)", ["PK app_id, month", "FK pseudonym", "30 BAF features", "ingested_at"], BLUE)
ent(29, 18, 21, "fraud_label", ["PK, FK app_id, month", "fraud_bool", "label_month"], BLUE)
ent(1, 18, 22, "snapshot", ["PK snapshot_id", "months, rows, frauds", "sha256, path", "model_retired_at", "deleted_at"], BLUE)
ent(57, 39, 20, "privacy_ledger", ["PK seq", "release_id, bank", "ε, δ, C, σ, q, steps, cap", "prev_hash, entry_hash"], ORG)
ent(57, 18, 20, "gate_decision", ["PK release_id, bank", "mia_auc, tpr", "ledger_ok, passed", "reasons"], ORG)
ent(80, 39, 19, "model_release", ["PK release_id", "status", "weights", "report_card"], ORG)
ent(80, 18, 19, "message_log, incident", ["src, dst, kind, bytes", "sha256, allowed", "notification deadlines"], ORG)
arrow(ax, (23, 32), (29, 32), "1 : n", dy=1.2)
arrow(ax, (39.5, 25.2), (39.5, 18), "1 : 1", dx=.8, dy=0, ha="left")
arrow(ax, (80, 32), (77, 32))
ax.plot([78.5, 78.5], [32, 13], color=INK, lw=1.1)
arrow(ax, (78.5, 13), (77, 13))
fig.savefig(F / "datamodel.png", dpi=300, bbox_inches="tight")
plt.close()
