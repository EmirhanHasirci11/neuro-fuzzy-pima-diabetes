"""All report/slide figures from ../Experimental_Results (run run_experiments.py first)."""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch
from sklearn.metrics import roc_curve, roc_auc_score
import torch

sys.path.insert(0, str(Path(__file__).parent))
import data

RES = Path(__file__).resolve().parent.parent / "Experimental_Results"
FIG = RES / "figures"; FIG.mkdir(exist_ok=True)
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
COL = {"NEFCLASS": "#2a78d6", "ANFIS": "#eb6834", "MLP": "#1baf7a",
       "LogisticRegression": "#6b6a65", "DecisionTree": "#a8a7a1"}
LABEL = {"NEFCLASS": "NEFCLASS", "ANFIS": "ANFIS", "MLP": "MLP",
         "LogisticRegression": "Logistic regression", "DecisionTree": "Decision tree"}
ORDER = ["NEFCLASS", "ANFIS", "MLP", "LogisticRegression", "DecisionTree"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True,
    "savefig.dpi": 220, "savefig.bbox": "tight", "axes.titleweight": "bold", "axes.titlecolor": INK,
    "axes.titlesize": 12})

test = pd.read_csv(RES / "test_metrics_per_seed.csv")
pred = pd.read_csv(RES / "test_predictions.csv")
best = json.loads((RES / "best_params.json").read_text())
X, y = data.load()

# ---------------------------------------------------------------- 1. missing values
miss = pd.Series(np.isnan(X).sum(0), index=data.FEATURES).sort_values()
fig, ax = plt.subplots(figsize=(6.2, 3.0))
bars = ax.barh(miss.index, miss.values, color=COL["NEFCLASS"], height=0.6)
for b, v in zip(bars, miss.values):
    ax.text(v + 5, b.get_y() + b.get_height() / 2, f"{v} ({v/len(X)*100:.1f}%)", va="center", fontsize=9, color=INK2)
ax.set_xlabel("missing values (zeros recoded as NaN), out of 768"); ax.set_xlim(0, 450)
ax.grid(axis="y", visible=False)
fig.savefig(FIG / "fig_missing_values.png"); plt.close(fig)

# ---------------------------------------------------------------- 2. metric comparison
metrics = [("accuracy", "Accuracy"), ("precision", "Precision"), ("recall", "Recall"),
           ("f1", "F1"), ("roc_auc", "ROC-AUC")]
fig, ax = plt.subplots(figsize=(5.2, 3.6))
for k, m in enumerate(ORDER):
    t = test[test.model == m]
    xs = np.arange(len(metrics)) + (k - 2) * 0.15
    mu = [t[c].mean() for c, _ in metrics]; sd = [t[c].std(ddof=1) for c, _ in metrics]
    ax.errorbar(xs, mu, yerr=sd, fmt="o", ms=5.5 if k < 3 else 5, color=COL[m], ecolor=COL[m],
                elinewidth=1.6, capsize=0, label=LABEL[m], mfc=COL[m] if k < 3 else "white", mew=1.6)
ax.set_xticks(range(len(metrics)), [l for _, l in metrics]); ax.set_ylim(0.5, 0.95)
ax.set_ylabel("test score (mean ± std)"); ax.grid(axis="x", visible=False)
ax.legend(frameon=False, ncol=3, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, 1.22), columnspacing=1.0, handletextpad=0.3)
fig.savefig(FIG / "fig_metric_comparison.png"); plt.close(fig)

# ---------------------------------------------------------------- 3. confusion matrices (pooled)
fig, axes = plt.subplots(1, 3, figsize=(5.4, 2.2), gridspec_kw=dict(wspace=0.08))
cmap = matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#eef4fc", "#2a78d6"])
for ax, m in zip(axes, ["NEFCLASS", "ANFIS", "MLP"]):
    s = test[test.model == m][["tn", "fp", "fn", "tp"]].sum()
    cm = np.array([[s.tn, s.fp], [s.fn, s.tp]])
    ax.imshow(cm, cmap=cmap, vmin=0, vmax=400); ax.grid(False)
    for (r, c), v in np.ndenumerate(cm):
        ax.text(c, r, str(v), ha="center", va="center", fontsize=12, fontweight="bold",
                color="white" if v > 200 else INK)
    ax.set_xticks([0, 1], ["no", "yes"]); ax.set_yticks([0, 1], ["no", "yes"])
    ax.set_title(LABEL[m]); ax.set_xlabel("predicted")
    for sp in ax.spines.values(): sp.set_visible(False)
axes[0].set_ylabel("true")
for ax in axes[1:]: ax.set_yticklabels([])
fig.savefig(FIG / "fig_confusion_matrices.png"); plt.close(fig)

# ---------------------------------------------------------------- 4. learning curves (seed 42)
fig, axes = plt.subplots(3, 1, figsize=(5.0, 6.2))
c = pd.read_csv(RES / "curves" / "NEFCLASS_seed42.csv")
ax = axes[0]
ax.plot(np.arange(len(c)), c.train_loss, color=COL["NEFCLASS"], lw=2, label="training")
ax.plot(np.arange(len(c)), c.val_loss, color=COL["NEFCLASS"], lw=2, ls=(0, (4, 3)), label="validation")
cut = (c.phase != c.phase.iloc[0]).idxmax()
if cut > 0:
    ax.axvline(cut, color=MUTED, lw=1, ls=":"); ax.text(cut + 3, ax.get_ylim()[1] * 0.97, "pruning", fontsize=8, color=INK2, va="top")
ax.set_title("NEFCLASS"); ax.set_xlabel("epoch"); ax.set_ylabel("SSE output error")
ax.legend(frameon=False, fontsize=9)
for ax, m in zip(axes[1:], ["ANFIS", "MLP"]):
    c = pd.read_csv(RES / "curves" / f"{m}_seed42.csv")
    ax.plot(c.epoch, c.train_loss, color=COL[m], lw=2, label="training")
    ax.plot(c.epoch, c.val_loss, color=COL[m], lw=2, ls=(0, (4, 3)), label="validation")
    be = int(c.val_loss.idxmin()) + 1
    ax.set_title(m); ax.set_xlabel("epoch"); ax.set_ylabel("BCE loss")
    ax.legend(frameon=False, fontsize=9)
fig.tight_layout(); fig.savefig(FIG / "fig_learning_curves.png"); plt.close(fig)

# ---------------------------------------------------------------- 5. NEFCLASS membership functions (seed 42)
from nefclass import NEFCLASS, TERM_NAMES
z = np.load(RES / "models" / "NEFCLASS_seed42.npz", allow_pickle=True)
ant = z["ant"]; q = int(z["n_sets"])
used = [i for i in range(len(data.FEATURES)) if (ant[:, i] >= 0).any()]
Xtr, _, _, _ = data.split(X, y, 42)
dummy = NEFCLASS(n_sets=q); dummy.A_, dummy.B_, dummy.C_ = z["A"], z["B"], z["C"]
names = TERM_NAMES[q]; tc = ["#2a78d6", "#1baf7a", "#eb6834"][:q] if q == 3 else ["#2a78d6", "#eb6834"]
fig, axes = plt.subplots(1, len(used), figsize=(1.8 * len(used), 2.3), sharey=True, squeeze=False)
for ax, i in zip(axes[0], used):
    lo, hi = np.nanmin(Xtr[:, i]), np.nanmax(Xtr[:, i]); xs = np.linspace(lo, hi, 400)
    G = np.full((len(xs), X.shape[1]), np.nan); G[:, i] = xs
    mu0 = dummy.memberships(G, z["A0"], z["B0"], z["C0"])[:, i, :]; mu1 = dummy.memberships(G)[:, i, :]
    for j in range(q):
        ax.plot(xs, mu0[:, j], color=tc[j], lw=1.3, ls=(0, (4, 3)), alpha=0.8)
        ax.plot(xs, mu1[:, j], color=tc[j], lw=2.4, label=names[j])
    ax.set_title(data.FEATURES[i], fontsize=10); ax.set_ylim(0, 1.05); ax.tick_params(labelsize=8)
axes[0][0].set_ylabel("membership μ"); axes[0][0].legend(frameon=False, fontsize=8)
fig.savefig(FIG / "fig_nefclass_mfs.png"); plt.close(fig)

# ---------------------------------------------------------------- 6. ANFIS membership functions (seed 42)
ck = torch.load(RES / "models" / "ANFIS_seed42.pt", weights_only=False)
cen = ck["state"]["c"].numpy(); sig = np.exp(ck["state"]["log_s"].numpy())
mean, scale = ck["mean"], ck["scale"]; R = ck["n_rules"]
rc = ["#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#e87ba4", "#eda100", "#008300", "#e34948"]
fig, axes = plt.subplots(2, 4, figsize=(12, 4.8), sharey=True)
for i, ax in enumerate(axes.ravel()):
    lo, hi = np.nanpercentile(X[:, i], 1), np.nanpercentile(X[:, i], 99); xs = np.linspace(lo, hi, 400)
    for r in range(R):
        c0 = cen[r, i] * scale[i] + mean[i]; s0 = sig[r, i] * scale[i]
        ax.plot(xs, np.exp(-0.5 * ((xs - c0) / s0) ** 2), color=rc[r], lw=2.2, label=f"rule {r+1}")
    ax.set_title(data.FEATURES[i], fontsize=10); ax.set_ylim(0, 1.05)
axes[0][0].set_ylabel("membership μ"); axes[1][0].set_ylabel("membership μ")
axes[0][0].legend(frameon=False, fontsize=8)
fig.suptitle(f"ANFIS Gaussian membership functions after training (seed 42, {R} rules, original units)", fontsize=10, color=INK2)
fig.tight_layout(); fig.savefig(FIG / "fig_anfis_mfs.png"); plt.close(fig)

# ---------------------------------------------------------------- 7. ROC curves (pooled)
fig, ax = plt.subplots(figsize=(4.8, 4.4))
for m in ORDER:
    p = pred[pred.model == m]
    fpr, tpr, _ = roc_curve(p.y_true, p.score)
    ax.plot(fpr, tpr, color=COL[m], lw=2.2 if m in ORDER[:3] else 1.6,
            label=f"{LABEL[m]} (AUC {test[test.model == m].roc_auc.mean():.3f})")
ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls=":")
ax.set_xlabel("false positive rate"); ax.set_ylabel("true positive rate (recall)")
ax.legend(frameon=False, fontsize=8.5, loc="lower right"); ax.set_aspect("equal")
fig.savefig(FIG / "fig_roc.png"); plt.close(fig)

# ---------------------------------------------------------------- 8. accuracy vs. complexity
def n_params(m, p):
    d = X.shape[1]
    if m == "ANFIS": return p["n_rules"] * (2 * d + d + 1)
    if m == "MLP": return p["hidden"] * (d + 1) + p["hidden"] + 1
    if m == "LogisticRegression": return d + 1
    return None
rows = []
for _, r in test.iterrows():
    p = best[str(r.seed)][r.model]
    if r.model == "NEFCLASS":
        zz = np.load(RES / "models" / f"NEFCLASS_seed{r.seed}.npz", allow_pickle=True)
        npar = 3 * int(zz["n_sets"]) * int(((zz["ant"] >= 0).any(0)).sum())
    elif r.model == "DecisionTree":
        npar = 2 * int(r.n_rules) - 1
    else:
        npar = n_params(r.model, p)
    rows.append(dict(model=r.model, seed=r.seed, params=npar, f1=r.f1))
cx = pd.DataFrame(rows); cx.to_csv(RES / "model_complexity.csv", index=False)
fig, ax = plt.subplots(figsize=(6.2, 3.8))
for m in ORDER:
    t = cx[cx.model == m]
    ax.scatter(t.params, t.f1, color=COL[m], s=40, alpha=0.35)
    ax.scatter(t.params.mean(), t.f1.mean(), color=COL[m], s=130, edgecolor="white", lw=1.5, zorder=3)
    off = {"MLP": (8, -14), "NEFCLASS": (-10, -16), "DecisionTree": (8, 6), "ANFIS": (8, 6), "LogisticRegression": (8, 6)}[m]
    ax.annotate(LABEL[m], (t.params.mean(), t.f1.mean()), xytext=off, ha="right" if m == "NEFCLASS" else "left",
                textcoords="offset points", fontsize=9.5, color=INK)
ax.set_xscale("log"); ax.set_xlabel("trainable parameters (log scale)"); ax.set_ylabel("test F1")
ax.set_ylim(0.58, 0.78)
fig.savefig(FIG / "fig_complexity_vs_f1.png"); plt.close(fig)

# ---------------------------------------------------------------- 9. ANFIS structure diagram
fig, ax = plt.subplots(figsize=(10, 4.6)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 5.6)
xs_ = [0.7, 2.6, 4.5, 6.2, 7.9, 9.4]
heads = [("Inputs", "x₁ … x₈"), ("Layer 1", "Gaussian μ"), ("Layer 2", "Π  firing w"),
         ("Layer 3", "N  normalise"), ("Layer 4", "f = p·x + q"), ("Layer 5", "Σ → sigmoid")]
for x0, (h, s) in zip(xs_, heads):
    ax.text(x0, 5.4, h, ha="center", fontsize=11, fontweight="bold", color=INK)
    ax.text(x0, 5.08, s, ha="center", fontsize=9.5, color=INK2)
yin = [4.1, 3.0, 1.9, 0.8]; lab = ["x₁", "x₂", "⋮", "x₈"]
ymf = [4.4, 3.8, 3.2, 2.6, 2.0, 1.4, 0.8]
yr = [3.4, 1.8]
for yi in yin:
    for ym in ymf: ax.plot([xs_[0] + 0.3, xs_[1] - 0.3], [yi, ym], color=GRID, lw=0.8, zorder=1)
for k, ym in enumerate(ymf):
    ax.plot([xs_[1] + 0.3, xs_[2] - 0.3], [ym, yr[k % 2]], color=rc[k % 2], lw=1.1, zorder=1)
for a in yr:
    for b in yr: ax.plot([xs_[2] + 0.3, xs_[3] - 0.3], [a, b], color=GRID, lw=1, zorder=1)
    ax.plot([xs_[3] + 0.3, xs_[4] - 0.3], [a, a], color=INK2, lw=1.2, zorder=1)
    ax.plot([xs_[4] + 0.3, xs_[5] - 0.35], [a, 2.6], color=INK2, lw=1.2, zorder=1)
for yi, l in zip(yin, lab):
    ax.add_patch(Circle((xs_[0], yi), 0.3, fc="white", ec=INK2, lw=1.4, zorder=2)); ax.text(xs_[0], yi, l, ha="center", va="center", fontsize=12, zorder=3)
for k, ym in enumerate(ymf):
    ax.add_patch(FancyBboxPatch((xs_[1] - 0.3, ym - 0.2), 0.6, 0.4, boxstyle="round,pad=0.02", fc="#f3f2ef", ec=MUTED, zorder=2))
    t = np.linspace(-0.25, 0.25, 40); ax.plot(xs_[1] + t, ym - 0.15 + 0.3 * np.exp(-0.5 * (t / 0.08) ** 2), color=rc[k % 2], lw=1.3, zorder=3)
for i, a in enumerate(yr):
    for x0, txt in zip(xs_[2:5], ["Π", "N", f"f{i+1}"]):
        ax.add_patch(Circle((x0, a), 0.3, fc="white", ec=rc[i], lw=1.8, zorder=2)); ax.text(x0, a, txt, ha="center", va="center", fontsize=12, zorder=3)
ax.add_patch(Circle((xs_[5], 2.6), 0.35, fc="white", ec=INK, lw=2, zorder=2)); ax.text(xs_[5], 2.6, "Σ", ha="center", va="center", fontsize=14, zorder=3)
ax.text(xs_[5], 1.95, "P(diabetes)", ha="center", fontsize=9.5, color=INK2)
ax.text(5, 0.05, "Each rule (blue, orange) has its own Gaussian for every input; rule consequents are linear functions of all inputs.",
        ha="center", fontsize=9.5, color=INK2)
fig.savefig(FIG / "fig_anfis_structure.png"); plt.close(fig)

# ---------------------------------------------------------------- 10. learned NEFCLASS network (seed 42)
fig, ax = plt.subplots(figsize=(9, 3.8)); ax.axis("off"); ax.set_xlim(0, 9); ax.set_ylim(0, 4.3)
cls = ["no diabetes", "diabetes"]; con = z["con"]
uy = np.linspace(3.4, 0.8, len(used)); ry = np.linspace(3.0, 1.2, ant.shape[0]); cy = [3.0, 1.2]
for r in range(ant.shape[0]):
    for k, i in enumerate(used):
        if ant[r, i] >= 0:
            ax.plot([1.6, 3.8], [uy[k], ry[r]], color=COL["NEFCLASS"] if con[r] == 0 else COL["ANFIS"], lw=1.8)
            ax.text(2.55, (uy[k] * 0.55 + ry[r] * 0.45) + 0.08, names[ant[r, i]], fontsize=9, color=INK2, ha="center",
                    bbox=dict(fc="white", ec="none", pad=0.5))
    ax.plot([4.2, 6.6], [ry[r], cy[con[r]]], color=INK2, lw=1.6); ax.text(5.4, (ry[r] + cy[con[r]]) / 2 + 0.1, "1", fontsize=9, color=INK2)
for k, i in enumerate(used):
    ax.add_patch(FancyBboxPatch((0.1, uy[k] - 0.22), 1.5, 0.44, boxstyle="round,pad=0.02", fc="white", ec=INK2)); ax.text(0.85, uy[k], data.FEATURES[i], ha="center", va="center", fontsize=10)
for r in range(ant.shape[0]):
    ax.add_patch(Circle((4.0, ry[r]), 0.25, fc="white", ec=INK2, lw=1.4)); ax.text(4.0, ry[r], f"R{r+1}", ha="center", va="center", fontsize=10)
for c_, yy in enumerate(cy):
    ax.add_patch(FancyBboxPatch((6.6, yy - 0.25), 1.9, 0.5, boxstyle="round,pad=0.02", fc="white", ec=INK, lw=1.6)); ax.text(7.55, yy, cls[c_], ha="center", va="center", fontsize=10.5)
for x0, h in [(0.85, "inputs"), (2.4, "shared fuzzy sets"), (4.6, "rules (min)"), (7.55, "classes (max)")]:
    ax.text(x0, 4.05, h, ha="center", fontsize=10.5, fontweight="bold", color=INK)
fig.savefig(FIG / "fig_nefclass_structure.png"); plt.close(fig)
print("figures:", sorted(p.name for p in FIG.glob("*.png")))
