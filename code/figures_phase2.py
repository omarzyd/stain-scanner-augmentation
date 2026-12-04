"""Phase-2 figures and tables for the W2 + round-3 results (hospital 2 vs published, five hospitals, PCam, errors).

Usage (from paper/code):  python figures_phase2.py
Writes ../results/analysis/figures/fig_P2_*.png|pdf and ../results/analysis/tables/p2_*.csv; prints the numbers.
Reads the same files as analysis_w3.py (esm-runs results + PCam metrics).
Sources: matplotlib docs (scatter, plot, axhline, subplots); scikit-learn precision_recall_fscore_support,
roc_auc_score; colours = the categorical palette already used by analysis.py.                          # GLUE
"""
import glob, json, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score
import analysis_w3 as A

RES = A.RES
FIG, TAB = os.path.join(RES, "analysis", "figures"), os.path.join(RES, "analysis", "tables")
RUNS = os.path.join(RES, "esm-runs", "results")
ARMS = ["cmamae", "random13", "r13gao", "targeted", "erm"]
NAME = {"cmamae": "CMA-MAE (NIC search)", "random13": "Random 13-gene", "r13gao": "Union (genome + jitter)",
        "targeted": "Targeted stain jitter", "erm": "ERM (no augmentation)"}
COL = {"cmamae": "#257de0", "random13": "#f47230", "r13gao": "#00b894", "targeted": "#f2a600", "erm": "#666666"}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "text.color": INK,
                     "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight"})


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"))
    plt.close(fig)


def legend(fig, arms, y=0.0, extra=()):
    h = [Line2D([], [], marker="o", ls="", ms=6, mfc=COL[a], mec="white", mew=0.8, label=NAME[a]) for a in arms]
    fig.legend(handles=h + list(extra), loc="upper center", bbox_to_anchor=(0.5, y), ncol=3, fontsize=8,
               handletextpad=0.3, columnspacing=1.4)


def h2_frame(d):
    """Hospital-2 rows: W2 arms + W3 union (one row per run)."""
    return d[(d.hosp == 2) & (((d.exp == "W2")) | ((d.exp == "W3") & (d.arm == "r13gao")))]


def fig_h2(d):
    h = h2_frame(d)
    order = ["erm", "targeted", "random13", "r13gao", "cmamae"]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.6), sharey=True, gridspec_kw={"width_ratios": [1, 2.6]})
    for ax, xl in zip(axes, ((40, 90), (84, 97))):
        for y, a in enumerate(order):
            if (a == "erm") != (xl[0] == 40):          # left panel: ERM only; right panel: the augmented arms
                continue
            q = h[h.arm == a]
            jit = np.linspace(-0.13, 0.13, len(q))
            ax.scatter(q.r0, y + jit + 0.17, s=20, facecolor="white", edgecolor=COL[a], linewidth=1.0, zorder=3)
            ax.scatter(q.r1, y + jit - 0.17, s=24, color=COL[a], edgecolor="white", linewidth=0.7, zorder=3)
            ax.plot([q.r1.mean()] * 2, [y - 0.38, y + 0.04], color=INK, lw=1.8, solid_capstyle="round", zorder=4)
            if xl[0] <= q.r1.mean() <= xl[1]:
                ax.text(xl[1], y - 0.17, f" {q.r1.mean():.1f}", va="center", ha="left", fontsize=8)
        ax.set_xlim(*xl); ax.grid(axis="y", visible=False)
    for lab, x, ha in (("Gao 92.1 ", 92.1, "right"), ("CASA 93.9 ", 93.9, "right"), (" ContriMix 94.6", 94.6, "left")):
        axes[1].axvline(x, color=INK2, lw=0.8, ls=(0, (3, 3)), zorder=1)
        axes[1].text(x, 4.62, lab, ha=ha, va="bottom", fontsize=7, color=INK2)
    axes[0].axvline(70.3, color=INK2, lw=0.8, ls=(0, (3, 3)))
    axes[0].text(70.3, 4.62, "WILDS ERM 70.3", ha="center", va="bottom", fontsize=7, color=INK2)
    axes[0].set_yticks(range(len(order))); axes[0].set_yticklabels([NAME[a] for a in order])
    axes[0].set_ylim(-0.6, 5.0)
    axes[1].set_xlabel("Accuracy on test hospital 2 (%)"); axes[1].xaxis.set_label_coords(0.35, -0.13)
    legend(fig, [], y=-0.02, extra=[
        Line2D([], [], marker="o", ls="", ms=6, mfc="white", mec=INK2, label="validation-selected checkpoint (R0)"),
        Line2D([], [], marker="o", ls="", ms=6, mfc=INK2, mec="white", label="averaged weights, SWA (R1)"),
        Line2D([], [], color=INK, lw=1.8, label="R1 mean")])
    save(fig, "fig_P2_h2_vs_published")


def fig_hospitals(d):
    sel = d[((d.hosp.isin([1, 2])) & (((d.exp == "W2") & (d.arm != "r13gao")) | (d.exp == "W3")))
            | (d.exp.isin(["L0", "L3"]))]
    arms = ["cmamae", "random13", "r13gao", "targeted"]
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    for hx in range(5):
        for j, a in enumerate(arms):
            v = sel[(sel.arm == a) & (sel.hosp == hx)].r1.values
            x = hx + (j - 1.5) * 0.19
            ax.scatter(x + np.linspace(-0.04, 0.04, len(v)), v, s=14, color=COL[a], edgecolor="white", lw=0.5, zorder=3)
            ax.plot([x - 0.08, x + 0.08], [v.mean()] * 2, color=INK, lw=1.6, zorder=4)
    ax.set_xticks(range(5))
    ax.set_xticklabels(["H0\n(train 2,3,4)", "H1\n(val. subset)", "H2\n(official test)", "H3\n(train 0,1,2)",
                        "H4\n(train 0,1,2)"], fontsize=8)
    ax.set_ylabel("Accuracy, SWA (%)"); ax.set_ylim(89.5, 96.5); ax.grid(axis="x", visible=False)
    ax.axhline(94.6, color=INK2, lw=0.8, ls=(0, (3, 3)), zorder=1)
    ax.text(0.5, 94.65, "ContriMix, published (H2 only)", fontsize=7, color=INK2, ha="center", va="bottom")
    legend(fig, arms, y=-0.02)
    save(fig, "fig_P2_five_hospitals")


def fig_pcam():
    pc = pd.read_csv(os.path.join(RES, "external", "pcam", "pcam_metrics.csv"))
    pc = pc[pc.kind == "swa"]
    order = [a for a in ["erm", "targeted", "r13gao", "random13", "cmamae"] if a in set(pc.arm)]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.3), sharey=True)
    for ax, col, title, xl in zip(axes, ("acc", "auc"), ("Accuracy (%)", "AUC (%)"), ((50, 80), (65, 92))):
        for y, a in enumerate(order):
            v = 100 * pc[pc.arm == a][col].values
            ax.scatter(v, y + np.linspace(-0.15, 0.15, len(v)), s=22, color=COL[a], edgecolor="white", lw=0.7, zorder=3)
            ax.plot([v.mean()] * 2, [y - 0.3, y + 0.3], color=INK, lw=1.8, zorder=4)
            ax.text(xl[1], y, f" {v.mean():.1f}", va="center", ha="left", fontsize=8)
        ax.set_xlim(*xl); ax.set_title(title, fontsize=9, loc="left"); ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(order))); axes[0].set_yticklabels([NAME[a] for a in order])
    save(fig, "fig_P2_pcam")


def h2_errors(d):
    """Per-arm confusion-based metrics on hospital 2 (SWA, threshold 0.5), always-wrong patches, slide accuracy."""
    rows, wrong = [], {}
    for f in sorted(glob.glob(os.path.join(RUNS, "*", "metrics.json"))):
        m = json.load(open(f)); e, a = m["exp"], m["arm"]
        if not (e == "W2" or (e == "W3" and a == "r13gao")):
            continue
        dirp = os.path.dirname(f)
        base = np.load(os.path.join(dirp, "preds_test.npz"))
        y, p = base["y"].astype(int), np.load(os.path.join(dirp, "preds_test_swa.npz"))["prob_swa"].astype(float)
        pr = (p > 0.5).astype(int)
        P, R, F1, _ = precision_recall_fscore_support(y, pr, average="binary")
        tn = ((pr == 0) & (y == 0)).sum(); fp = ((pr == 1) & (y == 0)).sum()
        rows.append(dict(run=m["run_id"], arm=a, seed=m["seed"], acc=100 * (pr == y).mean(), precision=100 * P,
                         recall=100 * R, f1=100 * F1, specificity=100 * tn / (tn + fp), auc=100 * roc_auc_score(y, p),
                         pos_rate=100 * pr.mean(), worst_slide=100 * m["worst_slide_acc_swa"]))
        wrong.setdefault(a, []).append(pr != y)
        slides = base["slide"]
    t = pd.DataFrame(rows)
    s = t.groupby("arm").agg(n=("acc", "size"), acc=("acc", "mean"), precision=("precision", "mean"),
                             recall=("recall", "mean"), f1=("f1", "mean"), specificity=("specificity", "mean"),
                             auc=("auc", "mean"), pos_rate=("pos_rate", "mean"), worst_slide=("worst_slide", "mean")).round(2)
    s.to_csv(os.path.join(TAB, "p2_h2_metrics.csv")); t.to_csv(os.path.join(TAB, "p2_h2_metrics_runs.csv"), index=False)
    print("## Hospital 2, SWA, threshold 0.5 (mean over seeds)\n"); print(s.to_markdown()); print()
    W = np.stack(wrong["cmamae"]); allw = W.all(0)
    print(f"CMA-MAE: {100 * allw.mean():.2f}% of patches wrong on all {len(W)} seeds; "
          f"{100 * y[allw].mean():.0f}% of those are tumour; per slide:",
          {int(k): round(100 * allw[slides == k].mean(), 1) for k in np.unique(slides)})
    T = np.stack(wrong["targeted"]).mean(0) >= 0.8
    print(f"Of those, wrong for targeted on >= 80% of seeds: {100 * T[allw].mean():.0f}%\n")
    return t


def fig_errors(d):
    sel = d[((d.hosp == 2) & (((d.exp == "W2") & (d.arm != "r13gao")) | (d.exp == "W3")))
            | (d.exp.isin(["L0", "L3"]))]
    pc = pd.read_csv(os.path.join(RES, "external", "pcam", "pcam_metrics.csv")); pc = pc[pc.kind == "swa"]
    arms = ["cmamae", "random13", "r13gao", "targeted", "erm"]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.7), gridspec_kw={"width_ratios": [1.3, 1]})
    ax = axes[0]
    cols = [0, 2, 3, 4, "PCam"]
    for j, a in enumerate(arms):
        ys = [sel[(sel.arm == a) & (sel.hosp == h)].pos.mean() for h in cols[:-1]] + [100 * pc[pc.arm == a].pos_rate.mean()]
        xs = np.arange(len(cols)) + (j - 2) * 0.12
        ax.scatter(xs, ys, s=24, color=COL[a], edgecolor="white", lw=0.7, zorder=3)
    ax.axhline(50, color=INK, lw=0.9, ls=(0, (3, 3))); ax.text(4.45, 50.6, "true rate 50%", fontsize=7, ha="right", color=INK2)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(["H0", "H2", "H3", "H4", "PCam"])
    ax.set_ylabel("Predicted tumour rate (%)"); ax.set_ylim(5, 56); ax.grid(axis="x", visible=False)
    ax.set_title("a) Every model under-predicts tumour on new data", fontsize=9, loc="left")
    ax = axes[1]
    h = h2_frame(d)
    for f in glob.glob(os.path.join(RUNS, "W2-cmamae-s10", "metrics.json")):
        slides = sorted(json.load(open(f))["slide_acc_swa"], key=int)
    for j, a in enumerate(["cmamae", "random13", "targeted"]):
        acc = []
        for r in h[h.arm == a].run:
            sa = json.load(open(os.path.join(RUNS, r, "metrics.json")))["slide_acc_swa"]
            acc.append([100 * sa[s] for s in slides])
        acc = np.mean(acc, 0)
        ax.scatter(acc, np.arange(len(slides)) + (j - 1) * 0.22, s=20, color=COL[a], edgecolor="white", lw=0.6, zorder=3)
    ax.set_yticks(range(len(slides))); ax.set_yticklabels([f"slide {s}" for s in slides], fontsize=7)
    ax.set_xlabel("Accuracy on hospital 2 slide (%, mean of seeds)"); ax.grid(axis="y", visible=False)
    ax.set_title("b) Errors concentrate on a few slides", fontsize=9, loc="left")
    legend(fig, arms, y=-0.04)
    fig.tight_layout()
    save(fig, "fig_P2_errors")


def costs():
    rows = []
    for f in glob.glob(os.path.join(RUNS, "*", "metrics.json")):
        m = json.load(open(f))
        rows.append(dict(exp=m["exp"], arm=m["arm"], minutes=m.get("minutes", np.nan),
                         search=m.get("search_minutes", 0.0), swa=m.get("swa_minutes", 0.0)))
    c = pd.DataFrame(rows)
    w = c[c.exp.isin(["W2", "W3"])].groupby("arm")[["minutes", "search", "swa"]].mean().round(1)
    w.to_csv(os.path.join(TAB, "p2_costs.csv"))
    print("## Cost per run (W2/W3, one Kaggle T4, minutes)\n"); print(w.to_markdown())
    print(f"\nAll runs in the repository: {len(c)} runs, {c.minutes.sum() / 60:.0f} GPU-hours "
          f"(by track: {c.groupby(c.exp.str[0]).minutes.sum().div(60).round(0).to_dict()})\n")


def main():
    os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)
    d = A.rows()
    fig_h2(d); fig_hospitals(d); fig_pcam(); fig_errors(d)
    h2_errors(d); costs()
    print("figures: fig_P2_h2_vs_published, fig_P2_five_hospitals, fig_P2_pcam, fig_P2_errors")


if __name__ == "__main__":
    main()
