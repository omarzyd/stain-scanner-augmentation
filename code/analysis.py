"""Analysis of all finished runs: tables, statistics and paper figures.

Usage (from paper/code):
    python merge_results.py     # pull the newest results from GitHub first
    python analysis.py          # writes paper/results/analysis/{RESULTS.md, tables/*.csv, figures/*.png|pdf}

Works on whatever runs have finished; every table states n (seeds) per method.
Sources:
- SciPy stats: friedmanchisquare, ttest_rel, wilcoxon, spearmanr, t.ppf (https://docs.scipy.org/doc/scipy/reference/stats.html)
- Holm step-down adjustment: Holm (1979); same formula as statsmodels multipletests(method="holm")   # GLUE
- Cluster (seed x slide) bootstrap: Field & Welsh (2007), resampling seeds and test slides         # GLUE
- matplotlib: https://matplotlib.org/stable/ (scatter, plot, imshow, axvline)
Published reference numbers (WILDS Camelyon17 OOD test, DenseNet-121 from scratch): see paper/EVIDENCE_REGISTER.md.
"""
import glob, json, os
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.abspath(os.path.join(HERE, "..", "results"))
CLONE = os.environ.get("ESM_RESULTS_CLONE", os.path.join(RES, "esm-runs"))     # override for local tests
OUT = os.environ.get("ESM_ANALYSIS_OUT", os.path.join(RES, "analysis"))
TAB, FIG = os.path.join(OUT, "tables"), os.path.join(OUT, "figures")
RNG = np.random.default_rng(2026)
NBOOT = 10000

# ---------------------------------------------------------------- names, groups, colours (fixed per entity)
NAME = {"cmamae": "CMA-MAE (ours)", "mapelites": "MAP-Elites", "random13": "Random 13-gene", "cmaes_hard": "CMA-ES",
        "ga": "GA", "de": "DE", "pso": "PSO", "abc": "ABC", "acor": "ACOR", "gwo": "GWO",
        "hedjitter": "H&E jitter", "erm": "ERM"}
NAME.update({"targeted": "Targeted stain jitter", "hedlight": "HED-light", "hedstrong": "HED-strong",
             "hedjitter": "Weak HED (invalid)", "cmamae_x0": "CMA-MAE, random start", "qdcover": "QD-Cover",
             "hard64": "Hardest 64", "rand64": "Random 64", "easy64": "Easiest 64",
             "r13_stain": "Stain genes only", "r13_nostain": "No stain genes", "r13_notone": "No tone genes",
             "r13_nooptics": "No optics genes", "r13_noacq": "No noise/JPEG genes"})
NAME.update({f"randk{k}": f"K = {k}" for k in (1, 4, 16, 64, 256)})
GROUP = {"cmamae": "ours", "cmamae_x0": "ours", "mapelites": "diverse", "random13": "diverse", "qdcover": "diverse",
         "hedjitter": "baseline", "erm": "baseline", "targeted": "baseline", "hedlight": "baseline",
         "hedstrong": "baseline"}
GROUP.update({a: "hardest" for a in ("cmaes_hard", "ga", "de", "pso", "abc", "acor", "gwo")})
CONTROLLED = {"randk1", "randk4", "randk16", "randk64", "randk256", "hard64", "rand64", "easy64",
              "r13_stain", "r13_nostain", "r13_notone", "r13_nooptics", "r13_noacq"}
GROUP.update({a: "controlled" for a in CONTROLLED})
INVALID = {"hedjitter"}            # mis-scaled sprint baseline (REVIEW_AND_PLAN_V3 §3.1): appendix only
GLABEL = {"ours": "CMA-MAE (regret-driven QD)", "diverse": "Diversity-driven (random, MAP-Elites, QD-Cover)",
          "hardest": "Hardest-only NIC search", "baseline": "Baselines (no 13-gene genome)",
          "controlled": "Controlled variants"}
GCOL = {"ours": "#257de0", "diverse": "#f47230", "hardest": "#00b894", "baseline": "#f2a600",
        "controlled": "#666666"}   # categorical slots 1-4 (+ secondary ink for controlled variants)
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
PUBLISHED = [("ERM (WILDS)", 70.3, 6.4), ("Targeted H&E jitter", 92.1, 3.1), ("CASA", 93.9, 1.6), ("ContriMix", 94.6, 1.2)]
REFLINES = [("ERM 70.3", 0.703), ("Targeted H&E 92.1", 0.921), ("ContriMix 94.6", 0.946)]

plt.rcParams.update({"font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "text.color": INK,
                     "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight"})


# ---------------------------------------------------------------- loading
def load_runs(folder):
    rows, preds, logs, pools = [], {}, {}, {}
    for p in sorted(glob.glob(os.path.join(CLONE, folder, "*", "metrics.json"))):
        d = os.path.dirname(p); m = json.load(open(p))
        if "test_acc" not in m:                                  # X-scan (analysis-only run)
            continue
        st, cv = m.get("arm_stats", {}), m.get("target_coverage") or {}
        exp = m["exp"]
        track = "F" if exp[:1] == "F" and exp[1:].isdigit() else {"B2": "B"}.get(exp, exp)
        rows.append(dict(run_id=m["run_id"], exp=exp, track=track, fold=int(exp[1:]) if track == "F" else -1,
                         arm=m["arm"], seed=m["seed"], test=m["test_acc"],
                         val=m["val_acc"], worst=m["worst_slide_acc"], auc=m["test_auc"], minutes=m["minutes"],
                         best_epoch=m["best_epoch"], budget=m["shared_cfg"]["budget"], pool=m.get("final_pool"),
                         coverage=st.get("coverage"), cov_aug=cv.get("cov_aug"), cov_clean=cv.get("cov_clean")))
        f = os.path.join(d, "preds_test.npz")
        if os.path.exists(f):
            z = np.load(f); preds[m["run_id"]] = ((z["prob"].astype(np.float32) > 0.5) == z["y"], z["slide"])
        logs[m["run_id"]] = [json.loads(l) for l in open(os.path.join(d, "log.jsonl"))]
        f = os.path.join(d, "pool_final.npy")
        if os.path.exists(f):
            pools[m["run_id"]] = np.load(f)
    return pd.DataFrame(rows), preds, logs, pools


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); adj = np.empty_like(p); run = 0.0
    for r, i in enumerate(o):
        run = max(run, (len(p) - r) * p[i]); adj[i] = min(1.0, run)
    return adj


def diversity(pool):
    """Mean pairwise Euclidean distance between pool genomes in the [0,1]^13 gene space, scaled to [0,1]."""
    if pool is None or len(pool) < 2:
        return np.nan
    d = np.sqrt(((pool[:, None, :] - pool[None, :, :]) ** 2).sum(-1))
    return d[np.triu_indices(len(pool), 1)].mean() / np.sqrt(pool.shape[1])


def slide_matrix(preds, runs, slides):
    """correct-count matrix (runs x slides) and patch counts per slide."""
    C = np.array([[preds[r][0][preds[r][1] == s].sum() for s in slides] for r in runs], float)
    N = np.array([(preds[runs[0]][1] == s).sum() for s in slides], float)
    return C, N


def boot_contrast(df, preds, exp, a, b):
    """Paired cluster bootstrap over seeds and test slides of acc(a) - acc(b). Returns mean, 95% CI, P(diff>0)."""
    xa = df[(df.exp == exp) & (df.arm == a)].set_index("seed").run_id
    xb = df[(df.exp == exp) & (df.arm == b)].set_index("seed").run_id
    seeds = sorted(set(xa.index) & set(xb.index))
    if len(seeds) < 2:
        return None
    ra = [xa[s] for s in seeds]; rb = [xb[s] for s in seeds]
    if not all(r in preds for r in ra + rb):
        return None
    slides = np.unique(preds[ra[0]][1])
    CA, N = slide_matrix(preds, ra, slides); CB, _ = slide_matrix(preds, rb, slides)
    k, m = len(seeds), len(slides)
    si = RNG.integers(0, k, (NBOOT, k)); li = RNG.integers(0, m, (NBOOT, m))
    den = N[li].sum(1) * k
    da = CA[si[:, :, None], li[:, None, :]].sum((1, 2)) / den
    db = CB[si[:, :, None], li[:, None, :]].sum((1, 2)) / den
    diff = da - db
    obs = CA.sum() / (N.sum() * k) - CB.sum() / (N.sum() * k)
    return dict(exp=exp, a=a, b=b, seeds=k, diff=obs, lo=np.percentile(diff, 2.5), hi=np.percentile(diff, 97.5),
                p_gt0=float((diff > 0).mean()))


def summary(df):
    g = df.groupby(["exp", "arm"]).agg(n=("test", "size"), test_mean=("test", "mean"), test_sd=("test", "std"),
                                       worst_mean=("worst", "mean"), auc_mean=("auc", "mean"), val_mean=("val", "mean"),
                                       minutes=("minutes", "mean")).reset_index()
    g["method"] = g.arm.map(NAME); g["group"] = g.arm.map(GROUP)
    return g.sort_values(["exp", "test_mean"], ascending=[True, False])


def ci95(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return (np.nan, np.nan)
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return (x.mean() - h, x.mean() + h)


# ---------------------------------------------------------------- figures
def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"))
    plt.close(fig)


def group_legend(ax, groups, loc="lower right"):
    h = [Line2D([], [], marker="o", ls="", ms=6, mfc=GCOL[g], mec="white", mew=0.8, label=GLABEL[g]) for g in groups]
    ax.legend(handles=h, loc=loc, fontsize=8, handletextpad=0.3)


def fig_dots(df, exp, name, xlim, refs=False):
    d = df[df.exp == exp]
    order = d.groupby("arm").test.mean().sort_values().index.tolist()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 0.34 * len(order) + 1.3), sharey=True,
                             gridspec_kw={"width_ratios": [1.25, 1]})
    for ax, col, title in zip(axes, ("test", "worst"), ("Test hospital accuracy", "Worst test slide accuracy")):
        for y, a in enumerate(order):
            v = d[d.arm == a][col].values
            jit = np.linspace(-0.14, 0.14, len(v)) if len(v) > 1 else [0]
            ax.scatter(v, y + np.asarray(jit), s=26, color=GCOL[GROUP[a]], edgecolor="white", linewidth=0.8, zorder=3)
            ax.plot([v.mean()] * 2, [y - 0.3, y + 0.3], color=INK, lw=2, solid_capstyle="round", zorder=4)
            if col == "test":
                ax.text(xlim[1], y, f" {v.mean() * 100:.1f}", va="center", ha="left", fontsize=8, color=INK)
        if refs and col == "test":
            for i, (lab, x) in enumerate(REFLINES):
                ax.axvline(x, color=INK2, lw=0.8, ls=(0, (3, 3)), zorder=1)
                ax.text(x, len(order) - 0.45 + 0.42 * (i % 2), lab, ha="center", va="bottom", fontsize=7, color=INK2,
                        bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
        ax.set_xlim(*xlim if col == "test" else (min(0.15, d.worst.min() - 0.05), 1.0))
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(order))); axes[0].set_yticklabels([NAME[a] for a in order])
    axes[0].set_ylim(-0.6, len(order) - 0.4 + (0.9 if refs else 0))
    groups = [g for g in ("ours", "diverse", "hardest", "baseline") if g in set(d.arm.map(GROUP))]
    fig.legend(handles=[Line2D([], [], marker="o", ls="", ms=6, mfc=GCOL[g], mec="white", mew=0.8, label=GLABEL[g])
                        for g in groups], loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2, fontsize=8,
               handletextpad=0.3, columnspacing=1.5)
    fig.text(0.5, -0.02 - 0.045 * ((len(groups) + 1) // 2) * 6 / fig.get_figheight(),
             "Dots: seeds. Bar: mean. Number: mean test accuracy (%).", fontsize=7, color=INK2, ha="center", va="top")
    save(fig, name)


def fig_curves(logs, df, exp, name):
    d = df[df.exp == exp]
    style = {"cmamae": ("ours", "-"), "random13": ("diverse", "-"), "hedjitter": ("baseline", "-"), "erm": ("baseline", "--"),
             "mapelites": ("diverse", "--")}
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    ends = []
    for a in [x for x in ("cmamae", "random13", "hedjitter", "erm") if x in set(d.arm)]:
        runs = d[d.arm == a].run_id
        curves = np.array([[r["val_acc_ema"] for r in logs[r]] for r in runs])
        g, ls = style[a]; ep = np.arange(curves.shape[1])
        for c in curves:
            ax.plot(ep, c, color=GCOL[g], lw=0.7, alpha=0.35, ls=ls)
        ax.plot(ep, curves.mean(0), color=GCOL[g], lw=2, ls=ls)
        ends.append([curves.mean(0)[-1], NAME[a]])
    ends.sort(reverse=True)                                    # GLUE: push end labels apart (min gap 0.03)
    for i in range(1, len(ends)):
        ends[i][0] = min(ends[i][0], ends[i - 1][0] - 0.03)
    for y, lab in ends:
        ax.text(4.08, y, lab, va="center", fontsize=8, color=INK)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Validation hospital accuracy (EMA)")
    ax.set_xticks(range(5)); ax.set_xlim(-0.1, 5.3)
    save(fig, name)


def fig_slides(df, exp, name):
    d = df[df.exp == exp]
    arms = d.groupby("arm").test.mean().sort_values(ascending=False).index.tolist()
    sl = sorted(json.load(open(glob.glob(os.path.join(CLONE, "results", d.run_id.iloc[0], "metrics.json"))[0]))["slide_acc"])
    M = np.zeros((len(arms), len(sl)))
    for i, a in enumerate(arms):
        accs = [json.load(open(os.path.join(CLONE, "results", r, "metrics.json")))["slide_acc"] for r in d[d.arm == a].run_id]
        M[i] = [np.mean([x[s] for x in accs]) for s in sl]
    cmap = LinearSegmentedColormap.from_list("blue", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
    fig, ax = plt.subplots(figsize=(0.5 * len(sl) + 1.8, 0.4 * len(arms) + 1.0))
    ax.imshow(M, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i in range(len(arms)):
        for j in range(len(sl)):
            ax.text(j, i, f"{M[i, j] * 100:.0f}", ha="center", va="center", fontsize=7,
                    color="white" if M[i, j] > 0.55 else INK)
    ax.set_xticks(range(len(sl))); ax.set_xticklabels(sl); ax.set_yticks(range(len(arms)))
    ax.set_yticklabels([NAME[a] for a in arms]); ax.set_xlabel("Test slide (hospital 2)"); ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Accuracy per test slide (%), mean over seeds", fontsize=9, loc="left")
    save(fig, name)


def fig_diversity(df, name):
    d = df[(df.exp == "B") & df["pool_div"].notna()]
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    for g in ("ours", "diverse", "hardest"):
        s = d[d.arm.map(GROUP) == g]
        ax.scatter(s["pool_div"], s.test, s=26, color=GCOL[g], edgecolor="white", linewidth=0.8, label=GLABEL[g], zorder=3)
    rho, p = stats.spearmanr(d["pool_div"], d.test)
    ax.set_xlabel("Diversity of the final augmentation pool\n(mean pairwise genome distance)")
    ax.set_ylabel("Test hospital accuracy")
    ax.set_title(f"Track B search methods (n = {len(d)} runs), Spearman ρ = {rho:.2f}", fontsize=9, loc="left")
    ax.legend(fontsize=7, loc="lower right")
    save(fig, name)
    return rho, p


def fig_budget(bud, name):
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    bud = bud.sort_values("b600")
    for y, r in enumerate(bud.itertuples()):
        ax.plot([r.b200, r.b600], [y, y], color=AXIS, lw=1.5, zorder=1)
        ax.scatter(r.b200, y, s=30, facecolor="white", edgecolor=INK2, linewidth=1.2, zorder=3)
        ax.scatter(r.b600, y, s=30, color=GCOL[GROUP[r.arm]], edgecolor="white", linewidth=0.8, zorder=3)
    ax.set_yticks(range(len(bud))); ax.set_yticklabels([NAME[a] for a in bud.arm]); ax.grid(axis="y", visible=False)
    ax.set_xlabel("Test hospital accuracy (mean of seeds 0-1)")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", ms=6, mfc="white", mec=INK2, label="budget 200"),
                       Line2D([], [], marker="o", ls="", ms=6, mfc=INK2, mec="white",
                              label="budget 600 (colour = method group)")],
              fontsize=7, loc="lower right")
    save(fig, name)


def dots(ax, j, v, color, horizontal=False):
    """Seed dots plus a mean bar at category position j."""
    jit = np.linspace(-0.12, 0.12, len(v)) if len(v) > 1 else np.zeros(len(v))
    if horizontal:
        ax.scatter(v, j + jit, s=24, color=color, edgecolor="white", linewidth=0.8, zorder=3)
        if len(v): ax.plot([v.mean()] * 2, [j - 0.28, j + 0.28], color=INK, lw=2, solid_capstyle="round", zorder=4)
    else:
        ax.scatter(j + jit, v, s=24, color=color, edgecolor="white", linewidth=0.8, zorder=3)
        if len(v): ax.plot([j - 0.28, j + 0.28], [v.mean()] * 2, color=INK, lw=2, solid_capstyle="round", zorder=4)


def fig_dose(full, name):
    """Diversity dose-response: frozen pools of K random genomes vs the full random sampler (Track B recipe)."""
    Ks = [1, 4, 16, 64, 256]
    cols = [f"randk{k}" for k in Ks] + ["random13"]
    d = full[((full.exp == "B2") & full.arm.isin(cols[:-1])) | ((full.exp == "B") & (full.arm == "random13"))]
    piv = d.pivot(index="seed", columns="arm", values="test").reindex(columns=cols)
    if piv.notna().sum().sum() == 0:
        return None
    fig, ax = plt.subplots(figsize=(4.8, 3.0))
    for j, c in enumerate(cols):
        dots(ax, j, piv[c].dropna().values, GCOL["diverse"])
    ax.plot(range(len(cols)), piv.mean().values, color=AXIS, lw=1.2, zorder=2)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels([str(k) for k in Ks] + ["all\n(≈2,300)"])
    ax.set_xlabel("Distinct transforms the model trains on (K)"); ax.set_ylabel("Test hospital accuracy")
    ax.grid(axis="x", visible=False)
    save(fig, name)
    comp = piv.dropna()
    page = stats.page_trend_test(comp.values) if len(comp) >= 2 else None
    return piv, page


def fig_hardness(full, name):
    arms = ["easy64", "rand64", "hard64"]
    d = full[(full.exp == "B2") & full.arm.isin(arms)]
    if not len(d):
        return None
    r13 = full[(full.exp == "B") & (full.arm == "random13")].test.mean()
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    for j, a in enumerate(arms):
        dots(ax, j, d[d.arm == a].test.values, [GCOL["diverse"], GCOL["diverse"], GCOL["hardest"]][j])
    ax.axhline(r13, color=INK2, lw=0.8, ls=(0, (3, 3)), zorder=1)
    ax.text(2.45, r13, " random 13-gene\n (all candidates)", va="center", fontsize=7, color=INK2)
    ax.set_xticks(range(3)); ax.set_xticklabels([NAME[a] for a in arms]); ax.set_xlim(-0.5, 3.2)
    ax.set_ylabel("Test hospital accuracy"); ax.grid(axis="x", visible=False)
    ax.set_title("Same 600 candidates and pool size; only the selection differs", fontsize=8, loc="left")
    save(fig, name)
    piv = d.pivot(index="seed", columns="arm", values="test")
    return piv


def gene_deltas(full, track_exp_pairs):
    """Paired (by seed) difference of each gene-group variant vs random13, per experiment (B2 vs B, or a fold)."""
    rows = []
    for var_exp, ref_exp, label in track_exp_pairs:
        ref = full[(full.exp == ref_exp) & (full.arm == "random13")].set_index("seed").test
        for a in ("r13_stain", "r13_nostain", "r13_notone", "r13_nooptics", "r13_noacq"):
            v = full[(full.exp == var_exp) & (full.arm == a)].set_index("seed").test
            s = sorted(set(v.index) & set(ref.index))
            if len(s) >= 2:
                dlt = v[s].values - ref[s].values
                lo, hi = ci95(dlt)
                rows.append(dict(where=label, arm=a, n=len(s), delta=dlt.mean(), lo=lo, hi=hi))
    return pd.DataFrame(rows)


def fig_genes(G, name):
    g = G[G["where"] == "official split (B)"]
    if not len(g):
        return
    g = g.sort_values("delta")
    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    for y, r in enumerate(g.itertuples()):
        ax.plot([r.lo, r.hi], [y, y], color=AXIS, lw=2, zorder=1)
        ax.scatter(r.delta, y, s=30, color=GCOL["diverse"], edgecolor="white", lw=0.8, zorder=3)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yticks(range(len(g))); ax.set_yticklabels([NAME[a] for a in g.arm]); ax.grid(axis="y", visible=False)
    ax.set_xlabel("Change in test accuracy vs all 13 genes (95% CI over seeds)")
    save(fig, name)


def scanner_folds(full_dir):
    """Which folds have a test scanner unseen in training, from the X-scan run (optics clusters), if available."""
    p = os.path.join(full_dir, "results", "X-scan-s0", "metrics.json")
    if not os.path.exists(p):
        return None, None
    sc = json.load(open(p))["scan"]
    cl = sc["clusters3_optics"]
    FOLDS = {0: (1, (2, 3, 4)), 1: (2, (0, 3, 4)), 2: (1, (0, 3, 4)), 3: (4, (0, 1, 2)), 4: (3, (0, 1, 2))}
    unseen = {t: cl[t] not in {cl[h] for h in FOLDS[t][1]} for t in FOLDS}
    return unseen, sc


def fig_folds(full, unseen, name):
    f = full[full.track == "F"]
    if not len(f):
        return None
    M = f.groupby(["fold", "arm"]).test.mean().unstack()
    order = M.mean().sort_values(ascending=False).index.tolist()
    M = M[order]
    cmap = LinearSegmentedColormap.from_list("blue", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
    fig, ax = plt.subplots(figsize=(0.75 * len(order) + 2.2, 0.45 * len(M) + 1.4))
    ax.imshow(M.values, cmap=cmap, vmin=0.5, vmax=1, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M.values[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v * 100:.0f}", ha="center", va="center", fontsize=7, color="white" if v > 0.75 else INK)
    ax.set_xticks(range(len(order))); ax.set_xticklabels([NAME[a] for a in order], rotation=35, ha="right")
    lab = [f"test hospital {t}" + (" (unseen scanner)" if unseen and unseen.get(t) else "") for t in M.index]
    ax.set_yticks(range(len(M))); ax.set_yticklabels(lab); ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Rotation folds: test accuracy (%), mean over seeds", fontsize=9, loc="left")
    save(fig, name)
    return M


def fig_coverage(full, name):
    d = full[full.cov_aug.notna() & (full.exp == "B2")]
    d = pd.concat([d, full[full.cov_aug.notna() & (full.exp == "B")]])
    if len(d) < 5:
        return None
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    for g in ("controlled", "baseline", "ours", "diverse", "hardest"):
        s = d[d.arm.map(GROUP) == g]
        if len(s):
            ax.scatter(s.cov_aug, s.test, s=24, color=GCOL[g], edgecolor="white", lw=0.8, label=GLABEL[g], zorder=3)
    rho, p = stats.spearmanr(d.cov_aug, d.test)
    ax.set_xlabel("Coverage of the unseen hospital's appearance\nby the augmented training data (k-NN, k = 5)")
    ax.set_ylabel("Test hospital accuracy")
    ax.set_title(f"Track B, n = {len(d)} runs, Spearman ρ = {rho:.2f}", fontsize=9, loc="left")
    ax.legend(fontsize=6.5, loc="lower right")
    save(fig, name)
    return rho, p, len(d)


def fig_w_epochs(logs, full, name):
    w = full[full.exp == "W"]
    if not len(w):
        return
    style = {"cmamae": ("ours", "-"), "random13": ("diverse", "-"), "targeted": ("baseline", "-"), "erm": ("baseline", "--")}
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    ends = []
    for a in [x for x in style if x in set(w.arm)]:
        curves = [[r.get("test_acc_epoch", np.nan) for r in logs[rid]] for rid in w[w.arm == a].run_id]
        L = max(len(c) for c in curves)
        C = np.array([c + [np.nan] * (L - len(c)) for c in curves], float)
        g, ls = style[a]
        col = INK2 if a == "erm" else GCOL[g]          # ERM and targeted share a group; keep them apart
        ax.plot(np.arange(L), np.nanmean(C, 0), color=col, lw=2, ls=ls, label=NAME[a])
        ends.append([np.nanmean(C, 0)[-1], NAME[a]])
    ends.sort(reverse=True)
    for i in range(1, len(ends)):
        ends[i][0] = min(ends[i][0], ends[i - 1][0] - 0.016)
    for y, lab in ends:
        ax.text(L - 1 + 0.2, y, lab, va="center", fontsize=8, color=INK)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Test hospital accuracy\n(logged, not used for selection)")
    ax.set_xlim(-0.2, L + 3.2)
    ax.set_xticks(range(0, L, 2))
    fig.legend(loc="lower center", ncol=4, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, -0.13))
    save(fig, name)


# ---------------------------------------------------------------- main
def md_table(df, cols, fmt):
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in df.itertuples(index=False):
        lines.append("| " + " | ".join(fmt[c](getattr(r, c)) if c in fmt else str(getattr(r, c)) for c in cols) + " |")
    return "\n".join(lines)


def main():
    os.makedirs(TAB, exist_ok=True); os.makedirs(FIG, exist_ok=True)
    full, preds, logs, pools = load_runs("results")
    full["pool_div"] = [diversity(pools.get(r)) for r in full.run_id]
    full.to_csv(os.path.join(TAB, "runs.csv"), index=False)
    # main view: B2's new main arms join Track B (same recipe and split); controlled variants and the invalid
    # sprint baseline are analysed separately
    df = full[~full.arm.isin(CONTROLLED | INVALID) & (full.track != "F")].copy()
    df.loc[df.exp == "B2", "exp"] = "B"
    S = summary(df); S.to_csv(os.path.join(TAB, "methods.csv"), index=False)
    pct = lambda x: f"{x * 100:.1f}"
    F = {"test_mean": pct, "test_sd": lambda x: "–" if pd.isna(x) else pct(x), "worst_mean": pct, "auc_mean": lambda x: f"{x:.3f}",
         "val_mean": pct, "minutes": lambda x: f"{x:.0f}"}
    cnt = full.groupby("track").size().to_dict()
    out = ["# Results (auto-generated by paper/code/analysis.py — do not edit by hand)", "",
           f"Runs found: Track B {cnt.get('B', 0)} (60 sprint + up to 90 B2), Track C {cnt.get('C', 0)}/18, "
           f"Track F {cnt.get('F', 0)}/120, Track W {cnt.get('W', 0)}/20. "
           "Accuracy in %, on the unseen test hospital (WILDS hospital 2 unless a fold says otherwise); "
           "model selected on the validation hospital.", "",
           "The sprint's 'H&E jitter' arm is excluded from the main tables: it was mis-implemented "
           "(REVIEW_AND_PLAN_V3 §3.1). Its numbers are listed in the appendix section at the end.", ""]
    for exp, title in (("B", "Track B (dev): ResNet-18 ImageNet, 30k-patch subset, 5 epochs"),
                       ("C", "Track C (sprint, non-official recipe): DenseNet-121 from scratch, full training set, 5 epochs"),
                       ("W", "Track W (official WILDS/Gao recipe): DenseNet-121 from scratch, 10 epochs, constant lr")):
        s = S[S.exp == exp]
        if not len(s):
            continue
        out += [f"## {title}", "", md_table(s, ["method", "n", "test_mean", "test_sd", "worst_mean", "auc_mean", "val_mean", "minutes"], F), ""]

    # ---- Track W (and C) vs published (non-inferiority margin 1 point vs ContriMix)
    c = df[df.exp == "C"]
    for trk, c_ in (("W", df[df.exp == "W"]), ("C", c)):
        if not len(c_):
            continue
        out += [f"### Track {trk} vs published WILDS results (OOD test accuracy, mean ± SD)"
                + (" — recipe differs from the published one; indicative only" if trk == "C" else ""), "",
                "| Method | Source | n | Test acc | 95% CI (seeds) |", "|---|---|---|---|---|"]
        for lab, m, sd in PUBLISHED:
            out.append(f"| {lab} | published | 10 | {m:.1f} ± {sd:.1f} | – |")
        for a in c_.groupby("arm").test.mean().sort_values(ascending=False).index:
            v = c_[c_.arm == a].test.values; lo, hi = ci95(v)
            ci = "–" if np.isnan(lo) else f"{lo * 100:.1f} – {hi * 100:.1f}"
            sd = f" ± {v.std(ddof=1) * 100:.1f}" if len(v) > 1 else ""
            out.append(f"| {NAME[a]} | this work | {len(v)} | {v.mean() * 100:.1f}{sd} | {ci} |")
        out += ["", "Non-inferiority to ContriMix (margin δ = 1 point) requires the lower 95% CI bound > 93.6.", ""]
    # ---- Track B: Friedman + pairwise tests vs CMA-MAE and vs random13
    b = df[df.exp == "B"]
    piv = b.pivot(index="seed", columns="arm", values="test")
    piv = piv.loc[:, piv.notna().all()]                          # arms with every seed finished
    if piv.shape[1] >= 3 and len(piv) >= 2:
        fr = stats.friedmanchisquare(*[piv[a].values for a in piv.columns])
        ranks = piv.rank(axis=1, ascending=False).mean().sort_values()
        out += ["## Statistics, Track B", "",
                f"Friedman test across {piv.shape[1]} methods ({len(piv)} seeds as blocks): "
                f"χ² = {fr.statistic:.2f}, p = {fr.pvalue:.2g}.", "",
                "Mean rank (1 = best): " + ", ".join(f"{NAME[a]} {r:.1f}" for a, r in ranks.items()), ""]
        for ref in ("cmamae", "random13"):
            rows = []
            for a in piv.columns:
                if a == ref:
                    continue
                dlt = piv[ref] - piv[a]
                tp = stats.ttest_rel(piv[ref], piv[a]).pvalue
                wp = stats.wilcoxon(piv[ref], piv[a]).pvalue if (dlt != 0).any() else 1.0
                rows.append(dict(vs=NAME[a], diff=dlt.mean(), wins=int((dlt > 0).sum()), t_p=tp, w_p=wp))
            R = pd.DataFrame(rows); R["t_p_holm"] = holm(R.t_p); R["w_p_holm"] = holm(R.w_p)
            R = R.sort_values("diff"); R.to_csv(os.path.join(TAB, f"pairwise_B_{ref}.csv"), index=False)
            out += [f"### {NAME[ref]} vs each method (paired by seed, Holm-adjusted over {len(R)} comparisons)", "",
                    md_table(R, ["vs", "diff", "wins", "t_p", "t_p_holm", "w_p_holm"],
                             {"diff": lambda x: f"{x * 100:+.1f}", "wins": lambda x: f"{x}/{len(piv)}",
                              "t_p": lambda x: f"{x:.3g}", "t_p_holm": lambda x: f"{x:.3g}", "w_p_holm": lambda x: f"{x:.3g}"}), ""]
        out += ["With 5 seeds the exact two-sided Wilcoxon test cannot go below p = 0.0625, so it is reported for "
                "completeness; the paired t-test and the cluster bootstrap below carry the inference.", ""]
        # group contrast: diverse/QD vs hardest-only
        gm = {g: piv[[a for a in piv.columns if GROUP[a] in gs]].mean(axis=1)
              for g, gs in (("diverse_qd", ("ours", "diverse")), ("hardest", ("hardest",)))}
        tg = stats.ttest_rel(gm["diverse_qd"], gm["hardest"])
        qd_names = ", ".join(NAME[a] for a in piv.columns if GROUP[a] in ("ours", "diverse"))
        out += ["### Diverse / quality-diversity vs hardest-only search (Track B)", "",
                f"Per-seed mean of {qd_names}: {gm['diverse_qd'].mean() * 100:.1f}; "
                f"of the 7 hardest-only NIC arms: {gm['hardest'].mean() * 100:.1f}; difference "
                f"{(gm['diverse_qd'] - gm['hardest']).mean() * 100:+.1f} points, wins "
                f"{int(((gm['diverse_qd'] - gm['hardest']) > 0).sum())}/{len(piv)}, paired t p = {tg.pvalue:.3g}.", ""]
        rho, p = fig_diversity(df, "fig_diversity_vs_accuracy")
        out += [f"Pool diversity vs test accuracy across Track B search runs: Spearman ρ = {rho:.2f} (p = {p:.2g}).", ""]

    # ---- cluster bootstrap contrasts (seeds x slides)
    contrasts = [("W", "random13", "targeted"), ("W", "random13", "erm"), ("W", "targeted", "erm"),
                 ("W", "cmamae", "random13"),
                 ("B", "cmamae", "random13"), ("B", "random13", "targeted"), ("B", "random13", "hedstrong"),
                 ("B", "qdcover", "random13"), ("B", "cmamae_x0", "random13"), ("B", "cmamae_x0", "cmamae"),
                 ("B", "mapelites", "cmaes_hard"), ("C", "cmamae", "random13"), ("C", "random13", "erm"),
                 ("C", "cmamae", "erm")]
    bs = [r for r in (boot_contrast(df, preds, *c_) for c_ in contrasts) if r]
    bs += [r for r in (boot_contrast(full, preds, "B2", x, y) for x, y in
                       (("hard64", "rand64"), ("easy64", "rand64"), ("randk256", "randk1"))) if r]
    if bs:
        Bt = pd.DataFrame(bs); Bt.to_csv(os.path.join(TAB, "bootstrap_contrasts.csv"), index=False)
        out += ["## Cluster bootstrap contrasts (resampling seeds and test slides, 10,000 draws)", "",
                "| Track | A | B | seeds | A − B (points) | 95% CI | P(A > B) |", "|---|---|---|---|---|---|---|"]
        for r in bs:
            out.append(f"| {r['exp']} | {NAME[r['a']]} | {NAME[r['b']]} | {r['seeds']} | {r['diff'] * 100:+.1f} | "
                       f"{r['lo'] * 100:+.1f} to {r['hi'] * 100:+.1f} | {r['p_gt0']:.3f} |")
        out.append("")

    # ---- budget ablation (old budget-200 runs kept in ablation_budget200/)
    ab, _, _, _ = load_runs("ablation_budget200")
    if len(ab):
        new = b[b.seed.isin([0, 1])].groupby("arm").test.mean()
        old = ab.groupby("arm").test.mean()
        bud = pd.DataFrame({"arm": old.index, "b200": old.values, "b600": new.reindex(old.index).values}).dropna()
        bud.to_csv(os.path.join(TAB, "budget_ablation.csv"), index=False)
        fig_budget(bud, "fig_budget_ablation")
        out += ["## Search budget 200 vs 600 evaluations per update (Track B, seeds 0-1)", "",
                md_table(bud.assign(method=bud.arm.map(NAME), d=bud.b600 - bud.b200).sort_values("d"),
                         ["method", "b200", "b600", "d"], {"b200": pct, "b600": pct, "d": lambda x: f"{x * 100:+.1f}"}),
                f"\nMean change: {(bud.b600 - bud.b200).mean() * 100:+.1f} points.", ""]

    # ---- archive coverage of the QD arms
    q = df[df.arm.isin(["cmamae", "mapelites"])].groupby(["exp", "arm"]).agg(cov=("coverage", "mean"), pool=("pool", "mean"))
    if len(q):
        out += ["## Archive coverage at the end of training (share of the 16×16 map filled)", ""]
        out += [f"- Track {e}, {NAME[a]}: coverage {r["cov"] * 100:.0f}%, pool {r["pool"]:.0f} elites" for (e, a), r in q.iterrows()]
        out.append("")

    # ---- v3 mechanism experiments (Track B recipe): diversity dose, hardness at fixed size, gene groups
    dose = fig_dose(full, "fig_B2_diversity_dose")
    if dose is not None:
        piv, page = dose
        out += ["## Diversity dose-response (frozen pools of K random genomes; Track B recipe)", "",
                "| K | " + " | ".join(c.replace("randk", "") if c != "random13" else "all (random 13-gene)" for c in piv.columns) + " |",
                "|---|" + "---|" * piv.shape[1],
                "| mean test acc | " + " | ".join("–" if np.isnan(v) else f"{v * 100:.1f}" for v in piv.mean().values) + " |",
                "| seeds | " + " | ".join(str(int(n)) for n in piv.notna().sum().values) + " |", ""]
        if page is not None:
            out += [f"Page's trend test (accuracy increases with K; {len(piv.dropna())} complete seeds): "
                    f"L = {page.statistic:.1f}, p = {page.pvalue:.3g}.", ""]
    hard = fig_hardness(full, "fig_B2_hardness")
    if hard is not None:
        out += ["## Hardness at a fixed pool size (64 genomes from the same 600 candidates per update)", ""]
        for a in ("hard64", "easy64"):
            if a in hard and "rand64" in hard:
                pr = hard[[a, "rand64"]].dropna()
                if len(pr) >= 2:
                    dl = pr[a] - pr["rand64"]
                    out.append(f"- {NAME[a]} − Random 64: {dl.mean() * 100:+.1f} points, wins {int((dl > 0).sum())}/{len(pr)}, "
                               f"paired t p = {stats.ttest_rel(pr[a], pr['rand64']).pvalue:.3g}")
        out.append("")
    G = gene_deltas(full, [("B2", "B", "official split (B)")] + [(f"F{t}", f"F{t}", f"fold {t}") for t in range(5)])
    if len(G):
        G.to_csv(os.path.join(TAB, "gene_groups.csv"), index=False)
        fig_genes(G, "fig_B2_gene_groups")
        out += ["## Gene groups: change vs all 13 genes (paired by seed)", "",
                md_table(G.assign(method=G.arm.map(NAME)), ["where", "method", "n", "delta", "lo", "hi"],
                         {"delta": lambda x: f"{x * 100:+.1f}", "lo": lambda x: f"{x * 100:+.1f}",
                          "hi": lambda x: f"{x * 100:+.1f}"}), ""]

    # ---- rotation folds and scanner fingerprints
    unseen, scan = scanner_folds(CLONE)
    if scan is not None:
        out += ["## X-scan: per-hospital acquisition fingerprints", "",
                "Clusters (k = 3) on optics features (sharpness, grey std, noise, blockiness): "
                f"{scan['clusters3_optics']}; on all features: {scan['clusters3_all']} (hospitals 0–4).",
                "Folds whose test scanner is unseen in training (optics clusters): "
                + ", ".join(str(t) for t, u in unseen.items() if u) + ".", ""]
    M = fig_folds(full, unseen, "fig_F_folds")
    if M is not None:
        f = full[full.track == "F"]
        T = M.T.copy(); T.columns = [f"f{t}" for t in M.index]
        T["mean"] = M.mean(); T["method"] = [NAME[a] for a in T.index]
        pfmt = lambda v: "–" if pd.isna(v) else f"{v * 100:.1f}"
        out += ["## Rotation folds (each hospital held out; Track B recipe; 3 seeds; columns fN = test hospital N)", "",
                md_table(T.reset_index(drop=True), ["method"] + [f"f{t}" for t in M.index] + ["mean"],
                         {**{f"f{t}": pfmt for t in M.index}, "mean": pfmt}), ""]
        pf = f.pivot_table(index=["fold", "seed"], columns="arm", values="test")
        pf = pf.loc[:, pf.notna().all()]
        if pf.shape[1] >= 3 and len(pf) >= 3:
            fr = stats.friedmanchisquare(*[pf[a].values for a in pf.columns])
            rk = pf.rank(axis=1, ascending=False).mean().sort_values()
            out += [f"Friedman over {len(pf)} fold × seed blocks and {pf.shape[1]} methods: χ² = {fr.statistic:.1f}, "
                    f"p = {fr.pvalue:.2g}. Mean rank: " + ", ".join(f"{NAME[a]} {r:.1f}" for a, r in rk.items()), ""]

    # ---- coverage of the unseen hospital's appearance (mechanism)
    cv = fig_coverage(full, "fig_coverage_vs_accuracy")
    if cv is not None:
        out += [f"## Mechanism: coverage of the unseen hospital's appearance\n\nTrack B runs with the metric (n = {cv[2]}): "
                f"Spearman ρ(coverage, accuracy) = {cv[0]:.2f} (p = {cv[1]:.2g}).", ""]
        for trk in ("F", "W"):
            d = full[(full.track == trk) & full.cov_aug.notna()]
            if len(d) >= 5:
                r_, p_ = stats.spearmanr(d.cov_aug, d.test)
                out.append(f"- Track {trk} (n = {len(d)}): ρ = {r_:.2f} (p = {p_:.2g})")
        out.append("")

    # ---- appendix: the invalid sprint baseline
    inv = full[full.arm.isin(INVALID)].groupby("exp").test.agg(["size", "mean", "std"])
    if len(inv):
        out += ["## Appendix: sprint 'H&E jitter' arm (invalid baseline, kept for the record)", ""]
        out += [f"- Track {e}: n = {int(r['size'])}, test {r['mean'] * 100:.1f} ± {r['std'] * 100:.1f}" for e, r in inv.iterrows()]
        out.append("")

    # ---- figures
    if len(b):
        fig_dots(df, "B", "fig_trackB_methods", (0.6, 1.0))
    if len(c):
        fig_dots(df, "C", "fig_trackC_methods", (0.45, 1.0), refs=True)
        fig_curves(logs, df, "C", "fig_trackC_val_curves")
        fig_slides(df, "C", "fig_trackC_slides")
    if len(df[df.exp == "W"]):
        fig_dots(df, "W", "fig_trackW_methods", (0.45, 1.0), refs=True)
        fig_slides(df, "W", "fig_trackW_slides")
        fig_w_epochs(logs, full, "fig_trackW_test_by_epoch")
    out += ["## Figures", ""] + [f"- `figures/{os.path.basename(f)}`" for f in sorted(glob.glob(os.path.join(FIG, "*.png")))]
    open(os.path.join(OUT, "RESULTS.md"), "w", encoding="utf-8").write("\n".join(out) + "\n")
    print("wrote", os.path.join(OUT, "RESULTS.md"))


if __name__ == "__main__":
    main()
