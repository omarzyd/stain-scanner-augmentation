"""Builds every table, figure and in-text number of the IEEE paper in ../ieee/ from the result files.
v6 (4 Dec 2026): also the explainability figures, Table I (results at a glance) and the XAI table, from
../results/xai/ (written by xai.py; set XAI_DIR to test on another output folder).

Usage (from paper/code, after merge_results.py, analysis.py and pcam_eval.py):  python paper_assets.py
Reads:  ../results/esm-runs/results/*/{metrics.json, log.jsonl, preds_test.npz, preds_test_swa.npz, pool_final.npy}
        ../results/analysis/tables/*.csv and ../results/analysis/RESULTS.md (both written by analysis.py)
        ../results/external/pcam/pcam_metrics.csv (pcam_eval.py); PCam test patches (example figure only)
Writes: ../ieee/generated/numbers.tex  every result quoted in the text, used as \\res{key}
        ../ieee/generated/tab_*.tex    table bodies (captions and labels live in the section files)
        ../ieee/figures/fig_*.pdf      vector figures at IEEE column / page width (+ .png previews)
Sources: SciPy stats docs (ttest_rel, ttest_1samp, ttest_ind_from_stats, t, f); scikit-learn metrics docs;
matplotlib docs (patches, annotate, scatter, imshow); h5py quick start. analysis.py (names, groups, cluster
bootstrap) and analysis_w3.py (per-hospital rows, paired tests) are reused unchanged; esm_core.apply_genome
renders the example figure. The rest of this file is formatting glue.                                    # GLUE
"""
import glob, json, os, re, sys
import numpy as np, pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Rectangle
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analysis_w3 as A                      # noqa: E402  (per-hospital rows, paired tests, ContriMix constants)
import analysis as AN                        # noqa: E402  (names, groups, colours, cluster bootstrap)

RES = os.path.abspath(os.path.join(HERE, "..", "results"))
RUNS = os.path.join(RES, "esm-runs", "results")
TAB = os.path.join(RES, "analysis", "tables")
PCAM = os.path.join(RES, "external", "pcam")
PAPER = os.path.abspath(os.path.join(HERE, "..", "ieee"))
GEN, FIGD = os.path.join(PAPER, "generated"), os.path.join(PAPER, "figures")

# ---------------------------------------------------------------- style (IEEE: Times, 8 pt, 3.5 in / 7.16 in)
COLW, TEXTW = 3.5, 7.16
INK, INK2, GRID, AXIS = "#191919", "#555555", "#e6e6e6", "#bdbdbd"
# v5 palette, checked with the dataviz validator (CVD separation, lightness, contrast on white: all pass)
COL = {"cmamae": "#3F93D6", "random13": "#0B5CAD", "r13gao": "#14866A", "targeted": "#C47A00", "erm": "#8C8C8C"}
HARDC, PUBC, LIGHTC, BAND = "#C9461E", "#4D4D4D", "#BDBDBD", "#EAF2FB"
MRK = {"cmamae": "s", "random13": "o", "r13gao": "D", "targeted": "^", "erm": "v"}
NAME = {"cmamae": "Searched genome, CMA-MAE (ours)", "random13": "Sampled genome (ours)",
        "r13gao": "Union: genome + stain jitter", "targeted": "Targeted stain jitter", "erm": "ERM (no augmentation)"}
SNAME = {"cmamae": "Searched genome", "random13": "Sampled genome", "r13gao": "Union",
         "targeted": "Stain jitter", "erm": "ERM"}
TNAME = {"cmamae": "Searched genome (CMA-MAE)", "random13": "Sampled genome",
         "r13gao": "Union (genome + jitter)", "targeted": "Targeted jitter (our port)", "erm": "ERM"}
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
    "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True, "text.color": INK,
    "legend.frameon": False, "savefig.dpi": 600, "savefig.bbox": "tight", "savefig.pad_inches": 0.015})

# ---------------------------------------------------------------- formatting
NUM = {}
PLUS, MINUS = "\\ensuremath{+}", "\\ensuremath{-}"   # signs that work in text and math mode


def put(key, val):
    assert re.fullmatch(r"[A-Za-z0-9]+", key), key
    assert key not in NUM, f"duplicate key {key}"
    NUM[key] = val


def f(x, nd=2):
    return f"{x:.{nd}f}"


def NUM_f(key):
    """A stored plain number back as float (for differences of already-rounded values)."""
    return float(NUM[key])


def sg(x, nd=2):
    """Signed number with a typographic minus (text mode)."""
    v = round(float(x), nd)
    if v == 0:
        return f"{0:.{nd}f}"
    return ("\\ensuremath{+}" if v > 0 else "\\ensuremath{-}") + f"{abs(v):.{nd}f}"


def pv(p):
    """p-value: scientific below 0.001, three decimals below 0.1, else two."""
    if p < 1e-3:
        m, e = f"{p:.1e}".split("e")
        return f"\\ensuremath{{{m}\\times10^{{{int(e)}}}}}"
    return f"{p:.3f}" if p < 0.1 else f"{p:.2f}"


def pm(s, nd=2):
    s = pd.Series(s).dropna()
    return f"{s.mean():.{nd}f}\\ensuremath{{\\,\\pm\\,}}{s.std(ddof=1):.{nd}f}"


def write(name, text):
    with open(os.path.join(GEN, name), "w", encoding="utf-8") as fh:
        fh.write("% generated by paper/code/paper_assets.py -- do not edit by hand\n" + text)


def tabular(spec, head, rows, mids=()):
    """booktabs tabular; head and rows are lists of cell strings; a midrule goes before each row index in mids."""
    out = [f"\\begin{{tabular}}{{{spec}}}", "\\toprule", " & ".join(head) + " \\\\", "\\midrule"]
    for i, r in enumerate(rows):
        if i in mids:
            out.append("\\midrule")
        out.append(" & ".join(r) + " \\\\")
    out += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(out)


def save(fig, name):
    fig.savefig(os.path.join(FIGD, f"{name}.pdf"))
    fig.savefig(os.path.join(FIGD, f"{name}.png"), dpi=200)
    plt.close(fig)


def metrics(run):
    return json.load(open(os.path.join(RUNS, run, "metrics.json")))


def grab(pat, text):
    m = re.search(pat, text)
    assert m, f"pattern not found in RESULTS.md: {pat}"
    return m.groups()


# ================================================================= data
d = A.rows()
runs = pd.read_csv(os.path.join(TAB, "runs.csv"))
meth = pd.read_csv(os.path.join(TAB, "methods.csv"))
res_md = open(os.path.join(RES, "analysis", "RESULTS.md"), encoding="utf-8").read()
pc = pd.read_csv(os.path.join(PCAM, "pcam_metrics.csv"))
pc[["acc", "auc", "pos_rate", "sensitivity", "specificity"]] *= 100
ALLM = {os.path.basename(os.path.dirname(p)): json.load(open(p)) for p in glob.glob(os.path.join(RUNS, "*", "metrics.json"))}


def build_numbers():
    # ------------------------------------------------------------ run record
    put("NRuns", f"{len(ALLM)}")
    put("GPUh", f"{sum(m.get('minutes') or 0 for m in ALLM.values()) / 60:.0f}")
    m0 = metrics("W2-cmamae-s10")
    z = np.load(os.path.join(RUNS, "W2-cmamae-s10", "preds_test.npz"))
    put("NTest", f"{len(z['y']):,}"); put("NTestSlides", f"{len(np.unique(z['slide']))}")
    put("SWAsteps", f"{m0['swa_updates']:,}")

    # ------------------------------------------------------------ hospital 2 (W2 + W3 union), R0 / R1
    h2 = d[(d.hosp == 2) & ((d.exp == "W2") | ((d.exp == "W3") & (d.arm == "r13gao")))]
    r1 = h2.pivot_table(index="seed", columns="arm", values="r1")
    r0 = h2.pivot_table(index="seed", columns="arm", values="r0")
    pos = h2.pivot_table(index="seed", columns="arm", values="pos")
    key = {"cmamae": "CM", "random13": "RT", "r13gao": "UN", "targeted": "TG", "erm": "ERM"}
    for a, k in key.items():
        put(f"{k}hTwo", f(r1[a].mean())); put(f"{k}hTwoSD", f(r1[a].std(ddof=1)))
        put(f"{k}hTwoRzero", f(r0[a].mean())); put(f"{k}hTwoRzeroSD", f(r0[a].std(ddof=1)))
        put(f"{k}N", f"{r1[a].notna().sum()}")
    put("CMmin", f(r1.cmamae.min())); put("CMmax", f(r1.cmamae.max()))
    put("CMRzeroMin", f(r0.cmamae.min(), 1)); put("CMRzeroMax", f(r0.cmamae.max(), 1))
    put("RTRzeroMin", f(r0.random13.min(), 1)); put("RTRzeroMax", f(r0.random13.max(), 1))
    put("ERMdiff", f(r1.cmamae.mean() - r1.erm.mean(), 1))

    # H1: Welch non-inferiority against ContriMix's published mean/SD/n (margin 1 point)
    x = r1.cmamae.dropna(); m, s, k = x.mean(), x.std(ddof=1), len(x)
    v1, v2 = s ** 2 / k, A.CM_SD ** 2 / A.CM_N
    se = np.sqrt(v1 + v2); dfw = (v1 + v2) ** 2 / (v1 ** 2 / (k - 1) + v2 ** 2 / (A.CM_N - 1))
    diff = m - A.CM_MEAN; h = stats.t.ppf(0.95, dfw) * se
    put("HoneDiff", sg(diff)); put("HoneLo", sg(diff - h)); put("HoneHi", sg(diff + h))
    put("HoneP", pv(stats.t.sf((diff + A.DELTA) / se, dfw)))
    put("HoneSupP", pv(stats.ttest_ind_from_stats(m, s, k, A.CM_MEAN, A.CM_SD, A.CM_N, equal_var=False).pvalue))
    F = A.CM_SD ** 2 / s ** 2
    put("VarF", f(F, 1)); put("VarP", pv(stats.f.sf(F, A.CM_N - 1, k - 1)))
    put("SDratio", f(A.CM_SD / s, 1))
    put("NaboveCM", f"{int((x > A.CM_MEAN).sum())}")
    # the same Welch tests for the sampled genome (not pre-registered for this arm; reported as secondary)
    x = r1.random13.dropna(); m, s, k = x.mean(), x.std(ddof=1), len(x)
    v1, v2 = s ** 2 / k, A.CM_SD ** 2 / A.CM_N
    se = np.sqrt(v1 + v2); dfw = (v1 + v2) ** 2 / (v1 ** 2 / (k - 1) + v2 ** 2 / (A.CM_N - 1))
    diff = m - A.CM_MEAN; h = stats.t.ppf(0.95, dfw) * se
    put("RTnonDiff", sg(diff)); put("RTnonLo", sg(diff - h)); put("RTnonHi", sg(diff + h))
    put("RTnonP", pv(stats.t.sf((diff + A.DELTA) / se, dfw)))
    put("RTsupP", pv(stats.ttest_ind_from_stats(m, s, k, A.CM_MEAN, A.CM_SD, A.CM_N, equal_var=False).pvalue))
    put("RTSDratio", f(A.CM_SD / s, 1)); put("RTmin", f(x.min())); put("RTmax", f(x.max()))
    put("NaboveRT", f"{int((x > A.CM_MEAN).sum())}")
    put("NaboveCL", f"{int((x > 95.0).sum())}")             # seeds above Connect Later's leaderboard mean
    # H2: CMA-MAE vs targeted, paired by seed
    n2, d2, p2, w2 = A.paired(r1.cmamae, r1.targeted)
    t2 = stats.ttest_rel(r1.cmamae.dropna(), r1.targeted.dropna()).statistic
    put("HtwoDiff", sg(d2)); put("HtwoP", pv(p2)); put("HtwoWins", f"{w2}"); put("HtwoT", f(t2, 1))
    # H3: SWA gain larger for CMA-MAE than for targeted
    gain = r1 - r0
    n3, d3, p3, _ = A.paired(gain.cmamae, gain.targeted, "greater")
    put("GainCM", sg(gain.cmamae.mean())); put("GainTG", sg(gain.targeted.mean()))
    put("GainRT", sg(gain.random13.mean())); put("GainERM", sg(gain.erm.mean()))
    put("HthreeP", pv(p3))
    # H4: tumour-rate bias
    bias = (pos - 50).abs()
    _, _, p4, _ = A.paired(bias.cmamae, bias.targeted)
    put("BiasCM", f(bias.cmamae.mean())); put("BiasTG", f(bias.targeted.mean())); put("HfourP", pv(p4))
    put("PosTG", f(pos.targeted.mean(), 1)); put("PosCM", f(pos.cmamae.mean(), 1))
    put("PosTGP", pv(stats.ttest_1samp(pos.targeted.dropna(), 50, alternative="less").pvalue))
    # secondary: search vs no search, random genome vs targeted, union
    for b, kk in (("random13", "CMvRT"), ("r13gao", "CMvUN")):
        n_, dd, pp, ww = A.paired(r1.cmamae, r1[b]); put(f"{kk}", sg(dd)); put(f"{kk}P", pv(pp))
    n_, dd, pp, ww = A.paired(r1.random13, r1.targeted); put("RTvTG", sg(dd)); put("RTvTGP", pv(pp))
    put("RTvTGW", f"{ww}")
    n_, dd, pp, ww = A.paired(r1.r13gao, r1.targeted); put("UNvTGhTwo", sg(dd)); put("UNvTGhTwoP", pv(pp))
    n_, dd, pp, ww = A.paired(r1.r13gao, r1.random13); put("UNvRThTwo", sg(dd)); put("UNvRThTwoP", pv(pp))

    # cluster bootstrap (seeds x test slides) on the SWA predictions
    w2runs = h2[h2.exp == "W2"][["run", "arm", "seed"]].rename(columns={"run": "run_id"}).assign(exp="W2")
    preds = {}
    for r in w2runs.run_id:
        z = np.load(os.path.join(RUNS, r, "preds_test.npz"))
        p = np.load(os.path.join(RUNS, r, "preds_test_swa.npz"))["prob_swa"].astype(np.float32)
        preds[r] = ((p > 0.5) == z["y"], z["slide"])
    b1 = AN.boot_contrast(w2runs, preds, "W2", "cmamae", "targeted")
    put("BootTGd", sg(100 * b1["diff"])); put("BootTGlo", sg(100 * b1["lo"])); put("BootTGhi", sg(100 * b1["hi"]))
    put("BootTGp", f(1 - b1["p_gt0"], 3))
    b2 = AN.boot_contrast(w2runs, preds, "W2", "cmamae", "random13")
    put("BootRTlo", sg(100 * b2["lo"])); put("BootRThi", sg(100 * b2["hi"]))

    # standard read-out pooled over W (seeds 0-4) and W2 (seeds 10-19)
    w = runs[runs.exp == "W"]
    for a, kk in key.items():
        if a == "r13gao":
            continue
        v = pd.concat([100 * w[w.arm == a].test, r0[a].dropna()])
        put(f"{kk}pool", pm(v)); put(f"{kk}poolN", f"{len(v)}")

    # predictions on hospital 2: always-wrong patches, ensembles, best threshold (diagnostics on test labels)
    P = {}
    for r in h2.run:
        z = np.load(os.path.join(RUNS, r, "preds_test.npz"))
        P[r] = (z["y"].astype(int), np.load(os.path.join(RUNS, r, "preds_test_swa.npz"))["prob_swa"].astype(np.float32),
                z["slide"])
    arm_of = h2.set_index("run").arm
    Y = next(iter(P.values()))[0]

    def best_thr(y, p):
        o = np.argsort(p, kind="stable"); ys, ps = y[o], p[o]; n = len(y)
        neg = np.r_[0, np.cumsum(1 - ys)]; posc = np.r_[0, np.cumsum(ys)]
        acc = (neg + ys.sum() - posc) / n
        valid = np.r_[True, ps[1:] != ps[:-1], True]
        return acc[valid].max()

    wrong, ens, thr = {}, {}, {}
    for a in ("cmamae", "random13", "targeted", "r13gao"):
        rs = [r for r in h2.run if arm_of[r] == a]
        wrong[a] = np.stack([(P[r][1] > 0.5) != P[r][0] for r in rs])
        ens[a] = 100 * (((np.mean([P[r][1] for r in rs], 0)) > 0.5) == Y).mean()
        thr[a] = 100 * np.mean([best_thr(P[r][0], P[r][1]) for r in rs])
    allw = wrong["cmamae"].all(0)
    put("HardCore", f(100 * allw.mean())); put("HardCoreTumour", f"{100 * Y[allw].mean():.0f}")
    put("HardCoreTG", f"{100 * (wrong['targeted'].mean(0) >= 0.8)[allw].mean():.0f}")
    put("EnsCM", f(ens["cmamae"])); put("EnsRT", f(ens["random13"])); put("EnsTG", f(ens["targeted"]))
    put("ThrCM", f(thr["cmamae"])); put("ThrTG", f(thr["targeted"])); put("ThrRT", f(thr["random13"]))

    # hospital 2 slide accuracy (R1, mean over seeds)
    sl = {}
    for a in ("cmamae", "random13", "targeted"):
        rs = [r for r in h2.run if arm_of[r] == a]
        sl[a] = pd.DataFrame([{int(k): 100 * v for k, v in metrics(r)["slide_acc_swa"].items()} for r in rs]).mean()
    gapsl = (sl["cmamae"] - sl["targeted"]).sort_values(ascending=False)
    put("SlideGapIDs", ", ".join(str(i) for i in sorted(gapsl.index[:3])))
    put("SlideGapSum", f"{100 * gapsl.iloc[:3].clip(lower=0).sum() / gapsl.clip(lower=0).sum():.0f}")
    worst = sl["cmamae"].sort_values()
    put("SlideWorstIDs", ", ".join(str(i) for i in sorted(worst.index[:3])))
    put("WorstSlideCM", f(sl["cmamae"].min(), 1)); put("WorstSlideTG", f(sl["targeted"].min(), 1))

    # per-epoch instability of the single checkpoint (Track W logs test accuracy each epoch, analysis only)
    sds, drops = {}, {}
    for r, a in runs[(runs.exp == "W") & (runs.arm != "erm")][["run_id", "arm"]].itertuples(index=False):
        L = [json.loads(l) for l in open(os.path.join(RUNS, r, "log.jsonl"))]
        t = np.array([100 * e["test_acc_epoch"] for e in L if "test_acc_epoch" in e])
        sds.setdefault(a, []).append(t[5:10].std(ddof=1)); drops[r] = (np.max(t[5:9] - t[6:10]), t)
    arm_sd = {a: np.mean(v) for a, v in sds.items()}                         # mean SD over epochs 5-9, per arm
    put("EpochSDlo", f(min(arm_sd.values()), 1)); put("EpochSDhi", f(max(arm_sd.values()), 1))
    rmax = max(drops, key=lambda r: drops[r][0]); t = drops[rmax][1]; i = int(np.argmax(t[5:9] - t[6:10])) + 5
    put("EpochDropFrom", f(t[i], 1)); put("EpochDropTo", f(t[i + 1], 1)); put("EpochDropRun", rmax)
    sw_, rg_ = [], []                                  # the sampled genome only (Fig. 5a): epochs 5 to 9
    for r in runs[(runs.exp == "W") & (runs.arm == "random13")].run_id:
        L = [json.loads(l) for l in open(os.path.join(RUNS, r, "log.jsonl"))]
        t = np.array([100 * e["test_acc_epoch"] for e in L if "test_acc_epoch" in e])
        sw_.append(np.abs(np.diff(t[5:10])).max()); rg_.append(t[5:10].max() - t[5:10].min())
    put("RTepochJump", f(max(sw_), 1)); put("RTepochRange", f(np.mean(rg_), 1))

    # ------------------------------------------------------------ hospital 1 (validation hospital; SWA needs no selection)
    h1 = d[(d.hosp == 1) & ((d.exp == "W2") | ((d.exp == "W3") & (d.arm == "r13gao")))]
    p1 = h1.pivot_table(index="seed", columns="arm", values="r1")
    for b, kk in (("cmamae", "CMvTGhOne"), ("random13", "RTvTGhOne")):
        n_, dd, pp, ww = A.paired(p1[b], p1.targeted); put(kk, sg(dd)); put(kk + "P", pv(pp))
    ep = {}
    for r, a, s_ in h1[h1.exp == "W2"][["run", "arm", "seed"]].itertuples(index=False):
        L = [json.loads(l) for l in open(os.path.join(RUNS, r, "log.jsonl"))]
        ep[(a, s_)] = 100 * np.mean([e["val_acc_ema"] for e in L if 5 <= e["epoch"] <= 9])
    epm = pd.Series(ep).unstack(0)
    gains = (p1[epm.columns] - epm)
    aug = [a for a in ("cmamae", "random13", "targeted")]
    put("HoneSWAlo", f(gains[aug].mean().min(), 1)); put("HoneSWAhi", f(gains[aug].mean().max(), 1))
    put("HoneSWAp", pv(max(stats.ttest_rel(p1[a], epm[a]).pvalue for a in aug)))

    # ------------------------------------------------------------ five hospitals (round 3)
    sel = d[((d.hosp.isin([1, 2])) & (((d.exp == "W2") & (d.arm != "r13gao")) | (d.exp == "W3")))
            | (d.exp.isin(["L0", "L3"]))]
    five = sel.groupby(["arm", "hosp"]).r1.mean().unstack()
    nfive = sel.groupby(["arm", "hosp"]).r1.size().unstack()
    five["mean"], five["worst"] = five[[0, 1, 2, 3, 4]].mean(axis=1), five[[0, 1, 2, 3, 4]].min(axis=1)
    best = five.loc[["cmamae", "random13", "r13gao", "targeted"], [0, 1, 2, 3, 4]].max()
    five["gap"] = (best - five[[0, 1, 2, 3, 4]]).max(axis=1)
    for a, kk in key.items():
        put(f"{kk}five", f(five.loc[a, "mean"])); put(f"{kk}worst", f(five.loc[a, "worst"]))
        put(f"{kk}gap", f(five.loc[a, "gap"]))
        for hh in range(5):
            put(f"{kk}H{'ABCDE'[hh]}", f(five.loc[a, hh]))
    for hh in range(5):                            # sampled genome minus stain jitter, difference of means
        put(f"RTvTGH{'ABCDE'[hh]}", sg(five.loc["random13", hh] - five.loc["targeted", hh]))
    new = d[d.exp.isin(["L0", "L3"])].copy(); new["k"] = new.hosp.astype(str) + "-" + new.seed.astype(str)
    PL = lambda a, c="r1": new[new.arm == a].set_index("k")[c]
    g1 = A.paired(PL("cmamae"), PL("cmamae", "r0"), "greater")
    put("Gone", sg(g1[1])); put("GoneP", pv(g1[2])); put("GoneW", f"{g1[3]}"); put("GoneN", f"{g1[0]}")
    for hh in (0, 3, 4):
        q = new[(new.arm == "cmamae") & (new.hosp == hh)]
        put(f"GoneRzeroH{'ABCDE'[hh]}", f(q.r0.mean(), 1)); put(f"GoneRoneH{'ABCDE'[hh]}", f(q.r1.mean(), 1))
    g2 = A.paired(PL("cmamae"), PL("targeted"))
    put("Gtwo", sg(g2[1])); put("GtwoP", pv(g2[2])); put("GtwoW", f"{g2[3]}")
    h1u = d[(d.hosp == 1) & (((d.exp == "W3") & (d.arm == "r13gao")) | ((d.exp == "W2") & (d.arm == "random13")))]
    h1u = h1u.pivot_table(index="seed", columns="arm", values="r1")
    u1 = A.paired(h1u.r13gao, h1u.random13, "greater")
    put("Uone", sg(u1[1])); put("UoneP", pv(u1[2])); put("UoneW", f"{u1[3]}")
    x = r1.r13gao.dropna(); mu, su, ku = x.mean(), x.std(ddof=1), len(x)
    v1, v2 = su ** 2 / ku, A.CM_SD ** 2 / A.CM_N; se = np.sqrt(v1 + v2)
    dfu = (v1 + v2) ** 2 / (v1 ** 2 / (ku - 1) + v2 ** 2 / (A.CM_N - 1))
    put("UtwoP", pv(stats.t.sf((mu - A.CM_MEAN + A.DELTA) / se, dfu)))
    put("UtwoSupP", pv(stats.ttest_ind_from_stats(mu, su, ku, A.CM_MEAN, A.CM_SD, A.CM_N, equal_var=False).pvalue))
    u3 = [A.paired(PL("r13gao"), PL(b)) for b in ("random13", "targeted")]
    adj = A.holm(np.array([u[2] for u in u3]))
    for (nn, dd, pp, ww), pa, kk in zip(u3, adj, ("UthreeRT", "UthreeTG")):
        put(kk, sg(dd)); put(kk + "P", pv(pp)); put(kk + "Holm", pv(pa))
    nl = new[new.arm != "erm"].groupby("arm").seed.nunique().min()
    put("NLoho", f"{nl}")
    put("NLohoERM", f"{new[new.arm == 'erm'].groupby('hosp').seed.nunique().min()}")
    pos5 = sel.groupby(["arm", "hosp"]).pos.mean().unstack()
    put("PosMin", f(pos5.drop("erm").min().min(), 1)); put("PosMax", f(pos5.drop("erm").max().max(), 1))
    win = pd.read_csv(os.path.join(TAB, "w3_swa_windows.csv"))
    put("NgenRule", "none" if (five.drop("erm").gap > 1).all() else "met")

    # ------------------------------------------------------------ PCam
    s1 = pc[pc.kind == "swa"].pivot_table(index="seed", columns="arm", values="acc")
    s0 = pc[pc.kind == "raw"].pivot_table(index="seed", columns="arm", values="acc")
    e1 = A.paired(s1.cmamae, s1.targeted)
    put("Eone", sg(e1[1])); put("EoneP", pv(e1[2])); put("EoneW", f"{e1[3]}"); put("EoneN", f"{e1[0]}")
    e0 = A.paired(s0.cmamae, s0.targeted)
    put("EoneRzero", sg(e0[1])); put("EoneRzeroP", pv(e0[2]))
    agg = pc.groupby(["kind", "arm"]).agg(acc=("acc", "mean"), sd=("acc", "std"), auc=("auc", "mean"),
                                          pos=("pos_rate", "mean"))
    for a, kk in key.items():
        if ("swa", a) in agg.index:
            put(f"{kk}pc", f(agg.loc[("swa", a), "acc"])); put(f"{kk}pcAUC", f(agg.loc[("swa", a), "auc"]))
            put(f"{kk}pcPos", f(agg.loc[("swa", a), "pos"], 1)); put(f"{kk}pcSD", f(agg.loc[("swa", a), "sd"]))
    put("PcRzeroSDlo", f(min(agg.loc[("raw", a), "sd"] for a in ("cmamae", "random13")), 1))
    put("PcRzeroSDhi", f(max(agg.loc[("raw", a), "sd"] for a in ("cmamae", "random13")), 1))
    for b, kk in (("random13", "UNvRTpc"), ("targeted", "UNvTGpc"), ("random13", "CMvRTpc")):
        a0 = "cmamae" if kk == "CMvRTpc" else "r13gao"
        r_ = A.paired(s1[a0], s1[b]); put(kk, sg(r_[1])); put(kk + "P", pv(r_[2]))
    put("PcPosLo", f(agg.loc["swa"].pos.min(), 0)); put("PcPosHi", f(agg.loc["swa"].pos.max(), 0))
    r_ = A.paired(s1.random13, s1.targeted); put("RTvTGpc", sg(r_[1])); put("RTvTGpcP", pv(r_[2]))
    put("RTvTGpcW", f"{r_[3]}")

    # ------------------------------------------------------------ development track (Track B / B2; RESULTS.md)
    nm, chi, pf = grab(r"Friedman test across (\d+) methods \(5 seeds as blocks\): χ² = ([\d.]+), p = (\d+(?:\.\d+)?(?:e[-+]?\d+)?)", res_md)
    put("FriedN", nm); put("FriedChi", chi); put("FriedP", pv(float(pf)))
    put("RankRT", grab(r"Mean rank \(1 = best\): Random 13-gene ([\d.]+)", res_md)[0])
    dv, hd, df_, ww, nn, pp = grab(r"Per-seed mean of .*?: ([\d.]+); of the 7 hardest-only NIC arms: ([\d.]+); "
                                   r"difference \+([\d.]+) points, wins (\d)/(\d), paired t p = (\d+(?:\.\d+)?(?:e[-+]?\d+)?)\.", res_md)
    put("BDivMean", dv); put("BHardMean", hd); put("BDiv", "\\ensuremath{+}" + df_); put("BDivW", ww); put("BDivP", pv(float(pp)))
    rho, rp = grab(r"Pool diversity vs test accuracy across Track B search runs: Spearman ρ = ([\d.]+) \(p = (\d+(?:\.\d+)?(?:e[-+]?\d+)?)\)", res_md)
    put("Rho", rho); put("RhoP", pv(float(rp)))
    L, lp = grab(r"L = ([\d.]+), p = (\d+(?:\.\d+)?(?:e[-+]?\d+)?)", res_md); put("PageL", f"{float(L):.0f}"); put("PageP", pv(float(lp)))
    dose = grab(r"\| mean test acc \| ([^\n]*) \|", res_md)[0].split(" | ")
    for kk, v in zip(("Kone", "Kfour", "Ksixteen", "Ksixtyfour", "Ktwofivesix", "Kall"), dose):
        put(kk, v)
    hd, hw, hn, hp = grab(r"Hardest 64 − Random 64: (-?[\d.]+) points, wins (\d)/(\d), paired t p = (\d+(?:\.\d+)?(?:e[-+]?\d+)?)", res_md)
    put("HardSixtyFour", sg(float(hd), 1)); put("HardSixtyFourP", pv(float(hp)))
    ed, ew, en, ep_ = grab(r"Easiest 64 − Random 64: (-?[\d.]+) points, wins (\d)/(\d), paired t p = (\d+(?:\.\d+)?(?:e[-+]?\d+)?)", res_md)
    put("EasySixtyFour", sg(float(ed), 1)); put("EasySixtyFourP", pv(float(ep_))); put("EasySixtyFourW", ew)
    put("BudgetMean", sg(float(grab(r"Mean change: ([+-]?[\d.]+) points", res_md)[0]), 1))
    cn, cr, cp = grab(r"Track B runs with the metric \(n = (\d+)\): Spearman ρ\(coverage, accuracy\) = (-?[\d.]+) \(p = ([\d.]+)\)", res_md)
    put("CovN", cn); put("CovRho", cr); put("CovP", cp)
    fchi, fp = grab(r"Friedman over 15 fold × seed blocks and 8 methods: χ² = ([\d.]+), p = (\d+(?:\.\d+)?(?:e[-+]?\d+)?)", res_md)
    put("FoldChi", fchi); put("FoldP", pv(float(fp)))
    for tr_, kk in (("B", "HEDinvB"), ("C", "HEDinvC")):          # excluded sprint baseline (appendix)
        m_, s_ = grab(rf"- Track {tr_}: n = \d+, test ([\d.]+) ± ([\d.]+)", res_md)
        put(kk, f"{m_}\\ensuremath{{\\,\\pm\\,}}{s_}")
    mb = meth[meth.exp == "B"].set_index("arm")
    for a, kk in (("random13", "BRT"), ("cmamae", "BCM"), ("erm", "BERM"), ("targeted", "BTG"), ("qdcover", "BQD"),
                  ("mapelites", "BME"), ("cmamae_x0", "BCMx"), ("pso", "BPSO"), ("ga", "BGA"), ("cmaes_hard", "BES")):
        put(kk, f(100 * mb.loc[a, "test_mean"], 1)); put(kk + "SD", f(100 * mb.loc[a, "test_sd"], 1))
    pw = pd.read_csv(os.path.join(TAB, "pairwise_B_cmamae.csv")).set_index("vs")
    put("BCMvRT", sg(100 * pw.loc["Random 13-gene", "diff"], 1)); put("BCMvRTP", pv(pw.loc["Random 13-gene", "t_p"]))
    gg = pd.read_csv(os.path.join(TAB, "gene_groups.csv"))
    for a, kk in (("r13_stain", "GStain"), ("r13_nostain", "GNoStain"), ("r13_notone", "GNoTone"),
                  ("r13_nooptics", "GNoOptics"), ("r13_noacq", "GNoAcq")):
        q = gg[(gg["where"] == "official split (B)") & (gg.arm == a)].iloc[0]
        put(kk, sg(100 * q.delta, 1))
        q2 = gg[(gg["where"] == "fold 2") & (gg.arm == a)]
        if len(q2):
            put(kk + "Ftwo", sg(100 * q2.iloc[0].delta, 1))
            oth = gg[(gg["where"].isin(["fold 0", "fold 1", "fold 3", "fold 4"])) & (gg.arm == a)].delta
            put(kk + "Foth", sg(100 * oth.mean(), 1))
    fr = runs[runs.track == "F"].groupby(["arm", "fold"]).test.mean().unstack() * 100
    put("FRT", f(fr.loc["random13"].mean(), 1)); put("FCM", f(fr.loc["cmamae"].mean(), 1))
    put("FTG", f(fr.loc["targeted"].mean(), 1)); put("FPSO", f(fr.loc["pso"].mean(), 1))
    put("FCMtwo", f(fr.loc["cmamae", 2], 1)); put("FRTtwo", f(fr.loc["random13", 2], 1))
    put("FStainTwo", f(fr.loc["r13_stain", 2], 1))

    # ------------------------------------------------------------ pools, search effort, cost
    w2m = {r: m for r, m in ALLM.items() if m["exp"] == "W2"}
    acc_rate = [m["final_pool"] / 600 for m in w2m.values() if m["arm"] == "random13"]
    put("AcceptRate", f"{100 * np.mean(acc_rate):.0f}")
    cmp_ = [m for m in w2m.values() if m["arm"] == "cmamae"]
    put("PoolCM", f"{np.mean([m['final_pool'] for m in cmp_]):.0f}")
    put("CovCM", f"{100 * np.mean([m['arm_stats']['coverage'] for m in cmp_]):.0f}")
    put("PoolRT", f"{np.mean([m['final_pool'] for m in w2m.values() if m['arm'] == 'random13']):.0f}")
    cost = pd.DataFrame([dict(arm=m["arm"], minutes=m["minutes"], search=m.get("search_minutes", 0.0),
                              swa=m.get("swa_minutes", 0.0)) for m in ALLM.values() if m["exp"] in ("W2", "W3")])
    cost = cost.groupby("arm").mean()
    for a, kk in key.items():
        put(f"{kk}minutes", f(cost.loc[a, "minutes"], 1))
    put("CMsearch", f(cost.loc["cmamae", "search"], 1)); put("CMswa", f(cost.loc["cmamae", "swa"], 1))
    put("SearchShare", f"{100 * cost.loc['cmamae', 'search'] / cost.loc['cmamae', 'minutes']:.0f}")
    put("SearchPerUpdate", f"{60 * cost.loc['cmamae', 'search'] / 9:.0f}")
    put("CMgpuh", f(cost.loc["cmamae", "minutes"] / 60, 1))
    put("RTgpuh", f(cost.loc["random13", "minutes"] / 60, 1))
    put("RToverhead", f"{100 * (cost.loc['random13', 'minutes'] / cost.loc['erm', 'minutes'] - 1):.0f}")
    tm = pd.DataFrame([dict(exp=m["exp"], minutes=m.get("minutes") or 0) for m in ALLM.values()])
    fam = tm.exp.map(lambda e: "F" if e[:1] == "F" and e[1:].isdigit() else ("L" if e[:1] == "L" else e))
    cnt = fam.value_counts()
    for kk in ("B", "B2", "C", "F", "W", "W2", "W3", "L", "X"):
        put(f"Runs{kk.replace('2', 'two').replace('3', 'three')}", f"{cnt.get(kk, 0)}")

    # ------------------------------------------------------------ extra checks quoted in the text
    for hh in (0, 3, 4):                           # G2 per hospital: CMA-MAE - targeted (R1)
        a_ = new[new.hosp == hh].pivot_table(index="seed", columns="arm", values="r1")
        put(f"GtwoH{'ABCDE'[hh]}", sg((a_.cmamae - a_.targeted).mean()))
    tta = pd.DataFrame([dict(arm=m["arm"], seed=m["seed"], r1=100 * m["test_acc_swa"], r2=100 * m["test_acc_swa_tta"])
                        for m in ALLM.values() if m["exp"] == "W2" and m.get("test_acc_swa_tta") is not None])
    for a_, kk in (("cmamae", "TTACM"), ("random13", "TTART")):
        q = tta[tta.arm == a_]
        put(kk, sg((q.r2 - q.r1).mean())); put(kk + "P", pv(stats.ttest_rel(q.r2, q.r1).pvalue))
    wn = sel[sel.arm != "erm"].groupby(["arm", "hosp"])[["r0", "w3", "r1", "w7"]].mean().dropna()
    put("WinMaxDiff", f(max((wn.w3 - wn.r1).abs().max(), (wn.w7 - wn.r1).abs().max()), 1))
    put("WinBeatRzero", "yes" if ((wn[["w3", "r1", "w7"]].min(axis=1) - wn.r0) > 0).all() else "no")
    worst3 = {a_: set(sl[a_].sort_values().index[:3]) for a_ in sl}
    put("SlideWorstSame", "yes" if len({frozenset(v) for v in worst3.values()}) == 1 else "no")
    put("ThrCMgain", f(NUM_f("ThrCM") - NUM_f("CMhTwo")))

    # ------------------------------------------------------------ Track W / C (appendix)
    for e in ("W", "C"):
        me = meth[meth.exp == e].set_index("arm")
        for a, kk in (("cmamae", "CM"), ("random13", "RT"), ("targeted", "TG"), ("erm", "ERM")):
            if a in me.index:
                put(f"Tr{e}{kk}", f(100 * me.loc[a, "test_mean"], 1) + "\\ensuremath{\\,\\pm\\,}" + f(100 * me.loc[a, "test_sd"], 1))
    return dict(r0=r0, r1=r1, five=five, nfive=nfive, sl=sl, s1=s1, s0=s0, agg=agg, cost=cost, fr=fr, gg=gg,
                mb=mb, sel=sel, pos5=pos5, win=win)


# ================================================================= tables
def build_tables(D):
    r0, r1, five, agg, cost = D["r0"], D["r1"], D["five"], D["agg"], D["cost"]
    order = ["erm", "targeted", "r13gao", "cmamae", "random13"]
    rows = []
    for a in order:
        b = a == "random13"
        rows.append([TNAME[a], f"{r1[a].notna().sum()}", pm(r0[a]), ("\\textbf{%s}" if b else "%s") % pm(r1[a])])
    rows += [["ERM, WILDS benchmark~\\cite{koh2021wilds}", "10", "70.3\\ensuremath{\\,\\pm\\,}6.4", "n/a"],
             ["Targeted stain jitter~\\cite{gao2023targeted}", "10", "92.1\\ensuremath{\\,\\pm\\,}3.1", "n/a"],
             ["ContriMix~\\cite{nguyen2023contrimix}", "10", "94.6\\ensuremath{\\,\\pm\\,}1.2", "n/a"]]
    write("tab_main.tex", tabular("@{}lrcc@{}", ["Method", "$n$", "Single ckpt.", "Averaged"], rows, mids=(5,)))

    mb = D["mb"].copy(); mb = mb[mb.group != "controlled"].sort_values("test_mean", ascending=False)
    GL = {"ours": "QD, regret", "diverse": "diversity", "hardest": "hardest-only", "baseline": "no genome"}
    BN = dict(AN.NAME); BN.update({"cmamae": "CMA-MAE, regret", "random13": "Uniform sampling", "acor": "ACO$_\\mathbb{R}$",
                                   "cmaes_hard": "CMA-ES (hardest)", "targeted": "Targeted stain jitter"})
    rows = [[BN[a], GL[r.group], f(100 * r.test_mean, 1), f(100 * r.test_sd, 1), f(100 * r.worst_mean, 1)]
            for a, r in mb.iterrows()]
    write("tab_trackB.tex", tabular("@{}llrrr@{}", ["Method", "Pool type", "Acc.", "SD", "Worst slide"], rows))

    aug = ["random13", "cmamae", "r13gao", "targeted"]
    rows = []
    for a in aug + ["erm"]:
        cells = []
        for hh in range(5):
            v = f(five.loc[a, hh])
            cells.append(f"\\textbf{{{v}}}" if a != "erm" and five.loc[a, hh] == five.loc[aug, hh].max() else v)
        mean = f(five.loc[a, "mean"]); worst = f(five.loc[a, "worst"])
        if a != "erm" and five.loc[a, "mean"] == five.loc[aug, "mean"].max():
            mean = f"\\textbf{{{mean}}}"
        if a != "erm" and five.loc[a, "worst"] == five.loc[aug, "worst"].max():
            worst = f"\\textbf{{{worst}}}"
        rows.append([TNAME[a]] + cells + [mean, worst, f(five.loc[a, "gap"]) if a != "erm" else "n/a"])
    write("tab_hospitals.tex", tabular("@{}lrrrrrrrr@{}", ["Method", "H0", "H1", "H2", "H3", "H4", "Mean", "Worst",
                                                          "Max.\\ gap"], rows, mids=(4,)))

    rows = []
    for a in ["random13", "cmamae", "r13gao", "targeted", "erm"]:
        sw = agg.loc[("swa", a)] if ("swa", a) in agg.index else None
        rw = agg.loc[("raw", a)] if ("raw", a) in agg.index else None
        n = int((pc[(pc.kind == "swa") & (pc.arm == a)]).shape[0])
        rows.append([TNAME[a], f"{n}", f(sw.acc), f(sw.sd), f(sw.auc), f(sw.pos, 1),
                     (f(rw.acc, 1) + "\\ensuremath{\\,\\pm\\,}" + f(rw.sd, 1)) if rw is not None else "n/a"])
    write("tab_pcam.tex", tabular("@{}lrrrrrr@{}", ["Method", "$n$", "Acc.", "SD", "AUC", "Tumour",
                                                   "Ckpt."], rows))

    mt = h2_metrics()
    rows = [[TNAME[a]] + [f(mt.loc[a, c]) for c in ("acc", "precision", "recall", "f1", "specificity", "auc",
                                                       "worst_slide", "pos_rate")] for a in order]
    write("tab_metrics.tex", tabular("@{}lrrrrrrrr@{}", ["Method", "Acc.", "Precision", "Recall", "F1",
                                                        "Specificity", "AUC", "Worst slide", "Pred.\\ tumour"], rows))

    N = NUM
    rows = [
        ["P1", "CMA-MAE is non-inferior to ContriMix on H2 ($\\delta = 1$ point; one-sided Welch)",
         f"{N['HoneDiff']} [{N['HoneLo']}, {N['HoneHi']}], $p = {strip(N['HoneP'])}$", "pass"],
        ["", "\\quad same, superiority (two-sided Welch)", f"$p = {strip(N['HoneSupP'])}$", "not shown"],
        ["P2", "CMA-MAE $>$ targeted stain jitter on H2 (paired $t$)",
         f"{N['HtwoDiff']}, $p = {strip(N['HtwoP'])}$, {N['HtwoWins']}/10 seeds", "pass"],
        ["P3", "SWA gain larger for CMA-MAE than for targeted jitter",
         f"{N['GainCM']} vs.\\ {N['GainTG']}, $p = {strip(N['HthreeP'])}$", "pass"],
        ["P4", "Tumour-rate bias smaller for CMA-MAE; targeted below 50\\%",
         f"{N['BiasCM']} vs.\\ {N['BiasTG']} points, $p = {strip(N['HfourP'])}$", "pass"],
        ["G1", "SWA helps CMA-MAE on H0, H3, H4 (one-sided paired $t$)",
         f"{N['Gone']}, $p = {strip(N['GoneP'])}$, {N['GoneW']}/{N['GoneN']} pairs", "pass"],
        ["G2", "CMA-MAE vs.\\ targeted jitter on H0, H3, H4",
         f"{N['Gtwo']}, $p = {strip(N['GtwoP'])}$", "no difference"],
        ["U1", "Union $>$ random genome on the validation hospital H1",
         f"{N['Uone']}, $p = {strip(N['UoneP'])}$", "fail"],
        ["U2", "Union non-inferior to ContriMix on H2", f"$p = {strip(N['UtwoP'])}$ (superiority $p = {strip(N['UtwoSupP'])}$)",
         "pass"],
        ["U3", "Union vs.\\ random genome / targeted on H0, H3, H4 (Holm)",
         f"{N['UthreeRT']} ($p_{{\\mathrm{{Holm}}}} = {strip(N['UthreeRTHolm'])}$) / {N['UthreeTG']} ($p_{{\\mathrm{{Holm}}}} = {strip(N['UthreeTGHolm'])}$)",
         "no difference"],
        ["E1", "CMA-MAE $>$ targeted jitter on PCam (paired $t$)",
         f"{N['Eone']}, $p = {strip(N['EoneP'])}$, {N['EoneW']}/{N['EoneN']} seeds", "pass"],
        ["S1", "CMA-MAE vs.\\ random genome on H2 (secondary)", f"{N['CMvRT']}, $p = {strip(N['CMvRTP'])}$",
         "no difference"]]
    write("tab_tests.tex", tabular("@{}l>{\\raggedright\\arraybackslash}p{0.43\\textwidth}"
                                   ">{\\raggedright\\arraybackslash}p{0.33\\textwidth}l@{}",
                                   ["ID", "Pre-registered question", "Result (points)", "Verdict"], rows, mids=(5, 10)))

    gg = D["gg"]
    rows = []
    for a, lab in (("r13_stain", "Stain genes only"), ("r13_nostain", "No stain genes"), ("r13_notone", "No tone genes"),
                   ("r13_nooptics", "No optics genes"), ("r13_noacq", "No acquisition genes")):
        q = gg[(gg["where"] == "official split (B)") & (gg.arm == a)].iloc[0]
        q2 = gg[(gg["where"] == "fold 2") & (gg.arm == a)]
        oth = gg[(gg["where"].isin(["fold 0", "fold 1", "fold 3", "fold 4"])) & (gg.arm == a)].delta
        rows.append([lab, f"{sg(100 * q.delta, 1)} [{sg(100 * q.lo, 1)}, {sg(100 * q.hi, 1)}]",
                     sg(100 * q2.iloc[0].delta, 1) if len(q2) else "n/a", sg(100 * oth.mean(), 1) if len(oth) else "n/a"])
    write("tab_genes.tex", tabular("@{}lccc@{}", ["Variant", "Official split", "Fold 2", "Folds 0, 1, 3, 4"], rows))

    rows = [[TNAME[a], f(cost.loc[a, "minutes"], 1), f(cost.loc[a, "search"], 1),
             f"{100 * cost.loc[a, 'search'] / cost.loc[a, 'minutes']:.0f}"] for a in order]
    write("tab_cost.tex", tabular("@{}lrrr@{}", ["Method", "Run (min)", "Search (min)", "Search (\\%)"], rows))

    fr = D["fr"]
    FN = dict(AN.NAME); FN.update({"random13": "Uniform sampling", "cmamae": "CMA-MAE, regret",
                                   "r13_stain": "Stain genes only", "r13_nostain": "No stain genes"})
    order_f = fr.mean(axis=1).sort_values(ascending=False).index
    rows = [[FN[a]] + [f(fr.loc[a, k], 1) for k in range(5)] + [f(fr.loc[a].mean(), 1)] for a in order_f]
    write("tab_folds.tex", tabular("@{}lrrrrrr@{}", ["Method", "F0", "F1", "F2", "F3", "F4", "Mean"], rows))

    bud = pd.read_csv(os.path.join(TAB, "budget_ablation.csv")).set_index("arm")
    bud = bud.assign(dd=bud.b600 - bud.b200).sort_values("dd")
    BN2 = dict(BN); BN2["cmaes_hard"] = "CMA-ES (hardest)"
    rows = [[BN2[a], f(100 * r.b200, 1), f(100 * r.b600, 1), sg(100 * r.dd, 1)] for a, r in bud.iterrows()]
    write("tab_budget.tex", tabular("@{}lrrr@{}", ["Method", "200", "600", "Change"], rows))

    rows, mids = [], []
    for e, lab in (("W", "W"), ("C", "C")):
        me = meth[meth.exp == e].set_index("arm")
        if rows:
            mids.append(len(rows))
        first = True
        for a in ("cmamae", "random13", "targeted", "erm"):
            if a in me.index:
                rows.append([lab if first else "", TNAME[a], f"{int(me.loc[a, 'n'])}",
                             f(100 * me.loc[a, "test_mean"], 1) + "\\ensuremath{\\,\\pm\\,}" + f(100 * me.loc[a, "test_sd"], 1),
                             f(100 * me.loc[a, "worst_mean"], 1)])
                first = False
    write("tab_trackWC.tex", tabular("@{}llrrr@{}", ["Round", "Method", "$n$", "Single ckpt.", "Worst slide"], rows,
                                     mids=tuple(mids)))


def strip(s):
    """A \\res value used inside math mode: drop the $...$ wrappers."""
    return s.replace("$", "")


def h2_metrics():
    rows = []
    for r, m in ALLM.items():
        if not (m["exp"] == "W2" or (m["exp"] == "W3" and m["arm"] == "r13gao")):
            continue
        z = np.load(os.path.join(RUNS, r, "preds_test.npz"))
        y = z["y"].astype(int); p = np.load(os.path.join(RUNS, r, "preds_test_swa.npz"))["prob_swa"].astype(float)
        pr = (p > 0.5).astype(int)
        P, R, F1, _ = precision_recall_fscore_support(y, pr, average="binary")
        tn = ((pr == 0) & (y == 0)).sum(); fp = ((pr == 1) & (y == 0)).sum()
        rows.append(dict(arm=m["arm"], acc=100 * (pr == y).mean(), precision=100 * P, recall=100 * R, f1=100 * F1,
                         specificity=100 * tn / (tn + fp), auc=100 * roc_auc_score(y, p), pos_rate=100 * pr.mean(),
                         worst_slide=100 * m["worst_slide_acc_swa"]))
    t = pd.DataFrame(rows).groupby("arm").mean()
    for a, kk in (("cmamae", "CM"), ("targeted", "TG"), ("random13", "RT")):
        put(f"Rec{kk}", f(t.loc[a, "recall"], 1)); put(f"Prec{kk}", f(t.loc[a, "precision"], 1))
        put(f"Spec{kk}", f(t.loc[a, "specificity"], 1))
    put("PrecMin", f(np.floor(10 * t.drop("erm").precision.min()) / 10, 1))   # floor, used as "x% or higher"
    return t


# ================================================================= figures
def mean_tick(ax, x, y, horizontal, half=0.3, lw=1.3):
    if horizontal:
        ax.plot([x, x], [y - half, y + half], color=INK, lw=lw, solid_capstyle="butt", zorder=4)
    else:
        ax.plot([x - half, x + half], [y, y], color=INK, lw=lw, solid_capstyle="butt", zorder=4)


def fig_errors(D):
    sel, sl, pos5 = D["sel"], D["sl"], D["pos5"]
    arms = ["cmamae", "random13", "r13gao", "targeted", "erm"]
    fig, axes = plt.subplots(1, 2, figsize=(TEXTW, 1.95), gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.3})
    ax = axes[0]
    cols = [0, 2, 3, 4, "PCam"]                    # H1: read-out on the validation subset, not logged for W2 runs
    p = pc[pc.kind == "swa"]
    for j, a in enumerate(arms):
        ys = [pos5.loc[a, hh] for hh in cols[:-1]] + [p[p.arm == a].pos_rate.mean()]
        xs = np.arange(len(cols)) + (j - 2) * 0.13
        ax.scatter(xs, ys, s=13, marker=MRK[a], color=COL[a], edgecolor="white", lw=0.3, zorder=3)
    ax.axhline(50, color=INK, lw=0.7, ls=(0, (3, 2)))
    ax.text(4.45, 50.8, "true rate 50%", fontsize=6.5, ha="right", va="bottom", color=INK2)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(["H0", "H2", "H3", "H4", "PCam"])
    ax.set_ylabel("Predicted tumour rate (%)"); ax.set_ylim(5, 57); ax.grid(axis="x", visible=False)
    ax.set_title("(a) Every model under-predicts tumour on new data", loc="left", fontsize=7.5)
    ax = axes[1]
    slides = sorted(sl["cmamae"].index)
    for j, a in enumerate(["cmamae", "random13", "targeted"]):
        ax.scatter([sl[a][s] for s in slides], np.arange(len(slides)) + (j - 1) * 0.24, s=11, marker=MRK[a],
                   color=COL[a], edgecolor="white", lw=0.3, zorder=3)
    ax.set_yticks(range(len(slides))); ax.set_yticklabels([f"slide {s}" for s in slides], fontsize=6.5)
    ax.set_xlabel("Accuracy on the slide (%, mean over seeds)"); ax.grid(axis="y", visible=False)
    ax.set_title("(b) Errors concentrate on a few H2 slides", loc="left", fontsize=7.5)
    h = [Line2D([], [], marker=MRK[a], ls="", ms=4, mfc=COL[a], mec="white", label=NAME[a]) for a in arms]
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=5, handletextpad=0.2, columnspacing=1.2)
    save(fig, "fig_errors")


# ================================================================= v5: figures and tables of the rewritten paper
# WILDS leaderboard, Camelyon17 (wilds.stanford.edu/leaderboard, checked 2026-11-29). Published numbers, cited in the
# text; they are not results of this study. Fields: label, test mean, test SD, uses extra data (pretraining or
# unlabelled target-hospital patches).
LB = [("CLIP ViT-L/14, pretrained", 96.5, 0.4, True),
      ("Connect Later, + unlabelled", 95.0, 0.9, True),
      ("ContriMix", 94.6, 1.2, False),
      ("ICON, + unlabelled", 93.8, 0.3, True),
      ("MBDG, pretrained", 93.3, 1.0, True),
      ("Targeted stain jitter", 92.1, 3.1, False)]


def clean_axes(ax):
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)


def fig_leaderboard(D):
    r1 = D["r1"]
    rows = [(n, m, s, ex, None) for n, m, s, ex in LB]
    for a in ("random13", "cmamae"):
        v = r1[a].dropna()
        rows.append((SNAME[a] + " (ours)", v.mean(), v.std(ddof=1), False, a))
    rows.sort(key=lambda r: -r[1])
    fig, ax = plt.subplots(figsize=(COLW, 2.15))
    n = len(rows)
    ax.axvline(94.6, color=PUBC, lw=0.5, ls=(0, (2, 2)), zorder=1)
    for i, (lab, m, s, ex, a) in enumerate(rows):
        y = n - 1 - i
        if a is not None:
            ax.axhspan(y - 0.42, y + 0.42, color=BAND, lw=0, zorder=0)
            v = r1[a].dropna().values
            ax.scatter(v, y + np.linspace(-0.22, 0.22, len(v)), s=4, color=COL[a], alpha=0.6, lw=0, zorder=3)
            ax.plot([m - s, m + s], [y, y], color=COL[a], lw=2.0, solid_capstyle="butt", zorder=4)
            ax.scatter([m], [y], s=30, marker=MRK[a], color=COL[a], edgecolor="white", lw=0.7, zorder=5)
            txt = f"{m:.1f} ± {s:.1f}"
        else:
            ax.plot([m - s, m + s], [y, y], color=PUBC, lw=1.0, solid_capstyle="butt", zorder=2)
            ax.scatter([m], [y], s=20, marker="o", facecolor="white" if ex else PUBC, edgecolor=PUBC, lw=0.8, zorder=3)
            txt = f"{m:.1f} ± {s:.1f}"
        ax.annotate(txt, xy=(1.0, y), xycoords=("axes fraction", "data"), xytext=(3, 0), textcoords="offset points",
                    va="center", ha="left", fontsize=6.6, color=INK if a is None else COL[a],
                    fontweight="bold" if a == "random13" else "normal")
    ax.set_yticks(range(n)); ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=6.9)
    for t, r in zip(ax.get_yticklabels(), rows[::-1]):
        if r[4] is not None:
            t.set_color(COL[r[4]]); t.set_fontweight("bold" if r[4] == "random13" else "normal")
    ax.set_xlim(88.7, 97.3); ax.set_ylim(-0.6, n - 0.4); ax.set_xticks([90, 92, 94, 96])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Accuracy on the unseen test hospital (%)")
    ax.text(94.55, n - 0.42, "ContriMix mean", ha="right", va="bottom", fontsize=6, color=INK2)
    save(fig, "fig_leaderboard")


def demo_patches():
    """PCam test patches for the illustrations (tissue-rich, fixed seed) and the pool of one sampled-genome run."""
    import h5py
    X = h5py.File(os.path.join(PCAM, "camelyonpatch_level_2_split_test_x.h5"), "r")["x"]
    y = np.asarray(h5py.File(os.path.join(PCAM, "camelyonpatch_level_2_split_test_y.h5"), "r")["y"]).reshape(-1)
    xs = np.asarray(X[:4000]).astype(np.float32) / 255
    tissue = (xs.mean(-1) < 0.8).mean((1, 2))
    rng = np.random.default_rng(7)
    cand = np.where((y[:4000] == 1) & (tissue > 0.85))[0]
    pick = list(rng.choice(cand, 3, replace=False))
    pool = np.load(os.path.join(RUNS, "W2-random13-s10", "pool_final.npy"))
    return xs[pick], pool


def render(img, genomes):
    """Apply genomes (k x 13, coded in [0, 1]) to one HxWx3 patch; returns k HxWx3 arrays."""
    import torch
    import esm_core as E
    torch.manual_seed(0)
    x = torch.from_numpy(np.repeat(img[None], len(genomes), 0)).permute(0, 3, 1, 2).contiguous()
    out = E.apply_genome(x, torch.from_numpy(np.asarray(genomes, dtype=np.float32)))
    return [o.permute(1, 2, 0).numpy().clip(0, 1) for o in out]


def fig_pipeline(imgs, pool):
    rng = np.random.default_rng(3)
    thumbs = render(imgs[0], pool[rng.choice(len(pool), 3, replace=False)])
    fig, ax = plt.subplots(figsize=(TEXTW, 1.6))
    ax.set_xlim(0, 100); ax.set_ylim(-2.6, 20); ax.axis("off")
    EDGE, FILL, OEDGE = "#a3a3a3", "#f5f5f5", "#7fa7d4"

    def box(x0, x1, fc=FILL, ec=EDGE):
        ax.add_patch(FancyBboxPatch((x0, 4.2), x1 - x0, 15.4, boxstyle="round,pad=0.15,rounding_size=0.8",
                                    fc=fc, ec=ec, lw=0.6))
        return (x0 + x1) / 2

    def title(x, t):
        ax.text(x, 18.9, t, ha="center", va="top", fontsize=7.3, fontweight="bold", color=INK)

    def body(x, y, t, size=6.3, color=INK2, **k):
        ax.text(x, y, t, ha="center", va="top", fontsize=size, color=color, linespacing=1.3, **k)

    def arrow(x0, y0, x1, y1, lw=0.8, ls="-"):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", lw=lw, color=INK2, ls=ls,
                                                                     shrinkA=0, shrinkB=0, mutation_scale=7))
    B = {"gen": (0.3, 13.0), "pro": (15.8, 36.8), "fil": (39.4, 57.2), "pool": (59.8, 70.6), "tr": (73.2, 84.8),
         "avg": (87.4, 99.7)}
    c = box(*B["gen"]); title(c, "Genome")
    gcol = {"stain": "#0B5CAD", "tone": "#3F93D6", "optics": "#14866A", "acq": "#C47A00"}
    x = 1.3
    for g, k in (("stain", 5), ("tone", 3), ("optics", 3), ("acq", 2)):
        for _ in range(k):
            ax.add_patch(Rectangle((x, 12.3), 0.66, 2.6, fc=gcol[g], ec="none"))
            x += 0.78
        x += 0.3
    body(c, 11.0, "13 genes: stain,\ntone, optics and\nacquisition")
    c = box(*B["pro"], fc=BAND, ec=OEDGE); title(c, "Propose genomes")
    body(c, 16.5, "uniform sampling (ours)", size=6.7, color=COL["random13"], fontweight="bold")
    body(c, 13.5, "or one of 10 nature-inspired\nsearch algorithms (CMA-MAE,\nMAP-Elites, GA, PSO, ...)", size=6.0)
    cp = c
    c = box(*B["fil"]); title(c, "Keep plausible ones")
    body(c, 16.5, "image statistics within\nthe training-hospital range")
    body(c, 11.3, "teacher still right on\n60% of a probe")
    cf = c
    c = box(*B["pool"]); title(c, "Pool")
    for i, t in enumerate(thumbs):
        x0, y0, s_ = 60.7 + 1.8 * i, 5.4 + 1.6 * i, 6.2
        ax.imshow(t, extent=(x0, x0 + s_, y0, y0 + s_), zorder=3 + i, interpolation="bilinear")
        ax.add_patch(Rectangle((x0, y0), s_, s_, fc="none", ec="white", lw=0.8, zorder=3 + i))
    c = box(*B["tr"]); title(c, "Train")
    body(c, 16.5, "DenseNet-121\nfrom scratch,\n75% of patches\naugmented")
    ct = c
    c = box(*B["avg"], fc=BAND, ec=OEDGE); title(c, "Average")
    body(c, 16.5, "weights of\nepochs 5 to 9")
    arrow(c, 12.6, c, 10.5, lw=0.7)
    body(c, 10.0, "unseen\nhospital", size=6.6, color=INK, fontweight="bold")
    for a_, b_ in (("gen", "pro"), ("pro", "fil"), ("fil", "pool"), ("pool", "tr"), ("tr", "avg")):
        arrow(B[a_][1] + 0.35, 11.6, B[b_][0] - 0.35, 11.6)
    yl = 1.3
    ax.plot([ct, ct, cp], [4.0, yl, yl], color=INK2, lw=0.7, ls=(0, (3, 2)), solid_capstyle="butt")
    arrow(cp, yl, cp, 4.0, lw=0.7)
    arrow(cf, yl, cf, 4.0, lw=0.7)
    ax.text((cp + ct) / 2, yl - 0.5, "every epoch the pool is rebuilt and checked by the teacher, a moving average "
            "of the trained network; searchers also use it to score regret", ha="center", va="top", fontsize=5.9,
            color=INK2)
    save(fig, "fig_pipeline")


def fig_atlas(imgs, pool):
    import esm_core as E
    ident = E.IDENTITY.astype(np.float32)
    steps = np.linspace(0, 1, 5)
    genes = [("Haematoxylin", 0, "×0.5 to ×1.8"), ("Stain hue", 4, "−20° to +20°"), ("Gain", 5, "0.65 to 1.35"),
             ("Defocus", 8, "0 to 2 px"), ("JPEG quality", 11, "50 to 95")]
    rows = []
    for lab, gi, rng_txt in genes:
        G = np.repeat(ident[None], len(steps), 0); G[:, gi] = steps
        rows.append((lab, rng_txt, render(imgs[1], G)))
    rng = np.random.default_rng(11)
    rows.append(("Random draws", "from a training pool", render(imgs[1], pool[rng.choice(len(pool), 5, replace=False)])))
    fig, axes = plt.subplots(len(rows), 5, figsize=(COLW * 0.86, 3.25), gridspec_kw={"wspace": 0.05, "hspace": 0.09})
    c0 = 16
    for i, (lab, rng_txt, ims) in enumerate(rows):
        for j, im in enumerate(ims):
            ax = axes[i, j]
            ax.imshow(im[c0:96 - c0, c0:96 - c0], interpolation="nearest")
            clean_axes(ax)
        axes[i, 0].text(-0.1, 0.62, lab, transform=axes[i, 0].transAxes, ha="right", va="center", fontsize=7,
                        color=INK, fontweight="bold" if i == len(rows) - 1 else "normal")
        axes[i, 0].text(-0.1, 0.3, rng_txt, transform=axes[i, 0].transAxes, ha="right", va="center", fontsize=6,
                        color=INK2)
    for j, t in enumerate(["lower bound", "", "middle", "", "upper bound"]):
        axes[0, j].set_title(t, fontsize=6.2, color=INK2, pad=2)
    save(fig, "fig_atlas")


def fig_search(D):
    b = runs[runs.exp.isin(["B", "B2"])]
    base = 100 * b[(b.exp == "B") & (b.arm == "random13")].set_index("seed").test
    groups = [("Diversity-driven search", "#0B5CAD",
               [("qdcover", "QD-Cover"), ("mapelites", "MAP-Elites"), ("cmamae_x0", "CMA-MAE, random start"),
                ("cmamae", "CMA-MAE, regret")]),
              ("Hardest-only search", HARDC,
               [("abc", "ABC"), ("gwo", "GWO"), ("cmaes_hard", "CMA-ES"), ("acor", r"ACO$_\mathbb{R}$"),
                ("ga", "GA"), ("de", "DE"), ("pso", "PSO")]),
              ("No genome", PUBC,
               [("hedstrong", "HED-strong"), ("targeted", "Targeted stain jitter"), ("hedlight", "HED-light"),
                ("erm", "ERM")])]
    fig = plt.figure(figsize=(TEXTW, 2.3))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.75, 1.55, 1.35, 0.95], wspace=0.62, left=0.13, right=0.995,
                          bottom=0.17, top=0.9)
    ax = fig.add_subplot(gs[0])
    y, ticks, labs = 0, [], []
    XL = (-9.6, 2.2)
    for gname, gc, items in groups:
        ax.text(XL[0] - 0.1, -y + 0.05, gname, ha="right", va="center", fontsize=6.4, fontweight="bold", color=gc,
                transform=matplotlib.transforms.blended_transform_factory(ax.transData, ax.transData), clip_on=False)
        y += 1
        for a, lab in items:
            exp = "B" if (b[(b.exp == "B") & (b.arm == a)].shape[0]) else "B2"
            v = 100 * b[(b.exp == exp) & (b.arm == a)].set_index("seed").test
            dlt = (v - base).dropna()
            m, s_, k = dlt.mean(), dlt.std(ddof=1), len(dlt)
            h = stats.t.ppf(0.975, k - 1) * s_ / np.sqrt(k)
            c = COL["cmamae"] if a == "cmamae" else gc
            lo, hi = m - h, m + h
            if lo < XL[0]:
                ax.plot([XL[0] + 0.05, min(hi, XL[1])], [-y, -y], color=c, lw=1.1, solid_capstyle="butt")
                ax.annotate("", xy=(XL[0] + 0.02, -y), xytext=(XL[0] + 0.6, -y),
                            arrowprops=dict(arrowstyle="-|>", lw=0.8, color=c, mutation_scale=5, shrinkA=0, shrinkB=0))
                if m < XL[0]:
                    ax.text(min(hi, XL[1]) + 0.25, -y, "mean " + f"{m:.1f}".replace("-", "\u2212"), fontsize=5.6,
                            color=c, va="center", ha="left")
                else:
                    ax.scatter([m], [-y], s=13, color=c, edgecolor="white", lw=0.4, zorder=3)
            else:
                ax.plot([lo, hi], [-y, -y], color=c, lw=1.1, solid_capstyle="butt")
                ax.scatter([m], [-y], s=13, color=c, edgecolor="white", lw=0.4, zorder=3)
            ticks.append(-y); labs.append(lab)
            y += 1
        y += 0.35
    ax.axvline(0, color=COL["random13"], lw=1.0, zorder=1)
    ax.set_yticks(ticks); ax.set_yticklabels(labs, fontsize=6.3)
    ax.set_xlim(*XL); ax.set_ylim(-y + 0.6, 0.6); ax.grid(axis="y", visible=False)
    ax.set_xlabel("Accuracy vs. uniform sampling (points)")
    ax.text(0.12, 0.45, "uniform\nsampling", fontsize=6, color=COL["random13"], ha="left", va="top",
            fontweight="bold")
    ax.set_title("(a) Every searcher vs. sampling", loc="left", fontsize=7.4, x=-0.62)
    for t in ax.get_yticklabels():
        if t.get_text() == "CMA-MAE, regret":
            t.set_color(COL["cmamae"])
    # (b) pool diversity vs accuracy
    ax = fig.add_subplot(gs[1])
    dd = runs[(runs.exp == "B") & runs["pool_div"].notna()]
    fam = {a: ("uniform" if a == "random13" else AN.GROUP[a]) for a in dd.arm.unique()}
    style = {"uniform": (COL["random13"], "o", "uniform sampling"), "diverse": ("#7fb0e0", "o", "diversity-driven"),
             "ours": (COL["cmamae"], "s", "CMA-MAE, regret"), "hardest": (HARDC, "^", "hardest-only")}
    for key in ("hardest", "diverse", "ours", "uniform"):
        s_ = dd[dd.arm.map(fam) == key]
        c, mk, lab = style[key]
        ax.scatter(s_.pool_div, 100 * s_.test, s=11, color=c, marker=mk, edgecolor="white", lw=0.3, zorder=3,
                   label=lab)
    ax.set_xlabel("Diversity of the final pool"); ax.set_ylabel("Accuracy on H2 (%)")
    ax.set_xlim(-0.02, 0.5); ax.set_ylim(78.0, 95.3)
    ax.set_yticks([80, 85, 90, 95])
    ax.legend(loc="lower right", fontsize=5.8, handletextpad=0.1, borderaxespad=0.1, labelspacing=0.25,
              markerscale=0.9)
    ax.set_title(f"(b) Diversity predicts accuracy, ρ = {NUM['Rho']}", loc="left", fontsize=7.4)
    # (c) diversity dose
    ax = fig.add_subplot(gs[2])
    full = runs[runs.track == "B"]
    Ks = [1, 4, 16, 64, 256]
    cols = [f"randk{k}" for k in Ks] + ["random13"]
    dz = full[((full.exp == "B2") & full.arm.isin(cols[:-1])) | ((full.exp == "B") & (full.arm == "random13"))]
    piv = 100 * dz.pivot(index="seed", columns="arm", values="test").reindex(columns=cols)
    for j, c in enumerate(cols):
        v = piv[c].dropna().values
        ax.scatter(j + np.linspace(-0.13, 0.13, len(v)), v, s=7, color=COL["random13"], alpha=0.55, lw=0, zorder=3)
        mean_tick(ax, j, v.mean(), False, half=0.3)
    ax.plot(range(len(cols)), piv.mean().values, color=COL["random13"], lw=0.9, zorder=2)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels([str(k) for k in Ks] + ["all"])
    ax.set_xlabel("Distinct genomes in the pool"); ax.grid(axis="x", visible=False)
    ax.set_yticks([80, 85, 90]); ax.set_ylabel("Accuracy on H2 (%)", labelpad=1)
    ax.set_title("(c) More genomes help", loc="left", fontsize=7.4)
    # (d) hardness at a fixed pool size
    ax = fig.add_subplot(gs[3])
    arms = ["easy64", "rand64", "hard64"]
    hh = full[(full.exp == "B2") & full.arm.isin(arms)]
    for j, a in enumerate(arms):
        v = 100 * hh[hh.arm == a].test.values
        c = HARDC if a == "hard64" else COL["random13"]
        ax.scatter(j + np.linspace(-0.13, 0.13, len(v)), v, s=7, color=c, alpha=0.6, lw=0, zorder=3)
        mean_tick(ax, j, v.mean(), False, half=0.3)
    ax.set_xticks(range(3)); ax.set_xticklabels(["easy", "random", "hard"], fontsize=6.0)
    ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(1.0))
    ax.set_xlabel("64 of 600 candidates"); ax.grid(axis="x", visible=False)
    ax.set_title("(d) Hardness does not", loc="left", fontsize=7.4)
    save(fig, "fig_search")


def fig_averaging(D):
    r0, r1 = D["r0"], D["r1"]
    fig, axes = plt.subplots(1, 2, figsize=(COLW, 1.9), gridspec_kw={"width_ratios": [1.3, 1], "wspace": 0.42})
    ax = axes[0]
    w = runs[(runs.exp == "W") & (runs.arm == "random13")]
    lo_ = 100
    for r, be in w[["run_id", "best_epoch"]].itertuples(index=False):
        L = [json.loads(l) for l in open(os.path.join(RUNS, r, "log.jsonl"))]
        t = np.array([100 * e["test_acc_epoch"] for e in L if "test_acc_epoch" in e])
        ax.plot(range(3, 10), t[3:10], color=COL["random13"], lw=0.75, alpha=0.8, zorder=2)
        if be >= 3:
            ax.scatter([be], [t[be]], s=14, facecolor="white", edgecolor=COL["random13"], lw=0.8, zorder=3)
        lo_ = min(lo_, t[3:10].min())
    v = r1.random13.dropna().values
    ax.axvline(9.9, color=GRID, lw=0.6)
    ax.scatter(10.8 + np.linspace(-0.25, 0.25, len(v)), v, s=7, color=COL["random13"], lw=0, zorder=3)
    mean_tick(ax, 10.8, v.mean(), False, half=0.45)
    ax.axvspan(4.6, 9.4, color=BAND, lw=0, zorder=0)
    ax.text(7.0, np.floor(lo_) - 0.3, "averaging window", ha="center", va="bottom", fontsize=5.8, color=INK2)
    ax.set_xticks(list(range(3, 10)) + [10.8]); ax.set_xticklabels([str(i) for i in range(3, 10)] + ["avg."])
    ax.set_xlim(2.5, 11.5); ax.set_ylim(np.floor(lo_) - 0.6, 96.3)
    ax.set_xlabel("Epoch (single checkpoints)"); ax.set_ylabel("Accuracy on H2 (%)")
    ax.grid(axis="x", visible=False)
    ax.set_title("(a) Single checkpoints swing", loc="left", fontsize=7.4)
    ax = axes[1]
    arms = ["random13", "cmamae", "targeted"]
    for j, a in enumerate(arms):
        x0, x1 = 2.2 * j, 2.2 * j + 1
        q = pd.concat([r0[a], r1[a]], axis=1, keys=["r0", "r1"]).dropna()
        for _, rr in q.iterrows():
            ax.plot([x0, x1], [rr.r0, rr.r1], color=COL[a], lw=0.55, alpha=0.55, zorder=2)
        ax.plot([x0, x1], [q.r0.mean(), q.r1.mean()], color=COL[a], lw=1.8, zorder=3,
                marker=MRK[a], ms=3.5, mec="white", mew=0.4)
    ax.set_xticks([0, 1, 2.2, 3.2, 4.4, 5.4]); ax.set_xticklabels(["ckpt", "avg."] * 3, fontsize=5.3)
    ax.tick_params(axis="x", pad=1.5)
    for j, a in enumerate(arms):
        ax.text(2.2 * j + 0.5, -0.13, SNAME[a].replace(" genome", "\ngenome").replace("Stain jitter", "Stain\njitter"),
                transform=matplotlib.transforms.blended_transform_factory(ax.transData, ax.transAxes),
                ha="center", va="top", fontsize=6.2, color=COL[a])
    ax.set_xlim(-0.5, 5.9); ax.grid(axis="x", visible=False)
    ax.set_title("(b) Averaging helps the genome", loc="left", fontsize=7.4)
    save(fig, "fig_averaging")


def fig_hosp6(D):
    sel = D["sel"]; p = pc[pc.kind == "swa"]
    arms = ["random13", "cmamae", "r13gao", "targeted"]
    panels = [(0, "H0"), (1, "H1"), (2, "H2, new scanner"), (3, "H3"), (4, "H4"), ("pcam", "PCam, external")]
    fig, axes = plt.subplots(1, 6, figsize=(TEXTW, 1.5), gridspec_kw={"wspace": 0.5})
    for ax, (hh, title) in zip(axes, panels):
        allv = []
        for j, a in enumerate(arms):
            v = p[p.arm == a].acc.values if hh == "pcam" else sel[(sel.arm == a) & (sel.hosp == hh)].r1.values
            allv += list(v)
            ax.scatter(j + np.linspace(-0.14, 0.14, len(v)), v, s=6, marker=MRK[a], color=COL[a], edgecolor="white",
                       lw=0.2, zorder=3)
            mean_tick(ax, j, v.mean(), False, half=0.32, lw=1.3)
        erm = (p[p.arm == "erm"].acc.mean() if hh == "pcam" else sel[(sel.arm == "erm") & (sel.hosp == hh)].r1.mean())
        lo, hi = min(allv), max(allv); pad = 0.12 * (hi - lo)
        ax.set_ylim(lo - 2.2 * pad, hi + pad)
        ax.text(0.5, 0.015, f"ERM {erm:.0f}", transform=ax.transAxes, ha="center", va="bottom", fontsize=5.9,
                color=INK2)
        if hh == 2:
            ax.axhline(94.6, color=PUBC, lw=0.6, ls=(0, (2, 2)), zorder=1)
            ax.text(3.55, 94.5, "ContriMix", fontsize=5.6, color=INK2, ha="right", va="top")
        ax.set_xticks([]); ax.set_xlim(-0.6, 3.6); ax.grid(axis="x", visible=False)
        ax.set_title(title, fontsize=7.2, fontweight="bold" if hh in (2, "pcam") else "normal", pad=3)
        ax.tick_params(axis="y", labelsize=6.2)
    axes[0].set_ylabel("Accuracy (%)")
    h = [Line2D([], [], marker=MRK[a], ls="", ms=3.6, mfc=COL[a], mec="white", label=NAME[a]) for a in arms]
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=4, handletextpad=0.2,
               columnspacing=1.4, fontsize=6.6)
    save(fig, "fig_hosp6")


def fig_genes(D):
    gg = D["gg"]
    fig, axes = plt.subplots(1, 2, figsize=(COLW, 1.4), gridspec_kw={"width_ratios": [1.15, 1], "wspace": 0.95})
    ax = axes[0]
    items = [("r13_stain", "only stain genes"), ("r13_nostain", "without stain"), ("r13_notone", "without tone"),
             ("r13_nooptics", "without optics"), ("r13_noacq", "without acquisition")]
    for i, (a, lab) in enumerate(items):
        q = gg[(gg["where"] == "official split (B)") & (gg.arm == a)].iloc[0]
        y = len(items) - 1 - i
        ax.plot([100 * q.lo, 100 * q.hi], [y, y], color=COL["random13"], lw=1.1, solid_capstyle="butt")
        ax.scatter([100 * q.delta], [y], s=13, color=COL["random13"], edgecolor="white", lw=0.4, zorder=3)
    ax.axvline(0, color=INK2, lw=0.7)
    ax.set_yticks(range(len(items))); ax.set_yticklabels([l for _, l in items][::-1], fontsize=6.4)
    ax.grid(axis="y", visible=False); ax.set_xlabel("Change on H2 (points)")
    ax.set_title("(a) Remove one gene group", loc="left", fontsize=7.2, x=-0.7)
    ax = axes[1]
    for k in range(5):
        q = gg[(gg["where"] == f"fold {k}") & (gg.arm == "r13_stain")].iloc[0]
        c = HARDC if k == 2 else PUBC
        ax.plot([k, k], [100 * q.lo, 100 * q.hi], color=c, lw=1.1, solid_capstyle="butt")
        ax.scatter([k], [100 * q.delta], s=13, color=c, edgecolor="white", lw=0.4, zorder=3)
    ax.axhline(0, color=INK2, lw=0.7)
    ax.set_xticks(range(5)); ax.set_xticklabels([f"H{k}" for k in range(5)], fontsize=6.4)
    ax.get_xticklabels()[2].set_color(HARDC); ax.get_xticklabels()[2].set_fontweight("bold")
    ax.set_xlabel("Held-out hospital"); ax.set_ylabel("Change (points)", labelpad=1)
    ax.grid(axis="x", visible=False)
    ax.set_title("(b) Only stain genes", loc="left", fontsize=7.2)
    save(fig, "fig_genes")


def build_tables_v5(D):
    r0, r1 = D["r0"], D["r1"]
    N = NUM
    pm2 = lambda a, q: pm(q[a])
    # The two Camelyon17 leaderboards of WILDS (labelled data only; with unlabelled data), read on 4 Dec 2026.
    # Published numbers, cited and not generated. Left out: two ERM duplicates (random search 70.8, the same
    # recipe as the grid-search ERM), IRMX (65.5 and 74.0), CGD (69.4), AFN (83.2), the unlabelled CORAL (77.9)
    # and three entries with a non-default network (H&E jitter on SE-ResNeXt 91.6, JTT 63.8, MixUp 63.5).
    pmt = lambda m, sd: "%.1f\\ensuremath{\\,\\pm\\,}%.1f" % (m, sd)
    groups = [
        ("Labelled training hospitals only~\\cite{koh2021wilds,wildsleaderboard}", [
            ("CORAL~\\cite{sun2016deep}", 59.5, 7.7), ("IRM~\\cite{arjovsky2019invariant}", 64.2, 8.1),
            ("Group DRO~\\cite{sagawa2020distributionally}", 68.4, 7.3), ("ERM", 70.3, 6.4),
            ("Fish~\\cite{shi2022gradient}", 74.7, 7.1), ("LISA~\\cite{yao2022improving}", 77.1, 6.9),
            ("RandAugment~\\cite{cubuk2020randaugment}", 82.0, 7.4),
            ("Targeted stain jitter~\\cite{gao2023targeted}", 92.1, 3.1),
            ("ContriMix~\\cite{nguyen2023contrimix}", 94.6, 1.2)]),
        ("With unlabelled patches, test hospital included~\\cite{sagawa2022extending}", [
            ("Pseudo-Label", 67.7, 8.2), ("DANN", 68.4, 9.2), ("FixMatch", 71.0, 4.9), ("Noisy Student", 86.7, 1.7),
            ("SwAV", 91.4, 2.0), ("ICON~\\cite{yue2023make}", 93.8, 0.3),
            ("Connect Later~\\cite{qu2024connect}", 95.0, 0.9)]),
        ("Pretrained on external data$^{\\dagger}$", [
            ("MBDG~\\cite{robey2021model}", 93.3, 1.0), ("CLIP ViT-L/14~\\cite{kumar2024finetune}", 96.5, 0.4)]),
    ]
    out = ["\\begin{tabular}{@{}lr@{}}", "\\toprule", "Method & Test accuracy (\\%) \\\\"]
    for head_, rows_ in groups:
        out += ["\\midrule", "\\multicolumn{2}{@{}l}{\\emph{%s}} \\\\" % head_]
        out += ["%s & %s \\\\" % (n_, pmt(m_, s_)) for n_, m_, s_ in rows_]
    out += ["\\midrule", "\\multicolumn{2}{@{}l}{\\emph{This work: labelled training hospitals only, from scratch, 10 seeds}} \\\\",
            "Sampled genome, single checkpoint & %s \\\\" % pm(r0.random13),
            "Searched genome (CMA-MAE), averaged weights & %s \\\\" % pm(r1.cmamae),
            "\\textbf{Sampled genome, averaged weights} & \\textbf{%s} \\\\" % pm(r1.random13),
            "\\bottomrule", "\\end{tabular}", ""]
    # how the sampled genome compares with every published entry (the full leaderboards hold 27 entries)
    pub = [m_ for _, rows_ in groups for _, m_, _ in rows_]
    pub_sd = [s_ for _, rows_ in groups for _, _, s_ in rows_]
    ours_m, ours_sd = float(r1.random13.mean()), float(r1.random13.std(ddof=1))
    put("LBshown", str(len(pub)))
    put("LBabove", str(sum(m_ > ours_m for m_ in pub)))
    put("LBbelow", str(sum(m_ < ours_m for m_ in pub)))
    put("LBsdSmaller", str(sum(s_ < ours_sd for s_ in pub_sd)))
    inrules = [m_ for _, m_, _ in groups[0][1]]
    put("LBinRules", str(len(inrules)))
    put("LBvsERMpub", f(ours_m - 70.3, 1))
    put("LBvsBestInRules", sg(ours_m - max(inrules), 1))
    put("LBvsLISA", f(ours_m - 77.1, 1))                     # best general-purpose DG algorithm on the leaderboard
    put("LBvsRandAug", f(ours_m - 82.0, 1))
    put("LBvsCM", f(ours_m - 94.6, 1))
    put("LBvsCL", f(ours_m - 95.0, 1))                       # best entry that uses unlabelled data
    assert sum(m_ > ours_m for m_ in pub) == 1, "the text says that only one published entry has a higher mean"
    assert all(s_ > ours_sd for s_ in pub_sd), "the text says that no published entry has a smaller seed SD"
    write("tab_compare.tex", "\n".join(out))

    Y, X = "\\checkmark", "\\texttimes"
    rows = [
        ["\\multicolumn{3}{@{}l}{\\emph{Round 2, registered before its 35 runs (commit \\texttt{72586c2})}}"],
        ["Searched genome non-inferior to ContriMix on H2 (margin 1 point)",
         f"{N['HoneDiff']} [{N['HoneLo']}, {N['HoneHi']}], $p={strip(N['HoneP'])}$", Y],
        ["\\quad and better than ContriMix", f"$p={strip(N['HoneSupP'])}$", X],
        ["Searched genome beats stain jitter on H2", f"{N['HtwoDiff']}, {N['HtwoWins']} of 10 seeds", Y],
        ["Averaging helps it more than stain jitter", f"{N['GainCM']} vs.\\ {N['GainTG']}", Y],
        ["Its predicted tumour rate is less biased", f"{N['BiasCM']} vs.\\ {N['BiasTG']} points", Y],
        ["\\multicolumn{3}{@{}l}{\\emph{Round 3, registered before its 38 runs (commit \\texttt{2885a65})}}"],
        ["Averaging helps on H0, H3 and H4", f"{N['Gone']}, {N['GoneW']} of {N['GoneN']} pairs", Y],
        ["Searched genome differs from stain jitter on H0, H3, H4", f"{N['Gtwo']}, $p={strip(N['GtwoP'])}$", X],
        ["Union beats the sampled genome on H1 (selection)", f"{N['Uone']}, $p={strip(N['UoneP'])}$", X],
        ["Union non-inferior to ContriMix on H2", f"$p={strip(N['UtwoP'])}$", Y],
        ["Union differs from its parts on H0, H3, H4",
         f"$p_{{\\mathrm{{Holm}}}}\\ge{strip(min(N['UthreeRTHolm'], N['UthreeTGHolm'], key=float))}$", X],
        ["Searched genome beats stain jitter on PCam", f"{N['Eone']}, {N['EoneW']} of {N['EoneN']} seeds", Y],
        ["Some method within 1 point of the best on every hospital", "none", X],
    ]
    out = ["\\begin{tabular}{@{}>{\\raggedright\\arraybackslash}p{0.49\\columnwidth}"
           ">{\\raggedright\\arraybackslash}p{0.31\\columnwidth}c@{}}", "\\toprule",
           "Registered prediction & Result (points) & Supported \\\\", "\\midrule"]
    for i, r in enumerate(rows):
        if i == 6:
            out.append("\\midrule")
        out.append(" & ".join(r) + " \\\\")
    out += ["\\bottomrule", "\\end{tabular}", ""]
    write("tab_prereg.tex", "\n".join(out))


# ================================================================= v6: explainability (xai.py) and results at a glance
XAI = os.environ.get("XAI_DIR", os.path.join(RES, "xai"))
XARMS = ["erm", "targeted", "random13", "cmamae"]
XK = {"erm": "ERM", "targeted": "TG", "random13": "RT", "cmamae": "CM"}
XHEAD = {"erm": "ERM", "targeted": "Stain jitter", "random13": "Sampled genome", "cmamae": "Searched genome"}
HOSPC = {0: "#E69F00", 1: "#56B4E9", 2: "#C9461E", 3: "#009E73", 4: "#CC79A7"}   # Okabe-Ito hues; H2 = HARDC
GROUPS = [("stain", "Stain"), ("tone", "Tone"), ("optics", "Optics"), ("acquisition", "Acquisition")]
GENE_LABEL = {"logscale_H": "haematoxylin scale", "logscale_E": "eosin scale", "shift_H": "haematoxylin shift",
              "shift_E": "eosin shift", "rot_deg": "stain rotation", "gain": "gain", "contrast": "contrast",
              "cast": "red-blue cast", "blur_r": "defocus", "sharpen": "sharpening", "scale": "magnification",
              "noise": "noise", "jpeg_q": "JPEG"}


def xai_load():
    rd = lambda n: pd.read_csv(os.path.join(XAI, f"xai_{n}.csv"))
    X = {n: rd(n) for n in ("models", "attribution", "genes", "recolour", "probes")}
    X["meta"] = json.load(open(os.path.join(XAI, "xai_meta.json")))
    if os.path.exists(os.path.join(XAI, "xai_genes2.csv")):     # xai.py --genes: flips against the identity genome
        X["genes2"] = rd("genes2")
    return X


def xai_numbers(X):
    """Numbers quoted from the explainability analysis (means over seeds; per-seed wins for the key contrasts)."""
    meta = X["meta"]
    put("XaiSeeds", str(len(meta["seeds"])))
    put("XaiNtwo", f"{meta['n_h2']:,}")
    put("XaiNhosp", f"{meta['n_hosp'] // 5}")
    put("XaiNig", f"{meta['n_ig']}"); put("XaiNsens", f"{meta['n_sens']}"); put("XaiSteps", f"{meta['ig_steps']}")
    put("XaiMinutes", f"{meta['minutes']:.0f}")
    sl = [str(s) for s in meta["seeds"]]
    put("XaiSeedList", ", ".join(sl[:-1]) + " and " + sl[-1] if len(sl) > 1 else sl[0])
    maps = os.path.join(XAI, "xai_maps.npz")                       # large, kept out of Git; rebuilt by xai.py
    n_stab = meta.get("n_stab") or (len(np.load(maps)["st_idx"]) if os.path.exists(maps)
                                    else int(X["recolour"].map_corr_n.max()))
    put("XaiNstab", str(n_stab))
    at = X["attribution"]
    seedwise = {}
    m = X["models"].groupby("arm").mean(numeric_only=True)
    g6 = at[at.method == "gradcam6"].groupby("arm").mean(numeric_only=True)
    g3 = at[at.method == "gradcam3"].groupby("arm").mean(numeric_only=True)
    ig = at[at.method == "ig"].groupby("arm").mean(numeric_only=True)
    rc = X["recolour"].groupby("arm").mean(numeric_only=True)
    pr = X["probes"].groupby("arm").mean(numeric_only=True)
    ge = gene_flips(X)
    grp = ge.groupby(["arm", "group"]).flip.mean()
    put("XigDelta", f"{100 * at[at.method == 'ig'].ig_delta_rel.median():.0f}")
    for a in XARMS:
        k = XK[a]
        put(f"Xacc{k}", f(100 * m.loc[a, "acc"], 1))
        put(f"Xcentre{k}", f(100 * g6.loc[a, "centre_tumour"], 1))
        put(f"XcentreThree{k}", f(100 * g3.loc[a, "centre_tumour"], 1))
        put(f"XcentreIG{k}", f(100 * ig.loc[a, "centre_tumour"], 1))
        put(f"Xnuc{k}", f(ig.loc[a, "nuc_enrich_tumour"], 1))
        put(f"XnucShare{k}", f(100 * ig.loc[a, "nuc_share_tumour"], 0))
        # deletion check: extra drop in log-odds for the top pixels over the shifted mask (same patches, so the
        # difference of the means; a ratio is unstable because the control drop can be ~0 or negative for ERM)
        put(f"Xdel{k}", f(g6.loc[a, "del_top"] - g6.loc[a, "del_ctrl"], 2))
        put(f"XdelIG{k}", f(ig.loc[a, "del_top"] - ig.loc[a, "del_ctrl"], 2))
        put(f"XdelTop{k}", f(g6.loc[a, "del_top"], 2)); put(f"XdelCtrl{k}", f(g6.loc[a, "del_ctrl"], 2))
        put(f"XigDelta{k}", f(100 * ig.loc[a, "ig_delta_rel"], 0))
        put(f"Xstab{k}", f(rc.loc[a, "map_corr_tumour"], 2))
        put(f"Xrec{k}", f(100 * rc.loc[a, "acc"], 1))
        put(f"XrecFlip{k}", f(100 * rc.loc[a, "flip"], 1))
        put(f"XrecGain{k}", sg(100 * (rc.loc[a, "acc"] - m.loc[a, "acc"]), 1))
        for gname, lab in GROUPS:
            put(f"Xflip{lab}{k}", f(100 * grp.loc[(a, gname)], 1))
        put(f"XflipAll{k}", f(100 * ge[ge.arm == a].flip.mean(), 1))
        put(f"XidFlip{k}", f(100 * identity_flips(X).loc[a].mean(), 1))
        put(f"Xph{k}", f(100 * pr.loc[a, "probe_hospital"], 1))
        put(f"Xpc{k}", f(100 * pr.loc[a, "probe_class"], 1))
    put("XnucAreaRT", f(100 * ig.loc["random13", "nuc_area_tumour"], 0))
    # share of ERM's gap to the sampled genome on the H2 sample that recolouring alone recovers
    gap = m.loc["random13", "acc"] - m.loc["erm", "acc"]
    put("XgapERM", f(100 * gap, 1))
    put("XrecShareERM", f(100 * (rc.loc["erm", "acc"] - m.loc["erm", "acc"]) / gap, 0))
    # per-seed contrasts: genome (sampled) against ERM, paired by seed
    rcs = X["recolour"].groupby(["arm", "seed"]).mean(numeric_only=True)
    prs = X["probes"].set_index(["arm", "seed"])
    for metric, frame, better in (("map_corr_tumour", rcs, "higher"), ("flip", rcs, "lower"),
                                  ("probe_hospital", prs, "lower")):
        e, r = frame.loc["erm"][metric], frame.loc["random13"][metric]
        seedwise[metric] = int(((r > e) if better == "higher" else (r < e)).sum())
    put("XstabWins", str(seedwise["map_corr_tumour"])); put("XrecWins", str(seedwise["flip"]))
    put("XphWins", str(seedwise["probe_hospital"]))
    for a in XARMS:                                # every gene, for sentences (worse bound, mean over seeds)
        pg = ge[ge.arm == a].groupby("gene").flip.mean()
        for gname, gk in GENE_KEY.items():
            put(f"Xg{gk}{XK[a]}", f(100 * pg.loc[gname], 1))
    for a in XARMS:
        w = ge[ge.arm == a].groupby("gene").flip.mean().sort_values(ascending=False)
        put(f"XworstGene{XK[a]}", GENE_LABEL[w.index[0]]); put(f"XworstGene{XK[a]}flip", f(100 * w.iloc[0], 1))
    return X


def gene_flips(X):
    """Flip rate of each gene = the worse of its two bounds (per arm and seed), with the gene group attached.
    With xai_genes2.csv the flips are counted against the identity-genome output (JPEG at quality 95), which
    isolates the gene; otherwise against the clean patch."""
    if "genes2" in X:
        ge = X["genes2"][X["genes2"].gene != "identity"].rename(columns={"flip_ident": "flipx"})
        g = ge.groupby(["arm", "seed", "gene"]).flipx.max().rename("flip").reset_index()
    else:
        ge = X["genes"][X["genes"].gene != "identity"]
        g = ge.groupby(["arm", "seed", "gene"]).flip.max().reset_index()
    g["group"] = g.gene.map(GENE_GROUP)
    return g


def identity_flips(X):
    """Per arm and seed: decisions flipped by the identity genome itself (JPEG at quality 95) against the clean patch."""
    src = X["genes2"] if "genes2" in X else X["genes"]
    col = "flip_ident" if "genes2" in X else "flip"
    return src[src.gene == "identity"].groupby(["arm", "seed"])[col].mean()


def build_xai_table(X):
    """Table: explainability metrics by method (means over seeds)."""
    rows = [
        ("Accuracy on the H2 sample (\\%)", "Xacc"),
        ("\\quad after recolouring (\\%)", "Xrec"),
        ("Grad-CAM in label region (\\%)$^{a}$", "Xcentre"),
        ("IG on nuclei vs.\\ area ($\\times$)", "Xnuc"),
        ("Deletion check (log-odds)$^{b}$", "Xdel"),
        ("Map agreement, recoloured ($r$)", "Xstab"),
        ("Flipped by recolouring (\\%)", "XrecFlip"),
        ("Flipped by one gene (\\%)$^{c}$", "XflipAll"),
        ("Hospital probe (\\%)$^{d}$", "Xph"),
        ("Class probe (\\%)", "Xpc"),
    ]
    head = ["", "ERM", "Jitter", "Sampled", "Searched"]
    body = [[lab] + [NUM[f"{key}{XK[a]}"] for a in XARMS] for lab, key in rows]
    write("tab_xai.tex", tabular("@{}lrrrr@{}", head, body, mids=(2, 5, 8)))


def build_xai_seed_table(X):
    """Supplement table: the main explainability metrics per model (arm and seed), with its round-two run ID."""
    m = X["models"].set_index(["arm", "seed"])
    rc = X["recolour"].groupby(["arm", "seed"]).mean(numeric_only=True)
    pr = X["probes"].set_index(["arm", "seed"])
    ge = gene_flips(X).groupby(["arm", "seed"]).flip.mean()
    rows, mids = [], []
    for a in XARMS:
        seeds = sorted(m.loc[a].index)
        if rows:
            mids.append(len(rows))
        for s in seeds:
            k = (a, s)
            rows.append([f"\\texttt{{W2-{a}-s{s}}}",
                         f(100 * m.loc[k, "acc"], 1), f(100 * rc.loc[k, "acc"], 1), f(100 * rc.loc[k, "flip"], 1),
                         f(rc.loc[k, "map_corr_tumour"], 2), f(100 * ge.loc[k], 1),
                         f(100 * pr.loc[k, "probe_hospital"], 1)])
    head = ["Run", "Acc.", "Recol.", "Flip", "$r$", "Gene", "Hosp."]
    write("tab_xai_seeds.tex", tabular("@{}lrrrrrr@{}", head, rows, mids=tuple(mids)))
    # recolouring by target hospital (means over seeds), for the supplement text
    rt = X["recolour"].groupby(["arm", "target"]).mean(numeric_only=True)
    for a in XARMS:
        for h in (0, 3, 4):
            put(f"XrecH{'ADE'[(0, 3, 4).index(h)]}{XK[a]}", f(100 * rt.loc[(a, h), "acc"], 1))


def build_glance(D, X):
    """Table I: the main results at a glance (averaged weights)."""
    r1 = D["r1"]
    best = lambda vals, lower=False: [("\\textbf{%s}" % v) if float(v) == (min if lower else max)(map(float, vals))
                                      else v for v in vals]
    five = [NUM[f"{XK[a]}five"] for a in XARMS]
    gap = [NUM[f"{XK[a]}gap"] for a in XARMS]
    pc_ = [NUM[f"{XK[a]}pc"] for a in XARMS]
    mins = [f"{r1[a].dropna().min():.2f}" for a in XARMS]
    for a, v in zip(XARMS, mins):
        if a != "random13":
            put(f"{XK[a]}hTwoMin", v)
    gpu = [f"{float(NUM[XK[a] + 'minutes']) / 60:.1f}" for a in XARMS]
    means = [f"{r1[a].dropna().mean():.2f}" for a in XARMS]
    sds = [f"{r1[a].dropna().std(ddof=1):.2f}" for a in XARMS]
    rows = [["Unseen test hospital H2"] + best(means),
            ["\\quad seed standard deviation"] + best(sds, lower=True),
            ["\\quad lowest of the seeds"] + best(mins),
            ["Five held-out hospitals, mean"] + best(five),
            ["\\quad largest gap to the best"] + best(gap, lower=True),
            ["External PCam test"] + best(pc_),
            ["Flipped by recolouring (\\%)"] + best([NUM[f"XrecFlip{XK[a]}"] for a in XARMS], lower=True),
            ["Hospital probe (\\%)"] + best([NUM[f"Xph{XK[a]}"] for a in XARMS], lower=True),
            ["GPU-hours per run"] + gpu]
    head = ["", "ERM", "Jitter", "Sampled", "Searched"]
    write("tab_glance.tex", tabular("@{}>{\\raggedright\\arraybackslash}p{0.38\\columnwidth}rrrr@{}", head, rows,
                                    mids=(6, 8)))


def _cam(g, size=96):
    """Bilinear upsampling of a Grad-CAM map to the patch size, scaled to its maximum (zeros stay zeros)."""
    import torch
    import torch.nn.functional as Fnn
    t = Fnn.interpolate(torch.tensor(g, dtype=torch.float32)[None, None], size=(size, size), mode="bilinear",
                        align_corners=False)[0, 0].numpy()
    return t / t.max() if t.max() > 0 else t


def _gray(im):
    return np.repeat((im.astype(np.float32) @ np.array([0.299, 0.587, 0.114]) / 255)[..., None], 3, 2)


def fig_xai_maps(X):
    """Fig: Grad-CAM of ERM and of the sampled genome on test-hospital patches, before and after recolouring to the
    colours of training hospital H0, and Integrated Gradients of the sampled genome. Examples are drawn at random
    (fixed seed) within two categories that are fixed in advance."""
    from scipy.ndimage import gaussian_filter
    M = np.load(os.path.join(XAI, "xai_maps.npz"))
    x, y, ig_idx, st_idx = M["x"], M["y"], M["ig_idx"], M["st_idx"]
    lo = {a: M[f"lo_{a}"] for a in ("erm", "random13")}
    lor = {a: M[f"lor0_{a}"] for a in ("erm", "random13")}
    sig = lambda v: 1 / (1 + np.exp(-v))
    rng = np.random.default_rng(0)
    cats = [("Tumour,\nmissed by ERM", [i for i in ig_idx if y[i] == 1 and lo["erm"][i] <= 0 and lo["random13"][i] > 0]),
            ("Tumour,\nfound by both", [i for i in ig_idx if y[i] == 1 and lo["erm"][i] > 0 and lo["random13"][i] > 0])]
    picks = [(lab, int(rng.choice(c))) for lab, c in cats if len(c)]
    cols = ["Test patch (H2)", "ERM", "Sampled genome", "Sampled genome, IG", "Recoloured to H0", "ERM", "Sampled genome"]
    fig, axes = plt.subplots(len(picks), len(cols), figsize=(TEXTW, 1.07 * len(picks) + 0.28),
                             gridspec_kw={"wspace": 0.04, "hspace": 0.06})
    axes = np.atleast_2d(axes)
    cmap = plt.get_cmap("inferno")

    def show(ax, im, heat=None, p=None):
        if heat is None:
            ax.imshow(im, interpolation="none")
        else:
            ax.imshow(_gray(im) * 0.85, interpolation="none")
            rgba = cmap(heat); rgba[..., 3] = 0.15 + 0.7 * heat
            ax.imshow(rgba, interpolation="none")
        ax.add_patch(Rectangle((31.5, 31.5), 32, 32, fc="none", ec="white", lw=0.6, ls=(0, (2, 1.5))))
        if p is not None:
            ax.text(3, 92, f"P = {p:.2f}", color="white", fontsize=6.2, va="bottom", ha="left",
                    bbox=dict(boxstyle="round,pad=0.15", fc="black", ec="none", alpha=0.55))
        clean_axes(ax)

    for r, (lab, i) in enumerate(picks):
        j_ig = int(np.where(ig_idx == i)[0][0]); j_st = int(np.where(st_idx == i)[0][0])
        xr = M["xr0"][j_st]
        igm = np.clip(M["ig_random13"][j_ig].astype(np.float32), 0, None)
        igm = gaussian_filter(igm, 1.2); igm = np.clip(igm / (np.percentile(igm, 99.5) + 1e-12), 0, 1)
        show(axes[r, 0], x[i])
        show(axes[r, 1], x[i], _cam(M["gc6_erm"][i]), sig(lo["erm"][i]))
        show(axes[r, 2], x[i], _cam(M["gc6_random13"][i]), sig(lo["random13"][i]))
        show(axes[r, 3], x[i], igm)
        show(axes[r, 4], xr)
        show(axes[r, 5], xr, _cam(M["gc6r0_erm"][j_st]), sig(lor["erm"][i]))
        show(axes[r, 6], xr, _cam(M["gc6r0_random13"][j_st]), sig(lor["random13"][i]))
        axes[r, 0].set_ylabel(lab, fontsize=6.6, color=INK, labelpad=3)
    for c, t in enumerate(cols):
        axes[0, c].set_title(t, fontsize=6.8, color=INK, pad=2.5)
    # brackets over the two halves
    for c0, c1, t in ((0, 3, "Original test-hospital patch"), (4, 6, "Same patch, recoloured to a training hospital")):
        b0, b1 = axes[0, c0].get_position(), axes[0, c1].get_position()
        yb = b0.y1 + 0.085 / (1.07 * len(picks) + 0.28) * 3.4
        fig.add_artist(Line2D([b0.x0 + 0.004, b1.x1 - 0.004], [yb, yb], color=INK2, lw=0.6))
        fig.text((b0.x0 + b1.x1) / 2, yb + 0.006, t, ha="center", va="bottom", fontsize=7, color=INK, fontweight="bold")
    save(fig, "fig_xai_maps")
    return picks


XSHORT = {"erm": "ERM", "targeted": "Jitter", "random13": "Sampled", "cmamae": "Searched"}


def fig_xai_space(X):
    """Fig: (a) how often single physical changes flip decisions, by gene and method (counted against the identity
    genome), with the identity genome itself and recolouring as extra rows; (b) accuracy on the H2 sample before and
    after recolouring to the training-hospital colours, one pair per seed; (c) hospital recovered from the pooled
    features by a linear probe, one marker per seed (chance 20%)."""
    ge = gene_flips(X)
    genes = [g for g in E_GENES_ORDER if g in set(ge.gene)]
    mat = np.array([[100 * ge[(ge.arm == a) & (ge.gene == g)].flip.mean() for a in XARMS] for g in genes])
    rc = X["recolour"].groupby("arm").flip.mean()
    idf = identity_flips(X).groupby("arm").mean()
    mat = np.vstack([mat, [100 * idf.loc[a] for a in XARMS], [100 * rc.loc[a] for a in XARMS]])
    labels = [GENE_LABEL[g] for g in genes] + ["identity (JPEG 95)", "recolour to H0, H3, H4"]
    fig = plt.figure(figsize=(TEXTW, 2.15))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.32, 0.95, 0.9], wspace=0.36, left=0.115, right=0.995, top=0.86,
                          bottom=0.11)
    # (a) per-gene flips
    ax = fig.add_subplot(gs[0])
    vmax = max(30.0, mat.max())
    ax.imshow(mat, cmap="Oranges", vmin=0, vmax=vmax, aspect="auto")
    for i_ in range(mat.shape[0]):
        for j_ in range(mat.shape[1]):
            v = mat[i_, j_]
            ax.text(j_, i_, f"{v:.0f}" if v >= 0.5 else ("<1" if v > 0 else "0"), ha="center", va="center",
                    fontsize=5.8, color="white" if v > 0.55 * vmax else INK)
    ax.set_xticks(range(len(XARMS))); ax.set_xticklabels([XHEAD[a].replace(" genome", "\ngenome") for a in XARMS],
                                                          fontsize=6.2)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=6.0)
    ax.tick_params(length=0); ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    bounds = [0]
    for gname, _ in GROUPS:
        bounds.append(bounds[-1] + sum(GENE_GROUP.get(g) == gname for g in genes))
    for b in bounds[1:]:
        ax.axhline(b - 0.5, color="white", lw=1.4)
    ax.set_title("(a) Decisions flipped (%)", loc="left", fontsize=7.2, x=-0.62, y=1.13)
    # (b) recolouring: accuracy before (hollow) and after (filled), one pair per seed
    ax = fig.add_subplot(gs[1])
    m = X["models"].set_index(["arm", "seed"]).acc * 100
    rca = X["recolour"].groupby(["arm", "seed"]).acc.mean() * 100
    for j, a in enumerate(XARMS):
        seeds = sorted(m.loc[a].index)
        for i, sd in enumerate(seeds):
            dx = (i - (len(seeds) - 1) / 2) * 0.08
            x0, x1 = j - 0.2 + dx, j + 0.2 + dx
            y0, y1 = m.loc[(a, sd)], rca.loc[(a, sd)]
            ax.plot([x0, x1], [y0, y1], color=COL[a], lw=0.7, zorder=2)
            ax.scatter([x0], [y0], s=10, marker=MRK[a], facecolor="white", edgecolor=COL[a], lw=0.7, zorder=3)
            ax.scatter([x1], [y1], s=10, marker=MRK[a], color=COL[a], edgecolor="white", lw=0.2, zorder=3)
    ax.set_xticks(range(len(XARMS))); ax.set_xticklabels([XSHORT[a] for a in XARMS], fontsize=6.2)
    ax.set_xlim(-0.6, len(XARMS) - 0.4); ax.grid(axis="x", visible=False)
    ax.set_ylim(60, 100)
    ax.set_ylabel("Accuracy on the H2 sample (%)", fontsize=6.8)
    ax.tick_params(axis="y", labelsize=6.2)
    ax.set_title("(b) Recoloured to training colours", loc="left", fontsize=7.2)
    h = [Line2D([], [], ls="", marker="o", ms=3.2, mfc="white", mec=INK2, mew=0.7, label="original"),
         Line2D([], [], ls="", marker="o", ms=3.2, mfc=INK2, mec="white", mew=0.2, label="recoloured")]
    ax.legend(handles=h, loc="lower right", fontsize=6.0, handletextpad=0.1, borderaxespad=0.2)
    # (c) hospital probe on the pooled features
    ax = fig.add_subplot(gs[2])
    pr = X["probes"].set_index(["arm", "seed"]).probe_hospital * 100
    for j, a in enumerate(XARMS):
        v = pr.loc[a].values
        ax.scatter(j + np.linspace(-0.12, 0.12, len(v)), v, s=10, marker=MRK[a], color=COL[a], edgecolor="white",
                   lw=0.2, zorder=3)
        mean_tick(ax, j, v.mean(), False, half=0.3, lw=1.3)
    ax.axhline(20, color=PUBC, lw=0.6, ls=(0, (2, 2)), zorder=1)
    ax.text(len(XARMS) - 0.5, 21.5, "chance", fontsize=5.8, color=INK2, ha="right", va="bottom")
    ax.set_ylim(0, 60); ax.set_xlim(-0.6, len(XARMS) - 0.4)
    ax.set_xticks(range(len(XARMS))); ax.set_xticklabels([XSHORT[a] for a in XARMS], fontsize=6.2)
    ax.grid(axis="x", visible=False); ax.tick_params(axis="y", labelsize=6.2)
    ax.set_ylabel("Hospital recovered (%)", fontsize=6.8)
    ax.set_title("(c) Hospital in the features", loc="left", fontsize=7.2)
    save(fig, "fig_xai_space")


def fig_xai_tsne(X):
    """Supplement figure: t-SNE of the pooled features of patches from all five hospitals, one panel per method
    (first seed), coloured by hospital, with that model's hospital-probe accuracy."""
    M = np.load(os.path.join(XAI, "xai_maps.npz"))
    s0 = X["meta"]["seeds"][0]
    pr = X["probes"].set_index(["arm", "seed"]).probe_hospital * 100
    hh = M["tsne_hosp"]
    order = np.argsort(hh == 2)                       # H2 drawn last, on top
    fig, axes = plt.subplots(1, len(XARMS), figsize=(TEXTW, 1.95), gridspec_kw={"wspace": 0.06})
    for ax, a in zip(axes, XARMS):
        Z = M[f"tsne_{a}"]
        ax.scatter(Z[order, 0], Z[order, 1], s=1.6, c=[HOSPC[h] for h in hh[order]], lw=0, alpha=0.85,
                   rasterized=True)
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_color(AXIS)
        ax.set_title(f"{XHEAD[a]}: probe {pr.loc[(a, s0)]:.0f}%", loc="left", fontsize=7.0)
    h = [Line2D([], [], ls="", marker="o", ms=3.2, color=HOSPC[k], label=f"H{k}" + (" (test)" if k == 2 else ""))
         for k in range(5)]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, -0.07), ncol=5, handletextpad=0.1,
               columnspacing=1.0, fontsize=6.6)
    save(fig, "fig_xai_tsne")


GENE_KEY = {"logscale_H": "Hscale", "logscale_E": "Escale", "shift_H": "Hshift", "shift_E": "Eshift", "rot_deg": "Rot",
            "gain": "Gain", "contrast": "Contrast", "cast": "Cast", "blur_r": "Blur", "sharpen": "Sharpen",
            "scale": "Mag", "noise": "Noise", "jpeg_q": "Jpeg"}
E_GENES_ORDER = ["logscale_H", "logscale_E", "shift_H", "shift_E", "rot_deg", "gain", "contrast", "cast",
                 "blur_r", "sharpen", "scale", "noise", "jpeg_q"]
GENE_GROUP = {"logscale_H": "stain", "logscale_E": "stain", "shift_H": "stain", "shift_E": "stain",
              "rot_deg": "stain", "gain": "tone", "contrast": "tone", "cast": "tone", "blur_r": "optics",
              "sharpen": "optics", "scale": "optics", "noise": "acquisition", "jpeg_q": "acquisition"}


def xai_assets(D):
    """Explainability numbers, tables and figures from ../results/xai (xai.py). The CSVs are in Git; the image file
    xai_maps.npz is not (about 50 MB), so without it the two XAI figures are kept as they are."""
    X = xai_numbers(xai_load())
    build_xai_table(X)
    build_xai_seed_table(X)
    build_glance(D, X)
    if os.path.exists(os.path.join(XAI, "xai_maps.npz")):
        fig_xai_maps(X)
        fig_xai_space(X)
        fig_xai_tsne(X)                            # supplement
    else:
        print("xai_maps.npz missing (run xai.py --run): the XAI figures were not regenerated")


def figures_v5(D):
    imgs, pool = demo_patches()
    fig_leaderboard(D); fig_pipeline(imgs, pool); fig_atlas(imgs, pool); fig_search(D); fig_averaging(D)
    fig_hosp6(D); fig_genes(D)
    build_tables_v5(D)
    xai_assets(D)                                  # v6: explainability + Table I


def main():
    os.makedirs(GEN, exist_ok=True); os.makedirs(FIGD, exist_ok=True)
    D = build_numbers()
    build_tables(D)
    fig_errors(D)                                  # appendix
    figures_v5(D)
    for k, v in list(NUM.items()):                 # unsigned copies of signed values, for use in sentences
        if v.startswith((PLUS, MINUS)) and k + "U" not in NUM:
            NUM[k + "U"] = v[len(PLUS):]
    lines = ["\\makeatletter"]
    for k in sorted(NUM):
        lines.append(f"\\@namedef{{res@{k}}}{{{NUM[k]}}}")
    lines.append("\\makeatother")
    write("numbers.tex", "\n".join(lines) + "\n")
    print(f"wrote {len(NUM)} numbers, {len(glob.glob(os.path.join(GEN, 'tab_*.tex')))} tables, "
          f"{len(glob.glob(os.path.join(FIGD, '*.pdf')))} figures to {PAPER}")
    for k in sorted(NUM):
        print(f"  {k:18s} {NUM[k]}")


if __name__ == "__main__":
    main()
