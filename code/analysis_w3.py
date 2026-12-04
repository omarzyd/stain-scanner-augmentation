"""Round-3 analysis, exactly as pre-registered in paper/PREREG_W3.md (G1, G2, U1, U2, U3, E1 + descriptive tables).

Usage (from paper/code):  python analysis_w3.py  -> prints markdown; tables saved to ../results/analysis/tables/w3_*.csv
Reads ../results/esm-runs/results/*/metrics.json and ../results/external/pcam/pcam_metrics.csv.
Sources: scipy.stats ttest_rel / ttest_1samp / ttest_ind_from_stats docs; pandas pivot docs.          # GLUE
"""
import glob, json, os
import numpy as np, pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
OUT = os.path.join(RES, "analysis", "tables")
CM_MEAN, CM_SD, CM_N, DELTA = 94.6, 1.2, 10, 1.0          # ContriMix published, n = 10; margin from PREREG_W2/W3


def rows():
    """One row per (run, hospital) readout, in percent."""
    out = []
    for f in glob.glob(os.path.join(RES, "esm-runs", "results", "*", "metrics.json")):
        m = json.load(open(f))
        e, arm, s = m["exp"], m["arm"], m["seed"]
        if e not in ("W2", "W3", "L0", "L3"):
            continue
        base = dict(run=m["run_id"], exp=e, arm=arm, seed=s)
        sens = m.get("swa_sens") or {}
        if e in ("W2", "W3"):                                   # test hospital 2; hospital 1 = SWA on the val subset
            out.append(dict(base, hosp=2, r0=m["test_acc"], r1=m["test_acc_swa"], pos=m["pos_rate_swa"],
                            w3=sens.get("3", {}).get("test_acc_swa"), w7=sens.get("7", {}).get("test_acc_swa")))
            out.append(dict(base, hosp=1, r0=np.nan, r1=m["val_acc_swa"], pos=m.get("val_pos_rate_swa", np.nan),
                            w3=sens.get("3", {}).get("val_acc_swa"), w7=sens.get("7", {}).get("val_acc_swa")))
        else:
            h = m["split"]["test_hosps"][0]
            out.append(dict(base, hosp=h, r0=m["test_acc"], r1=m["test_acc_swa"], pos=m["pos_rate_swa"],
                            w3=sens.get("3", {}).get("test_acc_swa"), w7=sens.get("7", {}).get("test_acc_swa")))
            for k, x in (m.get("extra_tests") or {}).items():
                out.append(dict(base, hosp=x["test_hosp"], r0=x["test_acc"], r1=x["test_acc_swa"], pos=x["pos_rate_swa"],
                                w3=sens.get("3", {}).get(k, {}).get("test_acc_swa"),
                                w7=sens.get("7", {}).get(k, {}).get("test_acc_swa")))
    d = pd.DataFrame(out)
    for c in ("r0", "r1", "pos", "w3", "w7"):
        d[c] = 100 * d[c].astype(float)
    return d


def paired(a, b, alt="two-sided"):
    """a, b: Series indexed alike; returns n, mean diff, p, wins."""
    i = a.dropna().index.intersection(b.dropna().index)
    x = a[i] - b[i]
    return len(i), x.mean(), stats.ttest_rel(a[i], b[i], alternative=alt).pvalue, int((x > 0).sum())


def holm(ps):
    o = np.argsort(ps); adj = np.empty(len(ps)); run = 0
    for r, i in enumerate(o):
        run = max(run, min(1, (len(ps) - r) * ps[i])); adj[i] = run
    return adj


def main():
    os.makedirs(OUT, exist_ok=True)
    d = rows()
    new = d[d.exp.isin(["L0", "L3"])].copy(); new["key"] = new.hosp.astype(str) + "-" + new.seed.astype(str)
    P = lambda arm, col="r1": new[new.arm == arm].set_index("key")[col]
    print(f"# Round-3 results (code: analysis_w3.py; {d.run.nunique()} runs)\n")
    print("Runs per exp/arm:", d.drop_duplicates("run").groupby(["exp", "arm"]).size().to_dict(), "\n")

    # Five-hospital table. H1/H2: W2 for the W2 arms, W3 for r13gao. H0/H3/H4: L0/L3.
    sel = d[((d.hosp.isin([1, 2])) & (((d.exp == "W2") & (d.arm != "r13gao")) | (d.exp == "W3")))
            | (d.exp.isin(["L0", "L3"]))]
    t = sel.groupby(["arm", "hosp"]).r1.agg(["mean", "std", "size"]).round(2)
    tab = t["mean"].unstack(); n = t["size"].unstack()
    tab["mean5"] = tab[[0, 1, 2, 3, 4]].mean(axis=1); tab["worst"] = tab[[0, 1, 2, 3, 4]].min(axis=1)
    best = tab[[0, 1, 2, 3, 4]].max()
    tab["max_gap_to_best"] = (best - tab[[0, 1, 2, 3, 4]]).max(axis=1)
    tab.round(2).to_csv(os.path.join(OUT, "w3_five_hospitals.csv"))
    print("## Five hospitals, R1 (SWA 5-9), mean accuracy %\n"); print(tab.round(2).to_markdown()); print()
    print("seeds per cell:\n", n.to_markdown(), "\n")
    print("SD per cell:\n", t["std"].unstack().round(2).to_markdown(), "\n")
    gen = tab[(tab.mean5 == tab.mean5.drop("erm", errors="ignore").max()) & (tab.max_gap_to_best <= 1)]
    print("'Generalises across hospitals' rule met by:", list(gen.index) or "none", "\n")

    # G1, G2 (cmamae on hospitals 0, 3, 4; 9 hospital x seed pairs)
    print("## Hypotheses\n")
    g1 = paired(P("cmamae"), P("cmamae", "r0"), "greater")
    g2 = paired(P("cmamae"), P("targeted"))
    print(f"- G1 CMA-MAE R1-R0, h0/3/4: n={g1[0]}, diff {g1[1]:+.2f}, one-sided p={g1[2]:.2g}, positive {g1[3]}/{g1[0]}")
    for h in (0, 3, 4):
        q = new[(new.arm == "cmamae") & (new.hosp == h)]
        print(f"  - h{h}: R0 {q.r0.mean():.2f} -> R1 {q.r1.mean():.2f} ({len(q)} seeds)")
    print(f"- G2 CMA-MAE - targeted R1, h0/3/4: n={g2[0]}, diff {g2[1]:+.2f}, p={g2[2]:.2g}, CMA-MAE ahead {g2[3]}/{g2[0]}")
    for h in (0, 3, 4):
        a = new[(new.hosp == h)].pivot_table(index="seed", columns="arm", values="r1")
        print(f"  - h{h}: cmamae - targeted {(a.cmamae - a.targeted).mean():+.2f}")

    # U1: r13gao (W3) vs random13 (W2), hospital 1 SWA, seeds 10-19, one-sided
    h1 = d[(d.hosp == 1) & (((d.exp == "W3") & (d.arm == "r13gao")) | ((d.exp == "W2") & (d.arm == "random13")))]
    h1 = h1.pivot_table(index="seed", columns="arm", values="r1")
    u1 = paired(h1.r13gao, h1.random13, "greater")
    print(f"- U1 (selection) r13gao - random13 on h1: n={u1[0]}, diff {u1[1]:+.2f}, one-sided p={u1[2]:.2g}, ahead {u1[3]}/{u1[0]}"
          f" -> {'PASS: r13gao becomes the method' if u1[2] < .05 else 'FAIL: the genome alone stays the method'}")

    # U2: r13gao on hospital 2
    h2 = d[(d.hosp == 2) & (d.exp.isin(["W2", "W3"]))].pivot_table(index="seed", columns="arm", values="r1")
    x = h2.r13gao.dropna(); m, s, k = x.mean(), x.std(ddof=1), len(x)
    se = np.sqrt(s ** 2 / k + CM_SD ** 2 / CM_N)
    df = se ** 4 / ((s ** 2 / k) ** 2 / (k - 1) + (CM_SD ** 2 / CM_N) ** 2 / (CM_N - 1))
    p_ni = stats.t.sf((m - CM_MEAN + DELTA) / se, df)
    p_diff = stats.ttest_ind_from_stats(m, s, k, CM_MEAN, CM_SD, CM_N, equal_var=False).pvalue
    print(f"- U2 r13gao h2: {m:.2f} +/- {s:.2f} (n={k}); non-inferiority vs ContriMix p={p_ni:.2g}; two-sided Welch p={p_diff:.2g}")
    for b in ("random13", "targeted", "cmamae"):
        r = paired(h2.r13gao, h2[b]); print(f"  - paired vs {b}: diff {r[1]:+.2f}, p={r[2]:.2g} (n={r[0]})")

    # U3: r13gao vs random13 and targeted on h0/3/4, Holm over the two
    u3 = [paired(P("r13gao"), P(b)) for b in ("random13", "targeted")]
    adj = holm(np.array([u[2] for u in u3]))
    for b, u, pa in zip(("random13", "targeted"), u3, adj):
        print(f"- U3 r13gao - {b}, h0/3/4: n={u[0]}, diff {u[1]:+.2f}, p={u[2]:.2g}, Holm p={pa:.2g}, ahead {u[3]}/{u[0]}")

    # E1 + PCam table
    pc = pd.read_csv(os.path.join(RES, "external", "pcam", "pcam_metrics.csv"))
    pc[["acc", "auc", "pos_rate"]] *= 100
    s = pc[pc.kind == "swa"].pivot_table(index="seed", columns="arm", values="acc")
    e1 = paired(s.cmamae, s.targeted)
    print(f"- E1 PCam CMA-MAE - targeted (SWA): n={e1[0]}, diff {e1[1]:+.2f}, p={e1[2]:.2g}, ahead {e1[3]}/{e1[0]}")
    s0 = pc[pc.kind == "raw"].pivot_table(index="seed", columns="arm", values="acc")
    r0 = paired(s0.cmamae, s0.targeted)
    print(f"  - same on the standard checkpoint (R0): diff {r0[1]:+.2f}, p={r0[2]:.2g}")
    if "r13gao" in s:
        for b in ("random13", "targeted"):
            r = paired(s.r13gao, s[b]); print(f"  - PCam r13gao - {b} (SWA): diff {r[1]:+.2f}, p={r[2]:.2g} (n={r[0]})")
    pt = pc.groupby(["kind", "arm"]).agg(n=("acc", "size"), acc=("acc", "mean"), sd=("acc", "std"),
                                         auc=("auc", "mean"), pos_rate=("pos_rate", "mean")).round(2)
    pt.to_csv(os.path.join(OUT, "w3_pcam.csv"))
    print("\n## PCam test split (32,768 patches; true tumour rate 50.0%)\n"); print(pt.to_markdown()); print()

    # Descriptive: averaging windows, tumour rates, ERM
    w = sel.groupby(["arm", "hosp"])[["r0", "w3", "r1", "w7"]].mean().round(2)
    w.to_csv(os.path.join(OUT, "w3_swa_windows.csv"))
    print("## Averaging windows (sensitivity only; 5-9 is primary), mean %\n"); print(w.to_markdown()); print()
    pr = sel.groupby(["arm", "hosp"]).pos.mean().unstack().round(1)
    print("## Predicted tumour rate at R1 (%; truth about 50)\n"); print(pr.to_markdown())


if __name__ == "__main__":
    main()
