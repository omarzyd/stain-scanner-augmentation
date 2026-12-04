"""Independent check of the explainability results behind Fig. 8, Fig. 9 and Table IV of the paper.

It reloads the trained weights and recomputes, with code that does not use Captum or the functions of xai.py:
  1. accuracy of all 12 models on the 1,000 test-hospital patches                      (xai_models.csv)
  2. Grad-CAM (written by hand with autograd) and the predictions of the two models
     shown in Fig. 8, for the patches in the figure and for 100 random patches         (xai_maps.npz)
  3. Integrated Gradients with 128 steps for the patches in the figure (the paper uses 16)
  4. recolouring to H0, H3 and H4: accuracy, flipped decisions, map agreement          (xai_recolour.csv)
  5. gene counterfactuals for the seed-10 models                                       (xai_genes2.csv)
  6. the hospital probe, with a different split of the folds                           (xai_probes.csv)
  7. every plotted or tabulated mean against paper/ieee/generated/numbers.tex
Writes ../results/xai/VERIFICATION.md. Needs the weights and ../results/xai/data (python xai.py --fetch).

Sources: Grad-CAM as defined by Selvaraju et al. (2017); Integrated Gradients as defined by Sundararajan et al.
(2017), Riemann midpoint rule; Reinhard et al. (2001) colour transfer; scikit-learn LogisticRegression docs.
"""
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import esm_core as E  # noqa: E402  (model definition, input normalisation and the genome transform)

RES = os.path.abspath(os.path.join(HERE, "..", "results"))
XAI = os.path.join(RES, "xai")
WDIR = os.path.join(RES, "external", "pcam", "weights")
NUMS = os.path.abspath(os.path.join(HERE, "..", "ieee", "generated", "numbers.tex"))
ARMS = ["erm", "targeted", "random13", "cmamae"]
SEEDS = [10, 11, 12]
LINES, FAILS = [], []


def say(s=""):
    print(s, flush=True); LINES.append(s)


def check(name, got, want, tol):
    ok = bool(np.all(np.abs(np.asarray(got, float) - np.asarray(want, float)) <= tol))
    g = np.round(np.asarray(got, float), 4).tolist(); w = np.round(np.asarray(want, float), 4).tolist()
    say(f"- {'PASS' if ok else 'FAIL'}: {name}: recomputed {g}, stored {w} (tolerance {tol:g})")
    if not ok:
        FAILS.append(name)
    return ok


def model(arm, seed):
    sd = torch.load(os.path.join(WDIR, f"W2-{arm}-s{seed}-swa.pt"), map_location="cpu")
    sd = {k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()}
    m = E.make_model("densenet121_scratch"); m.load_state_dict(sd); m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def tens(x_u8):
    return torch.from_numpy(np.ascontiguousarray(x_u8)).permute(0, 3, 1, 2).float() / 255


def head(m, a3):
    """From the output of dense block 3 to the tumour log-odds (the rest of torchvision's DenseNet.forward)."""
    f = m.features
    h = f.norm5(f.denseblock4(f.transition3(a3)))
    z = m.classifier(F.adaptive_avg_pool2d(F.relu(h), 1).flatten(1))
    return z[:, 1] - z[:, 0]


def block3(m, x):
    f = m.features
    h = f.pool0(f.relu0(f.norm0(f.conv0(E.norm(x)))))
    h = f.transition1(f.denseblock1(h)); h = f.transition2(f.denseblock2(h))
    return f.denseblock3(h)


@torch.no_grad()
def logodds(m, x, bs=100):
    return torch.cat([head(m, block3(m, x[i:i + bs])) for i in range(0, len(x), bs)]).numpy()


def gradcam(m, x, bs=50):
    """Grad-CAM by hand: weights = mean gradient of the log-odds over space, map = ReLU(sum_k w_k A_k)."""
    out = []
    for i in range(0, len(x), bs):
        with torch.no_grad():
            a = block3(m, x[i:i + bs])
        a = a.clone().requires_grad_(True)
        g, = torch.autograd.grad(head(m, a).sum(), a)
        out.append(F.relu((g.mean((2, 3), keepdim=True) * a).sum(1)).detach())
    return torch.cat(out).numpy()


def intgrad(m, x, steps=128):
    """Integrated Gradients from a white image, midpoint rule; returns the map summed over colour channels and
    the completeness error |sum(attr) - (f(x) - f(white))|."""
    base = torch.ones_like(x); tot = torch.zeros_like(x)
    for k in range(steps):
        xi = (base + (k + 0.5) / steps * (x - base)).requires_grad_(True)
        g, = torch.autograd.grad(head(m, block3(m, xi)).sum(), xi)
        tot += g
    attr = (x - base) * tot / steps
    with torch.no_grad():
        gap = head(m, block3(m, x)) - head(m, block3(m, base))
    return attr.sum(1).numpy(), float((attr.sum((1, 2, 3)) - gap).abs().max())


def corr(a, b):
    a, b = a.reshape(len(a), -1).astype(np.float64), b.reshape(len(b), -1).astype(np.float64)
    a, b = a - a.mean(1, keepdims=True), b - b.mean(1, keepdims=True)
    den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    return np.where(den > 0, (a * b).sum(1) / np.where(den > 0, den, 1), np.nan)


def lab_stats(x_u8):
    from skimage.color import rgb2lab
    lab = rgb2lab(x_u8.reshape(-1, 1, 3)).reshape(-1, 3)
    return lab.mean(0), lab.std(0)


def reinhard(x_u8, src, dst):
    from skimage.color import rgb2lab, lab2rgb
    lab = (rgb2lab(x_u8) - src[0]) / src[1] * dst[1] + dst[0]
    return (np.clip(lab2rgb(lab), 0, 1) * 255).round().astype(np.uint8)


def paper_numbers():
    txt = open(NUMS, encoding="utf8").read()
    return dict(re.findall(r"namedef\{res@(\w+)\}\{([^}]*)\}", txt))


def main():
    t0 = time.time()
    torch.set_num_threads(max(1, (os.cpu_count() or 4) - 1))
    M = np.load(os.path.join(XAI, "xai_maps.npz"))
    D = dict(np.load(os.path.join(XAI, "data", "xai_patches.npz")))
    csv = {n: pd.read_csv(os.path.join(XAI, f"xai_{n}.csv")) for n in ("models", "recolour", "probes", "genes2",
                                                                         "attribution")}
    x, y, st_idx, ig_idx, se_idx = M["x"], M["y"], M["st_idx"], M["ig_idx"], M["se_idx"]
    X = tens(x)
    say("# Verification of the explainability results"); say()
    say(f"Run on {time.strftime('%Y-%m-%d %H:%M')} by `paper/code/verify_xai.py`: the trained weights are reloaded and "
        "the results are recomputed with code that uses neither Captum nor the functions of `xai.py`."); say()

    say("## 0. The patches"); say()
    t2 = D["part"] == "test"
    check("patches in xai_maps.npz equal the fetched test-hospital patches (max pixel difference)",
          np.abs(x.astype(int) - D["x"][t2].astype(int)).max(), 0, 0)
    check("labels equal the fetched labels (mismatches)", (y != D["y"][t2]).sum(), 0, 0)
    check("all 1,000 patches come from hospital 2", (D["hosp"][t2] != 2).sum(), 0, 0)
    check("class balance (tumour share)", y.mean(), 0.5, 0)
    say()

    # the figure's patches: same rule and random seed as fig_xai_maps in paper_assets.py
    rng = np.random.default_rng(0)
    lo_s = {a: M[f"lo_{a}"] for a in ARMS}
    cats = [[i for i in ig_idx if y[i] == 1 and lo_s["erm"][i] <= 0 and lo_s["random13"][i] > 0],
            [i for i in ig_idx if y[i] == 1 and lo_s["erm"][i] > 0 and lo_s["random13"][i] > 0]]
    picks = [int(rng.choice(c)) for c in cats]
    say(f"Patches shown in Fig. 8: sample rows {picks} (labels {[int(y[i]) for i in picks]}); the candidate sets "
        f"hold {len(cats[0])} and {len(cats[1])} patches, and one of each is drawn at random with a fixed seed."); say()

    hosp_stats = {h: lab_stats(D["x"][D["hosp"] == h]) for h in (0, 3, 4)}
    src = lab_stats(x)
    rec = {h: reinhard(x, src, hosp_stats[h]) for h in (0, 3, 4)}
    say("## 1 to 4. Predictions, maps and recolouring, recomputed from the weights"); say()
    for h in (0, 3, 4):
        check(f"recoloured patches to H{h} equal the stored ones (max pixel difference, 300 patches)",
              np.abs(rec[h][st_idx].astype(int) - M[f"xr{h}"].astype(int)).max(), 0, 1)
    R = {h: tens(rec[h]) for h in (0, 3, 4)}
    rsub = np.random.default_rng(1).choice(len(x), 100, replace=False)
    got_m, got_r, feats_all = [], [], {}
    hs = np.concatenate([np.where(~t2)[0], np.where(t2)[0][np.concatenate([np.where(y == c)[0][:100] for c in (0, 1)])]])
    Xh, hh, yh = tens(D["x"][hs]), D["hosp"][hs], D["y"][hs]
    for seed in SEEDS:
        for arm in ARMS:
            m = model(arm, seed)
            lo = logodds(m, X)
            got_m.append(dict(arm=arm, seed=seed, acc=float(((lo > 0) == y).mean())))
            g_st = gradcam(m, X[st_idx])
            for h in (0, 3, 4):
                lr = logodds(m, R[h])
                gr = gradcam(m, R[h][st_idx])
                mc = corr(g_st, gr)
                got_r.append(dict(arm=arm, seed=seed, target=h, acc=float(((lr > 0) == y).mean()),
                                  flip=float(((lr > 0) != (lo > 0)).mean()),
                                  map_corr_tumour=float(np.nanmean(mc[y[st_idx] == 1]))))
                if seed == SEEDS[0] and h == 0 and arm in ("erm", "random13"):
                    check(f"{arm} seed {seed}: log-odds after recolouring to H0, Fig. 8 patches", lr[picks],
                          M[f"lor0_{arm}"][picks], 2e-3)
                    j = [int(np.where(st_idx == i)[0][0]) for i in picks]
                    c = corr(gr[j], M[f"gc6r0_{arm}"][j])
                    check(f"{arm} seed {seed}: hand-written Grad-CAM vs stored map, recoloured Fig. 8 patches "
                          "(correlation)", c, [1, 1], 1e-3)
            if seed == SEEDS[0]:
                check(f"{arm} seed {seed}: log-odds of all 1,000 patches (max abs difference)",
                      np.abs(lo - M[f"lo_{arm}"]).max(), 0, 2e-3)
                gc = gradcam(m, X[rsub])
                c = corr(gc, M[f"gc6_{arm}"][rsub])
                keep = np.isfinite(c)
                check(f"{arm} seed {seed}: hand-written Grad-CAM vs stored map, 100 random patches "
                      f"(lowest correlation; {int((~keep).sum())} empty maps skipped)", np.min(c[keep]), 1, 1e-3)
                check(f"{arm} seed {seed}: the same maps, largest absolute difference relative to the map maximum",
                      np.max(np.abs(gc - M[f"gc6_{arm}"][rsub]).reshape(100, -1).max(1)
                             / np.maximum(M[f"gc6_{arm}"][rsub].reshape(100, -1).max(1), 1e-9)), 0, 1e-2)
                if arm in ("erm", "random13"):
                    gp = gradcam(m, X[picks])
                    check(f"{arm} seed {seed}: Grad-CAM of the Fig. 8 patches (correlation)",
                          corr(gp, M[f"gc6_{arm}"][picks]), [1, 1], 1e-3)
                    say(f"  - probabilities printed in Fig. 8 for {arm}: original "
                        f"{[round(float(v), 2) for v in 1 / (1 + np.exp(-lo[picks]))]}, recoloured "
                        f"{[round(float(v), 2) for v in 1 / (1 + np.exp(-logodds(m, R[0][picks])))]}")
                if arm == "random13":
                    ig, err = intgrad(m, X[picks], 128)
                    j = [int(np.where(ig_idx == i)[0][0]) for i in picks]
                    c = corr(np.clip(ig, 0, None), np.clip(M["ig_random13"][j].astype(np.float32), 0, None))
                    say(f"  - Integrated Gradients, 128 steps by hand vs the stored 16-step maps of the Fig. 8 patches: "
                        f"correlation of the positive part {np.round(c, 3).tolist()}; completeness error at 128 steps "
                        f"{err:.3f} log-odds")
                    if np.min(c) < 0.9:
                        FAILS.append("IG agreement below 0.9")
            with torch.no_grad():
                f = torch.cat([F.adaptive_avg_pool2d(F.relu(m.features(E.norm(Xh[i:i + 100]))), 1).flatten(1)
                               for i in range(0, len(Xh), 100)]).numpy()
            feats_all[(arm, seed)] = f
            # 5. gene counterfactuals for the first seed
            if seed == SEEDS[0]:
                Xs = X[se_idx]
                ident = torch.tensor(E.IDENTITY, dtype=torch.float32).repeat(len(Xs), 1)
                def pert(g):
                    torch.manual_seed(0)
                    return torch.cat([(E.apply_genome(Xs[i:i + 100], g[i:i + 100]) * 255).round() / 255
                                      for i in range(0, len(Xs), 100)])
                li = logodds(m, pert(ident))
                rows = []
                for j, gname in enumerate(E.GENES):
                    worst = 0.0
                    for v in (0.0, 1.0):
                        if abs(v - E.IDENTITY[j]) < 1e-6:
                            continue
                        g = ident.clone(); g[:, j] = v
                        worst = max(worst, float(((logodds(m, pert(g)) > 0) != (li > 0)).mean()))
                    rows.append(worst)
                st = csv["genes2"][(csv["genes2"].arm == arm) & (csv["genes2"].seed == seed)
                                   & (csv["genes2"].gene != "identity")]
                want = [st[st.gene == gname].flip_ident.max() for gname in E.GENES]
                check(f"{arm} seed {seed}: decisions flipped by each of the 13 genes (worse bound), Fig. 9a",
                      rows, want, 0.004)
            say(f"  ({arm} seed {seed} done, {time.time() - t0:.0f} s)")
    gm = pd.DataFrame(got_m).merge(csv["models"], on=["arm", "seed"], suffixes=("", "_csv"))
    check("accuracy of the 12 models on the 1,000 patches (Fig. 9b, hollow markers)", gm.acc, gm.acc_csv, 1e-9)
    gr = pd.DataFrame(got_r).merge(csv["recolour"], on=["arm", "seed", "target"], suffixes=("", "_csv"))
    check("accuracy after recolouring, 12 models x 3 target hospitals (Fig. 9b, filled markers)", gr.acc, gr.acc_csv,
          0.002)
    check("decisions flipped by recolouring, 12 models x 3 targets", gr.flip, gr.flip_csv, 0.002)
    check("Grad-CAM agreement before and after recolouring, 12 models x 3 targets", gr.map_corr_tumour,
          gr.map_corr_tumour_csv, 0.01)
    say()

    say("## 6. Hospital probe with a different split of the folds"); say()
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    pr = csv["probes"].set_index(["arm", "seed"]).probe_hospital
    rows = []
    for (arm, seed), f in feats_all.items():
        cv = StratifiedKFold(5, shuffle=True, random_state=7)
        acc = cross_val_score(make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)), f, hh,
                              cv=list(cv.split(f, hh * 2 + yh))).mean()
        rows.append(dict(arm=arm, seed=seed, again=acc, stored=pr.loc[(arm, seed)]))
    pb = pd.DataFrame(rows)
    say("Stored values use fold seed 0; these use fold seed 7, so small differences are expected.")
    say(); say("| Method | stored mean (%) | recomputed mean (%) |"); say("|---|---|---|")
    for arm in ARMS:
        s = pb[pb.arm == arm]
        say(f"| {arm} | {100 * s.stored.mean():.1f} | {100 * s.again.mean():.1f} |")
    say()
    check("hospital probe, per model, new folds vs stored", pb.again, pb.stored, 0.03)
    order_ok = all(pb[(pb.arm == "random13") & (pb.seed == s)].again.item()
                   < pb[(pb.arm == "erm") & (pb.seed == s)].again.item() for s in SEEDS)
    say(f"- {'PASS' if order_ok else 'FAIL'}: the sampled genome is below ERM on each seed with the new folds")
    if not order_ok:
        FAILS.append("probe order")
    say()

    say("## 7. Numbers printed in the paper against the result files"); say()
    N = paper_numbers()
    K = {"erm": "ERM", "targeted": "TG", "random13": "RT", "cmamae": "CM"}
    mm = csv["models"].groupby("arm").acc.mean() * 100
    rc = csv["recolour"].groupby("arm")[["acc", "flip", "map_corr_tumour"]].mean()
    g2 = csv["genes2"][csv["genes2"].gene != "identity"].groupby(["arm", "seed", "gene"]).flip_ident.max()
    gf = g2.groupby("arm").mean() * 100
    ph = csv["probes"].groupby("arm").probe_hospital.mean() * 100
    for a in ARMS:
        for key, val, nd in ((f"Xacc{K[a]}", mm[a], 1), (f"Xrec{K[a]}", rc.acc[a] * 100, 1),
                             (f"XrecFlip{K[a]}", rc.flip[a] * 100, 1), (f"Xstab{K[a]}", rc.map_corr_tumour[a], 2),
                             (f"XflipAll{K[a]}", gf[a], 1), (f"Xph{K[a]}", ph[a], 1)):
            if key in N:
                check(f"\\res{{{key}}}", round(float(val), nd), float(N[key]), 10 ** -nd / 2 + 1e-9)
            else:
                say(f"- note: key {key} is not used in the paper")
    say()
    say(f"## Result: {'all checks passed' if not FAILS else 'FAILED: ' + '; '.join(FAILS)}")
    say(f"({(time.time() - t0) / 60:.1f} minutes on CPU)")
    open(os.path.join(XAI, "VERIFICATION.md"), "w", encoding="utf8").write("\n".join(LINES) + "\n")
    json.dump({"fails": FAILS}, open(os.path.join(XAI, "verification.json"), "w"))


if __name__ == "__main__":
    main()
