"""Explainability (XAI) analysis of the round-two models (official protocol, test hospital H2, averaged weights).

What it computes (paper Section V-F and the two XAI figures):
1. Where the evidence is. Grad-CAM [Selvaraju et al. 2017] on dense blocks 3 (6x6) and 4 (3x3) and Integrated
   Gradients [Sundararajan et al. 2017] with a white, stain-free baseline, both for the tumour log-odds, on a random
   sample of test-hospital patches. Metrics: share of the attribution inside the central 32x32 region that defines
   the label; IG share on haematoxylin-rich (nuclear) pixels relative to their area; a deletion check (whiten the
   10% most attributed pixels, or the same mask shifted elsewhere, and measure the drop in log-odds).
2. What changes the decision. Counterfactual appearance changes: every gene moved to each bound with all other
   genes at identity, and colour transfer of the H2 patches to the colour statistics of each training hospital
   [Reinhard et al. 2001]. Metrics: flip rate against the clean prediction, accuracy, mean |change| in P(tumour),
   and the correlation between the Grad-CAM map of a patch and that of its recoloured copy (map stability).
3. What the network represents. Pooled features of patches from all five hospitals: t-SNE maps and linear probes
   that try to recover the hospital (chance 20%) and the class from the features.

Usage (from paper/code):
    python xai.py --fetch            # downloads only the sampled patches from the Kaggle data notebook (Range requests)
    python xai.py --run              # every analysis, CPU or GPU, writes ../results/xai/
    python xai.py --run --smoke      # 24 patches, one seed: a quick end-to-end test
    python xai.py --genes            # gene counterfactuals again, flips against the identity genome (xai_genes2.csv)
On Kaggle, skip --fetch and pass --data /kaggle/input/esm-prepare/esm_data (the same sample is drawn).
Data: output of the esm-prepare notebook (omr0zyd/esm-prepare), arrays {test,val,train}_{x,y,hosp,slide,idx}.npy.
Weights: round-two averaged weights W2-<arm>-s<seed>-swa.pt in ../results/external/pcam/weights (pcam_eval.py).

Sources (official docs this file adapts):
- Captum: LayerGradCam, IntegratedGradients, LayerAttribution.interpolate (captum.ai/api, "Model interpretation for
  pretrained ResNet" and "Integrated Gradients" tutorials)
- torchvision DenseNet.forward (features -> relu -> adaptive_avg_pool2d -> flatten -> classifier), copied into LogOdds
- scikit-image: color.rgb2hed, color.rgb2lab / lab2rgb, filters.threshold_otsu
- scikit-learn: TSNE, PCA, LogisticRegression, StandardScaler, make_pipeline, StratifiedKFold, cross_val_score
- numpy.lib.format (read_magic, read_array_header_1_0); Kaggle API list_kernel_session_output (file URLs)
- esm_core.py: make_model, norm, apply_genome, GENES, IDENTITY (the genome itself)
GLUE (custom code, flagged with "# GLUE"): the sample, the patch fetcher, the metrics and the output tables.
"""
import argparse, io, json, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import esm_core as E                                                     # noqa: E402

RES = os.path.abspath(os.path.join(HERE, "..", "results"))
OUT = os.path.join(RES, "xai")
WDIR = os.path.join(RES, "external", "pcam", "weights")
GROUP = {"logscale_H": "stain", "logscale_E": "stain", "shift_H": "stain", "shift_E": "stain", "rot_deg": "stain",
         "gain": "tone", "contrast": "tone", "cast": "tone", "blur_r": "optics", "sharpen": "optics",
         "scale": "optics", "noise": "acquisition", "jpeg_q": "acquisition"}


# ---------------------------------------------------------------------------------------- sample   # GLUE
def balanced(y, n_per_class, seed, mask=None):
    """Sorted indices of n_per_class random patches of each class (optionally within mask)."""
    rng = np.random.default_rng(seed)
    ok = np.ones(len(y), bool) if mask is None else mask
    return np.sort(np.concatenate([rng.choice(np.where(ok & (y == c))[0], n_per_class, replace=False)
                                   for c in (0, 1)]))


def plan(meta, n_h2, n_hosp):
    """Which patches to use: n_h2 test-hospital patches (half tumour), n_hosp per other hospital (half tumour).
    meta[part] = dict(y=..., hosp=...) for part in test, val, train. Returns a list of (part, index) in order."""
    rows = [("test", i) for i in balanced(meta["test"]["y"], n_h2 // 2, 0)]
    rows += [("val", i) for i in balanced(meta["val"]["y"], n_hosp // 2, 1)]
    for k, h in enumerate((0, 3, 4)):
        rows += [("train", i) for i in balanced(meta["train"]["y"], n_hosp // 2, 2 + k, meta["train"]["hosp"] == h)]
    return rows


def kaggle_urls(owner="omr0zyd", slug="esm-prepare"):
    from kaggle.api.kaggle_api_extended import KaggleApi
    from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest
    api = KaggleApi(); api.authenticate()
    with api.build_kaggle_client() as kg:
        req = ApiListKernelSessionOutputRequest(); req.user_name = owner; req.kernel_slug = slug; req.page_size = 100
        files = kg.kernels.kernels_api_client.list_kernel_session_output(req).files or []
    return {os.path.basename(f.file_name): f.url for f in files}


def fetch(n_h2, n_hosp):
    """Download the small label arrays, then only the sampled patches (one HTTP Range request each)."""   # GLUE
    import requests
    from concurrent.futures import ThreadPoolExecutor
    urls = kaggle_urls()
    get = lambda name: np.load(io.BytesIO(requests.get(urls[name], timeout=300).content))
    meta = {p: {k: get(f"{p}_{k}.npy") for k in ("y", "hosp", "slide", "idx")} for p in ("test", "val", "train")}
    rows = plan(meta, n_h2, n_hosp)
    offs = {}
    for p in ("test", "val", "train"):
        head = io.BytesIO(requests.get(urls[f"{p}_x.npy"], headers={"Range": "bytes=0-1023"}, timeout=60).content)
        np.lib.format.read_magic(head)
        shape, _, _ = np.lib.format.read_array_header_1_0(head)
        assert shape[1:] == (96, 96, 3), shape
        offs[p] = head.tell()
    n_b = 96 * 96 * 3
    sess = requests.Session()

    def one(r):
        p, i = r
        a = offs[p] + int(i) * n_b
        for _ in range(5):
            try:
                b = sess.get(urls[f"{p}_x.npy"], headers={"Range": f"bytes={a}-{a + n_b - 1}"}, timeout=60).content
                if len(b) == n_b:
                    return np.frombuffer(b, np.uint8).reshape(96, 96, 3)
            except Exception:
                time.sleep(2)
        raise RuntimeError(f"failed to fetch {p}[{i}]")
    t0 = time.time()
    with ThreadPoolExecutor(16) as ex:
        x = np.stack(list(ex.map(one, rows)))
    d = {"x": x, "part": np.array([p for p, _ in rows]), "row": np.array([i for _, i in rows])}
    for k in ("y", "hosp", "slide", "idx"):
        d[k] = np.array([meta[p][k][i] for p, i in rows])
    os.makedirs(os.path.join(OUT, "data"), exist_ok=True)
    np.savez_compressed(os.path.join(OUT, "data", "xai_patches.npz"), **d)
    print(f"fetched {len(rows)} patches in {time.time() - t0:.0f} s", flush=True)


def load_patches(data_dir, n_h2, n_hosp):
    """The sampled patches: from the fetched file, or straight from the full arrays (e.g. on Kaggle)."""
    if data_dir is None:
        d = dict(np.load(os.path.join(OUT, "data", "xai_patches.npz")))
        assert (d["part"] == "test").sum() == n_h2, "fetched sample does not match --n-h2"
        return d
    meta = {p: {k: np.load(f"{data_dir}/{p}_{k}.npy") for k in ("y", "hosp", "slide", "idx")}
            for p in ("test", "val", "train")}
    rows = plan(meta, n_h2, n_hosp)
    X = {p: np.load(f"{data_dir}/{p}_x.npy", mmap_mode="r") for p in ("test", "val", "train")}
    d = {"x": np.stack([X[p][i] for p, i in rows]), "part": np.array([p for p, _ in rows]),
         "row": np.array([i for _, i in rows])}
    for k in ("y", "hosp", "slide", "idx"):
        d[k] = np.array([meta[p][k][i] for p, i in rows])
    return d


# ---------------------------------------------------------------------------------------- model
class LogOdds(nn.Module):
    """torchvision DenseNet.forward on [0,1] images, returning the tumour log-odds z1 - z0 as (B, 1).
    The final ReLU is not in-place, so Captum's layer hooks see unmodified activations."""
    def __init__(self, m):
        super().__init__(); self.m = m

    def feats(self, x):
        f = F.relu(self.m.features(E.norm(x)))
        return F.adaptive_avg_pool2d(f, (1, 1)).flatten(1)

    def forward(self, x):
        z = self.m.classifier(self.feats(x))
        return (z[:, 1] - z[:, 0]).unsqueeze(1)


def load_net(arm, seed, device):
    path = os.path.join(WDIR, f"W2-{arm}-s{seed}-swa.pt")
    sd = {k: (v.float() if v.is_floating_point() else v) for k, v in torch.load(path, map_location="cpu").items()}
    m = E.make_model("densenet121_scratch"); m.load_state_dict(sd)
    net = LogOdds(m).to(device).eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net


def to_u8(x):
    """(N, 96, 96, 3) uint8 array -> (N, 3, 96, 96) uint8 tensor; batches become floats in [0, 1] only when used."""
    return torch.from_numpy(np.ascontiguousarray(x)).permute(0, 3, 1, 2).contiguous()


def fl(xb, device):
    return xb.to(device).float() / 255 if xb.dtype == torch.uint8 else xb.to(device)


@torch.no_grad()
def logodds(net, X, device, bs=100):
    return torch.cat([net(fl(X[i:i + bs], device)).cpu() for i in range(0, len(X), bs)])[:, 0]


@torch.no_grad()
def feats(net, X, device, bs=100):
    return torch.cat([net.feats(fl(X[i:i + bs], device)).cpu() for i in range(0, len(X), bs)]).numpy()


# ---------------------------------------------------------------------------------------- 1. evidence
def gradcam(net, X, device, layer, bs=50):
    from captum.attr import LayerGradCam
    gc = LayerGradCam(net, layer)
    return torch.cat([gc.attribute(fl(X[i:i + bs], device), target=0, relu_attributions=True).detach().cpu()
                      for i in range(0, len(X), bs)])[:, 0]                       # (N, h, w)


def intgrad(net, X, device, steps, bs=10):
    from captum.attr import IntegratedGradients
    ig = IntegratedGradients(net)
    out, delta = [], []
    for i in range(0, len(X), bs):
        xb = fl(X[i:i + bs], device)
        a, d = ig.attribute(xb, baselines=torch.ones_like(xb), target=0, n_steps=steps,
                            internal_batch_size=bs * 4, return_convergence_delta=True)
        out.append(a.detach().sum(1).cpu()); delta.append(d.detach().abs().cpu())
    return torch.cat(out), torch.cat(delta)                                      # (N, 96, 96) signed, (N,)


def map_corr(a, b):                                                               # GLUE
    """Pearson correlation between two attribution maps of the same patch (NaN if either map is constant)."""
    a, b = a.flatten(1).double(), b.flatten(1).double()
    a, b = a - a.mean(1, keepdim=True), b - b.mean(1, keepdim=True)
    den = (a.norm(dim=1) * b.norm(dim=1))
    return ((a * b).sum(1) / den).where(den > 0, torch.tensor(float("nan"), dtype=torch.double)).numpy()


def centre_share(a):                                                              # GLUE
    """Share of the (non-negative) attribution inside the central 32x32 label region, per patch (NaN if empty)."""
    a = a.clamp(min=0)
    h = a.shape[-1]; lo, hi = h // 3, 2 * h // 3
    tot = a.sum(dim=(-2, -1))
    return (a[..., lo:hi, lo:hi].sum(dim=(-2, -1)) / tot).where(tot > 0, torch.tensor(float("nan"))).numpy()


def nuclei_masks(x_uint8):                                                        # GLUE
    """Haematoxylin-rich pixels: skimage rgb2hed H channel above its Otsu threshold, per patch."""
    from skimage.color import rgb2hed
    from skimage.filters import threshold_otsu
    out = np.zeros(x_uint8.shape[:3], bool)
    for i, im in enumerate(x_uint8):
        h = rgb2hed(im)[..., 0]
        out[i] = h > threshold_otsu(h)
    return out


def deletion(net, X, amap, device, frac=0.10, seed=0):                            # GLUE
    """Whiten the top `frac` attributed pixels, or the same mask shifted by a random offset; drop in log-odds."""
    if len(X) == 0:
        return np.full(1, np.nan), np.full(1, np.nan)
    g = torch.Generator().manual_seed(seed)
    a = F.interpolate(amap[:, None].float(), size=X.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
    k = int(frac * a[0].numel())
    top = torch.zeros_like(a.flatten(1), dtype=torch.bool)
    top.scatter_(1, a.flatten(1).topk(k, dim=1).indices, True)
    top = top.view_as(a)
    X = fl(X, "cpu")
    sh = torch.randint(24, 73, (len(X), 2), generator=g)
    ctrl = torch.stack([torch.roll(top[i], (int(sh[i, 0]), int(sh[i, 1])), (0, 1)) for i in range(len(X))])
    base = logodds(net, X, device)
    d_top = base - logodds(net, torch.where(top[:, None], torch.ones_like(X), X), device)
    d_ctrl = base - logodds(net, torch.where(ctrl[:, None], torch.ones_like(X), X), device)
    return d_top.numpy(), d_ctrl.numpy()


# ---------------------------------------------------------------------------------------- 2. counterfactuals
def gene_levels():
    """(gene, coded value) for each bound that differs from the identity genome."""
    return [(gname, v) for j, gname in enumerate(E.GENES) for v in (0.0, 1.0) if abs(v - E.IDENTITY[j]) > 1e-6]


@torch.no_grad()
def perturb(X, gene, v, seed=0, bs=100):
    g = torch.tensor(E.IDENTITY, dtype=torch.float32).repeat(len(X), 1)
    if gene is not None:
        g[:, E.GENES.index(gene)] = v
    torch.manual_seed(seed)                                                       # same noise for every model
    return torch.cat([(E.apply_genome(fl(X[i:i + bs], "cpu"), g[i:i + bs]) * 255).round().to(torch.uint8)
                      for i in range(0, len(X), bs)])


def lab_stats(x_uint8):
    from skimage.color import rgb2lab
    lab = rgb2lab(x_uint8.reshape(-1, 1, 3)).reshape(-1, 3)
    return lab.mean(0), lab.std(0)


def recolour(x_uint8, src, dst):                                                  # GLUE
    """Reinhard et al. (2001) colour transfer in CIELAB, from the H2 statistics src to a hospital's dst."""
    from skimage.color import rgb2lab, lab2rgb
    lab = rgb2lab(x_uint8)
    lab = (lab - src[0]) / src[1] * dst[1] + dst[0]
    return (np.clip(lab2rgb(lab), 0, 1) * 255).round().astype(np.uint8)


# ---------------------------------------------------------------------------------------- 3. representation
def probes(Fm, hosp, y):                                                          # GLUE
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    strata = hosp * 2 + y
    acc_h = cross_val_score(clf, Fm, hosp, cv=list(cv.split(Fm, strata))).mean()
    acc_y = cross_val_score(clf, Fm, y, cv=list(cv.split(Fm, strata))).mean()
    return float(acc_h), float(acc_y)


def tsne(Fm):
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    z = PCA(50, random_state=0).fit_transform((Fm - Fm.mean(0)) / (Fm.std(0) + 1e-6))
    return TSNE(2, perplexity=30, init="pca", learning_rate="auto", random_state=0).fit_transform(z)


# ---------------------------------------------------------------------------------------- driver   # GLUE
def run(a):
    torch.set_num_threads(a.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = OUT if not a.smoke else os.path.join(OUT, "smoke")
    os.makedirs(out, exist_ok=True)
    d = load_patches(a.data, a.n_h2, a.n_hosp)
    t2 = np.where(d["part"] == "test")[0]
    if a.smoke:                                                                    # 12 tumour + 12 normal
        t2 = np.concatenate([t2[d["y"][t2] == c][:12] for c in (0, 1)])
    x2, y2 = d["x"][t2], d["y"][t2]
    X2 = to_u8(x2)
    n_ig = min(a.n_ig, len(t2)) if not a.smoke else 8
    n_se = min(a.n_sens, len(t2)) if not a.smoke else len(t2)
    ig_idx = np.concatenate([np.where(y2 == c)[0][:n_ig // 2] for c in (0, 1)])
    se_idx = np.concatenate([np.where(y2 == c)[0][:n_se // 2] for c in (0, 1)])
    st_idx = np.concatenate([np.where(y2 == c)[0][:(a.n_stab if not a.smoke else 8) // 2] for c in (0, 1)])
    hs = np.concatenate([np.where(d["part"] != "test")[0],
                         np.concatenate([t2[y2 == c][:a.n_hosp // 2] for c in (0, 1)])])
    if a.smoke:
        hs = np.concatenate([np.where((d["hosp"] == h) & (d["y"] == c))[0][:5] for h in range(5) for c in (0, 1)])
    Xh, hh, yh = to_u8(d["x"][hs]), d["hosp"][hs], d["y"][hs]
    nuc = nuclei_masks(x2[ig_idx])
    hosp_stats = {h: lab_stats(d["x"][(d["hosp"] == h)]) for h in (0, 3, 4)}
    src = lab_stats(x2)
    recol = {h: to_u8(recolour(x2, src, hosp_stats[h])) for h in (0, 3, 4)}
    T = lambda i: torch.from_numpy(np.asarray(i))
    levels = [(None, None)] + gene_levels()
    pert = {}
    arms, seeds = a.arms.split(","), [int(s) for s in a.seeds.split(",")]
    if a.smoke:
        seeds = seeds[:1]
    rows_m, rows_a, rows_s, rows_r, rows_p = [], [], [], [], []
    keep = {}
    t_all = time.time()
    for seed in seeds:
        for arm in arms:
            t0 = time.time()
            net = load_net(arm, seed, device)
            tag = f"{arm}-s{seed}"
            lo = logodds(net, X2, device).numpy()
            lo_white = logodds(net, torch.ones(1, 3, 96, 96), device).item()
            pred = (lo > 0).astype(int)
            rows_m.append(dict(arm=arm, seed=seed, n=len(y2), acc=float((pred == y2).mean()),
                               pos_rate=float(pred.mean()), acc_tumour=float(pred[y2 == 1].mean()),
                               acc_normal=float(1 - pred[y2 == 0].mean())))
            # 1. evidence
            g6 = gradcam(net, X2, device, net.m.features.denseblock3)
            g3 = gradcam(net, X2, device, net.m.features.denseblock4)
            igm, igd = intgrad(net, X2[T(ig_idx)], device, a.ig_steps)
            for name, amap, idx in (("gradcam6", g6, np.arange(len(y2))), ("gradcam3", g3, np.arange(len(y2))),
                                    ("ig", igm, ig_idx)):
                cs = centre_share(amap)
                tp = (y2[idx] == 1) & (pred[idx] == 1)
                dt, dc = deletion(net, X2[T(idx)][T(tp)], amap[T(tp)], device)
                r = dict(arm=arm, seed=seed, method=name, n=len(idx), n_tp=int(tp.sum()),
                         centre_tumour=float(np.nanmean(cs[y2[idx] == 1])),
                         centre_normal=float(np.nanmean(cs[y2[idx] == 0])),
                         centre_tp=float(np.nanmean(cs[tp])),
                         empty_frac=float(np.isnan(cs).mean()),
                         del_top=float(np.mean(dt)), del_ctrl=float(np.mean(dc)))
                if name == "ig":
                    pos = igm.clamp(min=0).numpy()
                    share = (pos * nuc).sum((1, 2)) / np.maximum(pos.sum((1, 2)), 1e-12)
                    enr = share / nuc.mean((1, 2))
                    r.update(nuc_share_tumour=float(share[y2[ig_idx] == 1].mean()),
                             nuc_area_tumour=float(nuc.mean((1, 2))[y2[ig_idx] == 1].mean()),
                             nuc_enrich_tumour=float(enr[y2[ig_idx] == 1].mean()),
                             nuc_enrich_normal=float(enr[y2[ig_idx] == 0].mean()),
                             ig_delta_med=float(igd.median()),
                             ig_delta_rel=float(np.median(igd.numpy() / np.maximum(np.abs(lo[ig_idx] - lo_white), 1e-6))))
                rows_a.append(r)
            if seed == seeds[0]:
                keep[f"gc6_{arm}"] = g6.numpy().astype(np.float32)
                keep[f"gc3_{arm}"] = g3.numpy().astype(np.float32)
                keep[f"ig_{arm}"] = igm.numpy().astype(np.float16)
                keep[f"lo_{arm}"] = lo.astype(np.float32)
            # 2. counterfactuals
            for gene, v in levels:
                key = (gene, v)
                if key not in pert:
                    pert[key] = perturb(X2[T(se_idx)], gene, v)
                lp = logodds(net, pert[key], device).numpy()
                p0, p1 = 1 / (1 + np.exp(-lo[se_idx])), 1 / (1 + np.exp(-lp))
                rows_s.append(dict(arm=arm, seed=seed, gene=gene or "identity", group=GROUP.get(gene, "none"),
                                   value=-1 if v is None else v, acc=float(((lp > 0) == y2[se_idx]).mean()),
                                   flip=float(((lp > 0) != (lo[se_idx] > 0)).mean()),
                                   dp=float(np.abs(p1 - p0).mean()), pos_rate=float((lp > 0).mean())))
            for h, Xr in recol.items():
                lr = logodds(net, Xr, device).numpy()
                g6r = gradcam(net, Xr[T(st_idx)], device, net.m.features.denseblock3)
                mc = map_corr(g6[T(st_idx)], g6r)
                tum = y2[st_idx] == 1
                rows_r.append(dict(arm=arm, seed=seed, target=h, acc=float(((lr > 0) == y2).mean()),
                                   flip=float(((lr > 0) != (lo > 0)).mean()), pos_rate=float((lr > 0).mean()),
                                   acc_tumour=float((lr[y2 == 1] > 0).mean()),
                                   acc_normal=float((lr[y2 == 0] <= 0).mean()),
                                   map_corr_tumour=float(np.nanmean(mc[tum])), map_corr_all=float(np.nanmean(mc)),
                                   map_corr_n=int(np.isfinite(mc).sum())))
                if seed == seeds[0]:
                    keep[f"lor{h}_{arm}"] = lr.astype(np.float32)
                    keep[f"gc6r{h}_{arm}"] = g6r.numpy().astype(np.float32)
            # 3. representation
            Fm = feats(net, Xh, device)
            ah, ay = probes(Fm, hh, yh)
            rows_p.append(dict(arm=arm, seed=seed, n=len(hh), probe_hospital=ah, probe_class=ay))
            if seed == seeds[0]:
                keep[f"tsne_{arm}"] = tsne(Fm).astype(np.float32)
            print(f"{tag}: acc {rows_m[-1]['acc']:.3f}  centre(gc6, tumour) {rows_a[-3]['centre_tumour']:.3f}  "
                  f"probe hosp {ah:.3f}  ({time.time() - t0:.0f} s)", flush=True)
            del net
    import pandas as pd
    for name, rows in (("models", rows_m), ("attribution", rows_a), ("genes", rows_s), ("recolour", rows_r),
                       ("probes", rows_p)):
        pd.DataFrame(rows).to_csv(os.path.join(out, f"xai_{name}.csv"), index=False)
    keep.update({f"xr{h}": Xr[T(st_idx)].permute(0, 2, 3, 1).numpy() for h, Xr in recol.items()})
    np.savez_compressed(os.path.join(out, "xai_maps.npz"), x=x2, y=y2, slide=d["slide"][t2], ig_idx=ig_idx, st_idx=st_idx,
                        se_idx=se_idx, nuc=nuc, tsne_hosp=hh, tsne_y=yh, **keep)
    json.dump(dict(arms=arms, seeds=seeds, n_h2=int(len(y2)), n_ig=int(len(ig_idx)), n_sens=int(len(se_idx)),
                   n_stab=int(len(st_idx)),
                   n_hosp=int(len(hh)), ig_steps=a.ig_steps, device=str(device),
                   minutes=round((time.time() - t_all) / 60, 1),
                   wilds_idx_h2=[int(i) for i in d["idx"][t2]]), open(os.path.join(out, "xai_meta.json"), "w"))
    print("XAI_DONE", round((time.time() - t_all) / 60, 1), "min", flush=True)


def run_genes(a):                                                                  # GLUE
    """Gene counterfactuals with per-patch log-odds kept. The identity genome is not a no-op (it re-encodes the
    patch as JPEG at quality 95), so each gene's flip rate is measured against the identity-genome output
    (flip_ident), and the identity genome itself against the clean patch (the control row). Same patches and
    noise as run(); writes xai_genes2.csv and xai_gene_logodds.npz."""
    torch.set_num_threads(a.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d = load_patches(a.data, a.n_h2, a.n_hosp)
    t2 = np.where(d["part"] == "test")[0]
    x2, y2 = d["x"][t2], d["y"][t2]
    X2 = to_u8(x2)
    n_se = min(a.n_sens, len(t2))
    se_idx = np.concatenate([np.where(y2 == c)[0][:n_se // 2] for c in (0, 1)])
    Xs, ys = X2[torch.from_numpy(se_idx)], y2[se_idx]
    levels = [(None, None)] + gene_levels()
    pert = {key: perturb(Xs, *key) for key in levels}
    rows, keep = [], {}
    arms, seeds = a.arms.split(","), [int(s) for s in a.seeds.split(",")]
    for seed in seeds:
        for arm in arms:
            t0 = time.time()
            net = load_net(arm, seed, device)
            lc = logodds(net, Xs, device).numpy()                              # clean patches
            L = np.stack([logodds(net, pert[key], device).numpy() for key in levels])
            li = L[0]                                                          # identity genome
            for (gene, v), lp in zip(levels, L):
                ref = lc if gene is None else li
                rows.append(dict(arm=arm, seed=seed, gene=gene or "identity", group=GROUP.get(gene, "none"),
                                 value=-1 if v is None else v, n=len(ys), acc=float(((lp > 0) == ys).mean()),
                                 flip_clean=float(((lp > 0) != (lc > 0)).mean()),
                                 flip_ident=float(((lp > 0) != (ref > 0)).mean()),
                                 dp_ident=float(np.abs(1 / (1 + np.exp(-lp)) - 1 / (1 + np.exp(-ref))).mean())))
            keep[f"{arm}_s{seed}"] = np.vstack([lc[None], L]).astype(np.float32)
            print(f"genes {arm}-s{seed}: identity flips {rows[-len(levels)]['flip_ident']:.3f}  "
                  f"mean gene flips {np.mean([r['flip_ident'] for r in rows[-len(levels) + 1:]]):.3f}  "
                  f"({time.time() - t0:.0f} s)", flush=True)
            del net
    import pandas as pd
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "xai_genes2.csv"), index=False)
    np.savez_compressed(os.path.join(OUT, "xai_gene_logodds.npz"), se_idx=se_idx, y=ys,
                        levels=np.array([f"{g or 'identity'}:{v}" for g, v in levels]), **keep)
    print("GENES_DONE", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch", action="store_true"); ap.add_argument("--run", action="store_true")
    ap.add_argument("--genes", action="store_true", help="gene counterfactuals only, flips against the identity genome")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--data", default=None, help="folder with the full esm-prepare arrays (else the fetched sample)")
    ap.add_argument("--arms", default="erm,targeted,random13,cmamae")
    ap.add_argument("--seeds", default="10,11,12")
    ap.add_argument("--n-h2", type=int, default=1000); ap.add_argument("--n-hosp", type=int, default=200)
    ap.add_argument("--n-ig", type=int, default=200); ap.add_argument("--n-sens", type=int, default=500)
    ap.add_argument("--n-stab", type=int, default=300)
    ap.add_argument("--ig-steps", type=int, default=16); ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    if a.fetch:
        fetch(a.n_h2, a.n_hosp)
    if a.run:
        run(a)
    if a.genes:
        run_genes(a)


if __name__ == "__main__":
    main()
