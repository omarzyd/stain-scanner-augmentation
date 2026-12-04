"""Pull the run queue repo, check progress against the fixed run list, and write summary tables.

Usage (from paper/code, with `gh` logged in as omarzyd):
    python merge_results.py              # pull results from GitHub, print progress + per-method table
    python merge_results.py --weights    # also download all model weights from the "weights" release
Sources: git CLI, GitHub CLI `gh release download`, pandas groupby docs.               # GLUE
"""
import argparse, glob, json, os, subprocess, time
import pandas as pd
import esm_core as E

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.abspath(os.path.join(HERE, "..", "results"))
CLONE = os.path.join(RES, "esm-runs")
REPO = "omarzyd/esm-runs"


def sync():
    if os.path.exists(os.path.join(CLONE, ".git")):
        subprocess.run(["git", "-C", CLONE, "pull", "--quiet"], check=False)
    else:
        os.makedirs(RES, exist_ok=True)
        subprocess.run(["gh", "repo", "clone", REPO, CLONE, "--", "--quiet"], check=False)


def merge():
    rows = {}
    for p in glob.glob(os.path.join(CLONE, "results", "*", "metrics.json")):
        m = json.load(open(p))
        if "test_acc" not in m:                     # X-scan: analysis-only run
            continue
        rows[m["run_id"]] = {k: m.get(k) for k in ("run_id", "exp", "arm", "seed", "arch", "test_acc", "val_acc",
                                                     "test_auc", "worst_slide_acc", "best_epoch", "minutes",
                                                     "search_minutes", "final_pool")}
    claims, errors = {}, {}
    for p in glob.glob(os.path.join(CLONE, "claims", "*.json")):
        c = json.load(open(p)); claims[c["run"]] = c
    for p in glob.glob(os.path.join(CLONE, "errors", "*.json")):
        e = json.load(open(p)); errors[e["run"]] = e
    scan = os.path.exists(os.path.join(CLONE, "results", "X-scan-s0", "metrics.json"))
    for name, plan in E.run_lists().items():
        done = [r for r in plan if r in rows or (r == "X-scan-s0" and scan)]
        running = [f"{r} ({claims[r]['worker']}, {(time.time() - claims[r]['time']) / 60:.0f} min)"
                   for r in plan if r not in done and r in claims and r not in errors]
        todo = [r for r in plan if r not in done and r not in claims]
        print(f"track {name}: {len(done)}/{len(plan)} done | running {len(running)}: {running} | not started: {len(todo)}")
    for r, e in errors.items():
        if r not in rows:
            last = [l for l in e["error"].strip().splitlines() if l.strip()][-1][:160]
            print(f"ERROR {r} ({e['worker']}, code {e['code']}): {last}")
    if not rows:
        return
    df = pd.DataFrame(rows.values()).sort_values("run_id")
    df.to_csv(os.path.join(RES, "summary_runs.csv"), index=False)
    g = df.groupby(["exp", "arm"]).agg(n=("test_acc", "size"), test_mean=("test_acc", "mean"),
                                       test_sd=("test_acc", "std"), val_mean=("val_acc", "mean"),
                                       worst_slide=("worst_slide_acc", "mean"), auc=("test_auc", "mean"),
                                       minutes=("minutes", "mean")).reset_index()
    g = g.sort_values(["exp", "test_mean"], ascending=[True, False])
    g.to_csv(os.path.join(RES, "summary_arms.csv"), index=False)
    with pd.option_context("display.width", 160, "display.float_format", "{:.4f}".format):
        print(g.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--weights", action="store_true")
    a = ap.parse_args()
    sync()
    merge()
    if a.weights:
        dst = os.path.join(RES, "weights"); os.makedirs(dst, exist_ok=True)
        subprocess.run(["gh", "release", "download", "weights", "--repo", REPO, "-D", dst, "--skip-existing"])
