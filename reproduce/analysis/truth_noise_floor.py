"""Intrinsic (truth-vs-truth) variability of the stage-4 time-mean flux: |log(mean of 2nd half / mean of 1st half)| of each run's
stage 4, over every GX truth long_rollout/*-truth (Q at 0.5 units) with >= 300 units of stage 4 (ss_start of
config/stages/bounds-c3-all.json). An earlier, simpler measure than the reference uncertainty of the paper (0.029, the noise
floor of stellargx/eval/eval_suite.py); not the source of a published number. The original measurement globbed the truths of
the training-run tree; --glob restricts the set when the work directory holds more truths.
    python -m reproduce.analysis.truth_noise_floor [--glob 'long_rollout/*-truth/truth.npz']"""
import numpy as np, glob, json, os, argparse
from reproduce.paths import chdir_work
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--glob", default="long_rollout/*-truth/truth.npz", help="truth files, relative to the work directory")
args = ap.parse_args()
chdir_work()
B = {v["run"]: v for v in json.load(open("config/stages/bounds-c3-all.json")).values()}
R, L, short = [], [], 0
for f in sorted(glob.glob(args.glob)):
    w = np.load(f, allow_pickle=True); t, Q = w["t"], w["Q"]
    k = "/".join(os.path.normpath(str(w["path"])).split("/")[-2:]); b = B.get(k)
    if not b or b.get("ss_start") is None or not np.isfinite(b["ss_start"]): continue
    m = t >= b["ss_start"]; tt, q = t[m], Q[m]
    if len(tt) < 2 or tt[-1] - tt[0] < 300: short += 1; continue
    h = tt[0] + (tt[-1] - tt[0]) / 2; a, c = q[tt < h].mean(0), q[tt >= h].mean(0)
    if (a <= 0).any() or (c <= 0).any(): continue
    R.append(np.abs(np.log(c / a))); L.append(tt[-1] - tt[0])
R, L = np.array(R), np.array(L)
print(f"runs {len(R)} (skipped {short} with < 300 units of stage 4); stage-4 length median {np.median(L):.0f}, half {np.median(L)/2:.0f} units")
for i, s in enumerate(["Q_i", "Q_e"]):
    x = R[:, i]
    print(f"{s}: median {np.median(x):.3f}  p75 {np.percentile(x,75):.3f}  p90 {np.percentile(x,90):.3f}  share > 10%: {np.mean(x > np.log(1.1)):.2f}")
