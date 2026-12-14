#!/usr/bin/env python3
"""Target B (geo_baselines.py, no leakage) for chosen rollout arms only, without refitting the regressors.
    python -m stellargx.eval.targetb_arms --arms d512-det-oracle:ep395 ... [--md ...]
Error = geo_baselines.err_of(roll window mean, truth future-span mean); median [90% bootstrap over runs], share within the 10% rule."""
import argparse, os, sys
from multiprocessing import Pool
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.environ.get("STELLARGX_WORK", os.getcwd()))  # work directory (reproduce/paths.py)
from stellargx.eval import geo_baselines as GB  # noqa: E402

def one(job):
    arm, ck, r = job
    e, ok = GB.err_of(GB.roll_mean(f"{ROOT}/long_rollout/hc/{arm}/{r['tag']}-{ck}-aedec", r), GB.future_mean(r))
    return float(e), bool(ok)

ap = argparse.ArgumentParser(); ap.add_argument("--arms", nargs="+", required=True); ap.add_argument("--md", required=True)
ap.add_argument("--boot", type=int, default=2000); a = ap.parse_args()
E = GB.eval_set(); rng = np.random.default_rng(0)
G = [("all", lambda r: True), ("ion-driven", lambda r: r["tp_i"] == 3.0), ("electron-driven", lambda r: r["tp_i"] == 1.0)]
L = ["# Target B for selected arms (188 held-out runs)\n", "`stellargx/eval/targetb_arms.py`: geo_baselines.py target B (truth over each "
     "rollout's own future span), median error [90% bootstrap over runs], share passing the 10% bias rule.\n",
     "| arm | " + " | ".join(f"{g} " for g, _ in G) + "|", "|---|" + "---|" * len(G)]
with Pool(16) as p:
    for spec in a.arms:
        arm, ck = spec.split(":")
        R = p.map(one, [(arm, ck, r) for r in E])
        cells = []
        for g, f in G:
            ix = [i for i, r in enumerate(E) if f(r)]; e = np.array([R[i][0] for i in ix]); ok = np.array([R[i][1] for i in ix])
            bs = [np.median(e[rng.integers(0, len(e), len(e))]) for _ in range(a.boot)]
            cells.append(f"{np.median(e):.3f} [{np.percentile(bs, 5):.3f}, {np.percentile(bs, 95):.3f}], {100 * ok.mean():.0f}% (n {len(e)})")
        L.append(f"| {arm} | " + " | ".join(cells) + " |")
txt = "\n".join(L); print(txt); open(os.path.join(ROOT, a.md), "w").write(txt + "\n")
