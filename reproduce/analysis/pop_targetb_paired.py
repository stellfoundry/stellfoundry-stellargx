"""pop_targetb_paired.py: per-run target-B errors of rollout arms on the 188 held-out runs and paired differences against a reference
arm (paper Sec. 4.6, HNODE row of Table pop).

Uses stellargx/eval/geo_baselines.py: error = err_of(roll mean, truth mean over the rollout's own future span), as targetb_arms.py.
Paired difference = arm error - reference error per run; mean and median with a 90% bootstrap over runs, and the number of runs where
the arm is worse. Rolls are read from <work>/long_rollout/hc/<arm>/; --md / --csv are relative to the work directory (reproduce/paths.py).
    python -m reproduce.analysis.pop_targetb_paired --ref d512-sst-oracle:ep395 --arms hn-a0-oracle:ep154 ... --md logs/eval/x.md \
        --csv logs/eval/x.csv
"""
import argparse
from multiprocessing import Pool
import numpy as np

from reproduce import paths
from stellargx.eval import geo_baselines as GB

ROOT = str(paths.work())


def one(job):
    arm, ck, r = job
    e, ok = GB.err_of(GB.roll_mean(f"{ROOT}/long_rollout/hc/{arm}/{r['tag']}-{ck}-aedec", r), GB.future_mean(r))
    return float(e), bool(ok)


ap = argparse.ArgumentParser(); ap.add_argument("--ref", required=True); ap.add_argument("--arms", nargs="+", required=True)
ap.add_argument("--md", required=True); ap.add_argument("--csv", required=True); ap.add_argument("--boot", type=int, default=2000)
a = ap.parse_args()
paths.chdir_work()
E = GB.eval_set(); rng = np.random.default_rng(0)
G = [("all", lambda r: True), ("ion-driven", lambda r: r["tp_i"] == 3.0), ("electron-driven", lambda r: r["tp_i"] == 1.0)]
specs = [a.ref] + a.arms
with Pool(16) as p:
    R = {s: p.map(one, [(*s.split(":"), r) for r in E]) for s in specs}
err = {s: np.array([x[0] for x in R[s]]) for s in specs}
L = [f"# Paired target-B differences against {a.ref} (188 held-out runs)\n",
     "`script/pop_targetb_paired.py`: per-run error as targetb_arms.py; difference = arm - reference per run, [90% bootstrap over runs].\n",
     "| arm | set | n | median error | reference median | mean difference | median difference | runs where the arm is worse |", "|---|---|---|---|---|---|---|---|"]
for s in a.arms:
    for g, f in G:
        ix = np.array([i for i, r in enumerate(E) if f(r)]); d = err[s][ix] - err[a.ref][ix]
        b = rng.integers(0, len(d), (a.boot, len(d)))
        bm, bd = d[b].mean(1), np.median(d[b], 1)
        L.append(f"| {s} | {g} | {len(d)} | {np.median(err[s][ix]):.3f} | {np.median(err[a.ref][ix]):.3f} | "
                 f"{d.mean():+.3f} [{np.percentile(bm, 5):+.3f}, {np.percentile(bm, 95):+.3f}] | "
                 f"{np.median(d):+.3f} [{np.percentile(bd, 5):+.3f}, {np.percentile(bd, 95):+.3f}] | {int((d > 0).sum())}/{len(d)} |")
txt = "\n".join(L); print(txt); open(a.md, "w").write(txt + "\n")
with open(a.csv, "w") as f:
    f.write("tag,tp_i," + ",".join(f"err_{s},pass_{s}" for s in specs) + "\n")
    for i, r in enumerate(E):
        f.write(f"{r['tag']},{r['tp_i']}," + ",".join(f"{R[s][i][0]:.5f},{int(R[s][i][1])}" for s in specs) + "\n")
