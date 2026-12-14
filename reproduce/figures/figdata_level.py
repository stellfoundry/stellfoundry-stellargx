"""Data of the level analysis (Sec. 4.3: LOGO level error 0.16 on electron-dominated and 0.039 on ion-dominated runs).

usage: python -m reproduce.figures.figdata_level [--out-dir <dir>]      (default $STELLARGX_WORK/figdata)

Writes level.csv       188 held-out runs: true and predicted level (18-input geometry regression of
                       reproduce/pipeline/fit_level_head.py, fit1) and the mean fluxes (target B of tab:pop, functions of
                       reproduce.analysis.targetb_lh) of GX and of the rollouts with the true level and with the predicted
                       level.
       level-logo.csv  training runs with stage times: level predicted with the run's geometry left out of the fit (same
                       model and row replication as fit1: rows x79, min_samples_leaf 20). The paper's split by regime is the
                       median over runs of mean(|logo_i - true_i|, |logo_e - true_e|) for tprim_i = 1 (electron-dominated)
                       and tprim_i = 3 (ion-dominated).
Inputs (work directory) as reproduce.analysis.ablate_geo.load (level-head/diag, level-head/fit1/heldout.csv,
latent_step/ae2-d512-state/states.npz, exp4-stages.csv) and reproduce.analysis.targetb_lh (units, the population rolls of
the true-level arm long_rollout/hc/d512-sst-oracle and of the 18-input geometry-level arm
level-head/root-geo/long_rollout/hc/d512-sst-lh, GX truths). Reads only, apart from the two csv files.
"""
import argparse
import csv
import glob
import os

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor as HGB

from reproduce import paths
from reproduce.analysis.ablate_geo import load
from reproduce.analysis.targetb_lh import ARMS, err_of, roll_and_truth, units

mk = lambda: HGB(max_iter=500, learning_rate=0.05, max_leaf_nodes=24, min_samples_leaf=20, l2_regularization=1.0, random_state=0)


def main(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    D = load()
    Xa, Y, four, ref, H = D["Xa"], D["Y"], D["four"], D["ref"], D["H"]

    # held-out runs
    Hrow = {h["tag"]: h for h in H}
    arms = {"true": ARMS[0][1], "geo": ARMS[3][1]}
    rows = []
    for u in units():
        h = Hrow[u["tag"]]; r = [u["tag"], "ion" if u["tp_i"] == 3.0 else "electron", h["set"], u["ref"], h["true0"], h["true1"], h["geo:ss:0"], h["geo:ss:1"]]
        q = None
        for a, root in arms.items():
            d = glob.glob(f"{root}/{u['tag']}-ep395-aedec")
            p, q, _ = roll_and_truth(d[0], u["truth"])
            e, ok = err_of(p, q)
            r += [f"{p[0]:.6g}", f"{p[1]:.6g}", f"{float(e):.5f}", int(bool(ok))]
        rows.append(r + [f"{q[0]:.6g}", f"{q[1]:.6g}"])
    with open(os.path.join(out_dir, "level.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow("tag regime set ref true_i true_e geo_i geo_e Qi_true Qe_true err_true ok_true Qi_geo Qe_geo err_geo ok_geo Qi_gx Qe_gx".split()); w.writerows(rows)
    for a, k in (("true", 10), ("geo", 14)):
        e = np.array([float(r[k]) for r in rows]); ok = np.array([int(r[k + 1]) for r in rows])
        print(f"{a}: runs {len(rows)} median error {np.median(e):.3f} within 10% {100 * ok.mean():.0f}%", flush=True)

    # leave one geometry out, training runs with stage times
    Xt, Yt, rt = Xa[four], Y[four], ref[four]
    P = np.full_like(Yt, np.nan)
    for g in np.unique(rt):
        te = rt == g
        for s in (0, 1):
            P[te, s] = mk().fit(np.repeat(Xt[~te], 79, 0), np.repeat(Yt[~te, s], 79, 0)).predict(Xt[te])
        e = np.abs(P[te] - Yt[te]).mean(1); print(f"geometry {g}: runs {te.sum()} median {np.median(e):.3f} mean {e.mean():.3f}", flush=True)
    e = np.abs(P - Yt).mean(1); print(f"leave one geometry out: runs {len(e)} median {np.median(e):.3f} mean {e.mean():.3f} (fit1 report: 0.062 / 0.347)")
    for name, tp in (("electron-dominated (tprim_i 1)", 1.0), ("ion-dominated (tprim_i 3)", 3.0)):
        k = Xt[:, 2] == tp
        print(f"leave one geometry out, {name}: runs {k.sum()} median {np.median(e[k]):.3f}")
    with open(os.path.join(out_dir, "level-logo.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow("ref tprim_i true_i true_e logo_i logo_e".split())
        w.writerows([[int(rt[i]), Xt[i, 2], f"{Yt[i, 0]:.5f}", f"{Yt[i, 1]:.5f}", f"{P[i, 0]:.5f}", f"{P[i, 1]:.5f}"] for i in range(len(Yt))])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default=str(paths.work("figdata")), help="directory for level.csv and level-logo.csv")
    main(ap.parse_args().out_dir)
