#!/usr/bin/env python3
"""Restart pilot read-out (paper Sec. 4.2: GX restarted from a decoded state): GX restarted on heldout-h1 from decoded / truncated /
stepped G (hc-gx/branch/restart-pilot/*) against Campaign #3's own run (read only) and the G2 branch hc-gx/branch/g2/heldout-h1 (GX
from t_c with an eps_rel 1e-2 density kick: the GX-vs-GX reference for "a different realization of the same turbulence").

    python -m reproduce.analysis.restart_pilot_readout [--md docs/eval/review-restart-pilot-2026-11-28.md]

Per run, gx.out HeatFlux_st (Q_i, Q_e) and ParticleFlux_st (Gamma; ambipolar), segments joined, the sample at the restart time dropped.
Reference level = Campaign #3 over the run's own late window [t0 + 40, t0 + 100] (mean, std; Campaign #3 samples every 0.25,
the branches every 0.5 units). The same numbers for G2 (GX vs GX, same start) are given beside each run.
  first sample      the run's first gx.out sample after t0 (t0 + 0.5), / reference mean
  floor             min over t0 < t <= t0 + 15 of x / reference mean (the depth of the collapse after the restart)
  recovery          first t - t0 at which the 2-unit running mean of x reaches 90% of the reference mean
  overshoot         max over [t0, t0 + 50] of the 5-unit running mean / reference mean
  late mean         mean over [t0 + 40, t0 + 100] / reference mean
  late std          std over the same span / reference std
Also: non-finite samples (a NaN restart is a result, reported here), Gamma's sign over the late window."""
import argparse
import glob
import json
import os
import re

import netCDF4 as nc
import numpy as np

from reproduce import paths

# heldout-h1 in the GX campaign (STELLARGX_GX_DATA); the branch runs hc-gx/... are in the work directory (reproduce/paths.py)
CAMP = "exp4-w7x_ref_21/exp-n125-s0.463-z0.0-fp0.5-0.5-tp3.0-3.0"
G2 = "hc-gx/branch/g2/heldout-h1"
RUNS = [("rp-trunc", "G_true m 0-3, m >= 4 = 0 (truncation control)"),
        ("rp-dec", "G_dec m 0-3, m >= 4 = checkpoint's"),
        ("rp-dec0", "G_dec m 0-3, m >= 4 = 0"),
        ("rp-step0", "G_step (stepper, t_c + 100) m 0-3, m >= 4 = 0")]
tval = lambda f: float(re.search(r"Time_([0-9.]+)\.nc$", f).group(1))


def series(path, t_lo=-1.0):
    fs = sorted(glob.glob(f"{path}/gx.out.nc.Time_*.nc"), key=tval)
    if not fs:
        fs = [f"{path}/gx.out.nc"]
    t, Q, P = [], [], []
    for f in fs:
        with nc.Dataset(f) as d:
            t.append(np.asarray(d["Grids"]["time"][:], np.float64))
            Q.append(np.asarray(d["Diagnostics"]["HeatFlux_st"][:], np.float64))
            P.append(np.asarray(d["Diagnostics"]["ParticleFlux_st"][:], np.float64))
    t, Q, P = np.concatenate(t), np.concatenate(Q), np.concatenate(P)
    _, i = np.unique(np.round(t, 6), return_index=True)
    t, Q, P = t[i], Q[i], P[i]
    k = t > t_lo
    return t[k], np.column_stack([Q[k, 0], Q[k, 1], P[k, 0]])  # Q_i, Q_e, Gamma


def win(t, X, a, b):
    k = (t >= a) & (t <= b)
    return X[k]


def runmean(t, x, w):
    n = max(1, int(round(w / np.median(np.diff(t)))))
    return t[n - 1:], np.convolve(x, np.ones(n) / n, "valid")


def metrics(t, x, t0, m, s):
    k = (t > t0) & (t <= t0 + 15)
    t2, r2 = runmean(t, x, 2.0)
    up = np.nonzero((r2 / m >= 0.9) & (t2 > t0))[0]
    t5, r5 = runmean(t, x, 5.0)
    k5 = (t5 >= t0) & (t5 <= t0 + 50)
    late = x[(t >= t0 + 40) & (t <= t0 + 100)]
    return dict(first=float(x[t > t0][0] / m), floor=float(np.min(x[k] / m)),
                recovery=float(t2[up[0]] - t0) if len(up) else np.nan, overshoot=float(np.max(r5[k5] / m)),
                late_mean=float(late.mean() / m), late_std=float(late.std() / s), late_sign=float(np.mean(np.sign(late) == np.sign(m))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", default="docs/eval/review-restart-pilot-2026-11-28.md")
    a = ap.parse_args()
    camp = str(paths.gx_data(CAMP))
    paths.chdir_work()
    for f in (a.md, a.md[:-3] + ".json"):
        if os.path.exists(f):
            raise SystemExit(f"{f} exists: not overwritten")
    tc_all, Xc_all = series(camp)
    tg_all, Xg_all = series(G2)
    names = ("Q_i", "Q_e", "Gamma")
    R, L = {}, []
    for run, desc in RUNS:
        W = f"hc-gx/branch/restart-pilot/{run}"
        t0 = tval(open(f"{W}/BRANCH_START").read().strip())
        t, X = series(W, t0 + 1e-3)
        ref = win(tc_all, Xc_all, t0 + 40, t0 + 100)
        kg = tg_all > t0 + 1e-3
        r = dict(desc=desc, t0=t0, t_end=float(t[-1]), samples=int(len(t)), nonfinite=int((~np.isfinite(X)).sum()))
        for j, n in enumerate(names):
            m, s = ref[:, j].mean(), ref[:, j].std()
            r[n] = dict(ref_mean=float(m), ref_std=float(s), run=metrics(t, X[:, j], t0, m, s), g2=metrics(tg_all[kg], Xg_all[kg, j], t0, m, s))
        R[run] = r
        np.savez(f"{W}/pilot-series.npz", t=t, X=X, names=names) if not os.path.exists(f"{W}/pilot-series.npz") else None
    L += ["# Restart pilot: GX from decoded / stepped G on heldout-h1 (card 2026-11-27b item 6), 2026-11-28\n",
          "`script/gx/restart_pilot_readout.py` (-hnode-common); runs hc-gx/branch/restart-pilot/* (job 6018054; REASON.md, "
          "config/gx/runs.csv restart-pilot-001..004; G written by script/gx/restart_pilot_write.py, RESTART_G.txt). "
          + " ".join(__doc__.split("\n\n")[2].split()) + "\n",
          "Start states (hc-gx/restart-pilot-states.npz, field solve on m 0-3): G_true Q [13.19, 2.39], Gamma -0.445; G_dec Q [13.90, 2.35], "
          "Gamma +1.479 (NMSE vs G_true 1.95); G_step (t_c + 100) Q [14.25, 2.42], Gamma +1.524 (GX at t_c + 100: Q [12.02, 2.09], "
          "Gamma -0.421).\n"]
    for n in names:
        L += [f"## {n}\n", "| run | start state | t0 | first sample / ref | floor 0-15 / ref | recovery to 90% (units) | overshoot / ref | "
              "late mean / ref | late std / ref | late sign as ref |", "|---|---|---|---|---|---|---|---|---|---|"]
        for run, r in R.items():
            for lab, x in ((run, r[n]["run"]), (f"G2 from {r['t0']:.0f}", r[n]["g2"])):
                if lab.startswith("G2") and run not in ("rp-trunc", "rp-step0"):
                    continue
                L.append(f"| {lab} | {r['desc'] if lab == run else 'GX, eps_rel 1e-2 kick at t_c (realization reference)'} | {r['t0']:.2f} | "
                         f"{x['first']:.3f} | {x['floor']:.3f} | {x['recovery']:.1f} | {x['overshoot']:.3f} | {x['late_mean']:.3f} | "
                         f"{x['late_std']:.2f} | {x['late_sign']:.0%} |")
        L.append("")
    L.append("Reference means (Campaign #3, [t0 + 40, t0 + 100]): " + "; ".join(
        f"{run} " + ", ".join(f"{n} {r[n]['ref_mean']:.4g} +- {r[n]['ref_std']:.3g}" for n in names) for run, r in R.items()))
    L.append("\nNon-finite samples: " + ", ".join(f"{run} {r['nonfinite']} of {r['samples']}" for run, r in R.items()) + ".\n")
    open(a.md, "w").write("\n".join(L) + "\n")
    json.dump(R, open(a.md[:-3] + ".json", "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
