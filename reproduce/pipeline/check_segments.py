#!/usr/bin/env python
"""Integrity check of the segmented exp4 campaign runs (reproduce/campaign/job-gx-frontier.sh output).

Per run directory: all 50-unit segments present for gx.out / gx.big / gx.gdist / gx.restart,
equal file sizes per kind, no leftover unfinished gx.{out,big,gdist}.nc, no NaN/inf in
HeatFlux_st, no gaps in gx.out time, gdist snapshots every 0.25 within each segment,
error keywords in the last run log; lists saved/reset-* dirs left by the automatic cleanup.

Usage (reference directories are relative to $STELLARGX_GX_DATA unless absolute):
  python -m reproduce.pipeline.check_segments exp4-w7x_ref_15 exp4-w7x_ref_17 exp4-w7x_ref_21 [--csv out.csv]
"""
import argparse, glob, os, re, sys
import numpy as np
from netCDF4 import Dataset
from multiprocessing import Pool

from reproduce.paths import gx_data

SEG, TMAX, DSNAP = 50.0, 600.0, 0.25

def tval(f):
    return float(re.search(r"Time_([0-9.]+)\.nc$", f).group(1))

def check(d):
    r = dict(run=d, issues=[])
    iss = r["issues"]
    outs = sorted(glob.glob(f"{d}/gx.out.nc.Time_*.nc"), key=tval)
    T = [tval(f) for f in outs]
    r["nseg"] = len(T)
    r["tlast"] = T[-1] if T else 0.0
    exp = [SEG * (i + 1) for i in range(len(T))]
    if any(abs(a - b) > 0.1 for a, b in zip(T, exp)):
        iss.append(f"segment times {T}")
    for kind in ("big", "gdist", "restart"):
        k = sorted(tval(f) for f in glob.glob(f"{d}/gx.{kind}.nc.Time_*.nc"))
        if k != sorted(T):
            iss.append(f"{kind} segments {len(k)} != out {len(T)}")
        sz = {os.path.getsize(f) for f in glob.glob(f"{d}/gx.{kind}.nc.Time_*.nc")}
        if len(sz) > 1:
            iss.append(f"{kind} sizes differ {sorted(sz)}")
    for f in ("gx.out.nc", "gx.big.nc", "gx.gdist.nc"):
        if os.path.exists(f"{d}/{f}"):
            iss.append(f"leftover {f}")
    if os.path.isdir(f"{d}/saved"):
        r["saved"] = ",".join(sorted(os.listdir(f"{d}/saved")))
    # heat flux + NaN, time continuity
    tt, q = [], []
    for f in outs:
        try:
            with Dataset(f) as nc:
                tt.append(nc["Grids/time"][:].data)
                q.append(nc["Diagnostics/HeatFlux_st"][:].data)
        except Exception as e:
            iss.append(f"unreadable {os.path.basename(f)}: {e}")
    if q:
        tt = np.concatenate(tt); q = np.concatenate(q)
        if not np.all(np.isfinite(q)):
            iss.append(f"NaN/inf in HeatFlux at t={tt[~np.isfinite(q).all(1)][0]:.2f}")
        gaps = np.diff(tt)
        if gaps.size and gaps.max() > 5 * np.median(gaps):
            iss.append(f"out time gap {gaps.max():.2f} at t={tt[np.argmax(gaps)]:.1f}")
        m = tt > TMAX - 200
        r["Qi_last200"] = float(np.nanmean(q[m, 0])) if m.any() else np.nan
        r["Qe_last200"] = float(np.nanmean(q[m, 1])) if m.any() and q.shape[1] > 1 else np.nan
    # snapshot times
    ns = 0
    for f in sorted(glob.glob(f"{d}/gx.gdist.nc.Time_*.nc"), key=tval):
        try:
            with Dataset(f) as nc:
                st = nc["time"][:].data
        except Exception as e:
            iss.append(f"unreadable {os.path.basename(f)}: {e}"); continue
        ns += st.size
        T1 = tval(f)
        want = np.arange(T1 - SEG + DSNAP, T1 + 1e-6, DSNAP)
        if st.size != want.size or np.abs(st - want[: st.size]).max() > 0.02:
            iss.append(f"gdist {T1:.0f}: {st.size} snaps, t {st.min():.3f}..{st.max():.3f}")
    r["nsnap"] = ns
    logs = sorted(glob.glob(f"{d}/run-*.log"))
    r["nlogs"] = len(logs)
    if logs:
        txt = open(logs[-1], errors="replace").read()
        m = re.search(r"real\s+(\d+)m", txt)
        r["last_min"] = int(m.group(1)) if m else None
        if re.search(r"\bnan\b|error|Segmentation|Bus error", txt, re.I):
            iss.append(f"log keyword in {os.path.basename(logs[-1])}")
    return r

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("refs", nargs="+", help="campaign ref directories (containing exp-*)")
    p.add_argument("--csv", help="write per-run results here")
    p.add_argument("-j", "--jobs", type=int, default=32)
    a = p.parse_args()
    csv_out = os.path.abspath(a.csv) if a.csv else None
    os.chdir(gx_data())  # run names in the output stay relative to the campaign directory, e.g. exp4-w7x_ref_21/exp-...
    dirs = sorted(d for r in a.refs for d in glob.glob(f"{r}/exp-*"))
    with Pool(a.jobs) as pool:
        res = pool.map(check, dirs)
    import pandas as pd
    df = pd.DataFrame(res)
    df["ref"] = df.run.str.extract(r"(ref_\d+)")
    df["done"] = df.tlast >= TMAX - 0.1
    if csv_out:
        df.to_csv(csv_out, index=False)
    print(df.groupby("ref").agg(runs=("run", "size"), done=("done", "sum"),
          seg_min=("nseg", "min"), snaps_min=("nsnap", "min"), logs_max=("nlogs", "max")))
    print("\nruns with issues:")
    for _, r in df[df.issues.str.len() > 0].iterrows():
        print(" ", r.run, "|", "; ".join(r.issues))
    if "saved" in df:
        print("\nruns resumed after an interruption (saved/reset-*):", df.saved.notna().sum())
    print("\nnot done:"); print(df[~df.done][["run", "nseg", "tlast"]].to_string())
