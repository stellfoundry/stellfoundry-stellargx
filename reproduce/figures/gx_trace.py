"""Heat-flux trace of one GX run from GX's own diagnostics: Grids/time and Diagnostics/HeatFlux_st of the run's
gx.out.nc.Time_*.nc segments (twelve 50-unit segments of 200 outputs each, every 0.25 time units), concatenated in time
order.

Writes an npz with t (float64, time) and Q (float32, (time, species): ion, electron), the inputs of
  fig_stages.py    figdata/gx-trace-ref3-s0547.npz  run exp4-w7x_ref_3/exp-n125-s0.547-z0.0-fp0.5-0.5-tp3.0-3.0
  fig_rollout2.py  figdata/gx-trace-h1.npz          run H1 = exp4-w7x_ref_21/exp-n125-s0.463-z0.0-fp0.5-0.5-tp3.0-3.0
(2,400 points each). Reads only; refuses to overwrite --output unless --force.

usage: python -m reproduce.figures.gx_trace --run exp4-w7x_ref_3/exp-n125-s0.547-z0.0-fp0.5-0.5-tp3.0-3.0 \\
           --output figdata/gx-trace-ref3-s0547.npz
       python -m reproduce.figures.gx_trace --run exp4-w7x_ref_21/exp-n125-s0.463-z0.0-fp0.5-0.5-tp3.0-3.0 \\
           --output figdata/gx-trace-h1.npz
  --run     GX run directory; a relative path that does not exist is taken relative to $STELLARGX_GX_DATA
  --output  relative paths are taken relative to $STELLARGX_WORK
"""
import argparse
import glob
import os
import re

import netCDF4 as nc
import numpy as np

from reproduce import paths


def segments(run):
    """gx.out.nc.Time_<t>.nc files of a run, in time order."""
    fs = glob.glob(os.path.join(run, "gx.out.nc.Time_*.nc"))
    return sorted(fs, key=lambda f: float(re.search(r"Time_([\d.]+)\.nc$", f).group(1)))


def trace(run):
    """(t, Q): concatenated Grids/time and Diagnostics/HeatFlux_st (time, species) of the run's segments."""
    T, Q = [], []
    for f in segments(run):
        with nc.Dataset(f) as g:
            T.append(np.asarray(g["Grids/time"][:]))
            Q.append(np.asarray(g["Diagnostics/HeatFlux_st"][:]))
    t, q = np.concatenate(T), np.concatenate(Q)
    assert np.all(np.diff(t) > 0), f"{run}: segment times overlap or are out of order"
    return t, q


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="GX run directory (relative paths: under $STELLARGX_GX_DATA)")
    ap.add_argument("--output", required=True, help="output npz (relative paths: under $STELLARGX_WORK)")
    ap.add_argument("--force", action="store_true", help="overwrite --output")
    a = ap.parse_args()
    run = a.run if (os.path.isdir(a.run) or os.path.isabs(a.run)) else str(paths.gx_data(a.run))
    out = a.output if os.path.isabs(a.output) else str(paths.work(a.output))
    assert segments(run), f"no gx.out.nc.Time_*.nc in {run}"
    assert a.force or not os.path.exists(out), f"{out} exists; not overwriting (--force)"
    t, q = trace(run)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez(out, t=t, Q=q)
    print(out, "points", len(t), f"t {t[0]:.3f} .. {t[-1]:.3f}", "segments", len(segments(run)), "from", run)
