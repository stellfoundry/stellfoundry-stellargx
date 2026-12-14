"""Ion and electron density (Hermite-Laguerre (0, 0) moment) in real space at the middle theta of one GX frame, read from
GX's own distribution output (gx.gdist.nc.Time_*.nc, variable G (time, Nspecies, Nm, Nl, Nz, Nkx, Nky, ri)).

The state figure (fig_state.py --gx500) uses the GX frame of run H1 nearest the rollout snapshot (t = 499.92) as a fourth
map. Same field as snap_gx of fig_rollout_data.py (density() on real_space()); checked by --check: this code on the frame
at snap_t (391.75) reproduces snap_gx of the fig8 npz with correlation 1.000 for both species. Reads only; refuses to
overwrite --output.

usage: python -m reproduce.figures.gx_density_frame --run exp4-w7x_ref_21/exp-n125-s0.463-z0.0-fp0.5-0.5-tp3.0-3.0 \
           --time 499.92 [--output figdata/gx-h1-dens-t500.npz] [--check logs/fig/d512-ss-stat-s0-ep395-h1-fig8.npz]
  --run     GX run directory; a relative path that does not exist is taken relative to $STELLARGX_GX_DATA
  --output  default $STELLARGX_WORK/figdata/gx-h1-dens-t500.npz; npz with t, dens (Nsp, x, y), source (segment file name)
"""
import argparse
import glob
import os

import netCDF4 as nc
import numpy as np

from reproduce import paths


def frame(run, t_want):
    """(t, density (Nsp, x, y)) of the frame nearest t_want."""
    best = None
    for f in glob.glob(os.path.join(run, "gx.gdist.nc.Time_*.nc")):
        with nc.Dataset(f) as g:
            t = np.asarray(g["time"][:], float)
            j = int(np.argmin(np.abs(t - t_want)))
            if best is None or abs(t[j] - t_want) < abs(best[1] - t_want):
                best = (f, t[j], j)
    f, t, j = best
    with nc.Dataset(f) as g:
        G = np.asarray(g["G"][j])                                  # (Nsp, Nm, Nl, Nz, Nkx, Nky, 2), k_x as stored
    c = (G[..., 0].astype(np.float64) + 1j * G[..., 1])[:, 0, 0]  # (0, 0) moment: (Nsp, Nz, Nkx, Nky)
    r = np.fft.irfft2(c, s=(c.shape[-2], 2 * (c.shape[-1] - 1)), axes=(-2, -1), norm="ortho")
    return t, r[:, r.shape[1] // 2].astype(np.float32), f


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="GX run directory (relative paths: under $STELLARGX_GX_DATA)")
    ap.add_argument("--time", type=float, required=True, help="time of the wanted frame (the nearest is taken)")
    ap.add_argument("--output", default=str(paths.work("figdata", "gx-h1-dens-t500.npz")))
    ap.add_argument("--check", help="fig_rollout_data.py npz: check this code against its snap_gx at snap_t")
    a = ap.parse_args()
    if not os.path.isdir(a.run) and not os.path.isabs(a.run):
        a.run = str(paths.gx_data(a.run))
    assert glob.glob(os.path.join(a.run, "gx.gdist.nc.Time_*.nc")), f"no gx.gdist.nc.Time_*.nc in {a.run}"
    assert not os.path.exists(a.output), f"{a.output} exists; not overwriting"
    os.makedirs(os.path.dirname(os.path.abspath(a.output)), exist_ok=True)
    if a.check:
        d = np.load(a.check)
        t0, x0, _ = frame(a.run, float(d["snap_t"]))
        r = [np.corrcoef(x0[s].ravel(), d["snap_gx"][s].ravel())[0, 1] for s in range(2)]
        print(f"check at t = {t0:.3f}: correlation with snap_gx {r[0]:.4f}, {r[1]:.4f}")
        assert min(r) > 0.9999
    t, x, f = frame(a.run, a.time)
    np.savez(a.output, t=t, dens=x, source=f)
    print(a.output, "t =", t, "from", f)
