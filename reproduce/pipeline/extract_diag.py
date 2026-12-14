"""Level head, step 1a: compact time series of GX's own diagnostics per run of the exp4 campaign.

usage: python -m reproduce.pipeline.extract_diag [<out dir> [n procs]]     (default out dir: <work>/level-head/diag)

Reads (mode 'r' only) the gx.out.nc.Time_*.nc segments of every run of $STELLARGX_GX_DATA/exp4-stages.csv and writes one
npz per run in <out dir>: a user who has run GX to time t0 has exactly these series up to t0. Nothing is written in the
campaign directories. Existing npz files are kept (a rerun completes a partial directory). SHARD=i/n (environment)
processes every n-th run from i.
  t (T,) every 0.5; Wg (T,2) free energy per species; Wg4 (T,2) the same over Hermite m < 4 (the stored part of G);
  Wg_m (T,2,16), Wg_l (T,2,4), Wg_ky (T,2,42); Phi2, Phi2_zonal, Apar2 (T,); Phi2_ky (T,42); Q (T,2), Q_ky (T,2,42);
  geometry scalars and theta profiles, species gradients, ky grid.
"""
import csv, glob, os, re, sys
from multiprocessing import Pool

import numpy as np

from reproduce.paths import gx_data, stages_csv, work

GX = str(gx_data())
OUT = sys.argv[1] if len(sys.argv) > 1 else str(work("level-head", "diag"))
NP = int(sys.argv[2]) if len(sys.argv) > 2 else 32


def one(d):
    import netCDF4 as nc
    out = os.path.join(OUT, d.replace("/", "__") + ".npz")
    if os.path.exists(out):
        return d, "have"
    segs = sorted(glob.glob(f"{GX}/{d}/gx.out.nc.Time_*.nc"), key=lambda f: float(re.search(r"Time_([0-9.]+)\.nc$", f).group(1)))
    if not segs:
        return d, "no segments"
    acc = {k: [] for k in ("t", "Wg", "Wg4", "Wg_m", "Wg_l", "Wg_ky", "Phi2", "Phi2_zonal", "Apar2", "Phi2_ky", "Q", "Q_ky")}
    geo = None
    try:
        for f in segs:
            z = nc.Dataset(f, "r")
            D = z["Diagnostics"]
            sl = slice(1, None, 2)  # samples every 0.25 -> every 0.5 (t = 0.5, 1.0, ...)
            acc["t"].append(np.asarray(z["Grids/time"][sl], np.float64))
            lm = np.asarray(D["Wg_lmst"][sl], np.float64)  # (T, s, m, l)
            acc["Wg"].append(np.asarray(D["Wg_st"][sl], np.float64))
            acc["Wg4"].append(lm[:, :, :4, :].sum((2, 3)))
            acc["Wg_m"].append(lm.sum(3)); acc["Wg_l"].append(lm.sum(2))
            acc["Wg_ky"].append(np.asarray(D["Wg_kyst"][sl], np.float64))
            acc["Phi2"].append(np.asarray(D["Phi2_t"][sl], np.float64))
            acc["Phi2_zonal"].append(np.asarray(D["Phi2_zonal_t"][sl], np.float64))
            acc["Apar2"].append(np.asarray(D["Apar2_t"][sl], np.float64))
            acc["Phi2_ky"].append(np.asarray(D["Phi2_kyt"][sl], np.float64))
            acc["Q"].append(np.asarray(D["HeatFlux_st"][sl], np.float64))
            acc["Q_ky"].append(np.asarray(D["HeatFlux_kyst"][sl], np.float64))
            if geo is None:
                G, S = z["Geometry"], z["Inputs/Species"]
                geo = dict(q=float(G["q"][...]), shat=float(G["shat"][...]), rmaj=float(G["rmaj"][...]),
                           zeta_center=float(G["zeta_center"][...]), gradpar=float(G["gradpar"][...]),
                           bmag=np.asarray(G["bmag"][:], np.float64), gds2=np.asarray(G["gds2"][:], np.float64),
                           gds21=np.asarray(G["gds21"][:], np.float64), gds22=np.asarray(G["gds22"][:], np.float64),
                           gbdrift=np.asarray(G["gbdrift"][:], np.float64), cvdrift=np.asarray(G["cvdrift"][:], np.float64),
                           gbdrift0=np.asarray(G["gbdrift0"][:], np.float64), grho=np.asarray(G["grho"][:], np.float64),
                           jacobian=np.asarray(G["jacobian"][:], np.float64), theta=np.asarray(z["Grids/theta"][:], np.float64),
                           ky=np.asarray(z["Grids/ky"][:], np.float64), tprim=np.asarray(S["T0_prime"][:], np.float64),
                           fprim=np.asarray(S["n0_prime"][:], np.float64))
            z.close()
    except Exception as e:  # a damaged segment: report, write nothing
        return d, f"error {type(e).__name__}: {e}"
    cat = {k: np.concatenate(v) for k, v in acc.items()}
    _, i = np.unique(np.round(cat["t"], 3), return_index=True)  # sorted, duplicates at segment joins dropped
    np.savez_compressed(out + ".tmp.npz", exp_dir=d, nseg=len(segs), **{k: (v[i] if k == "t" else v[i].astype(np.float32)) for k, v in cat.items()}, **geo)
    os.replace(out + ".tmp.npz", out)
    return d, f"ok {len(i)} samples, t {cat['t'][i][0]:.2f}-{cat['t'][i][-1]:.2f}, {len(segs)} segments"


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    runs = [r["exp_dir"] for r in csv.DictReader(open(stages_csv()))]
    if os.environ.get("SHARD"):  # "i/n": every n-th run from i (one shard per node)
        i, n = map(int, os.environ["SHARD"].split("/")); runs = runs[i::n]
    print(len(runs), "runs", flush=True)
    bad = 0
    with Pool(NP) as p:
        for k, (d, msg) in enumerate(p.imap_unordered(one, runs, chunksize=2)):
            if not msg.startswith(("ok", "have")):
                bad += 1; print(d, msg, flush=True)
            if k % 100 == 0:
                print(k, d, msg, flush=True)
    print("done; not ok:", bad, flush=True)
