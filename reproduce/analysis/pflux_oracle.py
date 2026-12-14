#!/usr/bin/env python3
"""Particle flux (and heat flux) of the d512 AE decoder on the TRUE latents, per frame of stage 4, against GX's own
ParticleFlux_st / HeatFlux_st (gx.out); paper Sec. 4.2 (particle flux on 190 held-out runs). One run per call.

    python -m reproduce.analysis.pflux_oracle --tag <tag> --probe <run_XX.npz> --preset <all-stage preset> [--out stoch_decoder/hc-pflux]

Latents: the probe file (latent_probe/ae2-d512-enc{,-ho}/run_XX.npz of stellargx/latent_probe.py: L = u, scale = per-species frame
scale), the same inputs as stellargx/stoch_decoder.py oracle --decoder untouched; decode = stoch_decoder.decode_latent x scale.
Geometry of the field solve from the preset's data module (stellargx.long_rollout.setup_physics); Q, Gamma =
stellargx.physics_scores.physics_qg. Stage 4: t >= ss_start (config/eval/al/bounds.json, else max(ss_start_i, ss_start_e) of
exp4-stages.csv, the same rule). Out <out>/pflux_<tag>.npz: t, Q_dec, P_dec (frames), t_gx, Q_gx, P_gx (every gx.out sample from
ss_start), ss_start, path. Relative paths are in the work directory (reproduce/paths.py); GX output from STELLARGX_GX_DATA.
Never overwrites (an existing output is skipped)."""
import argparse
import csv
import glob
import json
import os
import re
import time
from multiprocessing import get_context

import numpy as np

from reproduce import paths
from stellargx import long_rollout as LR
from stellargx.physics_scores import physics_qg

AE = "logs/gx-vit/exp-aes2-XLdec-d512-5880262"  # the d512 autoencoder (work directory)


def _phys(item):
    k, G = item
    Q, P, _ = physics_qg(G, LR._S["g"], LR._S["kperp2"], LR._S["flux_fac"])
    return k, Q, P


def ss_start_of(tag, path):
    b = json.load(open("config/eval/al/bounds.json"))
    if tag in b:
        return float(b[tag]["ss_start"])
    key = "/".join(path.rstrip("/").split("/")[-2:])
    for r in csv.DictReader(open(paths.stages_csv())):
        if r["exp_dir"] == key:
            return max(float(r["ss_start_i"]), float(r["ss_start_e"]))
    raise SystemExit(f"{tag}: no ss_start")


def gx_series(path):
    import netCDF4 as nc
    fs = sorted(glob.glob(f"{path}/gx.out.nc.Time_*.nc"), key=lambda f: float(re.search(r"Time_([0-9.]+)\.nc$", f).group(1)))
    t, Q, P = [], [], []
    for f in fs:
        with nc.Dataset(f) as d:
            t.append(np.asarray(d["Grids"]["time"][:], np.float64))
            Q.append(np.asarray(d["Diagnostics"]["HeatFlux_st"][:], np.float64))
            P.append(np.asarray(d["Diagnostics"]["ParticleFlux_st"][:], np.float64))
    t, Q, P = np.concatenate(t), np.concatenate(Q), np.concatenate(P)
    _, i = np.unique(np.round(t, 6), return_index=True)  # segment boundaries repeat a sample
    return t[i], Q[i], P[i]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--probe", required=True)
    ap.add_argument("--preset", required=True)
    ap.add_argument("--out", default="stoch_decoder/hc-pflux")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--chunk", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first N stage-4 frames only")
    ap.add_argument("--ae", default=AE, help="autoencoder run directory")
    a = ap.parse_args()
    paths.chdir_work()
    ae = a.ae
    fo = f"{a.out}/pflux_{a.tag}.npz"
    if os.path.exists(fo):
        print(f"{fo} exists: skipped")
        return
    import torch
    from stellargx.flow_decoder import load_ae
    from stellargx.stoch_decoder import ae_geo_for, decode_latent, preset_geo_raw

    z = np.load(a.probe, allow_pickle=True)
    path = str(z["path"])
    t = np.asarray(z["t"], np.float64)
    ss = ss_start_of(a.tag, path)
    ks = np.flatnonzero(t >= ss - 1e-6)
    if a.limit:
        ks = ks[:a.limit]
    dm, ds, dc = LR.data_module(a.preset)
    meta = [m for m in ds.meta_list if os.path.normpath(m["path"]) == os.path.normpath(path)]
    assert len(meta) == 1, f"{path} not in {a.preset}"
    LR.setup_physics(meta[0])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lit = load_ae(ae, dev)
    model = lit.model
    try:
        geo_np = ae_geo_for(ae, path)
    except RuntimeError:
        geo_np = ae_geo_for(ae, path, raw=preset_geo_raw(a.preset, path))
    geo = torch.as_tensor(geo_np, device=dev)[None]
    u = torch.as_tensor(np.asarray(z["L"], np.float32), device=dev)
    ls = torch.as_tensor(np.log(np.asarray(z["scale"], np.float64)).astype(np.float32), device=dev)
    Nsp = int(model.n_species)
    res, t0 = {}, time.time()
    pool = get_context("fork").Pool(a.workers)
    pend = []
    with torch.no_grad():
        for c0 in range(0, len(ks), a.chunk):
            kk = ks[c0:c0 + a.chunk]
            kt = torch.as_tensor(kk, device=dev)
            out = decode_latent(model, u[kt], geo.expand(len(kk), -1))
            phys = (out * ls[kt].exp().view(-1, Nsp, 1, 1, 1, 1, 1, 1)).float().cpu().numpy()
            for j, k in enumerate(kk):
                pend.append(pool.apply_async(_phys, ((int(k), phys[j]),)))
            while len(pend) > 4 * a.workers:
                k, Q, P = pend.pop(0).get()
                res[k] = (Q, P)
    for p in pend:
        k, Q, P = p.get()
        res[k] = (Q, P)
    pool.close()
    pool.join()
    tg, Qg, Pg = gx_series(path)
    m = tg >= ss - 1e-6
    os.makedirs(a.out, exist_ok=True)
    np.savez(fo, t=t[ks], Q_dec=np.stack([res[k][0] for k in ks]), P_dec=np.stack([res[k][1] for k in ks]),
             t_gx=tg[m], Q_gx=Qg[m], P_gx=Pg[m], ss_start=ss, path=path, tag=a.tag, probe=a.probe, ae=ae)
    Pd = np.stack([res[k][1] for k in ks])
    print(f"{a.tag}: {len(ks)} stage-4 frames in {time.time() - t0:.0f} s; mean Gamma dec {Pd.mean(0).round(4)} GX {Pg[m].mean(0).round(4)}; "
          f"mean Q dec {np.stack([res[k][0] for k in ks]).mean(0).round(3)} GX {Qg[m].mean(0).round(3)}", flush=True)


if __name__ == "__main__":
    main()
