#!/usr/bin/env python
"""AE error map over Campaign 3 (paper Sec. 4.2, Table ae-coverage): decode(encode(x)) against x for a few frames of EVERY run of
config/stages/bounds-c3-all.json (1,360 runs: the XL training set and the held-out runs) with one AE, so that the runs / regions of
(geometry, shear, drive) where the AE alone is weakest can be ranked. No training.

Per run and stage group ('s4' = --n4 frames evenly spaced from the run's ss_start to its end; 's2' = --n2 frames in the linear stage,
t_init_end .. t_lin_end), on the normalized frame (the AE's own input):
  Q_i, Q_e          mean decoded and mean true heat flux (stellargx.physics_scores.physics on the un-normalized frame), and their ratio
  qerr              mean over frames of |log(Q_dec / Q_true)| per species (per-frame flux error; nan where a flux changes sign)
  spec_dex          mean over ky of |log10 S_dec(ky) / S_true(ky)|, S = energy per ky of the normalized frame, frames averaged
  zonal_ratio       decoded / true zonal (ky = 0) energy share
  rms_ratio         decoded / true RMS
  relL2 (all / nz / z), cosine   pointwise, as aes_mirror_check.py ('id' row); ~1.2-1.4 by design (fidelity is statistical)
One JSON line per run in <out-dir>/rows-<shard>.jsonl; a rerun skips the runs already written. aes_error_map_table.py aggregates.
Relative paths are in the work directory (reproduce/paths.py). Table ae-coverage: the subset (Ls1, exp-aes2-Ls1-d512-5936094 ep17)
and full (exp-aes2-XL-d512-5859688 ep6) AEs, out dirs gates/aes2-Ls1-d512-ep17/errmap and gates/aes2-XL-d512-ep6/errmap.

  python -m reproduce.analysis.aes_error_map --ckpt-dir logs/gx-vit/exp-aes2-XLdec-d512-5880262 --label aes-r2-XL-d512 --shard 0/8 \
      --out-dir gates/aes2-XLdec-d512/errmap
"""
import argparse
import json
import os
import time

import numpy as np

from reproduce import paths

HELD_SHEARS = (0.126, 0.295, 0.463, 0.632)
H2 = "exp4-w7x_ref_21/exp-n125-s0.379-z0.0-fp0.5-0.5-tp3.0-3.0"


def heldout(v):
    """The held-out runs of the AE training sets: every ref-21 run at the four held-out shears, H2, and geometries 27 and 172."""
    if v["ref"] in (27, 172):
        return "geom"
    if v["ref"] == 21 and any(abs(v["s"] - s) < 1e-6 for s in HELD_SHEARS):
        return "shear"
    if v["run"] == H2:
        return "H2"
    return ""


def pick(times, lo, hi, n):
    ks = np.flatnonzero((times >= lo) & (times <= hi))
    if len(ks) == 0:
        return ks
    return np.unique(ks[np.linspace(0, len(ks) - 1, min(n, len(ks))).round().astype(int)])


def main():
    import torch
    import yaml
    from stellargx.compute_moments_and_field import compute_kperp2
    from stellargx.compute_pca_basis import _load_model_only
    from stellargx.gx_vit import GXDataModule, GXNormalizer
    from stellargx.latent_probe import geometry_from_meta
    from stellargx.physics_scores import physics
    from stellargx.stoch_decoder import ae_geo_for

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--bounds", default="config/stages/bounds-c3-all.json")
    ap.add_argument("--preset", default="config/gates/data-st-one-aesC3.yaml", help="loader keys of the gate presets (the run pattern is replaced)")
    ap.add_argument("--shard", default="0/1", help="i/n: runs i, i+n, ... of the sorted run list")
    ap.add_argument("--n4", type=int, default=8)
    ap.add_argument("--n2", type=int, default=4)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0, help="stop after this many runs (smoke)")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    paths.chdir_work()
    torch.set_num_threads(a.threads)
    si, sn = (int(v) for v in a.shard.split("/"))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bounds = json.load(open(a.bounds))
    keys = sorted(bounds)[si::sn]
    os.makedirs(a.out_dir, exist_ok=True)
    out = os.path.join(a.out_dir, f"rows-{si:02d}of{sn}.jsonl")
    done = set()
    if os.path.exists(out):
        for line in open(out):
            try:
                done.add(json.loads(line)["key"])
            except (ValueError, KeyError):
                pass
    lit = _load_model_only(a.ckpt_dir, dev)
    lit.eval()
    model = lit.model
    bn = model.bottleneck
    cfg = yaml.safe_load(open(os.path.join(a.ckpt_dir, "config.yaml")))
    pd = yaml.safe_load(open(a.preset))["data"]
    norm = None
    print(f"{a.label}: {a.ckpt_dir}, shard {a.shard}: {len(keys)} runs ({len(done)} done), device {dev}", flush=True)
    t00 = time.time()
    nrun = 0
    for key in keys:
        if key in done:
            continue
        if a.limit and nrun >= a.limit:
            break
        v = bounds[key]
        row = dict(key=key, run=v["run"], ref=v["ref"], s=v["s"], z=v["z"], fp=v["fp"], tp_i=v["tp_i"], cls=v.get("cls"), steady=v.get("steady"),
                   heldout=heldout(v), label=a.label)
        t0 = time.time()
        try:
            dc = dict(cfg["data"])
            dc.update(use_ddstore=False, num_workers=0)
            dc.update({k: pd[k] for k in ("frame_stride", "split_by", "block_len", "max_drift", "stages_csv", "t_range", "norm_min_scale") if k in pd})
            dc["expdir_glob_patterns"] = [v["run"]]
            if pd.get("t_range"):
                dc["stages_csv"], dc["max_drift"] = None, None
            dc["stage_stride_bounds"] = pd.get("stage_stride_bounds")
            dc["manifest_path"] = None
            if norm is None:
                norm = GXNormalizer(norm_global=dc["norm_global"], norm_per_species=dc["norm_per_species"], norm_min_scale=dc["norm_min_scale"],
                                    norm_ref_quantile=dc["norm_ref_quantile"], norm_ref_weight=dc["norm_ref_weight"])
            dm = GXDataModule(**dc)
            dm.prepare_data()
            dm.setup("fit")
            ds = dm.train_ds.dataset
            meta, times = ds.meta_list[0], np.asarray(ds.frame_times[0])
            g = geometry_from_meta(meta)
            kperp2 = compute_kperp2(g["kx"], g["ky"], g["gds2"], g["gds21"], g["gds22"], g["bmag"], g["shat"])
            flux_fac = g["jacobian"] / np.sum(g["jacobian"] * g["grho"])
            geo_e = torch.as_tensor(ae_geo_for(a.ckpt_dir, meta["path"], raw=meta["geo_raw"]), dtype=torch.float32, device=dev)[None]
            groups = {}
            if v.get("ss_start") is not None:
                groups["s4"] = pick(times, v["ss_start"], times[-1], a.n4)
            if v.get("t_init_end") is not None and v.get("t_lin_end") is not None:
                groups["s2"] = pick(times, v["t_init_end"], v["t_lin_end"], a.n2)
            row["t_end"] = float(times[-1])
            for gname, ks in groups.items():
                if len(ks) == 0:
                    continue
                num = den = num_nz = den_nz = num_z = den_z = dot = ny = 0.0
                St = Sd = 0.0
                Qd, Qt = [], []
                for b0 in range(0, len(ks), a.batch):
                    kb = ks[b0 : b0 + a.batch]
                    raws = [ds.read(int(k), 1)[0] for k in kb]
                    wins = [norm(r) for r in raws]
                    xb = torch.stack([w[0] for w in wins]).to(dev)
                    with torch.no_grad():
                        geo_enc = geo_e.expand(len(kb), -1) if model.geometry_embed is not None else None
                        zz, gs, os_ = model.encode(xb, geo=geo_enc)
                        L = bn.compress(zz)
                        rec, _ = model.decode(bn.expand(L, geo_e.expand(len(kb), -1) if bn.geo is not None else None), gs, os_)
                    x = xb[:, 0].float()
                    X = torch.complex(x[..., 0], x[..., 1])
                    R = torch.complex(rec.float()[..., 0], rec.float()[..., 1])
                    d = R - X
                    num += float((d.abs() ** 2).sum()); den += float((X.abs() ** 2).sum())
                    num_nz += float((d[..., 1:].abs() ** 2).sum()); den_nz += float((X[..., 1:].abs() ** 2).sum())
                    num_z += float((d[..., 0].abs() ** 2).sum()); den_z += float((X[..., 0].abs() ** 2).sum())
                    dot += float((R.conj() * X).real.sum()); ny += float((R.abs() ** 2).sum())
                    dims = tuple(range(X.ndim - 1))
                    St = St + (X.abs() ** 2).sum(dim=dims).double().cpu().numpy()
                    Sd = Sd + (R.abs() ** 2).sum(dim=dims).double().cpu().numpy()
                    for j in range(len(kb)):
                        sc = wins[j][1].float()
                        sc = sc.view(-1, *([1] * 6)) if sc.ndim == 1 else sc
                        G = torch.stack([R[j].real, R[j].imag], dim=-1).cpu() * sc
                        Qd.append(np.asarray(physics(G.numpy(), g, kperp2, flux_fac)[0], np.float64)[:2])
                        Qt.append(np.asarray(physics(raws[j][0].numpy(), g, kperp2, flux_fac)[0], np.float64)[:2])
                Qd, Qt = np.asarray(Qd), np.asarray(Qt)
                with np.errstate(divide="ignore", invalid="ignore"):
                    r = Qd / Qt
                    qerr = np.nanmean(np.where(r > 0, np.abs(np.log(r)), np.nan), axis=0)
                    ok = (St > 0) & (Sd > 0)
                    dex = float(np.mean(np.abs(np.log10(Sd[ok] / St[ok])))) if ok.any() else float("nan")
                    qr = Qd.mean(0) / Qt.mean(0)
                row[gname] = dict(n=int(len(ks)), t0=float(times[ks[0]]), t1=float(times[ks[-1]]),
                                  Qi_true=float(Qt[:, 0].mean()), Qe_true=float(Qt[:, 1].mean()), Qi_ratio=float(qr[0]), Qe_ratio=float(qr[1]),
                                  qerr_i=float(qerr[0]), qerr_e=float(qerr[1]), spec_dex=dex,
                                  zonal_ratio=float((Sd[0] / Sd.sum()) / (St[0] / St.sum())), rms_ratio=float(np.sqrt(ny / den)),
                                  relL2=float(np.sqrt(num / den)), relL2_nz=float(np.sqrt(num_nz / den_nz)),
                                  relL2_z=float(np.sqrt(num_z / den_z)) if den_z > 0 else float("nan"), cosine=float(dot / np.sqrt(den * ny)))
            del dm, ds
        except Exception as ex:  # one bad run directory must not stop the shard
            row["error"] = f"{type(ex).__name__}: {ex}"[:300]
        row["sec"] = round(time.time() - t0, 1)
        with open(out, "a") as f:
            f.write(json.dumps(row) + "\n")
        nrun += 1
        s4 = row.get("s4", {})
        print(f"  {nrun} {key}: {row['sec']} s, Q_i {s4.get('Qi_ratio', float('nan')):.2f} Q_e {s4.get('Qe_ratio', float('nan')):.2f} "
              f"dex {s4.get('spec_dex', float('nan')):.3f} {row.get('error', '')} (total {time.time() - t00:.0f} s)", flush=True)
    print(f"=== shard {a.shard} done: {nrun} runs in {time.time() - t00:.0f} s", flush=True)


if __name__ == "__main__":
    main()
