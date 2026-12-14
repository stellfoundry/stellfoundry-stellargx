#!/usr/bin/env python
"""How much the stepper's PCA truncation of the d512 latent costs, pixelwise and in heat flux (paper Sec. 4.2, relative L2 with and
without PCA). The 'id' row of reproduce/analysis/aes_mirror_check.py (decode(encode(x)) against x on 16 stage-4 frames per run,
relative L2 of the normalized frame, Q_i / Q_e of the decoded frame against the truth's), with the bottleneck latent
L = bn.compress(z) (the stepper's u, 512 wide) replaced by its projection on the leading k PCA components of the training encoder
outputs:
    L_k = u_bar + (L - u_bar) E_k^T E_k       (E = basis.npz of reproduce/analysis/pca_spectrum.py; k = 32 is the stepper's own basis)
then decoded as the AE does (bn.expand, model.decode). k = 0 rows = the untruncated AE (exactly the mirror check's 'id').
Presets: config/pca-trunc/data-st-<tag>-aesC3.yaml (--t-min = the run's ss_start). Relative paths are in the work directory
(reproduce/paths.py).
    python -m reproduce.analysis.pca_trunc_mirror --ckpt-dir <AE> --preset config/pca-trunc/data-st-one-aesC3.yaml --t-min 86.25 \
        --ks 32 128 512 --basis latent_step/ae3-d512-pca-full/basis.npz --tag one --out docs/ae3-gates/pca/trunc-one.csv
"""
import argparse
import csv
import os
import time

import numpy as np

from reproduce import paths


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
    ap.add_argument("--ckpt-dir", required=True); ap.add_argument("--preset", required=True); ap.add_argument("--t-min", type=float, required=True)
    ap.add_argument("--n", type=int, default=16); ap.add_argument("--batch", type=int, default=4); ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--ks", type=int, nargs="+", default=[32, 128, 512]); ap.add_argument("--basis", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--tag", default="")
    a = ap.parse_args()
    paths.chdir_work()
    torch.set_num_threads(a.threads)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lit = _load_model_only(a.ckpt_dir, dev); lit.eval(); model = lit.model; bn = model.bottleneck
    B = np.load(a.basis)
    ub = torch.as_tensor(B["u_bar"], dtype=torch.float64, device=dev); E = torch.as_tensor(B["E"], dtype=torch.float64, device=dev)
    cfg = yaml.safe_load(open(os.path.join(a.ckpt_dir, "config.yaml")))
    dc = dict(cfg["data"]); dc.update(use_ddstore=False, num_workers=0)
    pd = yaml.safe_load(open(a.preset))["data"]
    dc.update({k: pd[k] for k in ("expdir_glob_patterns", "frame_stride", "split_by", "block_len", "max_drift", "stages_csv", "t_range", "norm_min_scale") if k in pd})
    if pd.get("t_range"):
        dc["stages_csv"], dc["max_drift"] = None, None
    dc["stage_stride_bounds"] = pd.get("stage_stride_bounds"); dc["manifest_path"] = pd.get("manifest_path")
    norm = GXNormalizer(norm_global=dc["norm_global"], norm_per_species=dc["norm_per_species"], norm_min_scale=dc["norm_min_scale"],
                        norm_ref_quantile=dc["norm_ref_quantile"], norm_ref_weight=dc["norm_ref_weight"])
    dm = GXDataModule(**dc); dm.prepare_data(); dm.setup("fit")
    ds = dm.train_ds.dataset
    meta, times = ds.meta_list[0], ds.frame_times[0]
    g = geometry_from_meta(meta)
    kperp2 = compute_kperp2(g["kx"], g["ky"], g["gds2"], g["gds21"], g["gds22"], g["bmag"], g["shat"])
    flux_fac = g["jacobian"] / np.sum(g["jacobian"] * g["grho"])
    geo_e = torch.as_tensor(ae_geo_for(a.ckpt_dir, meta["path"], raw=meta["geo_raw"]), dtype=torch.float32, device=dev)[None]
    ks = np.flatnonzero(times >= a.t_min)
    ks = ks[np.linspace(0, len(ks) - 1, a.n).round().astype(int)]
    print(f"{meta['path']}: {len(ks)} frames t {times[ks[0]]:.1f}-{times[ks[-1]]:.1f}, device {dev}", flush=True)
    K = [0] + list(a.ks)
    acc = {k: dict(num=0.0, den=0.0, Q=[], lvar=0.0, ltot=0.0) for k in K}
    Qt = []
    t0 = time.time()
    for b0 in range(0, len(ks), a.batch):
        kb = ks[b0: b0 + a.batch]
        raws = [ds.read(int(k), 1)[0] for k in kb]
        wins = [norm(r) for r in raws]
        xb = torch.stack([w[0] for w in wins]).to(dev)
        with torch.no_grad():
            geo_enc = geo_e.expand(len(kb), -1) if model.geometry_embed is not None else None
            z, gs, os_ = model.encode(xb, geo=geo_enc)
            L = bn.compress(z)
            shp = L.shape
            Lf = L.reshape(len(kb), -1).double()
            assert Lf.shape[1] == E.shape[1], f"latent width {Lf.shape[1]} vs basis {E.shape[1]}"
            for k in K:
                if k == 0:
                    Lk = L
                else:
                    Ek = E[:k]
                    Lk = (ub + ((Lf - ub) @ Ek.T) @ Ek).to(L.dtype).reshape(shp)
                    acc[k]["lvar"] += float(((Lk.reshape(len(kb), -1).double() - Lf) ** 2).sum()); acc[k]["ltot"] += float(((Lf - ub) ** 2).sum())
                rec, _ = model.decode(bn.expand(Lk, geo_e.expand(len(kb), -1) if bn.geo is not None else None), gs, os_)
                x = xb[:, 0].float()
                X = torch.complex(x[..., 0], x[..., 1]); R = torch.complex(rec.float()[..., 0], rec.float()[..., 1])
                d = R - X; s = acc[k]
                s["num"] += float((d.abs() ** 2).sum()); s["den"] += float((X.abs() ** 2).sum())
                for j in range(len(kb)):
                    sc = wins[j][1].float()
                    sc = sc.view(-1, *([1] * 6)) if sc.ndim == 1 else sc
                    G = torch.stack([R[j].real, R[j].imag], dim=-1).cpu() * sc
                    s["Q"].append(physics(G.numpy(), g, kperp2, flux_fac)[0])
        for j in range(len(kb)):
            Qt.append(physics(raws[j][0].numpy(), g, kperp2, flux_fac)[0])
        print(f"  {b0 + len(kb)}/{len(ks)} frames, {time.time() - t0:.0f} s", flush=True)
    Qt = np.asarray(Qt)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["tag", "run", "k", "relL2", "Qi_ratio", "Qe_ratio", "latent_resid_frac"])
        for k in K:
            s = acc[k]; Q = np.asarray(s["Q"])
            row = [a.tag, meta["path"], k if k else "AE", f"{np.sqrt(s['num'] / s['den']):.4f}", f"{Q[:, 0].mean() / Qt[:, 0].mean():.4f}",
                   f"{Q[:, 1].mean() / Qt[:, 1].mean():.4f}", f"{s['lvar'] / s['ltot']:.5f}" if k else "0"]
            w.writerow(row); print(",".join(map(str, row)), flush=True)


if __name__ == "__main__":
    main()
