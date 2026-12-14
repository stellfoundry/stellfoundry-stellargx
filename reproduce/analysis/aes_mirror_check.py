#!/usr/bin/env python
"""AE mirror diagnostic (written for AEs whose decoded heat flux had the wrong sign): encode / decode a few stage-4 frames of one
reference run with an AE and compare the decoded normalized frame against the truth under the symmetry transforms of the half
ky spectrum F(kx, ky >= 0) that flip the heat flux sign:
  id            decoded as is
  conj          F -> conj(F): the point reflection (x, y) -> (-x, -y) of the real field; flips Q
  kxflip        F -> F(-kx, ky): the x-mirror; leaves Q unchanged (control)
  conj+kxflip   F -> conj(F(-kx, ky)): the y-mirror; flips Q
each applied to every mode or to the non-zonal modes (ky > 0) only. Reports the relative L2 error ||T(rec) - x|| / ||x|| (all modes, the
non-zonal part, the zonal ky = 0 column), the cosine, and the decoded heat fluxes Q_i / Q_e of each transform against the truth's
(stellargx.physics_scores.physics on the un-normalized frame). If one transform makes the error small while 'id' is large, the AE
learned a mirror image and a decode-time transform fixes it; if every transform is ~1, the AE matches amplitudes but not phases. The
'id' row is the relative L2 of paper Sec. 4.2 (see also pca_trunc_mirror.py). Relative paths are in the work directory
(reproduce/paths.py).
  python -m reproduce.analysis.aes_mirror_check --ckpt-dir logs/gx-vit/exp-aesw-XS5-5750761 --label aesw-XS5 --n 16 --out gates/aesw-XS5/mirror.md
"""
import argparse
import os
import time

import numpy as np

from reproduce import paths


def transforms(F, nonzonal_only):
    """F complex (..., kx sorted, ky half). kx index 41 of 83 is kx = 0, so the x-mirror is an index flip."""
    out = {}
    base = F
    for name, T in (("conj", lambda a: a.conj()), ("kxflip", lambda a: a.flip(-2)), ("conj+kxflip", lambda a: a.conj().flip(-2))):
        t = T(base)
        if nonzonal_only:
            t = t.clone()
            t[..., 0] = base[..., 0]
        out[name + (" (nonzonal)" if nonzonal_only else " (all)")] = t
    return out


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
    ap.add_argument("--preset", default="config/gates/data-st-one-aesC3.yaml")
    ap.add_argument("--n", type=int, default=16, help="stage-4 frames, evenly spaced from --t-min to the end")
    ap.add_argument("--t-min", type=float, default=86.3, help="stage-4 start of the reference run (config/stages/bounds.json, one)")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    paths.chdir_work()
    torch.set_num_threads(a.threads)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lit = _load_model_only(a.ckpt_dir, dev)
    lit.eval()
    model = lit.model
    bn = model.bottleneck
    cfg = yaml.safe_load(open(os.path.join(a.ckpt_dir, "config.yaml")))
    dc = dict(cfg["data"])
    dc.update(use_ddstore=False, num_workers=0)
    pd = yaml.safe_load(open(a.preset))["data"]
    dc.update({k: pd[k] for k in ("expdir_glob_patterns", "frame_stride", "split_by", "block_len", "max_drift", "stages_csv", "t_range", "norm_min_scale") if k in pd})
    if pd.get("t_range"):
        dc["stages_csv"], dc["max_drift"] = None, None
    dc["stage_stride_bounds"] = pd.get("stage_stride_bounds")
    dc["manifest_path"] = pd.get("manifest_path")
    norm = GXNormalizer(norm_global=dc["norm_global"], norm_per_species=dc["norm_per_species"], norm_min_scale=dc["norm_min_scale"],
                        norm_ref_quantile=dc["norm_ref_quantile"], norm_ref_weight=dc["norm_ref_weight"])
    dm = GXDataModule(**dc)
    dm.prepare_data()
    dm.setup("fit")
    ds = dm.train_ds.dataset
    e = 0
    meta, times = ds.meta_list[e], ds.frame_times[e]
    g = geometry_from_meta(meta)
    kperp2 = compute_kperp2(g["kx"], g["ky"], g["gds2"], g["gds21"], g["gds22"], g["bmag"], g["shat"])
    flux_fac = g["jacobian"] / np.sum(g["jacobian"] * g["grho"])
    geo_e = torch.as_tensor(ae_geo_for(a.ckpt_dir, meta["path"], raw=meta["geo_raw"]), dtype=torch.float32, device=dev)[None]
    base = ds.cum_frames[e - 1] if e > 0 else 0
    ks = np.flatnonzero(times >= a.t_min)
    ks = ks[np.linspace(0, len(ks) - 1, a.n).round().astype(int)]
    print(f"{a.label}: {a.ckpt_dir}, run {meta['path']}, {len(ks)} frames t {times[ks[0]]:.1f}-{times[ks[-1]]:.1f}, layout "
          f"{getattr(getattr(model, 'patch_embed', None), 'layout', type(None)).__class__.__name__}, device {dev}", flush=True)
    names = ["id"] + [n for nz in (False, True) for n in transforms(torch.zeros(1, 1, 3, 2, dtype=torch.complex64), nz)]
    acc = {n: dict(num=0.0, den=0.0, num_nz=0.0, den_nz=0.0, num_z=0.0, den_z=0.0, dot=0.0, nx=0.0, ny=0.0, Q=[]) for n in names}
    Qt = []
    t0 = time.time()
    for b0 in range(0, len(ks), a.batch):
        kb = ks[b0 : b0 + a.batch]
        raws = [ds.read(base + int(k), 1)[0] for k in kb]  # (1, Nsp, Nm, Nl, th, kx, ky, 2) each
        wins = [norm(r) for r in raws]
        xb = torch.stack([w[0] for w in wins]).to(dev)  # (B, 1, ...)
        with torch.no_grad():
            geo_enc = geo_e.expand(len(kb), -1) if model.geometry_embed is not None else None
            z, gs, os_ = model.encode(xb, geo=geo_enc)
            L = bn.compress(z)
            rec, _ = model.decode(bn.expand(L, geo_e.expand(len(kb), -1) if bn.geo is not None else None), gs, os_)
        x = xb[:, 0].float()
        X = torch.complex(x[..., 0], x[..., 1])
        R = torch.complex(rec.float()[..., 0], rec.float()[..., 1])
        cands = {"id": R}
        cands.update(transforms(R, False))
        cands.update(transforms(R, True))
        for n, C in cands.items():
            d = C - X
            s = acc[n]
            s["num"] += float((d.abs() ** 2).sum()); s["den"] += float((X.abs() ** 2).sum())
            s["num_nz"] += float((d[..., 1:].abs() ** 2).sum()); s["den_nz"] += float((X[..., 1:].abs() ** 2).sum())
            s["num_z"] += float((d[..., 0].abs() ** 2).sum()); s["den_z"] += float((X[..., 0].abs() ** 2).sum())
            s["dot"] += float((C.conj() * X).real.sum()); s["nx"] += float((X.abs() ** 2).sum()); s["ny"] += float((C.abs() ** 2).sum())
            for j in range(len(kb)):
                sc = wins[j][1].float()
                sc = sc.view(-1, *([1] * 6)) if sc.ndim == 1 else sc
                G = torch.stack([C[j].real, C[j].imag], dim=-1).cpu() * sc
                s["Q"].append(physics(G.numpy(), g, kperp2, flux_fac)[0])
        for j in range(len(kb)):
            Qt.append(physics(raws[j][0].numpy(), g, kperp2, flux_fac)[0])
        print(f"  {b0 + len(kb)}/{len(ks)} frames, {time.time() - t0:.0f} s", flush=True)
    Qt = np.asarray(Qt)
    lines = [f"# Mirror check of {a.label} ({a.ckpt_dir}) on {meta['path']}: {len(ks)} stage-4 frames (t >= {a.t_min})", "",
             "Relative L2 of the decoded normalized frame against the truth after each half-spectrum transform (conj = point reflection, "
             "kxflip = x-mirror, conj+kxflip = y-mirror; 'nonzonal' leaves the ky = 0 column as decoded); cosine; mean decoded Q_i / Q_e "
             f"against the truth's {Qt[:, 0].mean():.3f} / {Qt[:, 1].mean():.3f}.", "",
             "| transform | relL2 all | relL2 non-zonal | relL2 zonal | cosine | Q_i / Q_i truth | Q_e / Q_e truth |", "|---|---|---|---|---|---|---|"]
    for n in names:
        s = acc[n]
        Q = np.asarray(s["Q"])
        lines.append(f"| {n} | {np.sqrt(s['num'] / s['den']):.3f} | {np.sqrt(s['num_nz'] / s['den_nz']):.3f} | {np.sqrt(s['num_z'] / s['den_z']):.3f} | "
                     f"{s['dot'] / np.sqrt(s['nx'] * s['ny']):.3f} | {Q[:, 0].mean() / Qt[:, 0].mean():.2f} | {Q[:, 1].mean() / Qt[:, 1].mean():.2f} |")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    open(a.out, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
