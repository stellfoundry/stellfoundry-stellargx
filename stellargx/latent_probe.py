"""Can the encoder latent carry the dynamics? Offline probes on the latents of a
trained node/hnode model, for every frame of every run of its data preset.

Works on node/hnode checkpoints (L = the propagator's lift of z) and on latent
bottleneck autoencoders (bottleneck_dim > 0: L = the bottleneck state u, and
the reconstruction is the whole frame decoded from u).

Stage `encode` (one process per GPU, runs split over ranks): for each run and
each kept frame t (from the (Tin-1)-th on), the encoder sees the Tin frames
ending at t, normalized per window as in training, giving z(t) (N x E) and the
propagator state L(t) = lift(z(t)). Also, on test-block frames, the
autoencoder's reconstruction ceiling: decode(z) and decode(project(L)) are
denormalized and their heat flux Q_s and |phi|^2 k_y spectrum computed with the
field solve of stellargx/physics_scores.py, next to the true frame's. Writes
<out>/run_<e>.npz.

Stage `probe` (CPU): with the model's train/val/test blocks (data.split_by=block),
fits propagators on train-block pairs and scores them on test-block pairs:
  - k-step skill: predict L(t+k) from [L(t), L(t-1)] (and from the leading
    principal components of z), for k = 1, 2, 5, 10, with persistence, ridge
    regression and a small MLP; skill = 1 - MSE / MSE(persistence);
  - free rollouts of the 1-step ridge / MLP for 40 steps from test starts:
    error vs persistence, and latent fluctuation (std over the rollout) as a
    fraction of the true latent's;
  - how much of the latent's variance is over time within a run vs between runs;
  - the decoder on true-window latents, on test frames: Q error, Q fluctuation
    ratio and spectrum error of decode(z) and decode(project(L)), and the size
    of their Q and |phi|^2 relative to the true frame's. With predict_residual
    (the default) the decoder outputs an increment added to the previous frame,
    and decode(z) of a true window is the step-0 increment, trained toward 0:
    then only the relative sizes are meaningful, not a reconstruction ceiling.
Writes <out>/probe.json and prints a summary.

Usage:
  srun -n 8 python -m stellargx.latent_probe encode --ckpt-dir logs/gx-vit/<run> --out latent_probe/<name>
  python -m stellargx.latent_probe probe --out latent_probe/<name>
On a compute node: CKPT=logs/gx-vit/<run> NAME=<name> sbatch job-latent-probe.sh (not included in this repository)
"""

import argparse
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
import numpy as np  # noqa: E402

BLOCK_SPLITS = ("train", "val", "test")


def geometry_from_meta(m):
    kx_fft = np.asarray(m["kx_fft"], np.float64)
    return dict(
        kx=np.roll(kx_fft, len(kx_fft) // 2),  # same shift the loader applies to G
        ky=np.asarray(m["ky"], np.float64), gds2=m["gds2"], gds21=m["gds21"], gds22=m["gds22"],
        bmag=m["bmag"], jacobian=m["jacobian"], grho=m["grho_big"], shat=m["shat"], beta=m["beta"],
        fphi=m["fphi"], fapar=m["fapar"], fbpar=m["fbpar"],
        species=[dict(z=float(a), mass=float(b), dens=float(c), temp=float(d)) for a, b, c, d in zip(
            m["species_z"], m["species_mass"], m["species_dens"], m["species_temp"])],
    )


def encode(args):
    import torch
    import yaml
    from stellargx.compute_moments_and_field import compute_kperp2
    from stellargx.compute_pca_basis import _load_model_only
    from stellargx.gx_vit import GXDataModule, GXNormalizer
    from stellargx.physics_scores import physics

    rank, world = int(os.environ.get("SLURM_PROCID", 0)), int(os.environ.get("SLURM_NTASKS", 1))
    if torch.cuda.is_available():  # one GPU visible per rank with --gpu-bind, else pick by local rank
        n = torch.cuda.device_count()
        dev = torch.device(f"cuda:{int(os.environ.get('SLURM_LOCALID', 0)) % n}")
    else:
        dev = torch.device("cpu")
    lit = _load_model_only(args.ckpt_dir, dev)
    lit.eval()
    model, prop = lit.model, lit.model.propagator
    bn = getattr(model, "bottleneck", None)
    if bn is None and prop is None:
        raise SystemExit("checkpoint has neither a node/hnode propagator nor a latent bottleneck")
    # geometry (meta["geo"]) is z-scored over the data module's runs; the probe builds
    # the checkpoint's own data module, so the values match training
    cfg = yaml.safe_load(open(os.path.join(args.ckpt_dir, "config.yaml")))
    dc = dict(cfg["data"])
    dc.update(use_ddstore=False, num_workers=0)
    if args.preset:  # runs outside the checkpoint's module (2026-10-11, held-out test): the preset's runs and split
        # settings, the checkpoint's normalization; their geometry is z-scored with the checkpoint module's statistics
        pd = yaml.safe_load(open(args.preset))["data"]
        dc.update({k: pd[k] for k in ("expdir_glob_patterns", "frame_stride", "split_by", "block_len", "max_drift", "stages_csv", "t_range", "norm_min_scale") if k in pd})
        if pd.get("t_range"):  # a full-run preset (STAGES-PLAN): every stage, no stage table and no drift filter
            dc["stages_csv"], dc["max_drift"] = None, None
        # the preset defines the sampling and the manifest (AES, 2026-10-21): an AES checkpoint's config carries the stage-aware
        # sampling keys and a fixed manifest_path of its training set, which the loader would reuse unchecked
        dc["stage_stride_bounds"] = pd.get("stage_stride_bounds")
        dc["manifest_path"] = pd.get("manifest_path")
    Tin = dc["Tin"]
    norm = GXNormalizer(norm_global=dc["norm_global"], norm_per_species=dc["norm_per_species"],
                        norm_min_scale=dc["norm_min_scale"], norm_ref_quantile=dc["norm_ref_quantile"],
                        norm_ref_weight=dc["norm_ref_weight"])
    dm = GXDataModule(**dc)
    if rank == 0:
        dm.prepare_data()
    if world > 1:  # wait for rank 0's manifest
        import time
        while not os.path.exists(dm._manifest_path()):
            time.sleep(5)
    dm.setup("fit")
    ds = dm.train_ds.dataset
    os.makedirs(args.out, exist_ok=True)

    for e in range(rank, len(ds.n_times), world):
        meta = ds.meta_list[e]
        K = int(getattr(args, "shift_copies", 0) or 0)
        names = [f"run_{e:02d}.npz"] + [f"run_{e:02d}_sh{c}.npz" for c in range(1, K + 1)]
        if all(os.path.exists(os.path.join(args.out, n)) for n in names):  # resumable (a 2-h job over 80 runs)
            print(f"[{rank}] run {e} exists, skipped", flush=True)
            continue
        times = ds.frame_times[e]
        blocks = np.floor((times - times[0]) / dc["block_len"] + 1e-6).astype(int)
        split = np.array([BLOCK_SPLITS.index(dm.block_split[f"{meta['path']}|{b}"]) for b in blocks])
        g = geometry_from_meta(meta)
        kperp2 = compute_kperp2(g["kx"], g["ky"], g["gds2"], g["gds21"], g["gds22"], g["bmag"], g["shat"])
        flux_fac = g["jacobian"] / np.sum(g["jacobian"] * g["grho"])
        base = ds.cum_frames[e - 1] if e > 0 else 0
        nt = ds.n_times[e] if not getattr(args, "max_frames", None) else min(ds.n_times[e], int(args.max_frames))  # --max-frames: smoke tests
        print(f"[{rank}] run {e} {meta['path']}: {nt} frames", flush=True)
        geo_e = torch.as_tensor(np.asarray(meta["geo"]), dtype=torch.float32, device=dev)[None] if "geo" in meta else None
        if args.preset and geo_e is not None:
            from stellargx.stoch_decoder import ae_geo_for
            geo_e = torch.as_tensor(ae_geo_for(args.ckpt_dir, meta["path"], raw=meta["geo_raw"]), dtype=torch.float32, device=dev)[None]
        zs, Ls, scales, phys = [], [], [], {"idx": [], "Q": [], "S": []}
        # shifted copies: one phase per (run, copy), fixed over the run's frames (HNODE-STAGES-PLAN, the aug as whole runs)
        phis = [float(np.random.default_rng([int(args.shift_seed), e, c]).uniform(0, 2 * np.pi)) for c in range(1, K + 1)]
        Ls_sh = [[] for _ in phis]
        rots = None
        buf = None
        for c0 in range(0, nt, args.chunk):
            x, _ = ds.read(base + c0, min(args.chunk, nt - c0))
            buf = x if buf is None else torch.cat([buf[len(buf) - (Tin - 1):], x])
            first = c0 if c0 == 0 else c0 - (Tin - 1)  # frame index of buf[0]
            ks = [k for k in range(max(Tin - 1, first + Tin - 1), c0 + len(x))]
            for b0 in range(0, len(ks), args.batch):
                kb = ks[b0 : b0 + args.batch]
                wins = [norm(buf[k - first - Tin + 1 : k - first + 1]) for k in kb]
                xb = torch.stack([w[0] for w in wins]).to(dev)
                with torch.no_grad():
                    geo_enc = geo_e.expand(len(kb), -1) if model.geometry_embed is not None else None
                    z, gs, os_ = model.encode(xb, geo=geo_enc)
                    if bn is not None:  # bottleneck autoencoder: L is the bottleneck state u
                        geo_b = geo_e.expand(len(kb), -1) if bn.geo is not None else None
                        L = bn.compress(z)
                    else:
                        L = prop.lift_project.lift_z(z)
                    if not getattr(args, "no_z", False):
                        zs.append(z.half().cpu())
                    Ls.append(L.float().cpu())
                    if phis:  # the same frames shifted in y: G(ky_j) * exp(i j phi); the per-frame RMS scale is phase invariant
                        if rots is None:
                            j = torch.arange(xb.shape[-2], device=dev, dtype=torch.float32)
                            rots = [torch.polar(torch.ones_like(j), j * p) for p in phis]
                        for c, rot in enumerate(rots):
                            xc = torch.view_as_real(torch.view_as_complex(xb.float().contiguous()) * rot).to(xb.dtype)
                            zc, _, _ = model.encode(xc, geo=geo_enc)
                            Ls_sh[c].append((bn.compress(zc) if bn is not None else prop.lift_project.lift_z(zc)).float().cpu())
                    scales.append(torch.stack([torch.as_tensor(w[1]).float().reshape(-1) for w in wins]))
                    test = [i for i, k in enumerate(kb) if split[k] == 2 and k % args.phys_every == 0]
                    if test:
                        zt, Lt = z[test], L[test]
                        if bn is not None:  # whole-frame reconstruction through the bottleneck
                            rec, _ = model.decode(bn.expand(Lt, geo_b[test] if geo_b is not None else None), gs, os_)
                            recL = rec
                        else:
                            rec, _ = model.decode(zt, gs, os_)
                            recL, _ = model.decode(prop.lift_project.project_z(Lt, *zt.shape), gs, os_)
                        for j, i in enumerate(test):
                            sc = wins[i][1].float()
                            sc = sc.view(-1, *([1] * 6)) if sc.ndim == 1 else sc
                            true = buf[kb[i] - first].numpy()
                            out = []
                            for G in (true, (rec[j].float().cpu() * sc).numpy(), (recL[j].float().cpu() * sc).numpy()):
                                out.append(physics(G, g, kperp2, flux_fac))
                            phys["idx"].append(kb[i])
                            phys["Q"].append([o[0] for o in out])
                            phys["S"].append([o[1] for o in out])
        k0 = Tin - 1
        np.savez(os.path.join(args.out, f"run_{e:02d}.npz"), t=times[k0:], split=split[k0:], block=blocks[k0:],
                 z=(torch.cat(zs).numpy() if zs else np.zeros(0, np.float16)), L=torch.cat(Ls).numpy(), path=meta["path"], run=e,
                 geo=(geo_e[0].cpu().numpy() if geo_e is not None else np.zeros(0, np.float32)),  # the vector the encoder saw
                 scale=torch.cat(scales).numpy(),
                 phys_idx=np.asarray(phys["idx"]) - k0, phys_Q=np.asarray(phys["Q"]), phys_S=np.asarray(phys["S"]))
        for c, (p, Lc) in enumerate(zip(phis, Ls_sh), start=1):  # copies: no z tokens, no physics (same flux as copy 0)
            np.savez(os.path.join(args.out, f"run_{e:02d}_sh{c}.npz"), t=times[k0:], split=split[k0:], block=blocks[k0:],
                     L=torch.cat(Lc).numpy(), path=meta["path"], run=e, shift_copy=c, shift_phi=p,
                     geo=(geo_e[0].cpu().numpy() if geo_e is not None else np.zeros(0, np.float32)),
                     scale=torch.cat(scales).numpy())
        print(f"[{rank}] run {e} done: {nt - k0} latents ({K} shifted copies), {len(phys['idx'])} test frames with physics", flush=True)


def ridge(X, Y, lam):
    mx, my = X.mean(0), Y.mean(0)
    Xc = X - mx
    W = np.linalg.solve(Xc.T @ Xc + lam * len(X) * np.eye(X.shape[1]), Xc.T @ (Y - my))
    return lambda Z: (Z - mx) @ W + my


def mlp(X, Y, Xv, Yv, hidden=256, epochs=300, seed=0):
    import torch
    torch.manual_seed(seed)
    mx, sx, my, sy = X.mean(0), X.std(0) + 1e-8, Y.mean(0), Y.std(0) + 1e-8
    t = lambda a: torch.tensor(a, dtype=torch.float32)  # noqa: E731
    Xt, Yt, Xvt, Yvt = t((X - mx) / sx), t((Y - my) / sy), t((Xv - mx) / sx), t((Yv - my) / sy)
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], hidden), torch.nn.GELU(), torch.nn.Linear(hidden, hidden),
                              torch.nn.GELU(), torch.nn.Linear(hidden, Y.shape[1]))
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    best, state = np.inf, None
    for ep in range(epochs):
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 256):
            b = perm[i : i + 256]
            loss = ((net(Xt[b]) - Yt[b]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            v = ((net(Xvt) - Yvt) ** 2).mean().item()
        if v < best:
            best, state = v, {k: x.clone() for k, x in net.state_dict().items()}
    net.load_state_dict(state)
    net.eval()

    def f(Z):
        with torch.no_grad():
            return net(t((Z - mx) / sx)).numpy() * sy + my
    return f


def probe(args):
    runs = [dict(np.load(f, allow_pickle=True)) for f in sorted(glob.glob(os.path.join(args.out, "run_*.npz")))]
    if args.dt is None:
        args.dt = float(np.median(np.diff(runs[0]["t"])))
    print(f"frame spacing {args.dt:g}", flush=True)
    print(f"{len(runs)} runs, {sum(len(r['t']) for r in runs)} latents", flush=True)
    res = {}

    # principal components of z (fit on train frames), as a second representation
    Ztr = np.concatenate([r["z"][r["split"] == 0].reshape((r["split"] == 0).sum(), -1).astype(np.float32) for r in runs])
    zmean = Ztr.mean(0)
    sub = Ztr[:: max(1, len(Ztr) // 4000)] - zmean
    _, sv, Vt = np.linalg.svd(sub, full_matrices=False)
    P = Vt[: args.n_pca]
    res["z_pca_energy"] = float((sv[: args.n_pca] ** 2).sum() / (sv ** 2).sum())
    del Ztr, sub
    for r in runs:
        r["zp"] = (r["z"].reshape(len(r["t"]), -1).astype(np.float32) - zmean) @ P.T
        del r["z"]

    for rep in ("L", "zp"):
        R = {}
        allv = np.concatenate([r[rep] for r in runs])
        within = np.mean(np.concatenate([(r[rep] - r[rep].mean(0)) ** 2 for r in runs]), 0).sum()
        R["var_within_run_frac"] = float(within / allv.var(0).sum())
        steps = np.concatenate([np.diff(r[rep], axis=0) for r in runs])
        R["step_over_within_std"] = float(np.sqrt((steps ** 2).mean(0).sum() / within))

        def pairs(k, which):
            X, Y, X0 = [], [], []
            for r in runs:
                v, s, t = r[rep], r["split"], r["t"]
                for i in range(1, len(v) - k):
                    if s[i - 1] == which and s[i + k] == which and abs(t[i + k] - t[i - 1] - (k + 1) * args.dt) < 1e-3:
                        X.append(np.concatenate([v[i], v[i - 1]]))
                        Y.append(v[i + k])
            X, Y = np.asarray(X), np.asarray(Y)
            return X, Y

        R["skill"] = {}
        for k in (1, 2, 5, 10):
            X, Y = pairs(k, 0)
            Xv, Yv = pairs(k, 1)
            Xt, Yt = pairs(k, 2)
            D = Y.shape[1]
            mse_p = ((Xt[:, :D] - Yt) ** 2).mean()
            out = {"n_train": len(X), "n_test": len(Xt), "persistence_mse": float(mse_p)}
            # linear extrapolation from the last two latents, as hnode's two-frame start
            out["linear_extrap"] = float(1 - ((Xt[:, :D] + k * (Xt[:, :D] - Xt[:, D:]) - Yt) ** 2).mean() / mse_p)
            best = None
            for lam in (1e-4, 1e-3, 1e-2, 1e-1):
                f = ridge(X, Y, lam)
                v = ((f(Xv) - Yv) ** 2).mean()
                if best is None or v < best[0]:
                    best = (v, f, lam)
            out["ridge"] = float(1 - ((best[1](Xt) - Yt) ** 2).mean() / mse_p)
            out["ridge_lambda"] = best[2]
            g = mlp(X, Y, Xv, Yv, epochs=args.mlp_epochs)
            out["mlp"] = float(1 - ((g(Xt) - Yt) ** 2).mean() / mse_p)
            if k == 1:
                R["_step_models"] = {"ridge": best[1], "mlp": g}
            R["skill"][k] = out
            print(f"{rep} k={k}: persistence MSE {mse_p:.3g}; skill linear-extrap {out['linear_extrap']:+.3f} "
                  f"ridge {out['ridge']:+.3f} mlp {out['mlp']:+.3f}  ({len(X)} train / {len(Xt)} test pairs)", flush=True)

        # free rollouts of the 1-step models from test starts
        K = args.rollout
        starts = []
        for ri, r in enumerate(runs):
            s, t = r["split"], r["t"]
            for i in range(1, len(t) - K, args.rollout_every):
                if (s[i - 1 : i + K + 1] == 2).all() and abs(t[i + K] - t[i - 1] - (K + 1) * args.dt) < 1e-3:
                    starts.append((ri, i))
        R["rollout"] = {"n_starts": len(starts), "steps": K}
        for name, f in R.pop("_step_models").items():
            err, perr, fl = np.zeros(K), np.zeros(K), []
            for ri, i in starts:
                v = runs[ri][rep]
                cur, prev = v[i], v[i - 1]
                traj = []
                for k in range(K):
                    nxt = f(np.concatenate([cur, prev])[None])[0]
                    prev, cur = cur, nxt
                    traj.append(cur)
                traj = np.asarray(traj)
                true = v[i + 1 : i + K + 1]
                err += ((traj - true) ** 2).mean(1)
                perr += ((v[i] - true) ** 2).mean(1)
                fl.append(traj.std(0).sum() / true.std(0).sum())
            ratio = err / perr
            R["rollout"][name] = {"mse_over_persistence@" + str(s): float(ratio[s - 1]) for s in (1, 5, 10, 20, K)}
            R["rollout"][name]["fluct_ratio"] = float(np.mean(fl))
            print(f"{rep} rollout {name}: MSE/persistence @1 {ratio[0]:.2f} @5 {ratio[4]:.2f} @10 {ratio[9]:.2f} "
                  f"@20 {ratio[19]:.2f} @{K} {ratio[-1]:.2f}; latent fluctuation ratio {np.mean(fl):.2f} "
                  f"({len(starts)} starts)", flush=True)
        print(f"{rep}: within-run share of variance {R['var_within_run_frac']:.3f}; "
              f"rms one-step change / within-run std {R['step_over_within_std']:.3f}", flush=True)
        res[rep] = R

    # reconstruction ceiling on test frames
    Q = np.concatenate([r["phys_Q"] for r in runs if len(r["phys_idx"])])  # (n, 3, Nsp)
    S = np.concatenate([r["phys_S"] for r in runs if len(r["phys_idx"])])  # (n, 3, Nky)
    rc = {"n_frames": len(Q)}
    for j, name in ((1, "decode_z"), (2, "decode_project_lift")):
        rc[name] = {"Q_err_ion": float(np.mean(np.abs(Q[:, j, 0] - Q[:, 0, 0]) / np.abs(Q[:, 0, 0]))),
                    "Q_err_el": float(np.mean(np.abs(Q[:, j, 1] - Q[:, 0, 1]) / np.abs(Q[:, 0, 1]))),
                    "spec_dex": float(np.mean(np.abs(np.log10(S[:, j] + 1e-30) - np.log10(S[:, 0] + 1e-30))))}
        # fluctuation over time within each run's test frames, relative to the truth's
        fl = []
        for r in runs:
            if len(r["phys_idx"]) > 5:
                q = r["phys_Q"]
                fl.append([q[:, j, s].std() / q[:, 0, s].std() for s in (0, 1)])
        rc[name]["Q_std_ratio_ion"], rc[name]["Q_std_ratio_el"] = (float(x) for x in np.mean(fl, 0))
        # correlation of reconstructed and true Q over time (does the recon track the fluctuations?)
        cc = [np.corrcoef(r["phys_Q"][:, j, 0], r["phys_Q"][:, 0, 0])[0, 1] for r in runs if len(r["phys_idx"]) > 5]
        rc[name]["Q_ion_time_corr"] = float(np.mean(cc))
        rc[name]["Q_over_true_median"] = np.median(np.abs(Q[:, j]) / np.abs(Q[:, 0]), axis=0).tolist()
        rc[name]["phi2_over_true_median"] = float(np.median(S[:, j].sum(-1) / S[:, 0].sum(-1)))
        print(f"reconstruction {name}: Q err ion/el {rc[name]['Q_err_ion']:.0%}/{rc[name]['Q_err_el']:.0%}, "
              f"Q fluctuation ratio {rc[name]['Q_std_ratio_ion']:.2f}/{rc[name]['Q_std_ratio_el']:.2f}, "
              f"corr with true Q_i {rc[name]['Q_ion_time_corr']:.2f}, spectrum {rc[name]['spec_dex']:.2f} dex "
              f"({len(Q)} test frames); median |Q|/|Q_true| {np.round(rc[name]['Q_over_true_median'], 9).tolist()}, "
              f"|phi|^2 / true {rc[name]['phi2_over_true_median']:.2e}", flush=True)
    res["reconstruction"] = rc
    json.dump(res, open(os.path.join(args.out, "probe.json"), "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("encode", "probe"))
    ap.add_argument("--ckpt-dir")
    ap.add_argument("--preset", help="encode: data preset whose runs to encode instead of the checkpoint's (geometry z-scored "
                                     "with the checkpoint module's statistics; a run need not be one of the checkpoint's)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--chunk", type=int, default=40, help="frames read at a time")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--shift-copies", type=int, default=0, help="encode: also write K binormal-shifted copies of every run "
                    "(run_NN_shK.npz, K = 1..): mode ky_j times exp(i j phi_K), one phi_K per run and copy for all its frames, as "
                    "the training shift augmentation (gx_vit._random_y_shift); flux and spectra unchanged (HNODE-STAGES-PLAN)")
    ap.add_argument("--max-frames", type=int, default=None, help="encode: only the first N frames of each run (smoke tests)")
    ap.add_argument("--no-z", action="store_true", help="encode: do not keep the encoder tokens z (an empty z array is written; "
                    "~722 MB of a 724 MB run file at 1200 frames); everything but the probe stage reads only L, scale, t, split, geo "
                    "(-ae2 2026-10-23, the S / L / XL tiers)")
    ap.add_argument("--shift-seed", type=int, default=0, help="seed of the copies' phases (phi = f(seed, run, copy))")
    ap.add_argument("--phys-every", type=int, default=2, help="physics on every n-th test frame")
    ap.add_argument("--n-pca", type=int, default=64)
    ap.add_argument("--dt", type=float, default=None, help="time between kept frames (default: from the frame times)")
    ap.add_argument("--rollout", type=int, default=40)
    ap.add_argument("--rollout-every", type=int, default=5)
    ap.add_argument("--mlp-epochs", type=int, default=200)
    args = ap.parse_args()
    encode(args) if args.stage == "encode" else probe(args)


if __name__ == "__main__":
    main()
