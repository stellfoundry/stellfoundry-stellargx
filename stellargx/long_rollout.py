"""Long free rollouts, scored by the statistics of the run (no truth needed past the data).

The 100-step scores of physics_scores.py cover ~50 time units (about 1.3 correlation times of
the ion heat flux), from starts within ~5 time units of each other; over that span persistence
already matches the mean flux. Here each model runs far past the end of the data and is judged
on the statistics of the whole quasi-steady stage of the run instead.

Stages
  truth  every frame of the preset's run(s) at the dataset frame stride: heat flux Q_s and
         |phi|^2 k_y spectrum (field solve of physics_scores.py), RMS of G per (species, m, l)
         and the zonal (k_y = 0) share of each species' |G|^2. CPU pool. -> <out>/truth.npz
  roll   one start window per rank (default: the start of the test and val blocks and 30 time
         units into each; windows end at the same frame for every model), --steps free steps of
         one model. Every step: RMS per (species, m, l) and zonal share (GPU); every
         --phys-every steps: Q_s and spectrum (CPU pool, overlapped with the GPU); every
         --snap-every steps: a float16 snapshot of G. A window stops early if it blows up
         (non-finite, or RMS above --blowup x the start frame's). -> <out>/w<r>.npz
  score  rollout statistics vs the truth's, per window and averaged over windows: mean Q_s
         error, Q_s std ratio, integrated autocorrelation time of Q_i, spectrum error (dex) of
         the time-mean spectrum, |G| RMS and zonal share relative to the truth's, the same per
         50-unit block (drift). Files are grouped into windows by (split, offset); a window's
         members (w<window>_m<member>.npz; old w<r>.npz files are member 0) are scored one by
         one and averaged. Added per window and rollout: n_members, seed_spread (std over
         members of the late Q mean / truth mean), trend (Q mean and |G| RMS of the first 200
         units after burn-in over the last 200), Q_std_ratio_late200 (late std over the truth's
         own mean 200-unit-window std), ks_Qi (KS distance of the pooled per-frame Q_i to the
         truth's marginal), frac_Qi_pos, and with >= 2 members the time-matched fair CRPS of Q
         over the matched horizon (truth frames of the window's block after its end) divided by
         the climatological CRPS (ensemble = the truth's train frames), the rank histogram of
         the truth among the members, and the ensemble-collapse pair: member_corr_<sp> (mean
         pairwise correlation of the members' Q after 100 units; independent members ~0, a
         start-locked ensemble ~1) and member_spread_<sp> (sd over members of Q at each time
         after 100 units, averaged, over the truth's Q std; independent members ~1).
         -> <out>/score.json, and score.png over all given rollouts.

Models (--model)
  gx:logs/gx-vit/<EXPID>[:<ckpt file>]
                            StellarFormer (hnode / node / none propagator) stepped exactly as
                            LitGXViT.predict_step (latent rollout, or frame window for none);
                            checkpoints/last.ckpt unless a file is named (e.g. best_stats.ckpt).
                            The preset's frame_stride must equal the model's (its step is its
                            training dt); the run set may differ (config/data-ONE-s4.yaml rolls
                            the stride-4 C3XS models on run ONE).
  lat:<dir>[:<ckpt.pt>]     latent-step model of stellargx/latent_models.py (stoch_step or var; <dir>/best_stats.pt
                            unless a file is named) on the state of stellargx/latent_state.py, started from the
                            frozen bottleneck AE's encoding of the window's last two frames (--ae <AE run
                            dir>, required; each frame normalized by its own per-species RMS as the probe)
                            and decoded through the AE's bottleneck expand -> decode: --dec frozen (the
                            AE's own decoder) or --dec <decoder.pt> (fine-tuned decoder with a noise head,
                            xi ~ N(0, I) per step, AR(1) across steps with --xi-rho). --members M runs M
                            stochastic members per start window (rank = window * M + member, one member
                            per rank), seeded by 1000 * window + member + --seed. --store-latent keeps the
                            rolled state; --check-latent <npz> asserts the start frame's u against a
                            stored latent series (probe run_XX.npz or states.npz). PROB-PLAN.md 2.6.

Usage (see reproduce/slurm/job-long-rollout.sh)
  python -m stellargx.long_rollout truth --preset config/data-ONE.yaml --out long_rollout/one-truth
  srun -n 4 python -m stellargx.long_rollout roll --model gx:logs/gx-vit/<EXPID> --out long_rollout/<name>
  srun -n 8 python -m stellargx.long_rollout roll --model lat:latent_step/<arm> --ae logs/gx-vit/<AE> \
      --dec stoch_decoder/<arm>/decoder.pt --members 2 --out long_rollout/<name>
  python -m stellargx.long_rollout score --truth long_rollout/one-truth long_rollout/<name> [...]
"""

import argparse
import collections
import glob
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
import numpy as np  # noqa: E402

PAD = 10  # window end = block start + PAD frames, so every model (Tin <= 11) starts at the same frame
_S = {}  # state shared with forked pool workers


# ---------------------------------------------------------------- shared
def data_module(preset, rank=0, world=1, overrides=None):
    import yaml
    from stellargx.gx_vit import GXDataModule

    dc = dict(yaml.safe_load(open("config/config.yaml"))["data"])
    dc.update(yaml.safe_load(open(preset))["data"])
    dc.update(overrides or {})
    dc.update(use_ddstore=False, num_workers=0, Tin=1, target_gap=0, rollout_steps=1)
    dm = GXDataModule(**dc)
    if rank == 0:
        dm.prepare_data()
    if world > 1:  # wait for rank 0's manifest
        while not os.path.exists(dm._manifest_path()):
            time.sleep(5)
    dm.setup("fit")
    return dm, dm.train_ds.dataset, dc


def frame_splits(dm, ds, e, block_len):
    """Split name of every frame of run e (train / val / test, from the data module's block split)."""
    times = np.asarray(ds.frame_times[e])
    blocks = np.floor((times - times[0]) / block_len + 1e-6).astype(int)
    path = ds.meta_list[e]["path"]
    return times, np.array([dm.block_split.get(f"{path}|{b}", "none") for b in blocks])


def setup_physics(meta):
    from stellargx.compute_moments_and_field import compute_kperp2
    from stellargx.latent_probe import geometry_from_meta

    g = geometry_from_meta(meta)
    kperp2 = compute_kperp2(g["kx"], g["ky"], g["gds2"], g["gds21"], g["gds22"], g["bmag"], g["shat"])
    flux_fac = g["jacobian"] / np.sum(g["jacobian"] * g["grho"])
    _S.update(g=g, kperp2=kperp2, flux_fac=flux_fac)


def _physics(item):
    """(k, G) -> (k, Q, S, P). P is the particle flux per species when --pflux is set (same field solve as Q), else None."""
    from stellargx.physics_scores import physics, physics_qg

    k, G = item
    pflux = bool(_S.get("pflux"))
    if not np.all(np.isfinite(G)):
        return k, np.full(2, np.nan), np.full(G.shape[-2], np.nan), (np.full(2, np.nan) if pflux else None)
    with np.errstate(all="ignore"):
        if pflux:
            Q, P, S = physics_qg(G, _S["g"], _S["kperp2"], _S["flux_fac"])
            return k, np.asarray(Q, np.float64), np.asarray(S, np.float64), np.asarray(P, np.float64)
        Q, S = physics(G, _S["g"], _S["kperp2"], _S["flux_fac"])
    return k, np.asarray(Q, np.float64), np.asarray(S, np.float64), None


def diag_np(G):
    """G (Nsp, Nm, Nl, th, kx, ky, 2) -> RMS per (species, m, l), zonal share of |G|^2 per species."""
    G = G.astype(np.float64)
    e = (G ** 2).mean(axis=(3, 4, 5, 6))
    tot = (G ** 2).sum(axis=(1, 2, 3, 4, 5, 6))
    zon = (G[..., 0, :] ** 2).sum(axis=(1, 2, 3, 4, 5))
    return np.sqrt(e), zon / np.maximum(tot, 1e-300)


# ---------------------------------------------------------------- truth
def _truth_frame(i):
    G = _S["ds"].read(_S["base"] + i, 1)[0][0].numpy()
    _, Q, S, _ = _physics((i, G))
    rms, zon = diag_np(G)
    return i, Q, S, rms, zon


def truth(args):
    from multiprocessing import get_context

    dm, ds, dc = data_module(args.preset)
    os.makedirs(args.out, exist_ok=True)
    for e in range(len(ds.n_times)):
        meta = ds.meta_list[e]
        times, split = frame_splits(dm, ds, e, dc["block_len"])
        nt = len(times) if args.max_frames is None else min(len(times), args.max_frames)
        times, split = times[:nt], split[:nt]
        setup_physics(meta)
        ds._ds_cache = {}
        _S.update(ds=ds, base=ds.cum_frames[e - 1] if e > 0 else 0)
        res = {}
        t0 = time.time()
        with get_context("fork").Pool(args.workers) as pool:
            for n, r in enumerate(pool.imap_unordered(_truth_frame, range(nt), chunksize=2)):
                res[r[0]] = r[1:]
                if n % 100 == 0:
                    print(f"  run {e}: {n}/{nt} frames, {time.time() - t0:.0f} s", flush=True)
        Q, S, rms, zon = (np.stack([res[i][j] for i in range(nt)]) for j in range(4))
        name = "truth.npz" if len(ds.n_times) == 1 else f"truth_{e:02d}.npz"
        np.savez(os.path.join(args.out, name), t=times, split=split, Q=Q, S=S, rms=rms, zonal=zon,
                 path=meta["path"], preset=args.preset)
        print(f"run {e} {meta['path']}: {nt} frames, t {times[0]:.2f}-{times[-1]:.2f}, mean Q {Q.mean(0).round(3)}, "
              f"std Q {Q.std(0).round(3)}", flush=True)


# ---------------------------------------------------------------- roll
def from_model_complex_torch(X, nsp):
    """Torch version of gx_layout.from_model_complex (same FFT conventions)."""
    import torch

    X = X.reshape(nsp, 4, *X.shape[1:]).double()
    r = torch.complex(X[:, 0] + X[:, 2], X[:, 1] + X[:, 3])
    Gc = torch.fft.fftshift(torch.fft.fftn(r, dim=(4, 5), norm="forward"), dim=4)
    return torch.stack([Gc.real, Gc.imag], dim=-1).float()


def gx_stepper(spec, window, dev, steps):
    """Yields (k, physical frame on dev) for k = 0..steps-1, as LitGXViT.predict_step."""
    import torch
    import yaml
    from stellargx.compute_pca_basis import _load_model_only
    from stellargx.gx_vit import GXNormalizer

    ckpt_dir, _, ckpt_file = spec.partition(":")
    lit = _load_model_only(ckpt_dir, dev, ckpt_file or "last.ckpt")
    lit.eval()
    cfg = yaml.safe_load(open(os.path.join(ckpt_dir, "config.yaml")))
    dc, hp = cfg["data"], lit.hparams
    if cfg["trainer"].get("precision") not in (None, "32-true", "32", 32):
        raise SystemExit(f"precision {cfg['trainer'].get('precision')}: only 32-true is handled")
    norm = GXNormalizer(norm_global=dc["norm_global"], norm_per_species=dc["norm_per_species"],
                        norm_min_scale=dc["norm_min_scale"], norm_ref_quantile=dc["norm_ref_quantile"],
                        norm_ref_weight=dc["norm_ref_weight"])
    Tin = int(dc["Tin"])
    xn, sc = norm(window[-Tin:])
    sc = torch.as_tensor(sc, dtype=torch.float32, device=dev)
    if sc.ndim == 1:  # per species
        sc = sc.view(-1, *([1] * 6))
    elif sc.ndim > 1:  # per mode (1, Nsp, ...)
        sc = sc.reshape(sc.shape[-7:])
    x_in = xn[None].to(dev)
    geo = lit._geo_from_meta(_S["meta_t"], x_in)
    print(f"  {os.path.basename(ckpt_dir)}: propagator {hp.propagator_type}, Tin {Tin}, residual {hp.predict_residual}",
          flush=True)
    with torch.no_grad():
        if hp.propagator_type != "none":
            z, gs, os_, z_prev = lit._encode_for_rollout(x_in, geo=geo)
            state, last = None, x_in[:, -1]
            for k in range(steps):
                if k > 0:
                    z, state = lit.model.propagate(z, state, z_prev=z_prev, geo=geo)
                dec, _ = lit.model.decode(z, gs, os_)
                pred = last + dec if hp.predict_residual else dec
                last = pred
                yield k, pred[0] * sc
        else:
            win = x_in
            for k in range(steps):
                pred, _ = lit._forward_with_residual(win, geo=geo)
                win = torch.cat([win[:, 1:], pred.unsqueeze(1)], dim=1)
                yield k, pred[0] * sc


def ae_geo(ae_dir, run_path, dev, raw=None):
    """The run's geometry vector as the AE saw it in training: meta['geo'] is z-scored over the data
    module's runs (distdataset.attach_geo_conditioning), so it comes from the AE's own data module (the
    preset's single-run module gives zeros, which is not what the probe encoded with). A run outside the
    AE's runs (2026-10-11, held-out-shear test) gets its raw 12-vector `raw` (the preset module's
    meta['geo_raw'], distdataset.compute_geo_features) z-scored with the mean / std of the AE module's
    meta['geo_raw'] rows: the same three lines as attach_geo_conditioning, which keeps no other copy of
    those statistics (not the checkpoint, not hparams, not the manifest)."""
    import torch
    import yaml
    from stellargx.gx_vit import GXDataModule

    dc = dict(yaml.safe_load(open(os.path.join(ae_dir, "config.yaml")))["data"])
    dc.update(use_ddstore=False, num_workers=0)
    dm = GXDataModule(**dc)
    dm.prepare_data()
    dm.setup("fit")
    metas = dm.train_ds.dataset.meta_list
    for m in metas:
        if os.path.normpath(m["path"]) == os.path.normpath(run_path):
            return torch.as_tensor(np.asarray(m["geo"]), dtype=torch.float32, device=dev)[None]
    if raw is None:
        raise SystemExit(f"{run_path} is not one of {ae_dir}'s runs: no geometry vector for it")
    r_ae = np.stack([np.asarray(m["geo_raw"], np.float64) for m in metas], axis=0)  # as attach_geo_conditioning
    from stellargx.distdataset import load_geo_norm
    gn = load_geo_norm(dc["geo_norm"]) if dc.get("geo_norm") else None
    if gn is not None:  # fixed statistics of the AE (data.geo_norm), as its in-sample runs' meta['geo'] (-ae2 2026-10-22 step 0)
        mean, std = np.asarray(gn["mean"], np.float64), np.asarray(gn["std"], np.float64)
    else:
        mean, std = r_ae.mean(axis=0), r_ae.std(axis=0)
        std = np.where(std < 1e-8, 1.0, std)
    g = (np.asarray(raw, np.float64) - mean) / std
    z_ae = (r_ae - mean) / std
    out = np.flatnonzero((g < z_ae.min(0)) | (g > z_ae.max(0))).tolist()
    print(f"  geo: {os.path.basename(run_path)} is not one of {ae_dir}'s {len(metas)} runs; z-scored with {'data.geo_norm ' + str(dc['geo_norm']) if gn is not None else 'their statistics'}: "
          f"{np.round(g, 3).tolist()}; outside those runs' range in dims {out}", flush=True)
    return torch.as_tensor(g, dtype=torch.float32, device=dev)[None]


def train_log_scale(truth_path, run_path, min_scale):
    """l_bar of a run from its long_rollout truth.npz: the mean over its train frames of log(per-species scale), the row
    prep_one_latent --all-runs writes to l_bar_run (r['ls'][train].mean(0), ls = log of the probe's GXNormalizer scale).
    With norm_per_species that scale is sqrt(mean G^2 over every dim but species) (gx_vit.GXNormalizer.scale_from),
    i.e. the (Nm, Nl) quadratic mean of truth.npz 'rms' (diag_np): no frame is read or encoded. Reproduces
    l_bar_run[ONE] of latent_step/c3xs-state from long_rollout/one-truth/truth.npz to 2e-6."""
    t = np.load(truth_path, allow_pickle=True)
    if os.path.normpath(str(t["path"])) != os.path.normpath(run_path):
        raise SystemExit(f"{truth_path} is the truth of {t['path']}, not of {run_path}")
    rms_sp = np.sqrt((np.asarray(t["rms"], np.float64) ** 2).mean(axis=(2, 3)))  # (T, Nsp), the normalizer's scale
    tr = np.asarray(t["split"]).astype(str) == "train"
    if not tr.any():
        raise SystemExit(f"{truth_path} has no train frames")
    return np.log(np.maximum(rms_sp[tr], min_scale)).astype(np.float32).mean(0)


def window_log_scale(truth_path, run_path, t_end, width, min_scale):
    """l_bar from a run's history only (--ls-window): the mean of log(per-species scale) over the truth frames with
    t_end - width < t <= t_end, i.e. the frames up to and including the start frame and none after it. The per-frame
    scale is the (Nm, Nl) quadratic mean of truth.npz 'rms', the same quantity as train_log_scale. The paper's
    "level from 25 units" row uses --ls-window 25."""
    t = np.load(truth_path, allow_pickle=True)
    if os.path.normpath(str(t["path"])) != os.path.normpath(run_path):
        raise SystemExit(f"{truth_path} is the truth of {t['path']}, not of {run_path}")
    tt = np.asarray(t["t"], np.float64)
    sel = (tt > t_end - width) & (tt <= t_end + 1e-6)
    if sel.sum() < 2:
        raise SystemExit(f"--ls-window {width:g}: {sel.sum()} truth frames in ({t_end - width:.2f}, {t_end:.2f}] of {truth_path}")
    rms_sp = np.sqrt((np.asarray(t["rms"], np.float64)[sel] ** 2).mean(axis=(2, 3)))
    return np.log(np.maximum(rms_sp, min_scale)).astype(np.float32).mean(0)


def load_decoder(lit, path):
    """decoder.pt (PROB-PLAN.md 2.7: state of model.bottleneck / velocity_encoder / decoder with a noise head
    of n_xi inputs) into the AE; returns n_xi."""
    import torch

    ck = torch.load(path, map_location="cpu", weights_only=False)
    n_xi = int(ck["n_xi"])
    bn = lit.model.bottleneck
    if not hasattr(bn, "add_noise_head"):
        raise SystemExit("LatentBottleneck.add_noise_head is missing from stellargx/gx_vit.py (PROB-PLAN.md 3): "
                         "--dec <decoder.pt> needs it; --dec frozen works without")
    if n_xi > 0:  # a deterministic decoder.pt (n_xi 0) has no noise head
        bn.add_noise_head(n_xi)
    pref = ("bottleneck.", "velocity_encoder.", "decoder.")
    state = {k: v for k, v in ck["state"].items() if k.startswith(pref)}
    missing, unexpected = lit.model.load_state_dict(state, strict=False)
    missing = [k for k in missing if k.startswith(pref)]
    if missing or unexpected:
        raise SystemExit(f"{path}: missing {missing[:5]}{'...' if len(missing) > 5 else ''}, unexpected {unexpected[:5]}")
    print(f"  decoder {path}: epoch {ck.get('epoch')}, ema {ck.get('ema')}, n_xi {n_xi}, {len(state)} tensors", flush=True)
    return n_xi


def check_latent(path, u, ls, smap, t_frame, tol):
    """The encoded start frame against a stored latent series at the same time: the probe's run_XX.npz
    (L, scale, t) compares u; a states.npz (s, t) compares the state. Raises above tol (relative L2)."""
    z = np.load(path, allow_pickle=True)
    if "t" not in z.files:
        raise SystemExit(f"{path} has no 't' field to find frame t = {t_frame}")
    j = int(np.argmin(np.abs(np.asarray(z["t"], np.float64) - t_frame)))
    if abs(float(z["t"][j]) - t_frame) > 1e-3:
        raise SystemExit(f"{path}: no frame at t = {t_frame:.3f} (nearest {float(z['t'][j]):.3f})")
    if "L" in z.files or "u" in z.files:
        ref, got, what = z["L" if "L" in z.files else "u"][j], u, "u"
    elif "s" in z.files:
        ref, got, what = z["s"][j], smap.to_state(u[None], ls[None])[0], "s"
    else:
        raise SystemExit(f"{path} has neither L/u nor s")
    got = np.asarray(got.detach().cpu().numpy(), np.float64)
    ref = np.asarray(ref, np.float64)
    rel = float(np.linalg.norm(got - ref) / max(np.linalg.norm(ref), 1e-30))
    print(f"  check-latent {os.path.basename(path)} frame {j} (t = {float(z['t'][j]):.2f}): {what} rel err {rel:.2e}"
          f"{'' if rel <= tol else f' > {tol:g}'}", flush=True)
    if rel > tol:
        raise SystemExit(f"encoded {what} differs from {path} by {rel:.2e} (> {tol:g}): wrong AE, geometry or normalization")
    return rel


def lat_stepper(spec, window, dev, steps, args, member=0, seed=0):
    """Yields (k, physical frame on dev): a latent-step model (stellargx/latent_models.py) rolled from the
    AE encodings of the window's last two frames and decoded through the AE's bottleneck expand ->
    decode (PROB-PLAN.md 2.6 / 2.7). The rolled states go to _S['latent'] when --store-latent."""
    import math

    import torch
    import yaml
    from stellargx.compute_pca_basis import _load_model_only
    from stellargx.gx_vit import GXNormalizer
    from stellargx.latent_models import load_latent_model
    from stellargx.latent_state import StateMap

    d, _, f = spec.partition(":")
    path = os.path.join(d, f or "best_stats.pt")
    model, pca, ck = load_latent_model(path, dev)
    dc = yaml.safe_load(open(os.path.join(args.ae, "config.yaml")))["data"]
    pd_ = yaml.safe_load(open(args.preset))["data"]
    if "norm_min_scale" in pd_:  # a full-run preset (STAGES-PLAN) lowers the AE's per-frame scale floor (1e-3 clips stage 2)
        dc["norm_min_scale"] = float(pd_["norm_min_scale"])
        print(f"per-frame scale floor {dc['norm_min_scale']:g} from {args.preset}", flush=True)
    norm = GXNormalizer(norm_global=dc["norm_global"], norm_per_species=dc["norm_per_species"],
                        norm_min_scale=dc["norm_min_scale"], norm_ref_quantile=dc["norm_ref_quantile"],
                        norm_ref_weight=dc["norm_ref_weight"])
    if not dc["norm_per_species"]:
        raise SystemExit(f"{args.ae} does not normalize per species; the latent state's log scale assumes it")
    if getattr(args, "ls_center", None):  # multi-run state files center the log scale per run (prep_one_latent --all-runs)
        z = np.load(args.ls_center, allow_pickle=True)
        if "l_bar_run" not in z.files:
            raise SystemExit(f"{args.ls_center} has no l_bar_run")
        paths = [os.path.normpath(str(q)) for q in np.atleast_1d(z["run_path"])]
        want = os.path.normpath(str(_S["run_path"]))
        # keyed by <reference dir>/<run>: run names repeat across reference geometries (tier states; the basename matched 14-15 runs in XL3)
        key = lambda q: os.sep.join(q.split(os.sep)[-2:])
        hits = [i for i, q in enumerate(paths) if key(q) == key(want)]
        if len(hits) == 1:
            row = int(np.asarray(z["run_index"])[hits[0]]) if "run_index" in z.files else hits[0]  # l_bar_run is indexed by run id
            lbr = np.asarray(z["l_bar_run"], np.float32)[row]
            src = f"l_bar_run row {row}"
        elif not hits and getattr(args, "ls_truth", None):  # a run outside the prep: its own train-frame mean log scale
            lbr = train_log_scale(args.ls_truth, want, float(dc["norm_min_scale"]))
            src = f"the train frames of {args.ls_truth} (not in {args.ls_center})"
        else:
            raise SystemExit(f"{args.ls_center}: run {want} matches {len(hits)} of {paths}"
                             + ("; for a run outside the prep pass --ls-truth <its truth.npz>" if not hits else ""))
        print(f"  ls-center: l_bar of this run {np.round(lbr, 3).tolist()} ({src}) replaces the global {np.round(np.asarray(pca['l_bar']), 3).tolist()} "
              f"(offset {np.round((lbr - np.asarray(pca['l_bar'])) / np.asarray(pca['sigma_l']), 2).tolist()} std)", flush=True)
        pca = dict(pca, l_bar=lbr)
    if getattr(args, "ls_window", None):  # level from the run's own history before this start only
        if not getattr(args, "ls_truth", None):
            raise SystemExit("--ls-window needs --ls-truth <the run's truth.npz> (its per-frame rms gives the per-frame log scale)")
        lbr_o = np.asarray(pca["l_bar"])
        lbr = window_log_scale(args.ls_truth, str(_S["run_path"]), float(_S["t_end"]), float(args.ls_window), float(dc["norm_min_scale"]))
        print(f"  ls-window: l_bar from the {args.ls_window:g} units ending at the start (t {float(_S['t_end']) - float(args.ls_window):.2f}-"
              f"{float(_S['t_end']):.2f}) {np.round(lbr, 3).tolist()} replaces {np.round(lbr_o, 3).tolist()} "
              f"(shift {np.round(lbr - lbr_o, 3).tolist()} in log scale)", flush=True)
        pca = dict(pca, l_bar=lbr)
    smap = StateMap(pca, dev)
    if smap.dim != model.dim:
        raise SystemExit(f"{path}: state dim {smap.dim} (pca) != model dim {model.dim}")
    lit = _load_model_only(args.ae, dev)
    lit.eval()
    m = lit.model
    if m.bottleneck is None:
        raise SystemExit(f"{args.ae} has no latent bottleneck (bottleneck_dim = 0)")
    n_xi = 0
    if args.dec != "frozen":
        n_xi = load_decoder(lit, args.dec)
        lit.to(dev).eval()
    geo = None
    if m.geometry_embed is not None or m.bottleneck.geo is not None or model.n_geo:
        geo = ae_geo(args.ae, _S["run_path"], dev, raw=_S.get("geo_raw"))
    g_enc = geo if m.geometry_embed is not None else None
    g_bn = geo if m.bottleneck.geo is not None else None
    g_lat = geo if model.n_geo else None
    if g_lat is not None and ck.get("args", {}).get("gamma_input"):  # -hnode-ae3 option 2: the run's z-scored growth rate after the geometry
        from stellargx.latent_models import gamma_column
        a_ = ck["args"]
        gc, _, _ = gamma_column(a_["gamma_input"], [_S["run_path"]], a_["gamma_mu"], a_["gamma_sd"])
        g_lat = torch.cat([geo, torch.as_tensor(gc, dtype=geo.dtype, device=dev).reshape(1, 1).expand(geo.shape[0], 1)], 1)
        print(f"  gamma input: {float(gc[0]):+.3f} (z-scored, {a_['gamma_input']})", flush=True)
    if g_lat is not None and g_lat.shape[1] != model.n_geo:
        raise SystemExit(f"{path} takes geo of length {model.n_geo}, the AE's geo (+ gamma) has {g_lat.shape[1]}")
    # the window's last two frames, each normalized by its own per-species RMS (Tin 1, as the probe)
    xs, ls = [], []
    for j in (-2, -1):
        xn, sc = norm(window[len(window) + j : len(window) + j + 1])
        xs.append(xn)
        ls.append(torch.log(torch.as_tensor(sc, dtype=torch.float32).reshape(-1)))
    x = torch.stack(xs).to(dev)  # (2, Tin = 1, Nsp, Nm, Nl, th, kx, ky, 2)
    ls = torch.stack(ls).to(dev)  # (2, Nsp)
    with torch.no_grad():
        z, gs, os_ = m.encode(x, geo=g_enc.expand(2, -1) if g_enc is not None else None)
        u = m.bottleneck.compress(z)  # (2, dim)
    if args.check_latent:
        check_latent(args.check_latent, u[1], ls[1], smap, float(_S["t_end"]), args.check_tol)
    s_prev, s = smap.to_state(u[:1], ls[:1]), smap.to_state(u[1:], ls[1:])
    # start-state ablation (paper Sec. 4.7, "another run's state"): --save-init writes the start state's PCA coordinates c
    # and stops; --init-c replaces c of both start frames (own: unchanged; mean: 0, the training mean; file:<npz>: a donor's
    # c from its --save-init file). The log-scale part, geometry, level, seeds and decoder stay the run's own.
    n_pc = smap.n_pc
    if getattr(args, "save_init", None):
        if int(member) == 0:
            os.makedirs(os.path.dirname(os.path.abspath(args.save_init)), exist_ok=True)
            np.savez(args.save_init, c_prev=s_prev[0, :n_pc].cpu().numpy(), c=s[0, :n_pc].cpu().numpy(), u=u.cpu().numpy(),
                     ls=ls.cpu().numpy(), s_norm=float(s.norm()), t_end=float(_S["t_end"]), run_path=str(_S["run_path"]), model=spec, n_pc=n_pc)
            print(f"  save-init: {args.save_init}: |s| {float(s.norm()):.4f}, |c| {float(s[0, :n_pc].norm()):.4f}, t_end {float(_S['t_end']):.3f}", flush=True)
        return
    mode = getattr(args, "init_c", "own") or "own"
    s_own = float(s.norm())
    if mode == "mean":
        s_prev, s = s_prev.clone(), s.clone()
        s_prev[:, :n_pc] = 0.0
        s[:, :n_pc] = 0.0
        print(f"  init-c mean: c of both start frames set to 0 (training mean); l kept {s[0, n_pc:].cpu().numpy().round(3)}; |s| own {s_own:.4f} -> {float(s.norm()):.4f}", flush=True)
    elif mode.startswith("file:"):
        dz = np.load(mode[5:], allow_pickle=True)
        if int(dz["n_pc"]) != n_pc:
            raise SystemExit(f"{mode}: n_pc {int(dz['n_pc'])} != {n_pc}")
        s_prev, s = s_prev.clone(), s.clone()
        s_prev[0, :n_pc] = torch.as_tensor(dz["c_prev"], dtype=s.dtype, device=s.device)
        s[0, :n_pc] = torch.as_tensor(dz["c"], dtype=s.dtype, device=s.device)
        print(f"  init-c donor: c of both start frames from {mode[5:]} (run {dz['run_path']}, t_end {float(dz['t_end']):.3f}); "
              f"l kept {s[0, n_pc:].cpu().numpy().round(3)}; |s| own {s_own:.4f} -> {float(s.norm()):.4f}", flush=True)
    elif mode != "own":
        raise SystemExit(f"--init-c {mode}: own, mean or file:<npz>")
    sd = 1000 * int(_S["window"]) + int(member) + int(seed)
    gen = torch.Generator(device=dev)  # latent noise eps
    gen.manual_seed(sd)
    gen_xi = torch.Generator(device=dev)  # decoder noise xi, separate so the latent path is the same for every --dec
    gen_xi.manual_seed(sd + 2 ** 20)
    rho = float(args.xi_rho)
    print(f"  {path}: kind {ck['kind']} (epoch {ck.get('epoch')}), dim {model.dim}, n_eps {model.n_eps}, geo {model.n_geo}; "
          f"decoder {'frozen' if not n_xi else f'{args.dec} (n_xi {n_xi}, xi rho {rho})'}; member {member} seed {sd}; "
          f"start log scale {ls[1].cpu().numpy().round(3)}, |s| {float(s.norm()):.2f}", flush=True)
    xi = None
    _S["latent"] = []
    with torch.no_grad():
        for k in range(steps):
            eps = torch.randn(1, model.n_eps, generator=gen, device=dev)
            if getattr(model, "n_slow", 0):  # slow OU noise channel (latent_models.StochStep)
                z_slow = model.step_slow(z_slow if k > 0 else model.init_slow(1, gen, dev), gen)
                s_prev, s = s, model(s, s_prev, eps, geo=g_lat, z=z_slow)
            else:
                s_prev, s = s, model(s, s_prev, eps, geo=g_lat)
            _S["latent"].append(s[0].float().cpu().numpy())
            u_k, ls_k = smap.from_state(s)
            if n_xi:
                n = torch.randn(1, n_xi, generator=gen_xi, device=dev)
                xi = n if xi is None else rho * xi + math.sqrt(1.0 - rho ** 2) * n
                tokens = m.bottleneck.expand(u_k, g_bn, xi=xi)
            else:
                tokens = m.bottleneck.expand(u_k, g_bn)
            det, _ = m.decode(tokens, gs, os_)
            yield k, det[0] * torch.exp(ls_k[0]).view(-1, *([1] * 6))


def roll(args):
    import torch
    from multiprocessing import get_context

    rank, world = int(os.environ.get("SLURM_PROCID", 0)), int(os.environ.get("SLURM_NTASKS", 1))
    kind, spec = args.model.split(":", 1)
    if kind not in ("gx", "lat"):
        raise SystemExit(f"unknown model kind {kind!r} in {args.model}")
    preset = args.preset
    M = max(1, int(args.members)) if kind == "lat" else 1
    if args.members > 1 and kind != "lat":
        print(f"note: --members applies to lat: models only; {kind} is deterministic, one member per window", flush=True)
    if kind in ("gx", "lat"):
        import yaml

        if kind == "lat" and not args.ae:
            raise SystemExit("lat: needs --ae <AE run dir> (the frozen bottleneck autoencoder)")
        ckpt_dir = spec.partition(":")[0] if kind == "gx" else args.ae
        cfg = yaml.safe_load(open(os.path.join(ckpt_dir, "config.yaml")))
        pats = cfg["data"]["expdir_glob_patterns"]
        p = yaml.safe_load(open(preset))["data"]
        if cfg["data"]["frame_stride"] != p.get("frame_stride"):  # gx: the model's step is its training dt
            if kind == "gx":
                raise SystemExit(f"{ckpt_dir} was trained at stride {cfg['data']['frame_stride']}, not {preset}'s")
            # lat: the AE only encodes / decodes single frames; the step's dt is that of the latent state it was trained on
            print(f"note: AE {ckpt_dir} trained at stride {cfg['data']['frame_stride']}; rolling the latent step on {preset}'s "
                  f"stride {p.get('frame_stride')} (must equal the latent state's spacing)", flush=True)
        if pats != p["expdir_glob_patterns"]:  # e.g. a 16-run model rolled on one of its runs
            print(f"note: {ckpt_dir} was trained on {pats}; rolling on {preset}", flush=True)
    dm, ds, dc = data_module(preset, rank, world)
    e = 0
    meta = ds.meta_list[e]
    times, split = frame_splits(dm, ds, e, dc["block_len"])
    starts = []
    if args.start_times:  # explicit start times (STAGES-PLAN: starts inside stages 1-3 of a full-run preset)
        for t0 in args.start_times:
            k = int(np.argmin(np.abs(times - t0)))
            kmin = PAD if args.min_start_frame is None else max(1, int(args.min_start_frame))  # the latent step needs two frames
            if k < kmin:
                print(f"start {t0:g} is before frame {kmin} (t {times[kmin]:.2f}); moved there", flush=True)
                k = kmin
            starts.append(("t", float(t0), k))
    for name in ([] if args.start_times else args.splits.split(",")):
        first = int(np.flatnonzero(split == name)[0])
        for off in args.offsets:
            starts.append((name, off, first + PAD + int(round(off / (times[1] - times[0])))))
    widx, member = divmod(rank, M)  # members are the fast index: rank = window * M + member
    if widx >= len(starts):
        print(f"[{rank}] no window", flush=True)
        return
    name, off, k_end = starts[widx]
    base = ds.cum_frames[e - 1] if e > 0 else 0
    pad = min(PAD, k_end)  # --min-start-frame < PAD (stage-1 starts, 2026-10-16): a shorter history ending at k_end
    window, meta_t = ds.read(base + k_end - pad, pad + 1)  # pad + 1 frames ending at k_end
    _S["meta_t"] = {k: (torch.as_tensor(np.asarray(v))[None] if k == "geo" else v) for k, v in meta_t.items()}
    setup_physics(meta)
    dt = float(times[1] - times[0])
    if args.dt_step is not None:  # a model whose step is not the preset's frame spacing 
        dt = float(args.dt_step)
    t_end = float(times[k_end])
    _S.update(run_path=meta["path"], geo_raw=meta.get("geo_raw"), window=widx, t_end=t_end, latent=None,
              pflux=bool(getattr(args, "pflux", False)))
    pool = get_context("fork").Pool(args.workers)  # before CUDA is initialized
    if torch.cuda.is_available():
        dev = torch.device(f"cuda:{int(os.environ.get('SLURM_LOCALID', 0)) % torch.cuda.device_count()}")
    else:
        dev = torch.device("cpu")
    print(f"[{rank}] {args.model}: window {widx} ({name}+{off:g}) ends at frame {k_end} (t = {t_end:.2f})"
          f"{f', member {member} of {M}' if M > 1 else ''}, {args.steps} steps of {dt}", flush=True)
    G0 = window[-1].numpy()
    rms0, zon0 = diag_np(G0)
    _, Q0, S0, P0 = _physics((-1, G0))
    if kind == "gx":
        stepper = gx_stepper(spec, window, dev, args.steps)
    else:
        stepper = lat_stepper(spec, window, dev, args.steps, args, member, args.seed)
        if getattr(args, "save_init", None):  # the generator stops after writing the start state
            for _ in stepper:
                pass
            pool.close()
            pool.join()
            return
    rms, zon, snaps, snap_k, phys = [], [], [], [], {}
    pending = collections.deque()
    blow, t0 = -1, time.time()
    lim = args.blowup * np.sqrt((rms0 ** 2).mean(axis=(1, 2)))  # per species
    if args.blowup_ref:  # a start in stage 1-3 is far below the saturated amplitude: the limit from the truth's stage-4 RMS
        tr = np.load(args.blowup_ref, allow_pickle=True)
        r_t = np.sqrt((np.asarray(tr["rms"], np.float64) ** 2).mean(axis=(2, 3)))  # (T, Nsp)
        lim = args.blowup * np.percentile(r_t, 99, axis=0)
        print(f"[{rank}] blow-up limit from {args.blowup_ref}: {lim} (start RMS {np.sqrt((rms0 ** 2).mean(axis=(1, 2)))})", flush=True)
    for k, P in stepper:
        e2 = P.pow(2).mean(dim=(3, 4, 5, 6))  # (Nsp, Nm, Nl)
        tot = P.pow(2).sum(dim=(1, 2, 3, 4, 5, 6))
        z = P[..., 0, :].pow(2).sum(dim=(1, 2, 3, 4, 5)) / tot.clamp(min=1e-30)
        r = e2.sqrt().double().cpu().numpy()
        rms.append(r)
        zon.append(z.double().cpu().numpy())
        bad = not np.all(np.isfinite(r)) or np.any(np.sqrt((r ** 2).mean(axis=(1, 2))) > lim)
        if (k + 1) % args.phys_every == 0 or bad:
            pending.append(pool.apply_async(_physics, ((k, P.cpu().numpy()),)))
            while len(pending) > args.max_pending:
                kk, Q, S, Pg = pending.popleft().get()
                phys[kk] = (Q, S, Pg)
        if (k + 1) % args.snap_every == 0:
            snaps.append(P.cpu().numpy().astype(np.float16))
            snap_k.append(k)
        if bad:
            blow = k
            print(f"[{rank}] blew up at step {k} (RMS {np.sqrt((r ** 2).mean(axis=(1, 2)))} vs start "
                  f"{np.sqrt((rms0 ** 2).mean(axis=(1, 2)))})", flush=True)
            break
        if (k + 1) % 100 == 0:
            print(f"[{rank}] step {k + 1}: {time.time() - t0:.0f} s, RMS/start {np.sqrt((r ** 2).mean(axis=(1, 2))) / np.sqrt((rms0 ** 2).mean(axis=(1, 2)))}, "
                  f"{len(pending)} physics pending", flush=True)
    while pending:
        kk, Q, S, Pg = pending.popleft().get()
        phys[kk] = (Q, S, Pg)
    pool.close()
    pool.join()
    ks = np.array(sorted(phys))
    os.makedirs(args.out, exist_ok=True)
    extra = dict(member=member, seed=int(args.seed), kind=kind)
    if _S.get("pflux"):  # particle flux per species of every physics frame (same field solve as Q)
        extra.update(P=np.stack([phys[k][2] for k in ks]), P0=P0)
    if args.store_latent and _S.get("latent"):
        extra["latent"] = np.asarray(_S["latent"], np.float32)  # (steps, dim) rolled state
    fname = f"w{widx}_m{member}.npz" if kind == "lat" else f"w{rank}.npz"
    np.savez(os.path.join(args.out, fname), model=args.model, split=name, offset=off, frame=k_end, t_end=t_end,
             dt=dt, steps=len(rms), blowup=blow, rms=np.stack(rms), zonal=np.stack(zon),
             phys_k=ks, Q=np.stack([phys[k][0] for k in ks]), S=np.stack([phys[k][1] for k in ks]),
             snap_k=np.array(snap_k, int), snaps=np.stack(snaps) if snaps else np.zeros(0, np.float16),
             rms0=rms0, zonal0=zon0, Q0=Q0, S0=S0, **extra)
    print(f"[{rank}] done: {len(rms)} steps in {time.time() - t0:.0f} s -> {fname}; "
          f"mean Q {np.stack([phys[k][0] for k in ks]).mean(0).round(3)}", flush=True)


# ---------------------------------------------------------------- score
def acf_time(x, dt):
    """Integrated autocorrelation time, summed to the first zero crossing."""
    x = np.asarray(x, np.float64)
    x = x[np.isfinite(x)] - np.nanmean(x)
    n = len(x)
    if n < 4 or not np.any(x):
        return np.nan
    f = np.fft.rfft(x, 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:n]
    ac = ac / ac[0]
    cut = int(np.argmax(ac <= 0)) if np.any(ac <= 0) else n
    return dt * (0.5 + ac[1:cut].sum())


def spec_dex(S, ref):
    """mean over k_y of |log10 S - log10 ref| (k_y with ref > 0)."""
    m = ref > 0
    with np.errstate(all="ignore"):
        return float(np.nanmean(np.abs(np.log10(np.maximum(S[..., m], 1e-300)) - np.log10(ref[m])), axis=-1).mean())


def stats(t, Q, S, rms, zon, ref):
    """Statistics of one series vs the truth's (ref: dict of truth statistics)."""
    out = {}
    mQ, sQ = np.nanmean(Q, 0), np.nanstd(Q, 0)
    for j, sp in enumerate(("ion", "el")):
        out[f"Q_err_{sp}"] = float(abs(mQ[j] - ref["Q_mean"][j]) / abs(ref["Q_mean"][j]))
        out[f"Q_bias_{sp}"] = float(mQ[j] / ref["Q_mean"][j])
        out[f"Q_std_ratio_{sp}"] = float(sQ[j] / ref["Q_std"][j])
    out["spec_dex_mean"] = spec_dex(np.nanmean(S, 0), ref["S_mean"])  # time-mean spectrum
    out["spec_dex_inst"] = spec_dex(S, ref["S_mean"])  # each frame vs the truth's time mean
    r = np.sqrt((rms ** 2).mean(axis=(-2, -1)))  # per species
    out["rms_ratio_ion"], out["rms_ratio_el"] = (np.nanmean(r, 0) / ref["rms_mean"]).tolist()
    out["zonal_ratio_ion"], out["zonal_ratio_el"] = (np.nanmean(zon, 0) / ref["zonal_mean"]).tolist()
    return out


def ks_distance(a, b):
    """Two-sample Kolmogorov-Smirnov distance (max |F_a - F_b|) of finite samples a and b."""
    a = np.sort(np.asarray(a, np.float64)[np.isfinite(a)])
    b = np.sort(np.asarray(b, np.float64)[np.isfinite(b)])
    if len(a) == 0 or len(b) == 0:
        return np.nan
    x = np.concatenate([a, b])
    return float(np.max(np.abs(np.searchsorted(a, x, side="right") / len(a) - np.searchsorted(b, x, side="right") / len(b))))


def fcrps_np(x, y):
    """Fair CRPS of members x (..., M) against y (...), numpy twin of stat_losses.fcrps:
    (1/M) sum_m |x_m - y| - (1/(2 M (M-1))) sum_{m != m'} |x_m - x_m'| (the pair sum from the sorted members)."""
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    M = x.shape[-1]
    t1 = np.abs(x - y[..., None]).mean(-1)
    if M == 1:
        return t1
    xs = np.sort(x, axis=-1)
    pair = (xs * (2 * np.arange(M) - M + 1)).sum(-1)  # sum_{i < j} (x_(j) - x_(i))
    return t1 - pair / (M * (M - 1))


def _avg_dicts(ds):
    """Member dicts (same keys, float or list values) -> element-wise nanmean."""
    out = {}
    for k in ds[0]:
        v = [d[k] for d in ds if k in d]
        out[k] = float(np.nanmean(v)) if np.ndim(v[0]) == 0 else np.nanmean(np.asarray(v, np.float64), axis=0).tolist()
    return out


def _series_stats(w, ref, args, tt, split_t, Q_t):
    """One member file -> its statistics (the pre-member keys plus trend, frac_Qi_pos and the late Q mean ratio)."""
    blk = args.block
    dt = float(w["dt"])
    tq = (w["phys_k"] + 1) * dt
    ok = tq > args.burn
    late = tq > tq.max() - args.late if len(tq) else ok
    tr = (np.arange(int(w["steps"])) + 1) * dt
    okr, later = tr > args.burn, tr > tr.max() - args.late
    r = {"split": str(w["split"]), "offset": float(w["offset"]), "t_end": float(w["t_end"]),
         "steps": int(w["steps"]), "blowup": int(w["blowup"]),
         "all": stats(tq[ok], w["Q"][ok], w["S"][ok], w["rms"][okr], w["zonal"][okr], ref),
         "late": stats(tq[late], w["Q"][late], w["S"][late], w["rms"][later], w["zonal"][later], ref),
         "acf_Qi": acf_time(w["Q"][ok, 0], float(tq[1] - tq[0]) if len(tq) > 1 else dt)}
    r["blocks"] = []
    for b in range(int(np.ceil(tq.max() / blk)) if len(tq) else 0):
        m = (tq > b * blk) & (tq <= (b + 1) * blk)
        mr = (tr > b * blk) & (tr <= (b + 1) * blk)
        if m.sum() > 2:
            r["blocks"].append(stats(tq[m], w["Q"][m], w["S"][m], w["rms"][mr], w["zonal"][mr], ref))
    # trend: first 200 units after burn-in over the last 200 units (Q mean, |G| RMS per species)
    T2 = 200.0
    early, earlyr = ok & (tq <= args.burn + T2), okr & (tr <= args.burn + T2)
    late2, late2r = tq > tq.max() - T2, tr > tr.max() - T2
    rs = np.sqrt((w["rms"] ** 2).mean(axis=(-2, -1)))  # per species per step
    with np.errstate(all="ignore"):
        tq_ratio = np.nanmean(w["Q"][early], 0) / np.nanmean(w["Q"][late2], 0) if early.any() and late2.any() else np.full(2, np.nan)
        tr_ratio = np.nanmean(rs[earlyr], 0) / np.nanmean(rs[late2r], 0) if earlyr.any() and late2r.any() else np.full(2, np.nan)
        sQ_late = np.nanstd(w["Q"][late], 0)
        late_ratio = np.nanmean(w["Q"][late], 0) / ref["Q_mean"]
    for j, sp in enumerate(("ion", "el")):
        r[f"trend_Q_{sp}"] = float(tq_ratio[j])
        r[f"trend_rms_{sp}"] = float(tr_ratio[j])
        r[f"Q_std_ratio_late200_{sp}"] = float(sQ_late[j] / ref["Q_std_200"][j])
        r[f"late_Q_ratio_{sp}"] = float(late_ratio[j])
    qi = w["Q"][ok, 0]
    r["frac_Qi_pos"] = float(np.mean(qi > 0)) if len(qi) else np.nan
    r["n_Qi"] = int(len(qi))
    return r


def _matched_truth(w, tt, split_t):
    """Truth frame index for every physics step of the window inside the matched horizon: the truth
    frames of the window's own block after its end frame (55 units at offset 0, 25 at offset 30), matched
    by time. -> (step indices into phys_k, truth indices)."""
    dt = float(w["dt"])
    t_abs = float(w["t_end"]) + (w["phys_k"] + 1) * dt
    j0 = int(np.argmin(np.abs(tt - float(w["t_end"]))))
    j1 = j0
    while j1 + 1 < len(tt) and split_t[j1 + 1] == split_t[j0]:
        j1 += 1
    horizon = tt[j1] + 1e-6
    js = np.clip(np.searchsorted(tt, t_abs), 1, len(tt) - 1)  # nearest truth frame (the spacing is not exactly uniform)
    js = np.where(np.abs(tt[js - 1] - t_abs) <= np.abs(tt[js] - t_abs), js - 1, js)
    sel = (t_abs <= horizon) & (np.abs(tt[js] - t_abs) < 0.25 * dt)
    return np.flatnonzero(sel), js[sel]


def _window_stats(W, ref, args, tt, split_t, Q_t, Q_train):
    """All member files of one (split, offset) window -> the window's record (member statistics averaged)."""
    mem = [_series_stats(w, ref, args, tt, split_t, Q_t) for w in W]
    M = len(W)
    r = {"split": mem[0]["split"], "offset": mem[0]["offset"], "t_end": mem[0]["t_end"],
         "steps": min(m["steps"] for m in mem), "blowup": max(m["blowup"] for m in mem),
         "n_members": M, "members_blown": sum(m["blowup"] >= 0 for m in mem),
         "all": _avg_dicts([m["all"] for m in mem]), "late": _avg_dicts([m["late"] for m in mem]),
         "acf_Qi": float(np.nanmean([m["acf_Qi"] for m in mem]))}
    nb = max(len(m["blocks"]) for m in mem)
    r["blocks"] = [_avg_dicts([m["blocks"][b] for m in mem if len(m["blocks"]) > b]) for b in range(nb)]
    for k in [k for k in mem[0] if k.startswith(("trend_", "Q_std_ratio_late200_"))]:
        r[k] = float(np.nanmean([m[k] for m in mem]))
    for j, sp in enumerate(("ion", "el")):
        r[f"seed_spread_{sp}"] = float(np.std([m[f"late_Q_ratio_{sp}"] for m in mem])) if M >= 2 else np.nan
    n_pos = sum(m["frac_Qi_pos"] * m["n_Qi"] for m in mem if np.isfinite(m["frac_Qi_pos"]))
    n_all = sum(m["n_Qi"] for m in mem)
    r["frac_Qi_pos"] = float(n_pos / n_all) if n_all else np.nan
    pooled = np.concatenate([w["Q"][((w["phys_k"] + 1) * float(w["dt"])) > args.burn, 0] for w in W])
    r["ks_Qi"] = ks_distance(pooled, Q_t[:, 0])
    r["members"] = [{k: m[k] for k in ("blowup", "steps", "acf_Qi", "frac_Qi_pos", "late_Q_ratio_ion", "late_Q_ratio_el")}
                    for m in mem]
    if M >= 2:  # time-matched fair CRPS over the matched horizon, against climatology; rank histogram
        ks = [dict(zip(w["phys_k"].tolist(), range(len(w["phys_k"])))) for w in W]
        common = sorted(set.intersection(*(set(k) for k in ks)))
        w0 = W[0]
        ii, jj = _matched_truth(w0, tt, split_t)
        cs = set(common)
        keep = [(i, j) for i, j in zip(ii, jj) if int(w0["phys_k"][i]) in cs]
        r["n_matched"] = len(keep)
        if keep:
            X = np.stack([np.stack([w["Q"][k[int(w0["phys_k"][i])]] for w, k in zip(W, ks)], -1) for i, _ in keep])  # (n, 2, M)
            Y = Q_t[[j for _, j in keep]]  # (n, 2)
            fin = np.all(np.isfinite(X), axis=(1, 2)) & np.all(np.isfinite(Y), 1)
            X, Y = X[fin], Y[fin]
            r["n_matched"] = int(fin.sum())
            for j, sp in enumerate(("ion", "el")):
                c = float(fcrps_np(X[:, j], Y[:, j]).mean()) if len(X) else np.nan
                cc = float(fcrps_np(np.broadcast_to(Q_train[:, j], (len(Y), len(Q_train))), Y[:, j]).mean()) if len(X) else np.nan
                r[f"crps_{sp}"], r[f"crps_clim_{sp}"], r[f"crps_ratio_{sp}"] = c, cc, c / cc if cc else np.nan
                rank = (X[:, j] < Y[:, j, None]).sum(-1)  # members below the truth: 0..M
                r[f"rank_hist_{sp}"] = np.bincount(rank, minlength=M + 1).tolist()
        # ensemble collapse: members of one start after 100 units should look like independent draws
        late = [k for k in common if (k + 1) * float(w0["dt"]) > 100.0]
        if len(late) >= 10:
            Xl = np.stack([np.stack([w["Q"][k[kk]] for kk in late]) for w, k in zip(W, ks)])  # (M, n, 2)
            for j, sp in enumerate(("ion", "el")):
                x = Xl[:, :, j]
                fin = np.all(np.isfinite(x), 0)
                x = x[:, fin]
                if x.shape[1] >= 10:
                    C = np.corrcoef(x)
                    r[f"member_corr_{sp}"] = float(C[np.triu_indices(M, 1)].mean())
                    r[f"member_spread_{sp}"] = float(x.std(0, ddof=1).mean() / ref["Q_std"][j])
    return r


def score(args):
    import warnings

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    warnings.filterwarnings("ignore", message="Mean of empty slice")  # nanmean of an all-nan member statistic

    T = np.load(os.path.join(args.truth, "truth.npz"))
    tt, dtt = T["t"], float(T["t"][1] - T["t"][0])
    split_t = np.asarray(T["split"]).astype(str)
    rms_t = np.sqrt((T["rms"] ** 2).mean(axis=(2, 3)))
    n200 = max(2, int(round(200.0 / dtt)))  # the truth's own 200-unit sliding-window std of Q
    Q_std_200 = np.mean([T["Q"][i : i + n200].std(0) for i in range(0, len(tt) - n200 + 1)], axis=0) if len(tt) > n200 \
        else T["Q"].std(0)
    ref = dict(Q_mean=T["Q"].mean(0), Q_std=T["Q"].std(0), S_mean=T["S"].mean(0), rms_mean=rms_t.mean(0),
               zonal_mean=T["zonal"].mean(0), Q_std_200=Q_std_200)
    Q_train = T["Q"][split_t == "train"] if np.any(split_t == "train") else T["Q"]
    blk = args.block
    nb = int((tt[-1] - tt[0]) // blk)
    tb = [(tt >= tt[0] + b * blk) & (tt < tt[0] + (b + 1) * blk) for b in range(nb)]
    truth = {"t": [float(tt[0]), float(tt[-1])], "Q_mean": ref["Q_mean"].tolist(), "Q_std": ref["Q_std"].tolist(),
             "acf_Qi": acf_time(T["Q"][:, 0], dtt), "acf_Qe": acf_time(T["Q"][:, 1], dtt),
             "block_Q_mean_spread": np.std([T["Q"][m].mean(0) for m in tb], axis=0).tolist(),
             "block_Q_std_mean": np.mean([T["Q"][m].std(0) for m in tb], axis=0).tolist(),
             "Q_std_200": Q_std_200.tolist(), "frac_Qi_pos": float(np.mean(T["Q"][:, 0] > 0)),
             "n_train_frames": int(len(Q_train)),
             "self": stats(tt, T["Q"], T["S"], T["rms"], T["zonal"], ref)}
    print(f"truth: t {tt[0]:.1f}-{tt[-1]:.1f} ({len(tt)} frames); Q mean {np.round(ref['Q_mean'], 3)}, "
          f"std {np.round(ref['Q_std'], 3)} (200-unit windows {np.round(Q_std_200, 3)}); ACF time Q_i {truth['acf_Qi']:.1f}, "
          f"Q_e {truth['acf_Qe']:.1f}; spread of {blk:g}-unit block means {np.round(truth['block_Q_mean_spread'], 3)}; "
          f"frame spectrum vs time mean {truth['self']['spec_dex_inst']:.3f} dex; frac(Q_i > 0) {truth['frac_Qi_pos']:.3f}; "
          f"{len(Q_train)} train frames for the climatological CRPS")
    rows, allres = [], {"truth": truth}
    fig, ax = plt.subplots(len(args.dirs), 3, figsize=(15, 3.2 * len(args.dirs)), squeeze=False)
    for i, d in enumerate(args.dirs):
        groups = {}  # (split, offset) -> member files, in file order
        for f in sorted(glob.glob(os.path.join(d, "w*.npz"))):
            w = np.load(f)
            groups.setdefault((str(w["split"]), float(w["offset"])), []).append(w)
        if not groups:
            print(f"{d}: no windows")
            continue
        res = {"windows": []}
        a = ax[i]
        for key, W in groups.items():
            res["windows"].append(_window_stats(W, ref, args, tt, split_t, T["Q"], Q_train))
            for w in W:
                dt = float(w["dt"])
                tq = (w["phys_k"] + 1) * dt
                tr = (np.arange(int(w["steps"])) + 1) * dt
                al = 1.0 if len(W) == 1 else 0.6
                for j in range(2):
                    a[j].plot(tq, w["Q"][:, j], lw=0.8, alpha=al)
                a[2].plot(tr, np.sqrt((w["rms"] ** 2).mean(axis=(2, 3)))[:, 0] / ref["rms_mean"][0], lw=0.8, alpha=al)
        win = res["windows"]
        for key in ("all", "late"):
            res[key] = {k: float(np.nanmean([r[key][k] for r in win])) for k in win[0][key]}
        res["acf_Qi"] = float(np.nanmean([r["acf_Qi"] for r in win]))
        res["blowups"] = sum(r["members_blown"] for r in win)
        res["steps"] = min(r["steps"] for r in win)
        res["n_members"] = max(r["n_members"] for r in win)
        for k in [k for k in win[0] if k.startswith(("trend_", "Q_std_ratio_late200_", "seed_spread_", "crps_", "member_"))] + \
                ["ks_Qi", "frac_Qi_pos"]:
            res[k] = float(np.nanmean([r[k] for r in win if k in r]))
        for sp in ("ion", "el"):
            hs = [r[f"rank_hist_{sp}"] for r in win if f"rank_hist_{sp}" in r]
            if hs:
                res[f"rank_hist_{sp}"] = np.sum([np.asarray(h) for h in hs if len(h) == len(hs[0])], axis=0).tolist()
        if any("n_matched" in r for r in win):
            res["n_matched"] = int(sum(r.get("n_matched", 0) for r in win))
        allres[d] = res
        name = os.path.basename(d.rstrip("/"))
        for j, sp in enumerate(("Q_i", "Q_e")):
            a = ax[i][j]
            a.axhline(ref["Q_mean"][j], color="k", lw=1)
            a.axhspan(ref["Q_mean"][j] - ref["Q_std"][j], ref["Q_mean"][j] + ref["Q_std"][j], color="k", alpha=0.12)
            a.set_title(f"{name}: {sp}" + (f" ({res['n_members']} members)" if res["n_members"] > 1 else ""), fontsize=9)
            a.set_xlabel("time after start")
        ax[i][2].axhline(1, color="k", lw=1)
        ax[i][2].set_yscale("log")
        ax[i][2].set_title(f"{name}: ion |G| RMS / truth mean", fontsize=9)
        A, L = res["all"], res["late"]
        fmt = lambda v, f: ("-" if not np.isfinite(v) else format(v, f)).rjust(len(format(0.0, f)))  # noqa: E731
        rows.append(f"{name[:44]:44s} {len(win)} {res['n_members']} {res['blowups']} {res['steps']:5d} | "
                    f"{A['Q_err_ion'] * 100:5.0f}%/{A['Q_err_el'] * 100:5.0f}% {A['Q_std_ratio_ion']:5.2f}/{A['Q_std_ratio_el']:5.2f} "
                    f"{res['acf_Qi']:5.1f} {A['spec_dex_mean']:5.2f} {A['rms_ratio_ion']:5.2f} {A['zonal_ratio_ion']:5.2f} | "
                    f"{L['Q_err_ion'] * 100:5.0f}%/{L['Q_err_el'] * 100:5.0f}% {L['Q_std_ratio_ion']:5.2f}/{L['Q_std_ratio_el']:5.2f} "
                    f"{L['spec_dex_mean']:5.2f} {L['rms_ratio_ion']:5.2f} | "
                    f"{fmt(res['frac_Qi_pos'], '4.2f')} {fmt(res['trend_Q_ion'], '4.2f')}/{fmt(res['trend_rms_ion'], '4.2f')} "
                    f"{fmt(res['seed_spread_ion'], '5.3f')} {fmt(res['ks_Qi'], '4.2f')} "
                    f"{fmt(res.get('crps_ratio_ion', np.nan), '4.2f')}/{fmt(res.get('crps_ratio_el', np.nan), '4.2f')} "
                    f"{fmt(res.get('member_corr_ion', np.nan), '5.2f')}/{fmt(res.get('member_spread_ion', np.nan), '4.2f')}")
    print(f"{'rollout':44s} W M B steps | after {args.burn:g}: Q err ion/el, std ratio ion/el, ACF Q_i "
          f"(truth {truth['acf_Qi']:.1f}), spec dex, RMS ratio ion, zonal ratio ion | last {args.late:g}: Q err, std ratio, "
          f"spec dex, RMS ratio | frac(Q_i>0), trend Q_i/RMS_i, seed spread Q_i, KS Q_i, CRPS/clim ion/el, "
          f"member corr/spread Q_i (after 100 units)")
    print("\n".join(rows))
    fig.tight_layout()
    out = args.out or args.dirs[0]
    fig.savefig(os.path.join(out, "score.png"), dpi=110)
    json.dump(allres, open(os.path.join(out, "score.json"), "w"), indent=1, default=float)
    print(f"wrote {out}/score.json, score.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("truth", "roll", "score"))
    ap.add_argument("--preset", default="config/data-ONE.yaml")
    ap.add_argument("--out")
    ap.add_argument("--workers", type=int, default=12, help="CPU processes for the field solves (per rank)")
    ap.add_argument("--model", help="gx:<autoencoder run dir> or lat:<dir>[:<ckpt.pt>]")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--ae", help="lat: the frozen bottleneck AE run dir (encoder, bottleneck and frozen decoder)")
    ap.add_argument("--dec", default="frozen", help="lat: 'frozen' (the AE's decoder) or a decoder.pt with a noise head")
    ap.add_argument("--members", type=int, default=1, help="lat: stochastic members per start window (one per rank)")
    ap.add_argument("--seed", type=int, default=0, help="lat: added to the per-(window, member) generator seed")
    ap.add_argument("--xi-rho", type=float, default=0.0, help="lat: AR(1) coefficient of the decoder noise across steps")
    ap.add_argument("--store-latent", action="store_true", help="lat: save the rolled state (steps, dim) as 'latent'")
    ap.add_argument("--ls-center", help="lat: states.npz of a multi-run prep (l_bar_run, run_path): center the log scale of the rolled run as that prep did")
    ap.add_argument("--ls-truth", help="lat: truth.npz of the rolled run (long_rollout truth): when --ls-center has no "
                                       "l_bar_run row for it, center its log scale on the mean log per-species RMS of its train frames")
    ap.add_argument("--ls-window", type=float, default=None, help="lat: level from the run's own history: l_bar from its truth "
                    "frames in the WIDTH units ending at the start frame (needs --ls-truth; applied after --ls-center)")
    ap.add_argument("--save-init", help="lat: save the start state's PCA coordinates (c of both start frames) to this npz and exit (no roll)")
    ap.add_argument("--init-c", default="own", help="lat: initial PCA coordinates c: own | mean (0, the training mean) | file:<npz of --save-init>")
    ap.add_argument("--pflux", action="store_true", help="roll: also record the particle flux per species of every physics frame (keys P, P0)")
    ap.add_argument("--check-latent", help="lat: npz with a stored latent series (probe run_XX.npz or states.npz) to "
                                           "compare the start frame's encoding with")
    ap.add_argument("--check-tol", type=float, default=1e-3, help="lat: relative tolerance of --check-latent")
    ap.add_argument("--splits", default="test,val", help="blocks to start in")
    ap.add_argument("--offsets", type=float, nargs="+", default=[0.0, 30.0], help="time units into each block")
    ap.add_argument("--min-start-frame", type=int, default=None, help="roll --start-times: earliest start frame (default PAD = 10; 1 for the latent step's stage-1 starts)")
    ap.add_argument("--start-times", type=float, nargs="*", default=None, help="roll: explicit start times instead of the split / offset rule (one window each; files say split 't', offset = the time)")
    ap.add_argument("--blowup-ref", default=None, help="roll: truth.npz whose 99th-percentile per-species RMS (x --blowup) is the blow-up limit, instead of the start frame's RMS")
    ap.add_argument("--dt-step", type=float, default=None, help="roll: time units per model step when it is not the preset's frame spacing")
    ap.add_argument("--phys-every", type=int, default=2)
    ap.add_argument("--snap-every", type=int, default=100)
    ap.add_argument("--max-pending", type=int, default=24)
    ap.add_argument("--blowup", type=float, default=100.0)
    ap.add_argument("--max-frames", type=int, help="truth: only the first N frames of each run (testing)")
    ap.add_argument("--truth", help="score: directory with truth.npz")
    ap.add_argument("--burn", type=float, default=25.0, help="score: time units skipped at the start")
    ap.add_argument("--late", type=float, default=200.0, help="score: length of the late window (time units)")
    ap.add_argument("--block", type=float, default=50.0, help="score: block length for drift (time units)")
    ap.add_argument("dirs", nargs="*", help="score: rollout directories")
    args = ap.parse_args()
    {"truth": truth, "roll": roll, "score": score}[args.stage](args)


if __name__ == "__main__":
    main()
