"""Generative decoder on the frozen fluxfix2 bottleneck latent (PROB-PLAN.md 2.3-2.5, experiment E1).

    G_hat(u, ls, xi) = PatchDecode3D(VelocityEncoder(expand(u, geo, xi))),   xi ~ N(0, I_n_xi)

in per-species unit-RMS units; the physical frame is G_hat * exp(ls) per species. `expand` is the
AE's LatentBottleneck.expand with the noise head (add_noise_head) adding xi_head(xi) to the 8 memory
tokens. The encoder and `compress` stay frozen, so u = compress(encode(frame)) is the probe's latent
(latent_probe/aebn-bn256-cb-fluxfix2/run_01.npz L) bit for bit; trainable are
bottleneck.{from_u, geo, token_queries, attn_out, norm_mem, mlp_out, blocks, xi_head},
velocity_encoder and decoder (~32.8M parameters).

Loss per true frame (M samples, PROB-PLAN.md 2.5; every physics term SIGNED, fair scores):
    L_dec = ES_frame + w_Q CRPS_Q + w_S ES_S + w_amp L_amp
    ES_frame  fair energy score per (species, m, l, k_y) slice, L2 over (theta, kx, re/im), weighted by
              the AE's ml_weight x species_weight                         (stat_losses.slice_es)
    CRPS_Q    sum_sp fCRPS(Q_sp(G_hat_m e^ls) / sigma_Q,sp ; Q_sp^true / sigma_Q,sp), sigma_Q = (1.389, 0.1635)
    ES_S      fES(log10 S(G_hat_m e^ls) ; log10 S^true) / sqrt(42)        (42 k_y bins, k_y = 0 included)
    L_amp     mean_{m,sp} (log rms_sp(G_hat_m))^2                           (ls alone carries amplitude)
Q, S of the samples through the AE's own float64 field solve (stat_losses.physics_of, differentiable),
of the true frame the same (no gradient). --det: M = 1, no noise head (the deterministic control; the
scores reduce to the weighted L2 frame error, |dQ|/sigma_Q and ||d log S||/sqrt(42)).

Stages
  fit      Lightning DDP, fp32, config/data-ONE.yaml without DDStore (Tin 1, target_gap 0,
           rollout_steps 1: each item is one frame normalized by its own per-species RMS, exactly as
           the probe; ONE's own block split from the data module). EMA weights, val every --val-every
           epochs on the val block, last.ckpt resume, decoder.pt export (PROB-PLAN.md 2.7 contract),
           --max-minutes wall budget.
  oracle   decode the TRUE latent trajectory (u, ls of every frame) with M xi draws (i.i.d. or AR(1)
           with --xi-rho), physics via the GyroSwin PhysOps einsums, long_rollout.stats-style
           statistics vs long_rollout/one-truth/truth.npz over all frames and the test block,
           frac(Q_i > 0), ACF time of each member's Q_i(t), fair CRPS of Q over the climatological
           CRPS. --decoder untouched = the frozen fluxfix2 decoder (reference row). -> oracle*.json
  check    u of a few data-module frames vs the probe latents (rel 1e-3) on the running device.

Usage (see job-stoch-decoder.sh (not included in this repository))
  srun -n 32 python -m stellargx.stoch_decoder fit --ae logs/gx-vit/<fluxfix2> --out stoch_decoder/stoch [--det]
  python -m stellargx.stoch_decoder oracle --decoder stoch_decoder/stoch/decoder.pt --members 4 [--xi-rho 0.9] [--pca16]
  python -m stellargx.stoch_decoder oracle --decoder untouched --limit 3 --members 2 --cpu
"""

import argparse
import json
import math
import os
import sys
import time

_T_START = time.time()  # process start: the wall budget's second clock (Checkpointing)

HERE = os.path.dirname(os.path.abspath(__file__))
import lightning as L  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402


from stellargx.stat_losses import (_SIGMA_Q, PhysOpsSorted, fcrps, fes, frame_rms, physics_of, repeat_meta,  # noqa: E402
                         slice_es, zonal_share)

AE_DEFAULT = os.environ.get("AE_RUN")  # the release run dir (reproduce/slurm/release.sh <R>); no built-in default (-ae2 2026-10-22)
PROBE_DEFAULT = "latent_probe/aebn-bn256-cb-fluxfix2/run_01.npz"
TRUTH_DEFAULT = "long_rollout/one-truth/truth.npz"
PHYSOPS_DEFAULT = "gyroswin/one/physops.npz"
STATE_DEFAULT = "latent_step/one-state/states.npz"
PCA_DEFAULT = "latent_step/one-state/pca.pt"
# trainable prefixes inside LitGXViT.model (PROB-PLAN.md 2.3); everything else of the AE is frozen
TRAIN_PREFIXES = ("bottleneck.from_u.", "bottleneck.geo.", "bottleneck.token_queries", "bottleneck.attn_out.",
                  "bottleneck.norm_mem.", "bottleneck.mlp_out.", "bottleneck.blocks.", "bottleneck.xi_head.",
                  "velocity_encoder.", "decoder.")
EXPORT_MODULES = ("bottleneck.", "velocity_encoder.", "decoder.")


def _rank0():
    return int(os.environ.get("SLURM_PROCID", os.environ.get("RANK", 0))) == 0


# ---------------------------------------------------------------- AE, geometry, data
def load_ae(ae_dir, device="cpu", ckpt_file="last.ckpt"):
    """The frozen bottleneck AE (strict load of its own checkpoint), eval, no gradients."""
    from stellargx.compute_pca_basis import _load_model_only
    lit = _load_model_only(ae_dir, torch.device(device), ckpt_file)
    if lit.model.bottleneck is None:
        raise SystemExit(f"{ae_dir} has no latent bottleneck (bottleneck_dim = 0)")
    lit.eval()
    for p in lit.parameters():
        p.requires_grad_(False)
    return lit


def one_data_config(preset="config/data-ONE.yaml", **over):
    dc = dict(yaml.safe_load(open("config/config.yaml"))["data"])
    dc.update(yaml.safe_load(open(preset))["data"])
    dc.update(use_ddstore=False, num_workers=4, Tin=1, target_gap=0, rollout_steps=1, batch_size=1)
    dc.update(over)
    return dc


def ae_data_module(ae_dir, preset=None, runs_from_preset=False, **over):
    """The AE's OWN data module (its config.yaml data section: the 16 C3XS runs, geometry z-scored across them as at
    the AE's training, so meta['geo'] per frame matches the probe latents), no DDStore, one frame per item; a preset
    may override frame_stride / split settings. Used by fit --multi-run (the 16-run decoder, PROB-PLAN E3)."""
    from stellargx.gx_vit import GXDataModule
    dc = dict(yaml.safe_load(open(os.path.join(ae_dir, "config.yaml")))["data"])
    if preset:
        pd = yaml.safe_load(open(preset))["data"]
        dc.update({k: pd[k] for k in ("frame_stride", "split_by", "block_len", "max_drift", "stages_csv", "t_range", "norm_min_scale") if k in pd})
        if pd.get("t_range"):  # a full-run preset (STAGES-PLAN): every stage, no stage table and no drift filter
            dc["stages_csv"], dc["max_drift"] = None, None
        if runs_from_preset:  # the preset's runs instead of the AE's (step 3, 2026-10-11): their geometry must be
            # z-scored with the AE's statistics (data.geo_norm, reproduce/pipeline/geo_norm.py), not over the preset's own runs
            if not pd.get("geo_norm"):
                raise SystemExit(f"{preset} changes the run set: it must set data.geo_norm (the AE's geometry statistics)")
            dc.update({k: pd[k] for k in ("expdir_glob_patterns", "restart_glob", "geom_glob", "geo_norm") if k in pd})
            # an AES checkpoint's config carries the stage-aware sampling keys and a fixed manifest_path of its training set
            # (which the loader would reuse unchecked): the preset's run set defines both (AES, 2026-10-21)
            dc["stage_stride_bounds"] = pd.get("stage_stride_bounds")
            dc["manifest_path"] = pd.get("manifest_path")
    dc.update(use_ddstore=False, num_workers=4, Tin=1, target_gap=0, rollout_steps=1, batch_size=1)
    dc.update(over)
    return GXDataModule(**dc)


def one_data_module(preset="config/data-ONE.yaml", **over):
    """config/config.yaml + the ONE preset, no DDStore, one frame per item normalized by its own
    per-species RMS (as the probe); ONE's own block split comes from the data module."""
    from stellargx.gx_vit import GXDataModule
    return GXDataModule(**one_data_config(preset, **over))


def ae_geo_for(ae_dir, run_path, raw=None):
    """The AE's geometry vector of one run: meta['geo'] is z-scored across the runs of the data module
    that produced it, so the ONE-only module gives zeros and the AE's own (16-run) module must be built
    (as stellargx/latent_hnode.py geo_of does) for u to match the probe latents. A run outside the AE's runs
    (2026-10-11, held-out test) needs its raw 12-vector `raw` (meta['geo_raw'] of any module that holds the run,
    distdataset.compute_geo_features), which is z-scored with the AE module's own mean / std: the same lines as
    distdataset.attach_geo_conditioning, which stores those statistics nowhere else (long_rollout.ae_geo does the same)."""
    from stellargx.gx_vit import GXDataModule
    from stellargx.distdataset import load_geo_norm
    dc = dict(yaml.safe_load(open(os.path.join(ae_dir, "config.yaml")))["data"])
    dc.update(use_ddstore=False, num_workers=0)
    dm = GXDataModule(**dc)
    dm.prepare_data()
    dm.setup("fit")
    ds = dm.train_ds.dataset
    hits = [np.asarray(m["geo"], np.float32) for m in ds.meta_list if os.path.normpath(m["path"]) == os.path.normpath(run_path)]
    if len(hits) == 1:
        return hits[0]
    if len(hits) > 1 or raw is None:
        raise RuntimeError(f"run {run_path} matched {len(hits)} entries of the AE's data module"
                           + ("" if hits else " (pass raw=meta['geo_raw'] for a run outside the AE's runs)"))
    r_ae = np.stack([np.asarray(m["geo_raw"], np.float64) for m in ds.meta_list], axis=0)
    gn = load_geo_norm(dc["geo_norm"]) if dc.get("geo_norm") else None
    if gn is not None:  # the AE was trained with fixed statistics (data.geo_norm): its in-sample runs' meta['geo'] use them, so must
        mean, std = np.asarray(gn["mean"], np.float64), np.asarray(gn["std"], np.float64)  # a run outside (-ae2 2026-10-22 step 0)
    else:
        mean, std = r_ae.mean(axis=0), r_ae.std(axis=0)
        std = np.where(std < 1e-8, 1.0, std)
    g = (np.asarray(raw, np.float64) - mean) / std
    z_ae = (r_ae - mean) / std
    print(f"  geo: {os.path.basename(run_path)} is not one of {ae_dir}'s {len(ds.meta_list)} runs; z-scored with "
          f"{'data.geo_norm ' + str(dc['geo_norm']) if gn is not None else 'their statistics'}: "
          f"{np.round(g, 3).tolist()}; outside those runs' range in dims {np.flatnonzero((g < z_ae.min(0)) | (g > z_ae.max(0))).tolist()}",
          flush=True)
    return g.astype(np.float32)


def preset_geo_raw(preset, run_path):
    """meta['geo_raw'] of run_path from the preset's data module (its single run's z-scored 'geo' is zeros, its raw vector
    is exact): the input of ae_geo_for(raw=) for a run outside the AE's runs."""
    dm = one_data_module(preset, num_workers=0)
    dm.prepare_data()
    dm.setup("fit")
    for m in dm.train_ds.dataset.meta_list:
        if os.path.normpath(m["path"]) == os.path.normpath(run_path):
            return np.asarray(m["geo_raw"], np.float64)
    raise RuntimeError(f"{run_path} is not a run of {preset}")


def grid_crop(model):
    """(grid_shape, crop_shape) that decode() needs for a whole frame (stellargx/latent_hnode.py 259-262)."""
    crop = (int(model.ntheta), int(model.kx), int(model.ky))
    grid = tuple(math.ceil(n / p) for n, p in zip(crop, model.patch_embed.patch_size))
    return grid, crop


KS_BANDS = ([0, 1, 2, 4, 8, 16, 99], [0, 1, 3, 6, 12, 24, 99])  # |k_x| / k_y index band edges [lo, hi) of --w-ks (log-spaced)
_KS_MAT = {}


def ks_log_energy(G):
    """G (N, Nsp, Nm, Nl, th, kx sorted, ky, 2) -> log10 energy (N, Nsp, Nm, Nl, nbx * nby) summed over theta and the (|k_x|, k_y)
    bands of KS_BANDS (an empty band -> -12)."""
    nkx, nky = G.shape[-3], G.shape[-2]
    key = (nkx, nky, str(G.device))
    if key not in _KS_MAT:
        kxa = (torch.arange(nkx) - nkx // 2).abs()
        ky = torch.arange(nky)
        bx = torch.stack([(kxa >= lo) & (kxa < hi) for lo, hi in zip(KS_BANDS[0][:-1], KS_BANDS[0][1:])], 1).float()
        by = torch.stack([(ky >= lo) & (ky < hi) for lo, hi in zip(KS_BANDS[1][:-1], KS_BANDS[1][1:])], 1).float()
        _KS_MAT[key] = (bx.to(G.device), by.to(G.device))
    bx, by = _KS_MAT[key]
    e = G.float().square().sum(-1).sum(4)  # (N, Nsp, Nm, Nl, kx, ky)
    e = torch.einsum("nsmlxy,xa,yb->nsmlab", e, bx, by)
    return e.clamp_min(1e-12).log10().flatten(-2)


def decode_latent(model, u, geo, xi=None, sigma=None):
    """u (B, dim), geo (B, n_geo) or None, xi (B, n_xi) or None, sigma (B,) noise level of u (passed to a diffusion-forcing
    bottleneck only; a plain bottleneck decodes a noisy u blind) -> normalized frame (B, Nsp, Nm, Nl, th, kx, ky, 2)."""
    grid, crop = grid_crop(model)
    bn = model.bottleneck
    kw = {"sigma": sigma} if (sigma is not None and getattr(bn, "sigma_embed", None) is not None) else {}
    out, _ = model.decode(bn.expand(u, geo if bn.geo is not None else None, xi=xi, **kw), grid, crop)
    return out


def trainable_names(model):
    return [n for n, _ in model.named_parameters() if n.startswith(TRAIN_PREFIXES)]


def _run_key(path):
    """<ref dir>/<run> of a run path (the key of config/stages/bounds-c3-all.json's 'run' field)."""
    return "/".join(str(path).rstrip("/").split("/")[-2:])


def export_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k.startswith(EXPORT_MODULES)}


def save_decoder(path, model, n_xi, ae_dir, epoch, ema, ema_params=None, extra=None):
    """decoder.pt (PROB-PLAN.md 2.7): state of model.bottleneck / velocity_encoder / decoder (keys as in
    LitGXViT.model), n_xi, ae_dir, epoch, ema. ema_params {name: tensor} replaces the trainable entries."""
    state = export_state(model)
    if ema_params:
        for k, v in ema_params.items():
            state[k] = v.detach().cpu().clone()
    torch.save({"state": state, "n_xi": int(n_xi), "ae_dir": str(ae_dir), "epoch": int(epoch), "ema": bool(ema),
                **(extra or {})}, path)


def load_stoch_decoder(path, device="cpu", ae_dir=None):
    """decoder.pt -> (LitGXViT with the fine-tuned decoder [+ noise head], checkpoint dict)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    lit = load_ae(ae_dir or ck["ae_dir"], device)
    if ck.get("n_xi", 0) > 0:
        lit.model.bottleneck.add_noise_head(ck["n_xi"])
    r = lit.model.load_state_dict(ck["state"], strict=False)
    bad = [k for k in r.missing_keys if k.startswith(EXPORT_MODULES)]
    if r.unexpected_keys or bad:
        raise RuntimeError(f"{path}: unexpected {r.unexpected_keys}, missing decoder keys {bad}")
    lit.eval()
    for p in lit.parameters():
        p.requires_grad_(False)
    return lit.to(device), ck


# ---------------------------------------------------------------- Lightning module
class LitStochDecoder(L.LightningModule):
    def __init__(self, ae_dir=AE_DEFAULT, n_xi=64, M=4, w_Q=1.0, w_S=1.0, w_amp=1.0, lr=1e-4, ema=0.999,
                 shift_aug=True, det=False, epochs=200, preset="config/data-ONE.yaml", run_path=None,
                 es_rel=False, s_lowk=1.0, ema_warmup=10, w_zon=0.0, multi_run=False, pair_rho=0.0, w_dq=0.0,
                 w_pre=0.0, bounds="config/stages/bounds-c3-all.json", q_floor=0.0, gan="", w_gan=0.1, lr_d=1e-4, d_ch=32,
                 vit_layers="0,1,3", w_mom=0.0, d_norm="frame", w_ks=0.0):
        super().__init__()
        self.save_hyperparameters()
        self._ss_start = None
        if float(w_pre) > 0:  # STAGES-PLAN stages 1-4 (2026-10-15): frames before the run's stage-4 start weighted w_pre in the loss
            import json
            bd = json.load(open(bounds))
            # keyed by <ref dir>/<run>: run names repeat across the reference geometries (a basename key gave every tier run outside
            # ref 21 a ref-21 run's stage-4 start, 2026-10-24); runs that never reach stage 4 have no ss_start (all frames pre-stage-4)
            self._ss_start = {_run_key(v["run"]): (float(v["ss_start"]) if v.get("ss_start") is not None else float("inf"))
                              for v in bd.values() if v.get("run")}
            if _rank0():
                print(f"pre-stage-4 frames (t < ss_start of {len(self._ss_start)} runs in {bounds}) weighted {float(w_pre)} in the loss", flush=True)
        self.ae = load_ae(ae_dir)
        m = self.ae.model
        if not det:
            m.bottleneck.add_noise_head(n_xi)
        for n, p in m.named_parameters():
            p.requires_grad_(n.startswith(TRAIN_PREFIXES))
        n_tr = sum(p.numel() for p in self.ae.parameters() if p.requires_grad)
        n_fr = sum(p.numel() for p in self.ae.parameters() if not p.requires_grad)
        if _rank0():
            groups = {}
            for n, p in m.named_parameters():
                if p.requires_grad:
                    g = n.split(".")[0] if not n.startswith("bottleneck.") else ".".join(n.split(".")[:2])
                    groups[g] = groups.get(g, 0) + p.numel()
            print(f"LitStochDecoder: trainable {n_tr / 1e6:.2f}M, frozen {n_fr / 1e6:.2f}M parameters; "
                  f"trainable groups {', '.join(f'{k} {v / 1e6:.2f}M' for k, v in groups.items())}", flush=True)
        if multi_run:  # every batch carries its frame's own geometry (meta['geo']); no fixed vector
            self.register_buffer("geo_vec", torch.zeros(int(getattr(m.bottleneck.geo, "in_features", 12)) if m.bottleneck.geo is not None else 1))
        else:
            if run_path is None:
                dm = one_data_module(preset, num_workers=0)
                dm.prepare_data()
                dm.setup("fit")
                run_path = dm.train_ds.dataset.meta_list[0]["path"]
                self.hparams.run_path = run_path
            self.register_buffer("geo_vec", torch.as_tensor(ae_geo_for(ae_dir, run_path)))
        self.register_buffer("sigma_Q", torch.tensor(_SIGMA_Q, dtype=torch.float32))
        self.Nl = int(self.ae.hparams.Nl)
        self._ema = {n: p.detach().clone() for n, p in m.named_parameters() if p.requires_grad} if ema > 0 else None
        self._t_steps = []
        # --gan cnn | vit (2026-11-06): the discriminator lives OUTSIDE the module's parameters (object.__setattr__), so Lightning's DDP
        # and optimizer see only the decoder; its own Adam steps inside training_step on detached fakes, with its gradients
        # all-reduced by hand (stellargx/gan_disc.py)
        object.__setattr__(self, "_disc", None)
        object.__setattr__(self, "_dopt", None)
        object.__setattr__(self, "_disc_ck", None)
        if gan:
            from stellargx.gan_disc import make_disc
            D = make_disc(gan, m, ch=int(d_ch), layers=tuple(int(i) for i in str(vit_layers).split(",")), norm=d_norm)
            for p in D.parameters():
                p.requires_grad_(False)
            object.__setattr__(self, "_disc", D)
            if _rank0():
                print(f"--gan {gan}: discriminator {sum(p.numel() for p in D.parameters()) / 1e6:.2f}M parameters, w_gan {w_gan}, "
                      f"lr_d {lr_d}", flush=True)

    # -- state: only the decoder side + own buffers go into Lightning checkpoints
    def state_dict(self, *a, **k):
        sd = super().state_dict(*a, **k)
        return {n: v for n, v in sd.items() if not n.startswith("ae.") or n.startswith(tuple("ae.model." + p for p in EXPORT_MODULES))}

    def load_state_dict(self, sd, strict=True, **k):
        return super().load_state_dict(sd, strict=False, **k)

    def on_save_checkpoint(self, checkpoint):
        if self._ema is not None:
            checkpoint["ema"] = {n: v.cpu() for n, v in self._ema.items()}
        if self._disc is not None:
            checkpoint["disc"] = {k: v.cpu() for k, v in self._disc.state_dict().items()}
            checkpoint["disc_opt"] = self._dopt.state_dict()

    def on_load_checkpoint(self, checkpoint):
        if self._ema is not None and "ema" in checkpoint:
            self._ema = {n: v.clone() for n, v in checkpoint["ema"].items()}
        if self._disc is not None and "disc" in checkpoint:  # restored before on_fit_start, which loads it on the device
            object.__setattr__(self, "_disc_ck", (checkpoint["disc"], checkpoint.get("disc_opt")))

    def on_fit_start(self):
        if self._ema is not None:
            self._ema = {n: v.to(self.device) for n, v in self._ema.items()}
        if self._disc is not None:
            D = self._disc.to(self.device)
            if self._disc_ck is not None:
                D.load_state_dict(self._disc_ck[0])
            import torch.distributed as dist
            if dist.is_available() and dist.is_initialized():  # every rank starts from rank 0's discriminator
                for t in list(D.parameters()) + list(D.buffers()):
                    dist.broadcast(t.data, 0)
            object.__setattr__(self, "_dopt", torch.optim.Adam(D.parameters(), lr=float(self.hparams.lr_d), betas=(0.9, 0.99)))
            if self._disc_ck is not None and self._disc_ck[1] is not None:
                self._dopt.load_state_dict(self._disc_ck[1])
            if self.global_rank == 0:
                print(f"--gan: discriminator on {self.device}{' (resumed)' if self._disc_ck is not None else ''}", flush=True)

    def _gan_term(self, G, out, u, uM, train):
        """Adversarial term of one frame (--gan): a discriminator step on the detached samples (train only), then the generator's
        RaGAN loss through the (now fixed) discriminator. G (B, ...) true, out (M B, ...) samples (index m B + b), u (B, dim), uM (M B, dim)."""
        from stellargx.gan_disc import ragan_losses
        D, m = self._disc, self.ae.model
        M = out.shape[0] // G.shape[0]
        D.train(train)  # eval in validation: no spectral-norm power iteration under inference mode
        with torch.no_grad():
            fr, sc = D.prepare(m, G, None)
        scf = sc.repeat(M, 1, 1, 1, 1) if sc is not None else None
        st = {}
        if train:
            with torch.no_grad():
                ff, _ = D.prepare(m, out.detach(), None)
            params = list(D.parameters())
            for p in params:
                p.requires_grad_(True)
            with torch.enable_grad():
                d_r, d_f = D.logits(fr, sc, u), D.logits(ff, scf, uM)
                ld, _ = ragan_losses(d_r, d_f)
                grads = torch.autograd.grad(ld, params)
            import torch.distributed as dist
            if dist.is_available() and dist.is_initialized():
                flat = torch.cat([g.reshape(-1) for g in grads])
                dist.all_reduce(flat)
                flat /= dist.get_world_size()
                grads = torch.split(flat, [g.numel() for g in grads])
            for p, g in zip(params, grads):
                p.grad = g.view_as(p)
                p.requires_grad_(False)
            self._dopt.step()
            self._dopt.zero_grad(set_to_none=True)
            st["gan_ld"] = ld.detach()
        ffg, _ = D.prepare(m, out, None)
        d_r = D.logits(fr, sc, u).detach()
        d_f = D.logits(ffg, scf, uM)
        ld_now, lg = ragan_losses(d_r, d_f)
        st.update(gan_lg=lg.detach(), gan_dreal=d_r.mean(), gan_dfake=d_f.detach().mean(), gan_ld_after=ld_now.detach())
        return lg, st

    # -- the loss
    def _terms(self, batch, train):
        """Per-frame terms (energy score per slice, signed flux CRPS, log-spectrum energy score, amplitude, zonal) on the
        target frame; with --pair-rho > 0 the batch carries TWO consecutive target frames (rollout_steps 2, one state step
        apart at the preset's frame stride), decoded with AR(1) noise xi_1 = rho xi_0 + sqrt(1 - rho^2) eta (the noise the
        harness uses with --xi-rho), the per-frame terms averaged over the pair, plus w_dq x the fair CRPS of the one-step
        flux increment (Q_1 - Q_0) / sigma_Q against the truth's. Why (2026-10-12 16:5x): on 56 runs the decoder's i.i.d.
        per-frame noise keeps 0.78 of the latent's flux memory (0.46 on the electron-driven runs); the truth's one-step
        increment is 3-6% of the flux std while the decoded one is ~10%: the increment score targets that roughness."""
        x_in, y_tgt, meta = batch
        hp = self.hparams
        pair = float(hp.pair_rho) > 0 and y_tgt.shape[1] >= 2
        frames = [y_tgt[:, 0]] + ([y_tgt[:, 1]] if pair else [])  # (B, Nsp, Nm, Nl, th, kx, ky, 2), normalized by the input frame's RMS
        B = frames[0].shape[0]
        scale = torch.as_tensor(meta["mode_scale"]).to(frames[0].device, torch.float32)
        if scale.ndim == 1:
            scale = scale[:, None].expand(-1, frames[0].shape[1])
        if train and hp.shift_aug:  # one random y-shift per sample, the same for both frames of a pair
            sh = self.ae._random_y_shift(*frames)
            frames = [sh[i] for i in range(len(frames))]
        m = self.ae.model
        if hp.multi_run:
            g = meta["geo"]
            geo = (g if torch.is_tensor(g) else torch.as_tensor(np.asarray(g))).to(device=frames[0].device, dtype=frames[0].dtype).view(B, -1)
        else:
            geo = self.geo_vec.to(frames[0].dtype)[None].expand(B, -1)
        M = 1 if hp.det else int(hp.M)
        geoM = geo.repeat(M, 1)
        xis = [None]
        if not hp.det:
            xi0 = torch.randn(M * B, hp.n_xi, device=frames[0].device, dtype=frames[0].dtype)
            xis = [xi0]
            if pair:
                rho = float(hp.pair_rho)
                xis.append(rho * xi0 + math.sqrt(1.0 - rho * rho) * torch.randn_like(xi0))
        sQ = self.sigma_Q
        loss, Qs_all, Qt_all, acc = 0.0, [], [], {}
        for G, xi in zip(frames, xis if pair else xis[:1]):
            with torch.no_grad():
                z, grid, crop = m.encode(G[:, None], geo=geo if m.geometry_embed is not None else None)
                u = m.bottleneck.compress(z)
                pht = physics_of(G, scale, meta, self.Nl)
            uM = u.repeat(M, 1)
            out, _ = m.decode(m.bottleneck.expand(uM, geoM if m.bottleneck.geo is not None else None, xi=xi), grid, crop)
            samples = out.view(M, B, *out.shape[1:])
            ph = physics_of(out, scale.repeat(M, 1), repeat_meta(meta, M), self.Nl)
            Nsp, Nky = ph["Q"].shape[1], ph["S"].shape[1]
            Qs = ph["Q"].float().view(M, B, Nsp)
            lS = torch.log10(ph["S"].float().clamp_min(1e-30)).view(M, B, Nky)
            sq = sQ[:Nsp]
            es_frame = slice_es(samples, G, self.ae.ml_weight, self.ae.species_weight, relative=bool(hp.es_rel))
            if float(getattr(hp, "q_floor", 0.0)) > 0:  # --q-floor: per-frame flux scale |Q_true| clamped to [q_floor sigma_Q, sigma_Q]
                sq = pht["Q"].float().abs().clamp(min=float(hp.q_floor) * sq, max=sq)  # (B, Nsp)
            crps_Q = fcrps((Qs / sq).permute(1, 2, 0), pht["Q"].float() / sq).sum(-1).mean()
            lS_t = torch.log10(pht["S"].float().clamp_min(1e-30))
            if float(hp.s_lowk) != 1.0:  # extra weight on the low-k_y bins 0-6 (zonal / field-solve-amplified), mean weight 1
                wb = torch.ones(Nky, device=lS.device); wb[:7] = float(hp.s_lowk); wb = (wb / wb.mean()).sqrt()
                lS, lS_t = lS * wb, lS_t * wb
            es_S = fes(lS.permute(1, 0, 2), lS_t).mean() / math.sqrt(Nky)
            rms_hat = frame_rms(out).float()  # (M B, Nsp), normalized units: target 1
            l_amp = rms_hat.log().square().mean()
            l_zon = (ph["zonal"].float().view(M, B, Nsp).clamp_min(1e-12).log()
                     - pht["zonal"].float().clamp_min(1e-12).log()[None]).square().mean()
            lf = es_frame + hp.w_Q * crps_Q + hp.w_S * es_S + hp.w_amp * l_amp + float(hp.w_zon) * l_zon
            extra = {}
            if float(getattr(hp, "w_mom", 0.0)) > 0:  # --w-mom: fair CRPS of log RMS per (species, m, l), weighted as the AE's loss
                # (ml_weight x species_weight, mean 1): the moment-energy split (2026-11-06; even the AE's decoder is 7-24x off on the
                # near-empty high moments, which the weights leave nearly free)
                K = G.shape[1] * G.shape[2] * G.shape[3]
                lr_s = frame_rms(out, per_ml=True).float().clamp_min(1e-12).log().view(M, B, K)
                lr_t = frame_rms(G, per_ml=True).float().clamp_min(1e-12).log().view(B, K)
                wk = (self.ae.species_weight.to(lr_t)[:, None, None] * self.ae.ml_weight.to(lr_t)[None]).reshape(-1)
                l_mom = (fcrps(lr_s.permute(1, 2, 0), lr_t) * wk).sum(-1).mean() / wk.sum()
                lf = lf + float(hp.w_mom) * l_mom
                extra["l_mom"] = l_mom.detach()
            if float(getattr(hp, "w_ks", 0.0)) > 0:  # --w-ks: the k-space envelope of G (2026-11-06): every decoder, the AE's own
                # included, puts too little of the density energy at |k_x| 1-4, k_y 1-6 and 2-8x too much at |k_x| >= 5; the spectrum term
                # sums Phi over k_x and the slice score fixes only each k_y slice's norm, so nothing held the energy's spread over k_x
                ks_s = ks_log_energy(out).view(M, B, -1)
                ks_t = ks_log_energy(G)
                wk = (self.ae.species_weight.to(ks_t)[:, None, None] * self.ae.ml_weight.to(ks_t)[None])[..., None].expand(-1, -1, -1, ks_t.shape[-1])
                ks_t = ks_t.reshape(B, -1)
                wk = wk.reshape(-1)[None] * (ks_t > -11.5)  # bins the truth leaves empty (k_x = k_y = 0) carry no weight
                l_ks = (fcrps(ks_s.permute(1, 2, 0), ks_t) * wk).sum(-1).div(wk.sum(-1)).mean()
                lf = lf + float(hp.w_ks) * l_ks
                extra["l_ks"] = l_ks.detach()
            if self._disc is not None:
                l_gan, gst = self._gan_term(G, out, u, uM, train)
                lf = lf + float(hp.w_gan) * l_gan
                extra.update(gst)
            loss = loss + lf / len(frames)
            Qs_all.append(Qs); Qt_all.append(pht["Q"].float())
            with torch.no_grad():
                t = dict(es_frame=es_frame.detach(), crps_Q=crps_Q.detach(), es_S=es_S.detach(), l_zon=l_zon.detach(),
                         l_amp=l_amp.detach(), frac_Qi_pos=(Qs[:, :, 0] > 0).float().mean(),
                         Qi_mean=Qs[:, :, 0].mean(), Qe_mean=Qs[:, :, 1].mean() if Nsp > 1 else Qs.new_zeros(()),
                         Qi_true=pht["Q"][:, 0].float().mean(), rms_hat=rms_hat.mean(),
                         Qi_spread=Qs[:, :, 0].std(0).mean() if M > 1 else Qs.new_zeros(()))
                t.update(extra)
                for k, v in t.items():
                    acc[k] = acc.get(k, 0.0) + v / len(frames)
        if pair and float(hp.w_dq) > 0:
            sq = sQ[:Qs_all[0].shape[-1]]
            if float(getattr(hp, "q_floor", 0.0)) > 0:  # --q-floor: the pair's larger |Q_true|, clamped to [q_floor sigma_Q, sigma_Q]
                sq = torch.maximum(Qt_all[0].abs(), Qt_all[1].abs()).clamp(min=float(hp.q_floor) * sq, max=sq)  # (B, Nsp)
            dq = (Qs_all[1] - Qs_all[0]) / sq  # (M, B, Nsp)
            dqt = (Qt_all[1] - Qt_all[0]) / sq  # (B, Nsp)
            crps_dQ = fcrps(dq.permute(1, 2, 0), dqt).sum(-1).mean()
            loss = loss + float(hp.w_dq) * crps_dQ
            with torch.no_grad():
                acc["crps_dQ"] = crps_dQ.detach()
                acc["dQ_ratio"] = (dq.std(0).mean() / dqt.std().clamp_min(1e-6)).detach()  # member spread of the increment / truth increment scale in the batch
        if self._ss_start is not None:  # --w-pre: weight of the frames before the run's stage-4 start (stages 1-3)
            paths = meta["path"] if isinstance(meta["path"], (list, tuple)) else [meta["path"]]
            ts = torch.as_tensor(meta["t_start"]).detach().to("cpu", torch.float32).view(-1)  # Lightning moved it to the GPU
            ss = torch.tensor([self._ss_start.get(_run_key(pp), float("inf")) for pp in paths], dtype=torch.float32)
            pre = (ts < ss).to(loss.device, loss.dtype)
            w = 1.0 + (float(hp.w_pre) - 1.0) * pre
            loss = loss * w.mean()
            with torch.no_grad():
                acc["pre_frac"] = pre.mean()
        acc["loss"] = loss.detach()
        return loss, acc, B

    def training_step(self, batch, batch_idx):
        t0 = time.time()
        loss, terms, B = self._terms(batch, train=True)
        for k, v in terms.items():
            self.log(f"train_{k}", v, on_step=True, on_epoch=False, prog_bar=(k in ("loss", "crps_Q")), batch_size=B)
        if self.global_step < 20 and self.global_rank == 0:
            mem = torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else float("nan")
            print(f"step {self.global_step}: loss {terms['loss']:.4f} = ES_frame {terms['es_frame']:.4f} + CRPS_Q {terms['crps_Q']:.4f}"
                  f" + ES_S {terms['es_S']:.4f} + L_amp {terms['l_amp']:.4f}; Q_i {terms['Qi_mean']:.2f} (true {terms['Qi_true']:.2f}),"
                  f" frac(Q_i>0) {terms['frac_Qi_pos']:.2f}; max_memory_allocated {mem:.2f} GiB; {time.time() - t0:.1f} s", flush=True)
        return loss

    def validation_step(self, batch, batch_idx):
        loss, terms, B = self._terms(batch, train=False)
        for k, v in terms.items():
            self.log(f"val_{k}", v, on_step=False, on_epoch=True, sync_dist=True, prog_bar=(k == "loss"), batch_size=B)

    def on_validation_epoch_end(self):
        if self.trainer.sanity_checking:
            return
        cm = self.trainer.callback_metrics
        if self.global_rank == 0:
            msg = " ".join(f"{k[4:]} {float(v):.4f}" for k, v in cm.items() if k.startswith("val_"))
            print(f"epoch {self.current_epoch} val: {msg}", flush=True)
            self.export(os.path.join(self.trainer.default_root_dir, "decoder.pt"))

    def on_train_batch_end(self, *args):
        if self._ema is None:
            return
        d = self.hparams.ema
        if self.hparams.ema_warmup:  # warm-up ramp: the EMA must not keep the initial (untouched) weights
            d = min(d, (1 + self.global_step) / (float(self.hparams.ema_warmup) + self.global_step))
        with torch.no_grad():
            for n, p in self.ae.model.named_parameters():
                if p.requires_grad:
                    self._ema[n].mul_(d).add_(p.detach(), alpha=1 - d)

    def export(self, path, epochs_done=None):  # epoch = epochs finished (the fit loop's processed count when given)
        save_decoder(path, self.ae.model, 0 if self.hparams.det else self.hparams.n_xi, self.hparams.ae_dir,
                     self.current_epoch if epochs_done is None else epochs_done, self._ema is not None, self._ema,
                     extra={"det": bool(self.hparams.det), "args": dict(self.hparams), "global_step": int(self.global_step)})

    def configure_optimizers(self):
        params = [p for p in self.ae.model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=self.hparams.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(self.hparams.epochs)), eta_min=self.hparams.lr * 0.01)
        return [opt], [sched]


class Checkpointing(L.Callback):
    """last.ckpt every ckpt_every epochs and at the end of training (plus decoder.pt), and a wall budget:
    training stops at a batch boundary after max_minutes of THIS job (unlike Trainer(max_time=...), whose
    Timer restores the elapsed time from the checkpoint, so a resumed job gets its own budget)."""

    def __init__(self, max_minutes, ckpt_every=5):
        self.limit = max_minutes * 60
        self.ckpt_every = max(1, int(ckpt_every))
        self.t0 = None
        self.tp = _T_START  # also capped from the process start + 2 min: a 16-node setup takes ~10 min of the 2 h
        self.t_ep, self.durs, self.saved_step = None, [], None

    def on_train_start(self, trainer, pl_module):
        self.t0 = self.t_ep = time.time()

    def _over(self, trainer, need=0.0):
        """Rank 0 decides and every rank follows: ranks reach the limit at different batches, and a stop on some ranks only
        hangs DDP until the job's time limit (every 2-h link of 2026-10-23 ended so, losing its partial epoch)."""
        now = time.time()
        over = self.t0 is not None and (now - self.t0 + need > self.limit or now - self.tp + need > self.limit + 120)
        return bool(trainer.strategy.broadcast(over, src=0))

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if batch_idx % 20 == 0 and not trainer.should_stop and self._over(trainer):
            trainer.should_stop = True
            if trainer.global_rank == 0:
                print(f"Checkpointing: {self.limit / 60:.0f} min reached at epoch {trainer.current_epoch} step {trainer.global_step}; stopping", flush=True)

    def _save(self, trainer, pl_module, why):
        trainer.save_checkpoint(os.path.join(trainer.default_root_dir, "last.ckpt"))
        self.saved_step = trainer.global_step
        if trainer.global_rank == 0:
            # epochs whose batches all ran (a periodic save inside the last epoch's end hook has current_epoch = E - 1)
            pl_module.export(os.path.join(trainer.default_root_dir, "decoder.pt"), trainer.fit_loop.epoch_progress.total.processed)
            print(f"saved last.ckpt and decoder.pt ({why}: epoch {trainer.current_epoch}, step {trainer.global_step}, "
                  f"{(time.time() - self.t0) / 60:.1f} min)", flush=True)

    def on_train_epoch_end(self, trainer, pl_module):
        now = time.time()
        self.durs, self.t_ep = (self.durs + [now - self.t_ep])[-2:], now  # last two (validation runs every other epoch)
        if (trainer.current_epoch + 1) % self.ckpt_every == 0 and not trainer.should_stop:
            self._save(trainer, pl_module, "periodic")
        # stop at the epoch boundary when the next epoch would not fit (a mid-epoch stop redoes that epoch on resume)
        if not trainer.should_stop and trainer.current_epoch + 1 < trainer.max_epochs and self._over(trainer, 1.05 * max(self.durs)):
            trainer.should_stop = True
            if trainer.global_rank == 0:
                print(f"Checkpointing: the next epoch (~{max(self.durs) / 60:.0f} min) would pass the budget; stopping after epoch "
                      f"{trainer.current_epoch}", flush=True)

    def on_train_end(self, trainer, pl_module):
        if self.saved_step != trainer.global_step:
            self._save(trainer, pl_module, "end of training")


def fit(args):
    model = LitStochDecoder(args.ae, n_xi=args.n_xi, M=args.members, w_Q=args.w_q, w_S=args.w_s, w_amp=args.w_amp, lr=args.lr,
                            es_rel=args.es_rel, s_lowk=args.s_lowk, ema_warmup=args.ema_warmup, w_zon=args.w_zon,
                            ema=args.ema, shift_aug=not args.no_shift_aug, det=args.det, epochs=args.epochs, preset=args.preset,
                            multi_run=args.multi_run, pair_rho=args.pair_rho, w_dq=args.w_dq, w_pre=args.w_pre, bounds=args.bounds,
                            q_floor=args.q_floor, gan=args.gan, w_gan=args.w_gan, lr_d=args.lr_d, d_ch=args.d_ch,
                            vit_layers=args.vit_layers, w_mom=args.w_mom, d_norm=args.d_norm, w_ks=args.w_ks)
    if args.init_decoder:  # fine-tune from an exported decoder.pt (its EMA weights become the start and the EMA state)
        ck = torch.load(args.init_decoder, map_location="cpu", weights_only=False)
        r = model.ae.model.load_state_dict(ck["state"], strict=False)
        bad = [k for k in r.missing_keys if k.startswith(EXPORT_MODULES)]
        if r.unexpected_keys or bad:
            raise SystemExit(f"{args.init_decoder}: unexpected {r.unexpected_keys}, missing decoder keys {bad}")
        if model._ema is not None:
            model._ema = {n: p.detach().clone() for n, p in model.ae.model.named_parameters() if p.requires_grad}
        if _rank0():
            print(f"init from {args.init_decoder} (epoch {ck.get('epoch')}, ema {ck.get('ema')})", flush=True)
    steps = 2 if args.pair_rho > 0 else 1
    dm = (ae_data_module(args.ae, args.preset, runs_from_preset=args.runs_from_preset, num_workers=args.workers, rollout_steps=steps) if args.multi_run
          else one_data_module(args.preset, num_workers=args.workers, rollout_steps=steps))
    os.makedirs(args.out, exist_ok=True)
    nn_ = int(os.environ.get("SLURM_NNODES", 1))
    gpu = torch.cuda.is_available() and not args.cpu
    trainer = L.Trainer(accelerator="gpu" if gpu else "cpu", devices=int(os.environ.get("SLURM_NTASKS_PER_NODE", 8)) if gpu else 1,
                        num_nodes=nn_ if gpu else 1, strategy="ddp" if gpu else "auto", precision="32-true",
                        max_epochs=args.epochs, callbacks=[Checkpointing(args.max_minutes, args.ckpt_every)], default_root_dir=args.out,
                        enable_checkpointing=False, logger=L.pytorch.loggers.CSVLogger(args.out, name="logs"),
                        check_val_every_n_epoch=args.val_every, gradient_clip_val=1.0, log_every_n_steps=5, num_sanity_val_steps=0,
                        limit_train_batches=args.limit_batches or 1.0, limit_val_batches=args.limit_batches or 1.0)
    last = os.path.join(args.out, "last.ckpt")
    trainer.fit(model, datamodule=dm, ckpt_path=last if os.path.exists(last) else None)


# ---------------------------------------------------------------- latent check
def make_batch(ds_w, i):
    """One item of a GXDatasetWithIndices through the default collate (exactly what Lightning feeds)."""
    from torch.utils.data import default_collate
    return default_collate([ds_w[i]])


@torch.no_grad()
def check_latents(lit, geo_vec, dm, probe_path, n=3, device="cpu"):
    """u = compress(encode(frame)) of n data-module frames vs the probe latents of the same frame index."""
    probe = np.load(probe_path)
    ds_w = dm.train_ds
    worst = 0.0
    for i in np.linspace(0, len(ds_w) - 1, n).astype(int):
        k = int(ds_w.indices[i])
        x_in, y_tgt, meta = make_batch(ds_w, i)
        G = y_tgt[:, 0].to(device)
        m = lit.model
        z, _, _ = m.encode(G[:, None], geo=geo_vec.to(device)[None])
        u = m.bottleneck.compress(z)[0].cpu()
        Lk = torch.as_tensor(probe["L"][k])
        rel = float((u - Lk).norm() / Lk.norm())
        ls_rel = float(np.abs(np.log(np.asarray(meta["mode_scale"][0])) - np.log(probe["scale"][k])).max())
        print(f"check frame {k} (t {float(meta['t_start'][0]):.2f}): u vs probe L rel {rel:.2e}, |ls - log probe scale| max {ls_rel:.2e}", flush=True)
        worst = max(worst, rel)
    if worst > 1e-3:
        raise RuntimeError(f"u differs from the probe latents (rel {worst:.2e} > 1e-3): geometry vector or normalization mismatch")
    return worst


def check(args):
    dev = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    lit = load_ae(args.ae, dev)
    dm = one_data_module(args.preset, num_workers=0)
    dm.prepare_data()
    dm.setup("fit")
    geo = torch.as_tensor(ae_geo_for(args.ae, dm.train_ds.dataset.meta_list[0]["path"]))
    check_latents(lit, geo, dm, args.probe, n=args.limit or 3, device=dev)


# ---------------------------------------------------------------- oracle
def load_states(path, probe_path, truth):
    """(u (T, 256), ls (T, Nsp), t (T,), split (T,) str) of every frame of the run: from
    latent_step/one-state/states.npz (u, ls or s + pca.pt), else from the probe run_01.npz with ONE's own
    split taken from truth.npz."""
    split_truth = np.asarray(truth["split"]).astype(str)
    if path and os.path.exists(path):
        z = np.load(path, allow_pickle=True)
        if "u" in z.files and "ls" in z.files:
            u, ls = np.asarray(z["u"], np.float32), np.asarray(z["ls"], np.float32)
        elif "s" in z.files:
            from stellargx.latent_state import from_state_np, pca_from_torch_dict
            pca = pca_from_torch_dict(torch.load(os.path.join(os.path.dirname(path), "pca.pt"), map_location="cpu", weights_only=False))
            u, ls = from_state_np(z["s"], pca)
        else:
            raise RuntimeError(f"{path}: neither (u, ls) nor s found")
        t = np.asarray(z["t"], np.float64)
        split = np.asarray(z["split"]).astype(str) if "split" in z.files else split_truth
        src = path
    else:
        z = np.load(probe_path)
        u, ls = np.asarray(z["L"], np.float32), np.log(np.asarray(z["scale"], np.float64)).astype(np.float32)
        t, split, src = np.asarray(z["t"], np.float64), split_truth, f"{probe_path} (states file {path} not found)"
    tt = np.asarray(truth["t"], np.float64)
    if len(t) != len(tt) or not np.allclose(t, tt):
        raise RuntimeError(f"states ({len(t)} frames) are not aligned with truth.npz ({len(tt)} frames)")
    return u, ls, t, split, src


def pca16_roundtrip(u, ls, split, pca_path, n_pc=16):
    """u -> its projection on the leading PCs through latent_state.StateMap (to_state -> from_state)."""
    from stellargx.latent_state import StateMap, fit_pca, pca_from_torch_dict
    if pca_path and os.path.exists(pca_path):
        pca = pca_from_torch_dict(torch.load(pca_path, map_location="cpu", weights_only=False))
        src = pca_path
    else:
        tr = split == "train"
        pca = fit_pca(u[tr], ls[tr], n_pc=n_pc)
        src = f"fit_pca on {int(tr.sum())} train frames ({pca_path} not found)"
    sm = StateMap(pca)
    u2, _ = sm.from_state(sm.to_state(torch.as_tensor(u), torch.as_tensor(ls)))
    return u2.numpy().astype(np.float32), src, int(pca["n_pc"])


def crps_ratio(Q, Qt, Q_clim):
    """Q (T, M, Nsp) members, Qt (T, Nsp) truth per frame, Q_clim (N, Nsp) climatological ensemble (the
    truth's train-frame values) -> (mean fair CRPS per species, mean climatological fair CRPS per species)."""
    x = torch.as_tensor(Q, dtype=torch.float64).permute(0, 2, 1)  # (T, Nsp, M)
    y = torch.as_tensor(Qt, dtype=torch.float64)
    c = fcrps(x, y).mean(0)
    xc = torch.as_tensor(Q_clim, dtype=torch.float64)  # (N, Nsp); the spread term does not depend on y
    N = xc.shape[0]
    term1 = (xc[None] - y[:, None]).abs().mean(1)  # (T, Nsp)
    spread = (xc[:, None] - xc[None]).abs().sum((0, 1)) / (2 * N * (N - 1)) if N > 1 else 0.0
    cc = (term1 - spread).mean(0)
    return c.numpy(), np.asarray(cc)


@torch.no_grad()
def oracle(args):
    from stellargx.long_rollout import acf_time, stats
    dev = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    truth = np.load(args.truth)
    untouched = args.decoder == "untouched"
    if untouched:
        lit, n_xi, ck = load_ae(args.ae, dev), 0, {"epoch": -1, "ema": False}
    else:
        lit, ck = load_stoch_decoder(args.decoder, dev, ae_dir=args.ae)
        n_xi = int(ck.get("n_xi", 0))
    model = lit.model
    u, ls, t, split, src = load_states(args.state, args.probe, truth)
    note = {}
    if args.pca16:
        u, pca_src, n_pc = pca16_roundtrip(u, ls, split, args.pca)
        note["pca"] = pca_src
    try:
        geo_np = ae_geo_for(args.ae, str(truth["path"]))
    except RuntimeError:  # a run outside the AE's runs: its raw geometry from the preset's module
        geo_np = ae_geo_for(args.ae, str(truth["path"]), raw=preset_geo_raw(args.preset, str(truth["path"])))
    geo = torch.as_tensor(geo_np, device=dev)[None]
    ops = PhysOpsSorted(args.physops, dev, torch.float64)
    T = len(t)
    idx = np.arange(T) if args.frames == "all" else np.flatnonzero(split == "test")
    if args.limit:
        idx = idx[: args.limit]
    M = max(1, args.members)
    Mdec = 1 if n_xi == 0 else M  # no noise head: every member is the same decode
    gen = torch.Generator(device="cpu").manual_seed(args.seed)
    xi = None
    if n_xi > 0:  # noise per frame, AR(1) along the frame sequence with --xi-rho
        XI = torch.zeros(T, M, n_xi)
        prev = None
        for k in range(T):
            n = torch.randn(M, n_xi, generator=gen)
            prev = n if prev is None or args.xi_rho == 0 else args.xi_rho * prev + math.sqrt(1 - args.xi_rho ** 2) * n
            XI[k] = prev
        xi = XI
    Nsp = int(model.n_species)
    Q = np.zeros((len(idx), M, Nsp)); S = np.zeros((len(idx), M, ops.ops.KF.shape[-1]))
    rms = np.zeros((len(idx), M, Nsp, int(model.Nm), int(model.Nl))); zon = np.zeros((len(idx), M, Nsp))
    t0 = time.time()
    uT, lsT = torch.as_tensor(u, device=dev), torch.as_tensor(ls, device=dev)
    # latent-noise robustness (AES 2 x 2 gate, 2026-10-22): decode u + sigma * std(u) * eps, std per dimension over the run's frames,
    # eps per frame (seeded); a diffusion-forcing bottleneck is told sigma, a plain one decodes the noisy latent blind
    noise = float(getattr(args, "latent_noise", 0.0) or 0.0)
    if noise > 0:
        stdT = uT.float().std(0).clamp_min(1e-8)
        epsT = torch.randn(T, uT.shape[1], generator=torch.Generator(device="cpu").manual_seed(args.seed + 1)).to(dev)
        uT = (uT.float() + noise * stdT[None, :] * epsT).to(uT.dtype)
        note["latent_noise"] = noise
        note["sigma_conditioned"] = bool(getattr(model.bottleneck, "sigma_embed", None) is not None)
        print(f"latent noise sigma {noise:g} (std units) on every frame; sigma-conditioned decode: {note['sigma_conditioned']}", flush=True)
    for c0 in range(0, len(idx), args.chunk):
        ks = idx[c0 : c0 + args.chunk]
        kk = torch.as_tensor(ks, device=dev)
        uB = uT[kk].repeat_interleave(Mdec, 0)
        xiB = xi[ks].to(dev).reshape(-1, n_xi) if xi is not None else None
        sigB = torch.full((len(uB),), noise, device=dev) if noise > 0 else None
        out = decode_latent(model, uB, geo.expand(len(uB), -1), xiB, sigma=sigB)  # (len(ks) * Mdec, ...) normalized
        phys = out * lsT[kk].exp().repeat_interleave(Mdec, 0).view(-1, Nsp, 1, 1, 1, 1, 1, 1)
        q, s = ops(phys)
        r, z = frame_rms(phys, per_ml=True), zonal_share(phys)
        for a, v in ((Q, q), (S, s), (rms, r), (zon, z)):
            v = v.view(len(ks), Mdec, *v.shape[1:]).cpu().numpy()
            a[c0 : c0 + len(ks)] = np.repeat(v, M // Mdec, axis=1) if Mdec != M else v
        if c0 == 0 or (c0 // args.chunk) % 20 == 0:
            print(f"  {c0 + len(ks)}/{len(idx)} frames, {time.time() - t0:.0f} s; frame {ks[0]} Q members {q[:Mdec].cpu().numpy().round(3).tolist()} truth {truth['Q'][ks[0]].round(3)}", flush=True)
    dt = float(t[1] - t[0])
    rms_t = np.sqrt((truth["rms"] ** 2).mean(axis=(2, 3)))
    ref = dict(Q_mean=truth["Q"].mean(0), Q_std=truth["Q"].std(0), S_mean=truth["S"].mean(0), rms_mean=rms_t.mean(0),
               zonal_mean=truth["zonal"].mean(0))
    Q_clim = truth["Q"][split == "train"]
    res = {"settings": dict(decoder=args.decoder, epoch=int(ck.get("epoch", -1)), ema=bool(ck.get("ema", False)), n_xi=n_xi,
                            members=M, xi_rho=args.xi_rho, pca16=bool(args.pca16), frames=args.frames, limit=args.limit,
                            seed=args.seed, states=src, members_identical=Mdec != M, **note),
           "truth": dict(Q_mean=ref["Q_mean"].tolist(), Q_std=ref["Q_std"].tolist(), acf_Qi=acf_time(truth["Q"][:, 0], dt),
                         n_train=int((split == "train").sum()))}
    for name, sel in (("all", np.ones(len(idx), bool)), ("test", split[idx] == "test")):
        if sel.sum() < 2:
            continue
        per = [stats(t[idx][sel], Q[sel, m], S[sel, m], rms[sel, m], zon[sel, m], ref) for m in range(M)]
        avg = {k: float(np.mean([p[k] for p in per])) for k in per[0]}
        c, cc = crps_ratio(Q[sel], truth["Q"][idx][sel], Q_clim)
        avg.update(n_frames=int(sel.sum()), frac_Qi_pos=float((Q[sel, :, 0] > 0).mean()),
                   acf_Qi=[acf_time(Q[sel, m, 0], dt) for m in range(M)],
                   acf_Qi_truth=acf_time(truth["Q"][idx][sel, 0], dt),
                   crps_Q=c.tolist(), crps_clim=cc.tolist(), crps_ratio=(c / cc).tolist(),
                   Q_mean=Q[sel].mean((0, 1)).tolist(), Q_std_member=Q[sel].std(0).mean(0).tolist(),
                   Q_spread=Q[sel].std(1).mean(0).tolist() if M > 1 else None, per_member=per)
        res[name] = avg
    tag = (f"_{args.tag}" if args.tag else "") + f"_M{M}_rho{args.xi_rho:g}" + ("_pca16" if args.pca16 else "") + \
          ("_test" if args.frames == "test" else "") + (f"_limit{args.limit}" if args.limit else "") + \
          (f"_n{noise:g}" if noise > 0 else "")
    out_dir = args.out or (os.path.dirname(os.path.abspath(args.decoder)) if not untouched else "stoch_decoder/untouched")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"oracle{tag}.json")
    json.dump(res, open(path, "w"), indent=1, default=float)
    if args.save_frames:  # per-frame decoded observables (STAGES-PLAN gate A: per-stage comparison against the truth)
        np.savez(path[:-5] + ".npz", t=t[idx], idx=idx, Q=Q, S=S, rms=rms, zon=zon, Q_truth=truth["Q"][idx], zonal_truth=truth["zonal"][idx],
                 rms_truth=np.sqrt((truth["rms"][idx] ** 2).mean(axis=(2, 3))), S_truth=truth["S"][idx])
        print(f"per-frame observables -> {path[:-5]}.npz", flush=True)
    a = res.get("all") or res.get("test")
    if a is None:
        print(f"oracle {args.decoder}: fewer than 2 frames scored -> {path}", flush=True)
        return res
    print(f"oracle {args.decoder} M {M} rho {args.xi_rho:g}{' pca16' if args.pca16 else ''}: {a['n_frames']} frames; "
          f"Q_err ion {a['Q_err_ion']:.3f} el {a['Q_err_el']:.3f}; Q_bias {a['Q_bias_ion']:.2f}/{a['Q_bias_el']:.2f}; "
          f"Q_std_ratio {a['Q_std_ratio_ion']:.2f}/{a['Q_std_ratio_el']:.2f}; spec_dex mean {a['spec_dex_mean']:.3f} inst {a['spec_dex_inst']:.3f}; "
          f"rms_ratio {a['rms_ratio_ion']:.2f}/{a['rms_ratio_el']:.2f}; zonal_ratio {a['zonal_ratio_ion']:.2f}/{a['zonal_ratio_el']:.2f}; "
          f"frac(Q_i>0) {a['frac_Qi_pos']:.3f}; acf_Qi {np.round(a['acf_Qi'], 1).tolist()} (truth {a['acf_Qi_truth']:.1f}); "
          f"CRPS ratio {np.round(a['crps_ratio'], 3).tolist()} -> {path}", flush=True)
    return res


# ---------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("fit", "oracle", "check"))
    ap.add_argument("--ae", default=AE_DEFAULT, required=AE_DEFAULT is None, help="bottleneck autoencoder run directory (default: $AE_RUN)")
    ap.add_argument("--preset", default="config/data-ONE.yaml")
    ap.add_argument("--multi-run", action="store_true", help="fit on the AE's own runs (its config.yaml data section, the 16 C3XS runs) with each frame's geometry from the batch; --preset then only overrides frame_stride / split settings (the 16-run decoder, PROB-PLAN E3)")
    ap.add_argument("--runs-from-preset", action="store_true", help="fit --multi-run: train on the --preset's runs (its expdir_glob_patterns; "
                                                                      "it must set geo_norm) instead of the AE's own")
    ap.add_argument("--out", default=None, help="fit: output directory (stoch_decoder/<arm>); oracle: json directory")
    ap.add_argument("--n-xi", type=int, default=64)
    ap.add_argument("--members", "-M", type=int, default=4, help="fit: samples per frame; oracle: members per frame")
    ap.add_argument("--w-q", type=float, default=1.0)
    ap.add_argument("--w-s", type=float, default=1.0)
    ap.add_argument("--w-amp", type=float, default=1.0)
    ap.add_argument("--pair-rho", type=float, default=0.0, help="fit: train on consecutive frame PAIRS with AR(1) noise of this coefficient across the pair (the harness --xi-rho) and the flux-increment CRPS (--w-dq); 0 = single frames")
    ap.add_argument("--w-dq", type=float, default=0.0, help="fit --pair-rho: weight of the fair CRPS of the one-step flux increment (Q_1 - Q_0) / sigma_Q against the truth's")
    ap.add_argument("--w-pre", type=float, default=0.0, help="fit: loss weight of the frames before their run's stage-4 start (stages 1-3, from --bounds; 0: off) - "
                    "the all-stage fine-tune of STAGES-PLAN step 5 at 45 runs, where stages 1-3 are a third of the frames")
    ap.add_argument("--bounds", default="config/stages/bounds-c3-all.json", help="--w-pre: per-run stage bounds (ss_start)")
    ap.add_argument("--q-floor", type=float, default=0.0, help="fit: > 0 scales the flux CRPS (and --w-dq increment CRPS) of each frame by its own "
                    "|Q_true| clamped to [q_floor sigma_Q, sigma_Q] instead of the fixed stage-4 sigma_Q, so the small stage-1/2 fluxes are "
                    "scored relative to their size (AE2-LOG 2026-10-19 gate 3: the pair fine-tune lost stage-2 flux); 0 = off")
    ap.add_argument("--init-decoder", default=None, help="fit: start from this exported decoder.pt (EMA weights), e.g. stoch_decoder/stoch3-ref21/decoder-final.pt")
    ap.add_argument("--w-zon", type=float, default=0.0, help="weight of the per-species log zonal-share error (|G|^2 in the k_y = 0 column)")
    ap.add_argument("--es-rel", action="store_true", help="frame energy score relative to the truth slice norm (O(1) like the other terms)")
    ap.add_argument("--s-lowk", type=float, default=1.0, help="weight of k_y bins 0-6 in the spectrum energy score (mean weight 1)")
    ap.add_argument("--ema-warmup", type=int, default=10, help="EMA decay ramp min(ema, (1+step)/(warmup+step)); 0 = off")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--gan", choices=("", "cnn", "vit"), default="", help="fit: adversarial term (stellargx/gan_disc.py): cnn = 3-D patch "
                    "discriminator on the real-space frame, vit = heads on the frozen AE encoder's tokens; both conditioned on u, RaGAN")
    ap.add_argument("--w-gan", type=float, default=0.1, help="fit --gan: weight of the generator's RaGAN loss (jhtdb-gen / Oommen et al.: 0.1)")
    ap.add_argument("--lr-d", type=float, default=1e-4, help="fit --gan: discriminator Adam learning rate (betas 0.9, 0.99)")
    ap.add_argument("--d-ch", type=int, default=32, help="fit --gan cnn: first-stage channels (x2, x4, x8, x8 after)")
    ap.add_argument("--d-norm", choices=("frame", "channel"), default="frame", help="fit --gan cnn: real-space input scale, one per "
                    "real frame (default) or per channel")
    ap.add_argument("--vit-layers", default="0,1,3", help="fit --gan vit: spatial-encoder blocks whose tokens get a head")
    ap.add_argument("--w-mom", type=float, default=0.0, help="fit: weight of the fair CRPS of log RMS per (species, m, l); 0 = off")
    ap.add_argument("--w-ks", type=float, default=0.0, help="fit: weight of the fair CRPS of log energy of G per (species, m, l, |k_x| band, "
                    "k_y band) (KS_BANDS; the k-space envelope, 2026-11-06); 0 = off")
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--no-shift-aug", action="store_true")
    ap.add_argument("--det", action="store_true", help="deterministic control: M = 1, no noise head")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--val-every", type=int, default=5)
    ap.add_argument("--ckpt-every", type=int, default=5)
    ap.add_argument("--max-minutes", type=float, default=110)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit-batches", type=int, default=0, help="fit: batches per epoch (tests)")
    ap.add_argument("--cpu", action="store_true")
    # oracle / check
    ap.add_argument("--decoder", default="untouched", help="decoder.pt, or 'untouched' for the frozen fluxfix2 decoder")
    ap.add_argument("--state", default=STATE_DEFAULT)
    ap.add_argument("--probe", default=PROBE_DEFAULT)
    ap.add_argument("--truth", default=TRUTH_DEFAULT)
    ap.add_argument("--physops", default=PHYSOPS_DEFAULT)
    ap.add_argument("--pca", default=PCA_DEFAULT)
    ap.add_argument("--pca16", action="store_true", help="project u on the 16 PCs (latent_state.StateMap round trip)")
    ap.add_argument("--xi-rho", type=float, default=0.0, help="AR(1) coefficient of xi across frames")
    ap.add_argument("--frames", choices=("all", "test"), default="all")
    ap.add_argument("--save-frames", action="store_true", help="oracle: also write the per-frame decoded Q, spectrum, RMS and zonal share (.npz next to the json)")
    ap.add_argument("--latent-noise", type=float, default=0.0, help="oracle: decode u + sigma std(u) eps (sigma in per-dimension std units; a diffusion-forcing bottleneck is told sigma); output tag suffix _n<sigma>")
    ap.add_argument("--limit", type=int, default=0, help="oracle: first N frames; check: frames")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=2, help="oracle: frames per decode call")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    if args.stage == "fit" and not args.out:
        ap.error("fit needs --out")
    {"fit": fit, "oracle": oracle, "check": check}[args.stage](args)


if __name__ == "__main__":
    main()
