"""Generative fine-scale decoder for GX: rectified flow matching on the residual of
a frozen bottleneck autoencoder (as jhtdb-gen EXP55's pod_flow_decoder.py, after
CorrDiff: deterministic large scales + generative residual).

    G_hat = D(u) + r,   r ~ p(r | D(u), u, geo)

  D(u): the frozen autoencoder (LitGXViT with bottleneck_dim > 0), whole-frame decode
        of its bottleneck state u, in the autoencoder's normalized units.
  r:    the residual G - D(u), scaled by a per-(species, m, l, re/im) std measured on
        training frames before training (stored in the checkpoint).
  Flow: x_tau = (1 - tau) x0 + tau r_s with x0 ~ N(0, I), tau ~ U(0, 1); the network
        predicts v = r_s - x0 (MSE). Condition dropout (cfg_drop, default 10%)
        replaces D(u), u and geo by zeros, for classifier-free guidance at sampling.
  Net:  a patch transformer on StellarFormer's 3D patches over (theta, kx, ky):
        input channels [x_tau, D(u)] (2 x 64), adaLN-Zero transformer blocks
        conditioned on the flow time, u and the geometry vector, zero-initialized
        output (starts as v = 0).
  Sampling: Heun (or Euler) over n_steps, guidance g, optional AR(1) noise over the
        frames of a rollout, eps_t = rho eps_{t-1} + sqrt(1 - rho^2) n_t, for
        temporally coherent fine scales.

  --pod fpod/<name>/fpod_basis.npz (frozen Fourier-POD instead of the autoencoder): u = the
        coefficients of the top --pod-modes (k, mode) pairs of script/fpod_gx.py (not included in this repository) (2 real numbers
        each, divided by each mode's training std), D(u) = the exact projection mean + sum c v
        (never worse than the mean), so r = G - D(u) is orthogonal to the kept modes. Works in
        physical units inside (G x the loader's per-frame scale), normalized units outside.
  --no-det: D(u) is replaced by zeros, so the flow generates the whole frame from u and the
        geometry alone (for latents too small for a useful deterministic decode).

Stages:
  fit       train on the autoencoder's data preset (its config.yaml), Lightning DDP
            over the Slurm allocation; checkpoints and EMA weights in --out.
  evaluate  on test frames: D(u) alone vs D(u) + sampled r against the truth: heat
            flux, |phi|^2 ky spectrum, residual variance ratio; writes evaluate.json.

Usage (see job-flow.sh (not included in this repository)):
  srun ... python -m stellargx.flow_decoder fit --ae logs/gx-vit/<bottleneck run> --out flow/<name>
  python -m stellargx.flow_decoder evaluate --ae logs/gx-vit/<bottleneck run> --out flow/<name>
"""

import argparse
import copy
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
import lightning as L  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from torch import nn  # noqa: E402

from stellargx.gx_vit import PatchDecode3D, PatchEmbed3D  # noqa: E402


# ---------------------------------------------------------------- network
def timestep_embedding(t, dim, max_period=10_000):
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    a = t.float()[:, None] * freqs[None] * 1000.0
    return torch.cat([torch.cos(a), torch.sin(a)], dim=-1)


class AdaLNBlock(nn.Module):
    """Transformer block with adaLN-Zero modulation (DiT)."""

    def __init__(self, dim, heads, mlp_ratio=4.0):
        super().__init__()
        self.n1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.n2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.mlp = nn.Sequential(nn.Linear(dim, int(dim * mlp_ratio)), nn.GELU(), nn.Linear(int(dim * mlp_ratio), dim))
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)

    def forward(self, x, c):
        s1, b1, g1, s2, b2, g2 = self.ada(c)[:, None].chunk(6, dim=-1)
        h = self.n1(x) * (1 + s1) + b1
        x = x + g1 * self.attn(h, h, h, need_weights=False)[0]
        h = self.n2(x) * (1 + s2) + b2
        return x + g2 * self.mlp(h)


class FlowNet(nn.Module):
    def __init__(self, channels, ntheta, kx, ky, u_dim, n_geo, dim=384, depth=8, heads=8, patch=(8, 12, 6)):
        super().__init__()
        self.channels = channels
        self.embed = PatchEmbed3D(2 * channels, dim, patch)
        n_tok = math.ceil(ntheta / patch[0]) * math.ceil(kx / patch[1]) * math.ceil(ky / patch[2])
        self.pos = nn.Parameter(torch.zeros(1, n_tok, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.t_mlp = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.u_mlp = nn.Sequential(nn.Linear(u_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.g_mlp = nn.Sequential(nn.Linear(n_geo, dim), nn.SiLU(), nn.Linear(dim, dim)) if n_geo else None
        self.blocks = nn.ModuleList([AdaLNBlock(dim, heads) for _ in range(depth)])
        self.n_out = nn.LayerNorm(dim, elementwise_affine=False)
        self.ada_out = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim))
        self.out = PatchDecode3D(dim, channels, patch)
        for m in (self.ada_out[-1], self.out.proj):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)
        self.dim = dim

    def forward(self, x_tau, x_det, tau, u, geo):
        """x_tau, x_det: (B, C, theta, kx, ky); tau (B,); u (B, u_dim); geo (B, n_geo) or None."""
        tokens, grid, crop, _ = self.embed(torch.cat([x_tau, x_det], dim=1))
        x = tokens + self.pos
        c = self.t_mlp(timestep_embedding(tau, self.dim)) + self.u_mlp(u)
        if self.g_mlp is not None and geo is not None:
            c = c + self.g_mlp(geo)
        for blk in self.blocks:
            x = blk(x, c)
        s, b = self.ada_out(c)[:, None].chunk(2, dim=-1)
        x = self.n_out(x) * (1 + s) + b
        return self.out(x, grid, crop)


# ---------------------------------------------------------------- layout helpers
def to_chan(G):
    """(B, Nsp, Nm, Nl, theta, kx, ky, ri) -> (B, C, theta, kx, ky), C = Nsp*Nm*Nl*ri (StellarFormer's order)."""
    B = G.shape[0]
    return G.permute(0, 1, 2, 3, 7, 4, 5, 6).reshape(B, -1, *G.shape[4:7])


def from_chan(X, shape):
    """Inverse of to_chan; shape = (Nsp, Nm, Nl, theta, kx, ky, ri)."""
    Nsp, Nm, Nl, th, kx, ky, ri = shape
    return X.reshape(X.shape[0], Nsp, Nm, Nl, ri, th, kx, ky).permute(0, 1, 2, 3, 5, 6, 7, 4)


def load_ae(ae_dir, device="cpu"):
    from stellargx.compute_pca_basis import _load_model_only
    lit = _load_model_only(ae_dir, torch.device(device))
    if lit.model.bottleneck is None:
        raise SystemExit(f"{ae_dir} has no latent bottleneck (bottleneck_dim = 0)")
    lit.eval()
    for p in lit.parameters():
        p.requires_grad_(False)
    return lit


@torch.no_grad()
def ae_decode(lit, G, geo):
    """G (B, Nsp, Nm, Nl, th, kx, ky, ri) normalized -> (D(u) same layout, u (B, D))."""
    m = lit.model
    z, gs, os_ = m.encode(G[:, None], geo=geo if m.geometry_embed is not None else None)
    u = m.bottleneck.compress(z)
    out, _ = m.decode(m.bottleneck.expand(u, geo if m.bottleneck.geo is not None else None), gs, os_)
    return out, u


def batch_scale(scale, B):
    """The loader's per-frame scale (meta["mode_scale"], batched) -> broadcastable to
    (B, Nsp, Nm, Nl, theta, kx, ky, ri)."""
    scale = torch.as_tensor(scale)
    if scale.ndim == 0:
        return scale
    if scale.ndim == 1:  # (B,): one per frame
        return scale.reshape(B, *([1] * 7))
    if scale.ndim == 2:  # (B, Nsp): per species
        return scale.reshape(B, -1, *([1] * 6))
    return scale.reshape(B, *scale.shape[-7:])  # per mode, (B, 1, Nsp, ...) -> (B, Nsp, ...)


class PODCoder(nn.Module):
    """Frozen Fourier-POD (script/fpod_gx.py basis): G (normalized, loader layout) and its
    per-frame scale -> (projection D(u) in normalized units, u (B, 2 r))."""

    def __init__(self, path, modes=32):
        super().__init__()
        d = np.load(path)
        shp = tuple(int(x) for x in d["shape"])  # (Nsp, Nm, Nl, th, kx, ky)
        self.shape6 = shp
        n_tr = len(d["frames_train"])
        V = torch.as_tensor(d["vecs"][:modes])                       # (r, D) complex
        self.register_buffer("Vr", V.real.float(), persistent=False)
        self.register_buffer("Vi", V.imag.float(), persistent=False)
        self.register_buffer("kidx", torch.as_tensor(d["k"][:modes]).long(), persistent=False)
        m = torch.as_tensor(d["mean"])
        self.register_buffer("mr", m.real.float(), persistent=False)
        self.register_buffer("mi", m.imag.float(), persistent=False)
        std = torch.as_tensor(np.sqrt(d["energy"][:modes] / n_tr)).float()  # rms of each coefficient
        self.register_buffer("cstd", std, persistent=False)
        self.modes = modes

    def forward(self, G, scale):
        with torch.autocast(G.device.type, enabled=False):  # exact projection in float32 (bf16 autocast in training)
            return self._forward(G, scale)

    def _forward(self, G, scale):
        B = G.shape[0]
        sc = batch_scale(scale, B).to(G.device, torch.float32)
        Gp = G.float() * sc
        Xr = Gp[..., 0] - self.mr
        Xi = Gp[..., 1] - self.mi
        nsp, nm, nl, th, nkx, nky = self.shape6
        Xr = Xr.reshape(B, nsp * nm * nl * th, nkx * nky)
        Xi = Xi.reshape(B, nsp * nm * nl * th, nkx * nky)
        Sr, Si = Xr[:, :, self.kidx], Xi[:, :, self.kidx]               # (B, D, r)
        # c = sum_d x_d conj(v_d)
        cr = torch.einsum("bdr,rd->br", Sr, self.Vr) + torch.einsum("bdr,rd->br", Si, self.Vi)
        ci = torch.einsum("bdr,rd->br", Si, self.Vr) - torch.einsum("bdr,rd->br", Sr, self.Vi)
        # projection: mean + sum c v
        Rr = torch.zeros_like(Xr).index_add_(2, self.kidx, torch.einsum("br,rd->bdr", cr, self.Vr) - torch.einsum("br,rd->bdr", ci, self.Vi))
        Ri = torch.zeros_like(Xi).index_add_(2, self.kidx, torch.einsum("br,rd->bdr", cr, self.Vi) + torch.einsum("br,rd->bdr", ci, self.Vr))
        P = torch.stack([Rr.reshape(B, *self.shape6) + self.mr, Ri.reshape(B, *self.shape6) + self.mi], dim=-1)
        u = torch.cat([cr / self.cstd, ci / self.cstd], dim=1)
        return (P / sc).to(G.dtype), u


# ---------------------------------------------------------------- Lightning module
class LitFlow(L.LightningModule):
    def __init__(self, ae_dir=None, dim=384, depth=8, heads=8, lr=3e-4, cfg_drop=0.1, ema=0.999, calib_batches=32, no_det=False,
                 pod=None, pod_modes=32):
        super().__init__()
        self.save_hyperparameters()
        if pod:
            self.ae, self.pod = None, PODCoder(pod, pod_modes)
            nsp, nm, nl, th, kx, ky = self.pod.shape6
            self.shape = (nsp, nm, nl, th, kx, ky, 2)
            C = nsp * nm * nl * 2
            self.use_geo = False  # one run (the basis is per run)
            self.net = FlowNet(C, th, kx, ky, 2 * pod_modes, 0, dim, depth, heads, (8, 12, 6))
            self.ema_net = copy.deepcopy(self.net)
            for p in self.ema_net.parameters():
                p.requires_grad_(False)
            self.register_buffer("r_std", torch.ones(1, C, 1, 1, 1))
            self.register_buffer("calibrated", torch.zeros(()))
            return
        self.pod = None
        self.ae = load_ae(ae_dir)
        h = self.ae.hparams
        self.shape = (h.n_species, h.Nm, h.Nl, h.ntheta or 96, h.kx, h.ky, h.ri)
        C = h.n_species * h.Nm * h.Nl * h.ri
        n_geo = h.n_geo if (h.use_geometry_conditioning or h.get("bottleneck_geo", False)) else 0
        self.use_geo = n_geo > 0
        self.net = FlowNet(C, self.shape[3], h.kx, h.ky, h.bottleneck_dim, n_geo, dim, depth, heads, tuple(h.patch_size))
        self.ema_net = copy.deepcopy(self.net)
        for p in self.ema_net.parameters():
            p.requires_grad_(False)
        self.register_buffer("r_std", torch.ones(1, C, 1, 1, 1))
        self.register_buffer("calibrated", torch.zeros(()))

    def _batch(self, batch):
        x_in, y_tgt, meta = batch
        G = x_in[:, -1]
        geo = torch.as_tensor(meta["geo"], dtype=G.dtype, device=G.device) if self.use_geo else None
        det, u = self.encode_det(G, meta["mode_scale"], geo)
        if self.hparams.get("no_det", False):  # whole-frame generation conditioned on u and geometry only
            det = torch.zeros_like(det)
        return to_chan(G), to_chan(det), u, geo

    @torch.no_grad()
    def encode_det(self, G, scale, geo):
        """(D(u) in G's layout and normalized units, u)."""
        if self.pod is not None:
            return self.pod(G, scale)
        return ae_decode(self.ae, G, geo)

    def on_fit_start(self):
        if self.calibrated.item():
            return
        # per-channel residual std from training batches, averaged over ranks
        dl = self.trainer.datamodule.train_dataloader()
        acc = torch.zeros(self.r_std.shape[1], device=self.device, dtype=torch.float64)
        n = 0
        for i, b in enumerate(dl):
            if i >= self.hparams.calib_batches:
                break
            b = (b[0].to(self.device), b[1].to(self.device), {k: (v.to(self.device) if torch.is_tensor(v) else v) for k, v in b[2].items()})
            G, det, _, _ = self._batch(b)
            acc += (G - det).double().pow(2).mean(dim=(0, 2, 3, 4))
            n += 1
        t = torch.cat([acc, torch.tensor([n], device=self.device, dtype=torch.float64)])
        if torch.distributed.is_initialized():
            torch.distributed.all_reduce(t)
        self.r_std.copy_((t[:-1] / t[-1]).sqrt().clamp(min=1e-8).view_as(self.r_std).float())
        self.calibrated.fill_(1.0)
        if self.global_rank == 0:
            print(f"residual std per channel: min {self.r_std.min():.3e} median {self.r_std.median():.3e} max {self.r_std.max():.3e}", flush=True)

    def _loss(self, batch):
        G, det, u, geo = self._batch(batch)
        r = (G - det) / self.r_std
        B = r.shape[0]
        tau = torch.rand(B, device=r.device)
        x0 = torch.randn_like(r)
        x_tau = (1 - tau.view(B, 1, 1, 1, 1)) * x0 + tau.view(B, 1, 1, 1, 1) * r
        keep = (torch.rand(B, device=r.device) >= self.hparams.cfg_drop).float()
        k5 = keep.view(B, 1, 1, 1, 1)
        v = self.net(x_tau, det * k5, tau, u * keep[:, None], geo * keep[:, None] if geo is not None else None)
        return (v.float() - (r - x0).float()).pow(2).mean()

    def training_step(self, batch, batch_idx):
        loss = self._loss(batch)
        self.log("train_loss", loss, on_step=True, prog_bar=True, batch_size=batch[0].shape[0])
        return loss

    def on_train_batch_end(self, *args):
        d = self.hparams.ema
        with torch.no_grad():
            for pe, p in zip(self.ema_net.parameters(), self.net.parameters()):
                pe.mul_(d).add_(p.detach(), alpha=1 - d)

    def validation_step(self, batch, batch_idx):
        loss = self._loss(batch)
        self.log("val_loss", loss, on_epoch=True, sync_dist=True, prog_bar=True, batch_size=batch[0].shape[0])

    def configure_optimizers(self):
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.hparams.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, self.trainer.max_epochs), eta_min=self.hparams.lr * 0.01)
        return [opt], [sched]

    def state_dict(self, *a, **k):  # the frozen autoencoder is not saved; it is reloaded from ae_dir
        return {n: v for n, v in super().state_dict(*a, **k).items() if not n.startswith(("ae.", "pod."))}

    def load_state_dict(self, sd, strict=True, **k):
        return super().load_state_dict(sd, strict=False, **k)

    @torch.no_grad()
    def sample(self, det, u, geo, n_steps=16, guidance=1.5, sampler="heun", noise=None):
        """Residual samples (normalized units, channel layout) for conditions (det, u, geo)."""
        net = self.ema_net
        x = torch.randn_like(det) if noise is None else noise
        B = det.shape[0]
        zero_geo = torch.zeros_like(geo) if geo is not None else None

        def vel(x, t):
            tt = torch.full((B,), t, device=x.device)
            v = net(x, det, tt, u, geo)
            if guidance != 1.0:
                vu = net(x, torch.zeros_like(det), tt, torch.zeros_like(u), zero_geo)
                v = vu + guidance * (v - vu)
            return v

        ts = torch.linspace(0, 1, n_steps + 1, device=det.device)
        for i in range(n_steps):
            t0, t1 = ts[i].item(), ts[i + 1].item()
            v0 = vel(x, t0)
            if sampler == "heun" and i < n_steps - 1:
                x1 = x + (t1 - t0) * v0
                x = x + (t1 - t0) * 0.5 * (v0 + vel(x1, t1))
            else:
                x = x + (t1 - t0) * v0
        return x * self.r_std


# ---------------------------------------------------------------- data
def data_module(ae_dir, rollout_steps=1, pod=None, **over):
    """The autoencoder's data config, or (--pod) config/config.yaml + the basis' preset."""
    from stellargx.gx_vit import GXDataModule
    if pod:
        dc = dict(yaml.safe_load(open("config/config.yaml"))["data"])
        dc.update(yaml.safe_load(open(str(np.load(pod)["preset"])))["data"])
        dc.update(use_ddstore=False)
    else:
        dc = dict(yaml.safe_load(open(os.path.join(ae_dir, "config.yaml")))["data"])
    dc.update(Tin=1, target_gap=0, rollout_steps=rollout_steps)
    dc.update(over)
    return GXDataModule(**dc)


def fit(args):
    torch.set_float32_matmul_precision("high")
    model = LitFlow(args.ae, dim=args.dim, depth=args.depth, heads=args.heads, lr=args.lr, cfg_drop=args.cfg_drop,
                    no_det=args.no_det, pod=args.pod, pod_modes=args.pod_modes)
    dm = data_module(args.ae, pod=args.pod, num_workers=args.workers) if args.pod else data_module(args.ae)
    os.makedirs(args.out, exist_ok=True)
    ckpt = L.pytorch.callbacks.ModelCheckpoint(dirpath=args.out, filename="flow-{epoch:03d}-{val_loss:.4f}",
                                               save_last=True, monitor="val_loss", save_top_k=2)
    nn_ = int(os.environ.get("SLURM_NNODES", 1))
    trainer = L.Trainer(accelerator="gpu", devices=int(os.environ.get("SLURM_NTASKS_PER_NODE", 8)), num_nodes=nn_,
                        strategy="ddp", precision="bf16-mixed", max_epochs=args.epochs, callbacks=[ckpt],
                        logger=L.pytorch.loggers.CSVLogger(args.out, name="logs"), check_val_every_n_epoch=args.val_every,
                        gradient_clip_val=1.0, max_time={"minutes": args.max_minutes}, log_every_n_steps=10)
    last = os.path.join(args.out, "last.ckpt")
    trainer.fit(model, datamodule=dm, ckpt_path=last if os.path.exists(last) else None)


@torch.no_grad()
def evaluate(args):
    from stellargx.compute_moments_and_field import compute_kperp2
    from stellargx.latent_probe import geometry_from_meta
    from stellargx.physics_scores import physics
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LitFlow.load_from_checkpoint(os.path.join(args.out, "last.ckpt"), map_location="cpu", ae_dir=args.ae)
    if model.pod is None:
        model.ae = load_ae(args.ae)
    model.to(dev).eval()
    dm = data_module(args.ae, rollout_steps=args.frames, pod=model.hparams.get("pod"), use_ddstore=False, num_workers=0)
    dm.prepare_data()
    dm.setup("test")
    ds = dm.test_ds
    shape = model.shape
    rows = []
    for w in range(min(args.windows, len(ds))):
        x_in, y_tgt, meta = ds[w * max(1, len(ds) // args.windows)]
        scale = torch.as_tensor(meta["mode_scale"]).float()
        g = geometry_from_meta(meta)
        kp = compute_kperp2(g["kx"], g["ky"], g["gds2"], g["gds21"], g["gds22"], g["bmag"], g["shat"])
        ff = g["jacobian"] / np.sum(g["jacobian"] * g["grho"])
        geo = torch.as_tensor(np.asarray(meta["geo"]), dtype=torch.float32, device=dev)[None] if model.use_geo else None
        eps = None
        for t in range(y_tgt.shape[0]):
            G = y_tgt[t][None].to(dev)
            det, u = model.encode_det(G, scale[None], geo)
            if model.hparams.get("no_det", False):
                det = torch.zeros_like(det)
            n = torch.randn_like(to_chan(det))
            eps = n if eps is None or args.rho == 0 else args.rho * eps + math.sqrt(1 - args.rho ** 2) * n
            r = model.sample(to_chan(det), u, geo, n_steps=args.steps, guidance=args.guidance, sampler=args.sampler, noise=eps)
            gen = from_chan(to_chan(det) + r, shape)
            sc = scale.view(-1, *([1] * 6)) if scale.ndim == 1 else scale
            out = {}
            for name, X in (("true", G[0]), ("det", det[0]), ("gen", gen[0])):
                Q, S = physics((X.float().cpu() * sc).numpy(), g, kp, ff)
                out[name] = (Q, S)
            res_true = (to_chan(G) - to_chan(det)).float().pow(2).mean().item()
            rows.append(dict(window=w, t=t, Q={k: v[0].tolist() for k, v in out.items()},
                             spec_dex={k: float(np.mean(np.abs(np.log10(out[k][1] + 1e-30) - np.log10(out["true"][1] + 1e-30))))
                                       for k in ("det", "gen")},
                             resid_var_ratio=float(r.float().pow(2).mean().item() / max(res_true, 1e-30))))
        print(f"window {w}: {y_tgt.shape[0]} frames", flush=True)
    Q = {k: np.array([r["Q"][k] for r in rows]) for k in ("true", "det", "gen")}
    summ = {k: {"Q_err_ion": float(np.mean(np.abs(Q[k][:, 0] - Q["true"][:, 0]) / np.abs(Q["true"][:, 0]))),
                "Q_err_el": float(np.mean(np.abs(Q[k][:, 1] - Q["true"][:, 1]) / np.abs(Q["true"][:, 1]))),
                "spec_dex": float(np.mean([r["spec_dex"][k] for r in rows]))} for k in ("det", "gen")}
    summ["resid_var_ratio"] = float(np.mean([r["resid_var_ratio"] for r in rows]))
    summ["settings"] = dict(steps=args.steps, guidance=args.guidance, sampler=args.sampler, rho=args.rho)
    json.dump({"summary": summ, "rows": rows}, open(os.path.join(args.out, "evaluate.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("fit", "evaluate"))
    ap.add_argument("--ae", default=None, help="bottleneck autoencoder run directory (logs/gx-vit/<run>)")
    ap.add_argument("--pod", default=None, help="frozen Fourier-POD basis (fpod/<name>/fpod_basis.npz) instead of --ae")
    ap.add_argument("--pod-modes", type=int, default=32, help="complex POD modes kept (2 real numbers each)")
    ap.add_argument("--workers", type=int, default=4, help="--pod: DataLoader workers (no DDStore)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dim", type=int, default=384)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--cfg-drop", type=float, default=0.1)
    ap.add_argument("--no-det", action="store_true",
                    help="generate the whole frame conditioned on u and geometry only (no deterministic D(u) mean)")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--val-every", type=int, default=5)
    ap.add_argument("--max-minutes", type=float, default=110)
    ap.add_argument("--windows", type=int, default=5)
    ap.add_argument("--frames", type=int, default=20)
    ap.add_argument("--steps", type=int, default=16)
    ap.add_argument("--guidance", type=float, default=1.5)
    ap.add_argument("--sampler", choices=("heun", "euler"), default="heun")
    ap.add_argument("--rho", type=float, default=0.8)
    args = ap.parse_args()
    _load = torch.load
    torch.load = lambda *a, **k: _load(*a, **{**k, "weights_only": False})  # our own checkpoints
    {"fit": fit, "evaluate": evaluate}[args.stage](args)


if __name__ == "__main__":
    main()
