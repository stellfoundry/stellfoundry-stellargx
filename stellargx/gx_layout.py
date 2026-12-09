"""GyroSwin (ml-jku/neural-gyrokinetics, arXiv:2510.07314) on GX data.

Follows GyroSwin's released "small" setup (one-step next-frame prediction of the
whole distribution function with phi and heat-flux heads, real-space x, y with
the zonal part in its own channels, FiLM conditioning) with GX's data:
  G (Nsp 2, m 4, l 4, theta 96, kx 83, ky 42, re/im), kx in sorted order as our
  loader gives it. To model layout: kx back to FFT order, split into zonal
  (ky = 0) and the rest, complex inverse FFT over (kx, ky) with norm "forward"
  (their do_ifft), giving channels [zf re, zf im, rest re, rest im] per species
  (8) on (m, l, theta, x, y). The inverse sums the two parts and FFTs back.
  phi target: the GX field solve of the true G, same inverse FFT, real part,
  laid out (x, theta, y) as the model's phi head. Flux target: (Q_i, Q_e) from
  script/physics_scores.py (matches gx.out); the flux head's last layer is
  widened from 1 to 2 outputs. Conditioning: the 12-value geometry vector.
  Each of the model's 8 channels x (m, l) is z-scored with training-frame stats.

Stages:
  prep     read every frame of the train and validation pairs of the data preset
           (same block split as our runs), transform, compute phi and Q, and write
           <out>/frames.npy (N, 8, 4, 4, 96, 83, 42), phi.npy, Q.npy, pairs and
           normalization stats. CPU, multiprocessing.
  train    DDP (NCCL) over the GPUs; frames copied to /dev/shm once per node and
           memory-mapped. One-step loss: df MSE + ramped phi and flux MSE (weights
           and ramps as their small config, flux weight 0.1 on z-scored flux).
           Adam (0.9, 0.95), lr 3e-4 cosine to 1e-6, wd 1e-5, clip 0.5, bf16.
           Checkpoints every epoch to <out>/ckpt.pt and resumes from it; stops
           before --max-minutes.
  physops  coefficient tensors of the GX field solve and heat flux for the run's geometry
           (<out>/physops.npz), used by the physics loss (--phys-flux-weight, --phys-spec-weight:
           heat flux and log |phi|^2 ky spectrum of the predicted frame vs the true frame).
  predict  autoregressive rollout from the step-0 true frame of each window of an
           existing prediction directory (--windows-from predict_outputs/<run>),
           written in the same file format next to the same true frames, so
           script/physics_scores.py and the run tracker score it on identical windows.

Usage (see job-gyroswin.sh):
  python script/gyroswin_gx.py prep --preset config/data-ONE.yaml --out gyroswin/one
  srun -n 8 python script/gyroswin_gx.py train --out gyroswin/one
  python script/gyroswin_gx.py predict --out gyroswin/one \
      --windows-from predict_outputs/exp-hnode3-one-frame32-init4-long40-cont2-5592480 \
      --pred-out predict_outputs/gyroswin-one-small
"""

import argparse
import glob
import math
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
import numpy as np  # noqa: E402
import torch  # noqa: E402

N_GEO = 12
NSP = 2
LAYOUT = "complex"  # "complex" (GyroSwin's: complex inverse FFT, re/im channels) or "real" (see to_model_real)


def set_layout(layout):
    global LAYOUT
    if layout not in ("complex", "real"):
        raise ValueError(f"layout must be complex or real, got {layout!r}")
    LAYOUT = layout


def chans():
    """Channels per frame: complex 2 species x (zonal, rest) x (re, im) = 8; real 2 x (zonal, rest) = 4."""
    return NSP * (4 if LAYOUT == "complex" else 2)


def ny_real(nky):
    """Real y grid: odd length 2 (nky - 1) + 1 keeps every ky mode exactly (no Nyquist mode)."""
    return 2 * (nky - 1) + 1


# ---------------------------------------------------------------- transforms
def to_model(G):
    return to_model_complex(G) if LAYOUT == "complex" else to_model_real(G)


def from_model(X, nky=42):
    return from_model_complex(X) if LAYOUT == "complex" else from_model_real(X, nky)


def phi_to_model(phi):
    return phi_to_model_complex(phi) if LAYOUT == "complex" else phi_to_model_real(phi)


def to_model_real(G):
    """G -> (Nsp * 2, Nm, Nl, th, x, y) float32: the physical real field. kx back to FFT order,
    split into zonal (ky = 0) and rest, real inverse FFT over (kx, ky) with norm "forward" on an
    (nkx, 2 (nky - 1) + 1) grid; the negative ky are the conjugates of the stored ky >= 0."""
    Gc = G[..., 0].astype(np.float64) + 1j * G[..., 1].astype(np.float64)
    Gc = np.fft.ifftshift(Gc, axes=4)
    nkx, nky = Gc.shape[4], Gc.shape[5]
    zf, rest = Gc.copy(), Gc.copy()
    zf[..., 1:] = 0.0
    rest[..., 0] = 0.0
    out = [np.fft.irfftn(part, s=(nkx, ny_real(nky)), axes=(4, 5), norm="forward") for part in (zf, rest)]
    return np.stack(out, axis=1).reshape(-1, *Gc.shape[1:4], nkx, ny_real(nky)).astype(np.float32)


def from_model_real(X, nky):
    """Inverse of to_model_real."""
    X = X.reshape(NSP, 2, *X.shape[1:]).astype(np.float64)
    r = X[:, 0] + X[:, 1]
    Gc = np.fft.rfftn(r, axes=(4, 5), norm="forward")[..., :nky]
    Gc = np.fft.fftshift(Gc, axes=4)
    return np.stack([Gc.real, Gc.imag], axis=-1).astype(np.float32)


def phi_to_model_real(phi):
    """phi (th, kx sorted, ky) complex -> real field (x, th, y) float32."""
    p = np.fft.ifftshift(phi, axes=1)
    r = np.fft.irfftn(p, s=(p.shape[1], ny_real(p.shape[2])), axes=(1, 2), norm="forward")
    return np.transpose(r, (1, 0, 2)).astype(np.float32)


def to_model_complex(G):
    """G (Nsp, Nm, Nl, th, kx sorted, ky, 2) float -> (Nsp * 4, Nm, Nl, th, x, y) float32."""
    Gc = G[..., 0].astype(np.float64) + 1j * G[..., 1].astype(np.float64)
    Gc = np.fft.ifftshift(Gc, axes=4)  # kx sorted -> FFT order (inverse of the loader's roll by Nkx // 2)
    zf, rest = Gc.copy(), Gc.copy()
    zf[..., 1:] = 0.0
    rest[..., 0] = 0.0
    out = []
    for part in (zf, rest):
        r = np.fft.ifftn(part, axes=(4, 5), norm="forward")
        out.append(np.stack([r.real, r.imag], axis=1))  # (Nsp, 2, ...)
    return np.concatenate(out, axis=1).reshape(-1, *G.shape[1:-1]).astype(np.float32)  # (Nsp*4, ...)


def from_model_complex(X):
    """Inverse of to_model_complex: (Nsp * 4, Nm, Nl, th, x, y) -> (Nsp, Nm, Nl, th, kx sorted, ky, 2) float32."""
    X = X.reshape(NSP, 4, *X.shape[1:]).astype(np.float64)
    r = (X[:, 0] + X[:, 2]) + 1j * (X[:, 1] + X[:, 3])
    Gc = np.fft.fftn(r, axes=(4, 5), norm="forward")
    Gc = np.fft.fftshift(Gc, axes=4)
    return np.stack([Gc.real, Gc.imag], axis=-1).astype(np.float32)


def phi_to_model_complex(phi):
    """phi (th, kx sorted, ky) complex -> (x, th, y) float32 (real part of the complex inverse FFT)."""
    p = np.fft.ifftshift(phi, axes=1)
    r = np.fft.ifftn(p, axes=(1, 2), norm="forward").real
    return np.transpose(r, (1, 0, 2)).astype(np.float32)


# ---------------------------------------------------------------- prep
_PREP = {}  # set in prep() before forking the workers: dataset, output dir, geometry


def _shape_of(gidx):
    return to_model(_PREP["ds"].read(gidx, 1)[0][0].numpy()).shape


def _prep_frame(args):
    from stellargx.compute_moments_and_field import compute_heat_flux_st, field_solve
    row, gidx = args
    ds, g = _PREP["ds"], _PREP["g"]
    G = ds.read(gidx, 1)[0][0].numpy()
    X = to_model(G)
    err = np.abs(from_model(X, nky=G.shape[-2]) - G).max() / (np.abs(G).max() + 1e-30)
    Gc = G[..., 0].astype(np.float64) + 1j * G[..., 1].astype(np.float64)
    phi, apar, bpar = field_solve(Gc, _PREP["kperp2"], g["bmag"], g["species"], g["beta"], Gc.shape[2],
                                  g["fphi"], g["fapar"], g["fbpar"])
    Q = compute_heat_flux_st(Gc, phi, apar, bpar, _PREP["kperp2"], _PREP["flux_fac"], g["ky"], g["species"], Gc.shape[2])
    o = _PREP["out"]
    # one positioned write per frame (writing through a shared memmap from many processes
    # left ~10x the file size allocated on Lustre)
    for name, arr in (("frames.npy", X), ("phi.npy", phi_to_model(np.asarray(phi)))):
        path = os.path.join(o, name)
        mm = np.load(path, mmap_mode="r")
        off = mm.offset + row * arr.nbytes
        del mm
        fd = os.open(path, os.O_WRONLY)
        try:
            os.pwrite(fd, np.ascontiguousarray(arr, dtype=np.float32).tobytes(), off)
        finally:
            os.close(fd)
    return row, np.asarray(Q, np.float64), float(err)


def prep(args):
    import yaml
    from multiprocessing import get_context
    from stellargx.compute_moments_and_field import compute_kperp2
    from stellargx.gx_vit import GXDataModule
    from stellargx.latent_probe import geometry_from_meta

    set_layout(args.layout)
    dc = dict(yaml.safe_load(open("config/config.yaml"))["data"])
    dc.update(yaml.safe_load(open(args.preset))["data"])
    dc.update(use_ddstore=False, num_workers=0, Tin=1, target_gap=1, rollout_steps=1)
    dm = GXDataModule(**dc)
    dm.prepare_data()
    dm.setup("fit")
    ds = dm.train_ds.dataset
    tr, va = dm.train_ds.indices, dm.val_ds.indices  # window starts: pairs (i, i + 1)
    frames = sorted(set(tr) | {i + 1 for i in tr} | set(va) | {i + 1 for i in va})
    row = {f: r for r, f in enumerate(frames)}
    os.makedirs(args.out, exist_ok=True)
    meta = ds.meta_list[0]
    # no reads in the parent before forking: the lazily opened (dask-backed) files
    # deadlock in forked workers if the parent has used them; the shape comes from a worker
    ds._ds_cache = {}
    _PREP["ds"] = ds
    with get_context("fork").Pool(1) as pool:
        shape = pool.apply(_shape_of, (frames[0],))
    print(f"{len(frames)} frames ({len(tr)} train / {len(va)} val pairs), model layout {shape}, "
          f"{len(frames) * np.prod(shape) * 4 / 2**30:.0f} GiB", flush=True)
    np.lib.format.open_memmap(os.path.join(args.out, "frames.npy"), "w+", np.float32, (len(frames), *shape)).flush()
    np.lib.format.open_memmap(os.path.join(args.out, "phi.npy"), "w+", np.float32,
                              (len(frames), shape[4], shape[3], shape[5])).flush()
    exp_of = [ds._locate(f)[0] for f in frames]
    geo = np.stack([np.asarray(ds.meta_list[e]["geo"], np.float32) for e in exp_of])
    g = geometry_from_meta(meta)
    kperp2 = compute_kperp2(g["kx"], g["ky"], g["gds2"], g["gds21"], g["gds22"], g["bmag"], g["shat"])
    flux_fac = g["jacobian"] / np.sum(g["jacobian"] * g["grho"])
    if len(set(exp_of)) > 1:
        raise SystemExit("prep handles one run (the field solve uses one geometry); multi-run needs per-run geometry")
    Q = np.zeros((len(frames), NSP))
    t0 = time.time()
    # forked workers inherit ds (same frame selection: stride, stage-4 start) and read lazily
    _PREP.update(ds=ds, out=args.out, g=g, kperp2=kperp2, flux_fac=flux_fac)
    errs = []
    with get_context("fork").Pool(args.workers) as pool:
        for n, (r, q, err) in enumerate(pool.imap_unordered(_prep_frame, [(row[f], f) for f in frames], chunksize=4)):
            Q[r] = q
            errs.append(err)
            if n % 100 == 0:
                print(f"  {n}/{len(frames)} frames, {time.time() - t0:.0f} s", flush=True)
    print(f"round-trip error of the transform: max {max(errs):.2e} (relative to max |G|)", flush=True)
    fr = np.load(os.path.join(args.out, "frames.npy"), mmap_mode="r")
    sub = fr[np.linspace(0, len(frames) - 1, min(64, len(frames))).astype(int)]
    x_mean = sub.mean(axis=(0, 4, 5, 6), keepdims=True)[0]  # per channel x (m, l)
    x_std = sub.std(axis=(0, 4, 5, 6), keepdims=True)[0] + 1e-12
    ph = np.load(os.path.join(args.out, "phi.npy"), mmap_mode="r")
    psub = ph[np.linspace(0, len(frames) - 1, min(64, len(frames))).astype(int)]
    np.savez(os.path.join(args.out, "data.npz"),
             pairs_train=np.array([(row[i], row[i + 1]) for i in tr]), pairs_val=np.array([(row[i], row[i + 1]) for i in va]),
             frames=np.array(frames), Q=Q, geo=geo, x_mean=x_mean, x_std=x_std,
             phi_mean=np.float32(psub.mean()), phi_std=np.float32(psub.std()),
             Q_mean=Q.mean(0), Q_std=Q.std(0) + 1e-12, preset=args.preset, layout=LAYOUT)
    print(f"wrote {args.out}: Q mean {Q.mean(0).round(3)} std {Q.std(0).round(3)}", flush=True)


# ---------------------------------------------------------------- differentiable physics
def physops(args):
    """Write <out>/physops.npz: the GX field solve and heat flux of script/physics_scores.py as
    coefficient tensors on (theta, kx in FFT order, ky), for one run's geometry (taken from the
    step-0 file of --windows-from). Every operation of field_solve and of the flux summands is
    pointwise in (theta, kx, ky) and linear in G, so
      field_f   = sum_{s,m,l} CF[f, s, m, l] G[s, m, l]            f = phi, apar, bpar
      bar_{f,s} = sum_{m,l}   CB[f, s, m, l] G[s, m, l]            (p_bar, q_bar, qB_bar of species s)
      Q_s       = sum_f W[f, s] sum ff ky Im(conj(field_f) bar_{f,s})
    (Re[conj(i ky F) B] = ky Im(conj(F) B)). Checked against compute_heat_flux_st on a true frame."""
    from stellargx.compute_moments_and_field import Jfac, Jflr, JflrB, compute_heat_flux_st, compute_kperp2, field_solve
    from stellargx.physics_scores import geometry
    f0 = sorted(glob.glob(os.path.join(args.windows_from, "*_step_00.npz")))[0]
    z = np.load(f0)
    g = geometry(z)
    kx_fft = np.asarray(z["meta_kx_fft"][0], np.float64)
    kp = compute_kperp2(kx_fft, g["ky"], g["gds2"], g["gds21"], g["gds22"], g["bmag"], g["shat"])
    ff = g["jacobian"] / np.sum(g["jacobian"] * g["grho"])
    G0 = z["true_phys"][0]
    nsp, nm, nl = G0.shape[:3]
    sh = kp.shape
    CF = np.zeros((3, nsp, nm, nl, *sh))
    for s in range(nsp):
        for m in range(nm):
            for l in range(nl):
                E = np.zeros((nsp, nm, nl, *sh), complex)
                E[s, m, l] = 1.0
                for f, F in enumerate(field_solve(E, kp, g["bmag"], g["species"], g["beta"], nl, g["fphi"], g["fapar"], g["fbpar"])):
                    assert np.abs(F.imag).max() == 0
                    CF[f, s, m, l] = F.real
    CB = np.zeros((3, nsp, nm, nl, *sh))
    W = np.zeros((3, nsp))
    for s, sp in enumerate(g["species"]):
        b = kp * sp["temp"] * sp["mass"] / sp["z"] ** 2
        for l in range(nl):
            CB[0, s, 0, l] = Jfac(l, b)
            CB[0, s, 2, l] = Jflr(l, b) / math.sqrt(2)
            CB[1, s, 1, l] = Jfac(l, b) + Jflr(l, b)
            CB[1, s, 3, l] = Jflr(l, b) * math.sqrt(1.5)
            CB[2, s, 0, l] = Jfac(l, b) + Jfac(l - 1, b)
            CB[2, s, 2, l] = JflrB(l, b) / math.sqrt(2)
        pres = sp["dens"] * sp["temp"]
        W[:, s] = 2.0 * pres * np.array([1.0, -math.sqrt(sp["temp"] / sp["mass"]), sp["temp"] / sp["z"]])
    KF = ff[:, None, None] * g["ky"][None, None, :] * np.ones(sh)
    np.savez(os.path.join(args.out, "physops.npz"), CF=CF.astype(np.float32), CB=CB.astype(np.float32),
             W=W, KF=KF.astype(np.float32), source=f0)
    # check against the reference on the true frame (kx sorted -> FFT order)
    Gc = G0[..., 0].astype(np.float64) + 1j * G0[..., 1].astype(np.float64)
    phi, apar, bpar = field_solve(np.fft.ifftshift(Gc, axes=4), kp, g["bmag"], g["species"], g["beta"], nl,
                                  g["fphi"], g["fapar"], g["fbpar"])
    Q_ref = compute_heat_flux_st(np.fft.ifftshift(Gc, axes=4), phi, apar, bpar, kp, ff, g["ky"], g["species"], nl)
    ops = PhysOps(os.path.join(args.out, "physops.npz"), torch.device("cpu"), dtype=torch.float64)
    Q, S = ops(torch.as_tensor(np.fft.ifftshift(Gc, axes=4))[None])
    S_ref = (np.abs(phi) ** 2).sum(axis=(0, 1))
    print(f"physops: Q ref {Q_ref} torch {Q[0].numpy()}; spectrum max rel err "
          f"{np.abs(S[0].numpy() / S_ref - 1).max():.2e}", flush=True)


class PhysOps:
    """Torch heat flux and |phi|^2 ky spectrum of complex G (B, Nsp, Nm, Nl, theta, kx FFT order, ky)."""

    def __init__(self, path, dev, dtype=torch.float32):
        d = np.load(path)
        self.CF, self.CB, self.KF = (torch.as_tensor(d[k], dtype=dtype, device=dev) for k in ("CF", "CB", "KF"))
        self.W = torch.as_tensor(d["W"], dtype=dtype, device=dev)

    def __call__(self, G):
        CF, CB = self.CF.to(G.real.dtype), self.CB.to(G.real.dtype)
        F = torch.complex(torch.einsum("fsml...,bsml...->bf...", CF, G.real),
                          torch.einsum("fsml...,bsml...->bf...", CF, G.imag))            # (B, 3, th, kx, ky)
        Bb = torch.complex(torch.einsum("fsml...,bsml...->bfs...", CB, G.real),
                           torch.einsum("fsml...,bsml...->bfs...", CB, G.imag))         # (B, 3, Nsp, th, kx, ky)
        im = (F.conj()[:, :, None] * Bb).imag * self.KF.to(G.real.dtype)
        Q = torch.einsum("fs,bfs->bs", self.W.to(G.real.dtype), im.sum(dim=(-3, -2, -1)))
        S = (F[:, 0].abs() ** 2).sum(dim=(1, 2))                                          # (B, ky)
        return Q, S


def model_to_G(X, nky):
    """Torch inverse of the model layout (unnormalized X: (B, chans, m, l, th, x, y)) -> complex G
    (B, Nsp, m, l, th, kx FFT order, ky); differentiable."""
    X = X.float()
    if LAYOUT == "complex":
        X = X.reshape(X.shape[0], NSP, 4, *X.shape[2:])
        r = torch.complex(X[:, :, 0] + X[:, :, 2], X[:, :, 1] + X[:, :, 3])
        return torch.fft.fftn(r, dim=(-2, -1), norm="forward")
    X = X.reshape(X.shape[0], NSP, 2, *X.shape[2:])
    return torch.fft.rfftn(X[:, :, 0] + X[:, :, 1], dim=(-2, -1), norm="forward")[..., :nky]


# ---------------------------------------------------------------- model
def build_model(dim=256, res=(4, 4, 96, 83, 42), patch=(1, 1, 8, 5, 4), window=(4, 4, 2, 9, 4)):
    """res: (m, l, theta, x, y) of the model layout; channels from the layout (chans())."""
    from neugk.gyroswin.models.gyroswin import GyroSwinMultitask
    from neugk.models.layers import ContinuousConditionEmbed
    cond = [f"g{i:02d}" for i in range(N_GEO)]
    m = GyroSwinMultitask(
        dim=dim, outputs=["df", "phi", "flux"],
        df_base_resolution=list(res), phi_base_resolution=list(res[2:]),
        df_patch_size=list(patch), phi_patch_size=list(patch[2:]), df_window_size=list(window),
        phi_window_size=list(window[2:]), depth=[2], num_heads=[8], in_channels=chans(), out_channels=chans(),
        num_layers=1, use_checkpoint=False, drop_path=0.1, use_abs_pe=False, c_multiplier=2,
        merging_hidden_ratio=4.0, unmerging_hidden_ratio=8.0, conditioning=cond,
        cond_embed=ContinuousConditionEmbed(128, N_GEO), act_fn=torch.nn.GELU, patch_skip=True,
        modulation="film", decouple_mu=True, swin_bottleneck=True, use_rpb=True, use_rope=False,
        latent_cross_attn=True, separate_zf=True, detach_flux_latents=False, real_potens=True,
        flux_reduce="max", flux_num_heads=8, flux_depth=1, flux_cond_embed=None,
    )
    # two-species flux: widen the flux head's last layer from 1 to NSP outputs
    mlp = m.flux_head.flux_mlp
    lin = [(n, mod) for n, mod in mlp.named_modules() if isinstance(mod, torch.nn.Linear)][-1]
    parent = mlp.get_submodule(lin[0].rsplit(".", 1)[0]) if "." in lin[0] else mlp
    new = torch.nn.Linear(lin[1].in_features, NSP)
    setattr(parent, lin[0].rsplit(".", 1)[-1], new)
    return m, cond


class Frames(torch.utils.data.Dataset):
    """Pairs (a, b = a + 1 frame). With unrolls K > 0 the target is a stack of the
    frames b, b + 1, ..., b + K (pushforward: the model is rolled n <= K steps from a
    without gradient, then trained on frame b + n); only pairs with K contiguous
    frames after b are kept."""

    def __init__(self, out, pairs, shm=None, unrolls=0):
        src = shm or out
        self.X = np.load(os.path.join(src, "frames.npy"), mmap_mode="r")
        self.P = np.load(os.path.join(src, "phi.npy"), mmap_mode="r")
        d = np.load(os.path.join(out, "data.npz"))
        self.K = unrolls
        if unrolls:
            fr = d["frames"]
            ok = [all(b + i < len(fr) and fr[b + i] == fr[b] + i for i in range(unrolls + 1)) for _, b in pairs]
            pairs = pairs[np.array(ok, bool)]
        self.pairs, self.Q, self.geo = pairs, d["Q"], d["geo"]
        self.xm, self.xs = d["x_mean"], d["x_std"]
        self.pm, self.ps, self.qm, self.qs = float(d["phi_mean"]), float(d["phi_std"]), d["Q_mean"], d["Q_std"]

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        a, b = self.pairs[i]
        x = (self.X[a] - self.xm) / self.xs
        if self.K:
            rows = list(range(b, b + self.K + 1))
            y = (np.stack([self.X[r] for r in rows]) - self.xm) / self.xs
            phi = (np.stack([self.P[r] for r in rows]) - self.pm) / self.ps
            q = (self.Q[rows] - self.qm) / self.qs
        else:
            y = (self.X[b] - self.xm) / self.xs
            phi = (self.P[b] - self.pm) / self.ps
            q = (self.Q[b] - self.qm) / self.qs
        return (torch.from_numpy(np.ascontiguousarray(x, np.float32)), torch.from_numpy(np.ascontiguousarray(y, np.float32)),
                torch.from_numpy(np.ascontiguousarray(phi, np.float32)), torch.from_numpy(q.astype(np.float32)),
                torch.from_numpy(self.geo[b]))


def ramp(frac, start, end):
    """their linear loss scheduler: 0 before start, 1 after end (fractions of training)."""
    return float(min(1.0, max(0.0, (frac - start) / max(end - start, 1e-9))))


# ---------------------------------------------------------------- train
def train(args):
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP

    t_start = time.time()
    world = int(os.environ.get("SLURM_NTASKS", 1))
    rank = int(os.environ.get("SLURM_PROCID", 0))
    local = int(os.environ.get("SLURM_LOCALID", 0))
    n_dev = torch.cuda.device_count()
    torch.cuda.set_device(local % n_dev)
    dev = torch.device("cuda", local % n_dev)
    if world > 1:
        dist.init_process_group("nccl", rank=rank, world_size=world, device_id=dev)
    shm = None
    if args.shm:
        shm = f"/dev/shm/gyroswin-{os.environ.get('SLURM_JOB_ID', 'local')}"
        if local == 0:
            os.makedirs(shm, exist_ok=True)
            for f in ("frames.npy", "phi.npy"):
                if not os.path.exists(os.path.join(shm, f)):
                    shutil.copy(os.path.join(args.out, f), os.path.join(shm, f) + ".tmp")
                    os.rename(os.path.join(shm, f) + ".tmp", os.path.join(shm, f))
        if world > 1:
            dist.barrier()
    d = np.load(os.path.join(args.out, "data.npz"))
    tr, va = Frames(args.out, d["pairs_train"], shm, unrolls=args.unrolls), Frames(args.out, d["pairs_val"], shm)
    # delta (residual) scale: per channel x (m, l) std of (y - x) in normalized units, first 64 train pairs
    ds_np = np.ones_like(tr.xm)
    if args.predict_delta:
        dd = np.stack([(va.X[b] - va.X[a]) / tr.xs for a, b in d["pairs_train"][:64]])
        ds_np = dd.std(axis=(0, 4, 5, 6), keepdims=True)[0] + 1e-12
    dsc = torch.as_tensor(ds_np, dtype=torch.float32, device=dev)[None]
    samp = torch.utils.data.distributed.DistributedSampler(tr, world, rank, shuffle=True, seed=0) if world > 1 else None
    dl = torch.utils.data.DataLoader(tr, batch_size=args.batch, sampler=samp, shuffle=samp is None,
                                     num_workers=args.workers, drop_last=True, persistent_workers=args.workers > 0)
    set_layout(str(d["layout"]) if "layout" in d.files else "complex")
    model, cond = build_model(dim=args.dim, res=tuple(tr.X.shape[2:]))
    model = model.to(dev)
    # AdamW (decoupled decay): with Adam's coupled L2, weights without a task gradient
    # (the phi / flux branches while their loss weights ramp up from 0) are pushed to 0
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=1e-5)
    steps_per_epoch = len(dl)
    total = args.epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (1e-6 / args.lr) + (1 - 1e-6 / args.lr) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    ckpt_path = os.path.join(args.out, f"ckpt-{args.tag}.pt")
    epoch0 = 0
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        epoch0 = ck["epoch"] + 1
        if rank == 0:
            print(f"resumed from {ckpt_path} at epoch {epoch0}", flush=True)
    if args.init_from and epoch0 == 0:  # fine-tune: model weights only, fresh optimizer and schedule
        model.load_state_dict(torch.load(args.init_from, map_location="cpu", weights_only=False)["model"])
        if args.predict_delta:
            ds_np = torch.load(args.init_from, map_location="cpu", weights_only=False)["delta_scale"]
            dsc = torch.as_tensor(ds_np, dtype=torch.float32, device=dev)[None]
        if rank == 0:
            print(f"initialized from {args.init_from}", flush=True)
    phys = None
    if args.phys_flux_weight > 0 or args.phys_spec_weight > 0:
        phys = PhysOps(os.path.join(args.out, "physops.npz"), dev)
        xm_t = torch.as_tensor(tr.xm, dtype=torch.float32, device=dev)[None]
        xs_t = torch.as_tensor(tr.xs, dtype=torch.float32, device=dev)[None]
        qs_t = torch.as_tensor(tr.qs, dtype=torch.float32, device=dev)[None]
        nky = phys.KF.shape[-1]

        def phys_loss(pred_n, y_n):
            """flux: squared error of Q_s(pred) in units of the training std of Q_s; spectrum: mean
            squared log10 error of the |phi|^2 ky spectrum (both from the field solve of the frames)."""
            Qp, Sp = phys(model_to_G(pred_n * xs_t + xm_t, nky))
            with torch.no_grad():
                Qt, St = phys(model_to_G(y_n * xs_t + xm_t, nky))
            lq = ((Qp - Qt) / qs_t).pow(2).mean()
            ls = (torch.log10(Sp + 1e-30) - torch.log10(St + 1e-30)).pow(2).mean()
            return lq, ls
    ddp = DDP(model, device_ids=[dev.index]) if world > 1 else model
    n_par = sum(p.numel() for p in model.parameters())
    if rank == 0:
        print(f"GyroSwin {n_par / 1e6:.1f}M params; {len(tr)} train / {len(va)} val pairs; "
              f"{steps_per_epoch} steps/epoch x {world} ranks x batch {args.batch}", flush=True)
    log = open(os.path.join(args.out, f"train-{args.tag}.log"), "a") if rank == 0 else None
    ep_time = None
    for epoch in range(epoch0, args.epochs):
        t_ep = time.time()
        if samp is not None:
            samp.set_epoch(epoch)
        frac = epoch / args.epochs
        w_phi = 0.1 * (1.0 if args.init_from else ramp(frac, 0.5, 0.7))
        w_flux = args.flux_weight * (1.0 if args.init_from else ramp(frac, 0.7, 0.9))
        ddp.train()
        acc = np.zeros(6)
        n_max = args.unrolls if frac >= args.unroll_start else 0
        for x, y, phi, q, geo in dl:
            x, y, phi, q, geo = (t.to(dev, non_blocking=True) for t in (x, y, phi, q, geo))
            kw = {c: geo[:, i : i + 1] for i, c in enumerate(cond)}
            if args.shift_aug:  # binormal shift: an integer roll along y, the same for all of a sample's frames
                sh = int(torch.randint(x.shape[-1], (1,)))
                x, y, phi = x.roll(sh, -1), y.roll(sh, -1), phi.roll(sh, -1)
            if args.unrolls:  # pushforward: roll n steps without gradient, train on frame n
                n = int(torch.randint(1, n_max + 1, (1,))) if (n_max and float(torch.rand(1)) < args.unroll_prob) else 0
                if world > 1:  # same n on every rank (DDP)
                    nt = torch.tensor([n], device=dev)
                    dist.broadcast(nt, 0)
                    n = int(nt)
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    for _ in range(n):
                        o = model(x, **kw)["df"].float()
                        x = x + o * dsc if args.predict_delta else o
                y, phi, q = y[:, n], phi[:, n], q[:, n]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = ddp(x, **kw)
            tgt = (y - x) / dsc if args.predict_delta else y
            l_df = (out["df"].float() - tgt).pow(2).mean()
            l_phi = (out["phi"].float().reshape(phi.shape) - phi).pow(2).mean()
            l_q = (out["flux"].float().reshape(q.shape) - q).pow(2).mean()
            loss = l_df + w_phi * l_phi + w_flux * l_q
            l_pq = l_ps = torch.zeros((), device=dev)
            if phys is not None:
                pred_n = x + out["df"].float() * dsc if args.predict_delta else out["df"].float()
                l_pq, l_ps = phys_loss(pred_n, y)
                loss = loss + args.phys_flux_weight * l_pq + args.phys_spec_weight * l_ps
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            opt.step()
            sched.step()
            acc += [loss.item(), l_df.item(), l_phi.item(), l_q.item(), l_pq.item(), l_ps.item()]
        acc /= max(1, steps_per_epoch)
        msg = f"epoch {epoch}: loss {acc[0]:.4f} df {acc[1]:.4f} phi {acc[2]:.4f} flux {acc[3]:.4f} (w_phi {w_phi:.3f} w_flux {w_flux:.3f})"
        if phys is not None:
            msg += f" physQ {acc[4]:.4f} physS {acc[5]:.4f}"
        if epoch % args.val_every == 0 or epoch == args.epochs - 1:
            ddp.eval()
            v = np.zeros(5)
            idx = list(range(rank, len(va), world))[: args.val_max]
            with torch.no_grad():
                for i in idx:
                    x, y, phi, q, geo = (t[None].to(dev) for t in va[i])
                    kw = {c: geo[:, j : j + 1] for j, c in enumerate(cond)}
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        out = model(x, **kw)
                    pred = x + out["df"].float() * dsc if args.predict_delta else out["df"].float()
                    v += [(pred - y).pow(2).mean().item(),
                          (out["phi"].float().reshape(phi.shape) - phi).pow(2).mean().item(),
                          (out["flux"].float().reshape(q.shape) - q).pow(2).mean().item(), 0.0, 0.0]
                    if phys is not None:
                        lq, ls = phys_loss(pred, y)
                        v[-2:] += [lq.item(), ls.item()]
            v = torch.tensor(np.r_[v, len(idx)], device=dev, dtype=torch.float64)
            if world > 1:
                dist.all_reduce(v)
            v = (v[:5] / v[5].clamp(min=1)).tolist()
            msg += f" | val df {v[0]:.4f} phi {v[1]:.4f} flux {v[2]:.4f}"
            if phys is not None:
                msg += f" physQ {v[3]:.4f} physS {v[4]:.4f}"
        ep_time = time.time() - t_ep
        if rank == 0:
            msg += f" | {ep_time:.0f} s"
            print(msg, flush=True)
            log.write(msg + "\n")
            log.flush()
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "epoch": epoch, "args": vars(args), "delta_scale": ds_np}, ckpt_path + ".tmp")
            os.replace(ckpt_path + ".tmp", ckpt_path)
        if (time.time() - t_start) / 60 + 2 * ep_time / 60 > args.max_minutes:
            if rank == 0:
                print(f"stopping at epoch {epoch} for the time limit; resume with the same command", flush=True)
            break
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


# ---------------------------------------------------------------- predict
def predict(args):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d = np.load(os.path.join(args.out, "data.npz"))
    ck = torch.load(os.path.join(args.out, f"ckpt-{args.tag}.pt"), map_location="cpu", weights_only=False)
    set_layout(str(d["layout"]) if "layout" in d.files else "complex")
    res = tuple(np.load(os.path.join(args.out, "frames.npy"), mmap_mode="r").shape[2:])
    model, cond = build_model(dim=ck["args"]["dim"], res=res)
    model.load_state_dict(ck["model"])
    model.to(dev).eval()
    xm, xs = d["x_mean"], d["x_std"]
    files = sorted(glob.glob(os.path.join(args.windows_from, "*_step_*.npz")))
    wins = sorted({f.rsplit("_step_", 1)[0] for f in files})
    os.makedirs(args.pred_out, exist_ok=True)
    print(f"{len(wins)} windows from {args.windows_from}; model from epoch {ck['epoch']}", flush=True)
    for w in wins:
        steps = sorted(glob.glob(w + "_step_*.npz"))
        z0 = np.load(steps[0])
        geo = torch.as_tensor(z0["meta_geo"].reshape(1, -1), dtype=torch.float32, device=dev)
        kw = {c: geo[:, j : j + 1] for j, c in enumerate(cond)}
        cur = (to_model(z0["true_phys"][0]) - xm) / xs
        for k, f in enumerate(steps):
            z = dict(np.load(f))
            if k > 0:
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    out = model(torch.as_tensor(cur[None], dtype=torch.float32, device=dev), **kw)
                o = out["df"].float()[0].cpu().numpy()
                cur = cur + o * ck["delta_scale"] if ck["args"].get("predict_delta") else o
                G = from_model(cur * xs + xm, nky=z0["true_phys"].shape[-2])
            else:
                G = z0["true_phys"][0]
            z["pred_phys"] = G[None]
            z["pred"] = G[None]
            z["true"] = z["true_phys"]
            np.savez(os.path.join(args.pred_out, os.path.basename(f)), **z)
        print(f"  {os.path.basename(w)}: {len(steps)} steps", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("prep", "physops", "train", "predict"))
    ap.add_argument("--out", required=True, help="prepared-data / checkpoint directory")
    ap.add_argument("--preset", default="config/data-ONE.yaml")
    ap.add_argument("--layout", choices=("complex", "real"), default="complex",
                    help="prep: complex = GyroSwin's (complex inverse FFT, re/im channels); real = physical real field "
                         "(real inverse FFT on an odd y grid of 2 (nky - 1) + 1 points)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--tag", default="small")
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--batch", type=int, default=2, help="per GPU")
    ap.add_argument("--epochs", type=int, default=500)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--flux-weight", type=float, default=0.1)
    ap.add_argument("--val-every", type=int, default=10)
    ap.add_argument("--val-max", type=int, default=32, help="validation pairs per rank")
    ap.add_argument("--max-minutes", type=float, default=110)
    ap.add_argument("--shm", action="store_true", help="copy frames to /dev/shm once per node")
    ap.add_argument("--predict-delta", action="store_true", help="predict the change from the current frame (their training.predict_delta)")
    ap.add_argument("--shift-aug", action="store_true", help="random binormal shift (integer roll along y) per batch")
    ap.add_argument("--unrolls", type=int, default=0, help="pushforward: max model steps rolled without gradient")
    ap.add_argument("--unroll-prob", type=float, default=0.5, help="probability of an unrolled step once unrolling starts")
    ap.add_argument("--unroll-start", type=float, default=0.2, help="fraction of training before unrolling starts")
    ap.add_argument("--init-from", help="train: start from this checkpoint's model weights (fresh optimizer; "
                    "phi / flux head weights on from the start)")
    ap.add_argument("--phys-flux-weight", type=float, default=0.0,
                    help="weight of the heat flux of the predicted frame (field solve; units of the training std of Q)")
    ap.add_argument("--phys-spec-weight", type=float, default=0.0,
                    help="weight of the mean squared log10 error of the predicted frame's |phi|^2 ky spectrum")
    ap.add_argument("--windows-from")
    ap.add_argument("--pred-out")
    args = ap.parse_args()
    {"prep": prep, "physops": physops, "train": train, "predict": predict}[args.stage](args)


if __name__ == "__main__":
    main()
