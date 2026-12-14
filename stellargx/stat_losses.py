"""Proper scoring rules and window statistics for the probabilistic pipeline (PROB-PLAN.md 2.5).

Members are always a separate tensor axis; truth values carry no gradient.

    fcrps(x, y)      x (..., M), y (...)        fair CRPS per element
    fes(x, y)        x (..., M, D), y (..., D)  fair energy score (L2 over D) per element
    window_functionals(traj, lags)   traj (..., M, H, D) -> (..., M, F): per-member time mean, time std and
                                     lag autocorrelations of every dimension over its own H steps
    acf_at_lags(x, lags)             x (..., H) -> (..., len(lags))

Physics helpers (signed heat flux, k_y spectrum, RMS, zonal share of a batch of frames; the GyroSwin
PhysOps einsums for a fixed geometry) are appended below by stellargx/stoch_decoder.py's author and are the
ONLY flux functionals to be used in a loss: _compute_flux_loss's log|Q| is sign-blind.
"""

import torch


def fcrps(x, y):
    """Fair CRPS of M members x (..., M) against y (...):
    (1/M) sum_m |x_m - y| - (1/(2 M (M-1))) sum_{m != m'} |x_m - x_m'|.  M = 1 -> |x - y|."""
    y = y.detach()
    M = x.shape[-1]
    term1 = (x - y.unsqueeze(-1)).abs().mean(-1)
    if M == 1:
        return term1
    diff = (x.unsqueeze(-1) - x.unsqueeze(-2)).abs().sum((-1, -2))  # sum over all ordered pairs, diagonal 0
    return term1 - diff / (2 * M * (M - 1))


def fes(x, y):
    """Fair energy score of M members x (..., M, D) against y (..., D), L2 norm over D."""
    y = y.detach()
    M = x.shape[-2]
    term1 = torch.linalg.vector_norm(x - y.unsqueeze(-2), dim=-1).mean(-1)
    if M == 1:
        return term1
    diff = torch.linalg.vector_norm(x.unsqueeze(-2) - x.unsqueeze(-3), dim=-1).sum((-1, -2))
    return term1 - diff / (2 * M * (M - 1))


def acf_at_lags(x, lags):
    """Sample autocorrelation of x (..., H) at the given lags (each < H), using the window's own mean and
    variance -> (..., len(lags))."""
    H = x.shape[-1]
    xc = x - x.mean(-1, keepdim=True)
    var = (xc ** 2).mean(-1).clamp_min(1e-12)
    out = []
    for k in lags:
        if k >= H:
            raise ValueError(f"lag {k} >= window length {H}")
        out.append((xc[..., : H - k] * xc[..., k:]).mean(-1) / var)
    return torch.stack(out, -1)


def acf_cum(x, K):
    """sum_{k=1..K} of the sample autocorrelation of x (..., H) (FFT; each lag normalized by its H - k pairs and the
    window's own variance) -> (...). NaN where H <= K. Why (2026-10-12 14:1x): the per-lag ACF term sits at its
    estimation floor (0.05-0.07 over 800-step rollouts x 32 trajectories) while the rolled memory is 0.7-0.9 of truth;
    the lag sum is the integrated memory (the harness quantity, up to the first zero crossing) with the per-lag
    noise averaged out, so a 10-30% memory deficit is visible above the floor."""
    H = x.shape[-1]
    out = torch.full(x.shape[:-1], float("nan"), device=x.device, dtype=x.dtype)
    if H <= K:
        return out
    xc = x - x.mean(-1, keepdim=True)
    var = (xc ** 2).mean(-1).clamp_min(1e-12)
    f = torch.fft.rfft(xc, n=2 * H)
    ac = torch.fft.irfft(f * f.conj(), n=2 * H)[..., 1 : K + 1]
    cnt = torch.arange(H - 1, H - K - 1, -1, device=x.device, dtype=x.dtype).clamp_min(1.0)
    return (ac / cnt / var.unsqueeze(-1)).sum(-1)


def window_functionals(traj, lags=(8, 32)):
    """traj (..., M, H, D) -> (..., M, D * (2 + len(lags))): [time mean_d, time std_d, acf_lag_d ...],
    each computed per member over its own H steps."""
    mean = traj.mean(-2)
    std = traj.std(-2, unbiased=False)
    lags = [k for k in lags if k < traj.shape[-2]]
    parts = [mean, std]
    if lags:
        ac = acf_at_lags(traj.transpose(-1, -2), lags)  # (..., M, D, n_lags)
        parts.append(ac.flatten(-2))
    return torch.cat(parts, -1)


def truth_functionals(true, lags=(8, 32)):
    """true (..., H, D) -> (..., D * (2 + len(lags))), same layout as window_functionals with M = 1."""
    return window_functionals(true.unsqueeze(-3), lags).squeeze(-2)


# ---------------------------------------------------------------- physics helpers (PROB-PLAN.md 2.4)
# Appended by the generative-decoder implementation (stellargx/stoch_decoder.py). All flux functionals
# below are SIGNED; nothing here takes log|Q|.

_SIGMA_Q = (1.389, 0.1635)  # run ONE std of the signed heat flux per species (ion, electron)


def frame_rms(G, per_ml=False):
    """G (B, Nsp, Nm, Nl, th, kx, ky, 2) -> RMS per species (B, Nsp) [per_ml: per (species, m, l)
    (B, Nsp, Nm, Nl)], as long_rollout.diag_np: sqrt of the mean of G^2 over the remaining axes."""
    dims = (4, 5, 6, 7) if per_ml else (2, 3, 4, 5, 6, 7)
    return (G.double() ** 2).mean(dim=dims).sqrt()


def zonal_share(G):
    """G (B, Nsp, Nm, Nl, th, kx, ky, 2) -> share of each species' |G|^2 in the k_y = 0 column (B, Nsp)."""
    G2 = G.double() ** 2
    tot = G2.sum(dim=(2, 3, 4, 5, 6, 7))
    zon = G2[..., 0, :].sum(dim=(2, 3, 4, 5, 6))
    return zon / tot.clamp_min(1e-300)


def repeat_meta(meta, M):
    """Tile every batched tensor of a meta dict M times along the batch axis (sample-major order,
    matching samples.reshape(M * B, ...))."""
    out = {}
    for k, v in meta.items():
        if torch.is_tensor(v) and v.ndim >= 1:
            out[k] = v.repeat(M, *([1] * (v.ndim - 1)))
        elif isinstance(v, (list, tuple)):
            out[k] = list(v) * M
        else:
            out[k] = v
    return out


def physics_of(G_norm, mode_scale, meta, Nl):
    """Differentiable GX physics of a batch of frames in the AE's normalized units.

    G_norm (B, Nsp, Nm, Nl, th, kx sorted, ky, 2) real; mode_scale (B,) or (B, Nsp) (the loader's
    per-frame scale, meta['mode_scale']); meta: the batched meta dict of the data module (every key of
    LitGXViT._FLUX_META_KEYS, per-sample geometry and species arrays, kx_fft in FFT order).

    Lifted from LitGXViT._compute_flux_loss: de-normalize by mode_scale, roll kx_fft to the loader's
    sorted order, batched geometry, float64 field solve (k = 0 mode zeroed), signed fluxes.
    Returns dict(Q (B, Nsp) SIGNED heat flux, Gamma (B, Nsp) particle flux, S (B, Nky) = sum over
    (theta, kx) of |Phi|^2, Phi (B, th, kx, ky) complex128, rms (B, Nsp) RMS of the physical frame,
    rms_ml (B, Nsp, Nm, Nl), zonal (B, Nsp) share of the k_y = 0 column). All float64.
    """
    from stellargx.gx_vit import LitGXViT, _torch_field_solve, _torch_heat_and_particle_flux, _torch_kperp2

    missing = [k for k in LitGXViT._FLUX_META_KEYS if k not in meta]
    if missing:
        raise RuntimeError(f"physics_of needs the batch geometry in meta, missing: {missing}")
    device, dt = G_norm.device, torch.float64

    def g(k):
        return torch.as_tensor(meta[k]).to(device=device, dtype=dt)

    gds2, gds21, gds22, bmag = g("gds2"), g("gds21"), g("gds22"), g("bmag")
    jacobian, grho_big = g("jacobian"), g("grho_big")
    kx_fft, ky, shat, beta = g("kx_fft"), g("ky"), g("shat"), g("beta")
    fphi = float(torch.as_tensor(meta["fphi"]).reshape(-1)[0])
    fapar = float(torch.as_tensor(meta["fapar"]).reshape(-1)[0])
    fbpar = float(torch.as_tensor(meta["fbpar"]).reshape(-1)[0])
    n_sp = G_norm.shape[1]
    species = [dict(z=g("species_z")[:, sp], mass=g("species_mass")[:, sp], dens=g("species_dens")[:, sp],
                    temp=g("species_temp")[:, sp]) for sp in range(n_sp)]
    # G has k_x in sorted order (loader roll), meta['kx_fft'] is FFT order: roll it the same way.
    kx_sorted = torch.roll(kx_fft, kx_fft.shape[-1] // 2, dims=-1)
    kperp2 = _torch_kperp2(kx_sorted, ky, gds2, gds21, gds22, bmag, shat)  # (B, Nz, Nkx, Nky)
    flux_fac = jacobian / (jacobian * grho_big).sum(dim=1, keepdim=True)  # (B, Nz)

    ms = torch.as_tensor(mode_scale).to(device=device, dtype=dt)
    Gc = torch.view_as_complex(G_norm.float().contiguous()).to(torch.complex128)
    if ms.ndim == 1:
        ms_exp = ms.view(ms.shape[0], *([1] * (Gc.ndim - 1)))
    else:
        ms_exp = ms.view(ms.shape[0], ms.shape[1], *([1] * (Gc.ndim - 2)))
    G_phys = Gc * ms_exp
    Phi, Apar, Bpar = _torch_field_solve(G_phys, kperp2, bmag, species, beta, Nl, fphi, fapar, fbpar)
    HQ, HP = _torch_heat_and_particle_flux(G_phys, Phi, Apar, Bpar, kperp2, flux_fac, ky, species, Nl)
    S = Phi.abs().square().sum(dim=(1, 2))  # (B, Nky)
    G_phys_ri = torch.view_as_real(G_phys)
    return dict(Q=HQ, Gamma=HP, S=S, Phi=Phi, rms=frame_rms(G_phys_ri), rms_ml=frame_rms(G_phys_ri, per_ml=True),
                zonal=zonal_share(G_phys_ri))


def slice_es(samples, truth, w_ml, w_sp, eps=1e-12, relative=False):
    """Fair energy score of M decoded frames per (species, m, l, k_y) slice, weighted and averaged.

    samples (M, B, Nsp, Nm, Nl, th, kx, ky, 2), truth (B, Nsp, Nm, Nl, th, kx, ky, 2) (no gradient),
    w_ml (Nm, Nl), w_sp (Nsp). ||.||_b is the L2 norm over (theta, kx, re/im) of slice b; the score is
    sum_b w_b fES_b / sum_b w_b with w_b = w_ml[m, l] w_sp[sp], then the mean over the batch.
    M = 1 reduces to the weighted L2 frame error. relative=True divides every slice's score by the truth
    slice's norm (no gradient), so the term is O(1) like the flux CRPS and the spectrum score. Returns a scalar."""
    truth = truth.detach()
    M = samples.shape[0]

    def nrm(d):  # (B, Nsp, Nm, Nl, th, kx, ky, 2) -> (B, Nsp, Nm, Nl, ky)
        return (d.float().square().sum(dim=(4, 5, 7)) + eps).sqrt()

    term1 = sum(nrm(samples[m] - truth) for m in range(M)) / M
    if M > 1:
        pair = sum(nrm(samples[m] - samples[m2]) for m in range(M) for m2 in range(m + 1, M))
        es = term1 - pair / (M * (M - 1))  # = sum over ordered pairs / (2 M (M - 1))
    else:
        es = term1
    if relative:
        es = es / nrm(truth).detach()
    w = (w_ml.to(es)[None, :, :, None] * w_sp.to(es)[:, None, None, None]).expand(*es.shape[1:])
    return (es * w).sum(dim=(1, 2, 3, 4)).mean() / w.sum()


class PhysOpsSorted:
    """GyroSwin PhysOps (stellargx/gx_layout.py) for a fixed geometry (gyroswin/<run>/physops.npz),
    taking PHYSICAL frames in the loader layout (B, Nsp, Nm, Nl, th, kx sorted, ky, 2):
    complex G, k_x ifftshifted to FFT order, then the einsums -> (Q (B, Nsp) signed, S (B, Nky))."""

    def __init__(self, path, device="cpu", dtype=torch.float64):
        from stellargx.gx_layout import PhysOps
        self.ops = PhysOps(path, torch.device(device), dtype=dtype)
        self.dtype = dtype
        self.cdtype = torch.complex128 if dtype == torch.float64 else torch.complex64

    def __call__(self, G_phys):
        Gc = torch.view_as_complex(G_phys.float().contiguous()).to(self.cdtype)
        Gc = torch.fft.ifftshift(Gc, dim=5)
        return self.ops(Gc)
