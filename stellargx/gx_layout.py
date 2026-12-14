"""Layout conversions of GX distribution functions and differentiable heat-flux operators.

G arrives as (Nsp, m, l, theta, kx sorted, ky, re/im), as the data loader gives it. The conversions map it to a
real-space model layout and back (complex or real inverse FFT over (kx, ky)). `physops` writes, for one run's
geometry, the GX field solve and heat flux as coefficient tensors on (theta, kx, ky); `PhysOps` applies them in torch,
so heat flux and the |phi|^2 ky spectrum of a decoded or predicted frame are differentiable.

usage: python -m stellargx.gx_layout physops --out <dir> --windows-from <prediction directory>
"""

import argparse
import glob
import math
import os

import numpy as np  # noqa: E402
import torch  # noqa: E402

NSP = 2
LAYOUT = "complex"  # "complex" (complex inverse FFT, re/im channels) or "real" (see to_model_real)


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
# ---------------------------------------------------------------- differentiable physics
def physops(args):
    """Write <out>/physops.npz: the GX field solve and heat flux of stellargx/physics_scores.py as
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


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("physops",))
    ap.add_argument("--out", required=True, help="output directory for physops.npz")
    ap.add_argument("--windows-from", required=True, help="prediction directory whose step-0 file gives the run's geometry")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    physops(args)


if __name__ == "__main__":
    main()
