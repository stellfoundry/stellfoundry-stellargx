#!/usr/bin/env -S python3 -u

"""
Compute gyrokinetic moments (Density, Upar, Tpar, Tperp) and electromagnetic
fields (Phi, Apar, Bpar) from G in gx-output.nc.  Compare against reference
values stored in the same file.

Input: gx-output.nc produced by exp-summarize.py --include_dist
       gx.in in the same directory (for beta, species, field-solver flags)

━━━ Moments (src/moments.cu:25-47, src/diagnostic_classes.cu:1047-1112) ━━━━━
  Direct slices of G — no integration required:
    Density : G[:, m=0, l=0, :]          scale ×1
    Upar    : G[:, m=1, l=0, :]          scale ×1
    Tpar    : G[:, m=2, l=0, :]          scale ×√2
    Tperp   : G[:, m=0, l=1, :]          scale ×1

  Real-space: irfft2 with zero-padding (kx: Nkx→Nx, ky: Nky→Nyc) × Nx×Ny,
  correcting for GX's 1/(Nx×Ny) forward-FFT normalization
  (mask_and_scale_kernel, src/device_funcs.cu:1291).

━━━ Fields (src/solver.cu:105-169, src/device_funcs.cu:2429-2585) ━━━━━━━━━━
  b_s      = kperp2(kx,ky,z) × rho2_s        rho2_s = T_s m_s / z_s²
  nbar     = Σ_s Σ_l  Jflr(l,b_s) × G[s,m=0,l] × n_s z_s
  jparbar  = Σ_s Σ_l  Jflr(l,b_s) × G[s,m=1,l] × jparfac_s
  jperpbar = Σ_s Σ_l JflrB(l,b_s) × B⁻² × G[s,m=0,l] × jperpfac_s

  All-kinetic + Bpar (fbpar > 0):
    QPhi = Σ_s n_s z_s/T_s × (1 − Σ_l Jflr²)
    QB   = Σ_s (−n_s z_s) × Σ_l Jflr JflrB
    APhi = Σ_s n_s z_s × β/2 × B⁻² × Σ_l Jflr JflrB
    AB   = 1 + Σ_s n_s T_s × β/2 × B⁻² × Σ_l JflrB²
    Phi  = fphi  × (AB nbar  − QB  jperpbar) / (QPhi AB − QB APhi)
    Bpar = fbpar × (QPhi jperpbar − APhi nbar) / (QPhi AB − QB APhi)

  Apar (independent):
    ampereParFac = kperp2 B² + β/2 × Σ_s n_s z_s²/m_s × Σ_l Jflr²
    Apar = fapar × jparbar / ampereParFac

  kperp2 = (ky(ky gds2 + 2(kx/shat) gds21) + (kx/shat)² gds22) / B²
  Jflr(l, b) = (−b/2)^l / l! × exp(−b/2)   (src/device_funcs.cu:131)
  JflrB(l, b) = Jflr(l,b) + Jflr(l−1,b)    (src/device_funcs.cu:150)

━━━ Heat Flux (src/device_funcs.cu:1927, src/diagnostic_classes.cu:255) ━━━━━
  Turbulent heat flux per species, summed over all (kx, ky, z):

    Jfac(l,b)   = 1.5·Jflr(l,b) + JflrA(l,b)
    JflrA(l,b)  = l·Jflr(l−1,b) + 2l·Jflr(l,b) + (l+1)·Jflr(l+1,b)

    p_bar  = Σ_l  Jfac(l,b)·G[m=0,l]  + 1/√2·Jflr(l,b)·G[m=2,l]
    q_bar  = Σ_l  Jfac(l,b)·G[m=1,l]  + Jflr(l,b)·(√1.5·G[m=3,l] + G[m=1,l])
    qB_bar = Σ_l (Jfac(l,b)+Jfac(l−1,b))·G[m=0,l]  + 1/√2·JflrB(l,b)·G[m=2,l]

    Q[s,kx,ky,z] = pres_s · Re[ conj(i ky Phi)·p_bar
                                − vts_s·conj(i ky Apar)·q_bar
                                + tzs_s·conj(i ky Bpar)·qB_bar ] × 2 × flux_fac[z]

    HeatFlux_st[s] = Σ_{kx,ky,z} Q[s,kx,ky,z]

  where  pres_s = n_s T_s,  vts_s = √(T_s/m_s),  tzs_s = T_s/z_s,
  and    flux_fac[z] = jacobian[z] / Σ_z' jacobian[z']·grho[z'].
  The ×2 accounts for the one-sided ky spectrum (reality condition);
  the ky=0 term vanishes automatically since i·ky·Phi = 0.

━━━ Precision note ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  GX runs in float32.  The QPhi denominator involves (1 − Σ Jflr²), which
  suffers catastrophic cancellation at small kperp2 (b_s ≈ 0), especially
  for ky=0 zonal modes.  This script uses float64 and is therefore more
  accurate than the stored big.nc values.  Expected residuals vs big.nc:
    Moments        : ~1e-7 relative  (float32 machine epsilon)
    Phi  ky=0      : ~1e-4 relative  (float32 precision loss in QPhi)
    Phi  ky>0      : ~1e-5 relative  (float32 rounding)
    Apar, Bpar     : ~1e-7 relative  (float32 machine epsilon)
    HeatFlux_st    : ~1e-6 relative  (float32 machine epsilon)

━━━ Usage ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  # expdir mode — reads raw gx.restart.nc / gx.big.nc directly
  python -m stellargx.compute_moments_and_field \
      exp-w7x_ref_3/group1.0/exp-n125-fp1.0-1.0-tp5.0-5.0/ -t 600

  # expdir mode, Campaign #3 — G from the gx.gdist.nc* snapshot nearest to
  # t=7.25 (m < 4 only, enough for moments/fields/fluxes), references from
  # the gx.big.nc* entry at that time (--source auto picks gdist here)
  python -m stellargx.compute_moments_and_field \
      exp4-w7x_ref_21/exp-n125-s0.042-z0.0-fp0.5-0.5-tp1.0-3.0/ -t 7.25

  # produce merged gx-output.nc first (requires --include_dist for G)
  python exp-summarize.py \
      exp-w7x_ref_3/group1.0/exp-n125-fp1.0-1.0-tp5.0-5.0/ --include_dist

  # file mode — reads merged gx-output.nc
  python -m stellargx.compute_moments_and_field \
      exp-w7x_ref_3/group1.0/exp-n125-fp1.0-1.0-tp5.0-5.0/gx-output.nc -t 600
"""

import argparse
import configparser
import glob
import math
import os
import re
import types

import matplotlib

# matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from natsort import natsorted

# ── Moment definitions: (name, m, l, scale, nc_var_k, nc_var_xy) ─────────────
MOMENTS = [
    ("Density", 0, 0, 1.0, "Density", "DensityXY"),
    ("Upar", 1, 0, 1.0, "Upar", "UparXY"),
    ("Tpar", 2, 0, np.sqrt(2.0), "Tpar", "TparXY"),
    ("Tperp", 0, 1, 1.0, "Tperp", "TperpXY"),
]


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Moment helpers
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


def extract_moment(G_np, m, l, scale=1.0):
    """
    Extract moment slice from G numpy array.
    G_np: (Nspecies, Nm, Nl, Nz, Nkx, Nky, ri) numpy array
    Returns complex (Nspecies, Nz, Nkx, Nky) in FFT kx order.
    """
    return (G_np[:, m, l, :, :, :, 0] + 1j * G_np[:, m, l, :, :, :, 1]) * scale


def moment_to_xy(mom_k, Nx, Ny, Nkx_pos, Nkx_neg):
    """
    Transform k-space moment to real space via irfft2 with zero-padding.
    mom_k: complex (Nspecies, Nz, Nkx, Nky) in FFT kx order.
    Returns real (Nspecies, Nz, Nx, Ny).
    The ×Nx×Ny factor corrects for GX's 1/(Nx×Ny) forward-FFT normalization.
    """
    Nyc = 1 + Ny // 2
    Nsp, Nz_loc, _, Nky = mom_k.shape
    padded = np.zeros((Nsp, Nz_loc, Nx, Nyc), dtype=complex)
    padded[:, :, :Nkx_pos, :Nky] = mom_k[:, :, :Nkx_pos, :]
    padded[:, :, Nx - Nkx_neg :, :Nky] = mom_k[:, :, Nkx_pos:, :]
    return np.fft.irfft2(padded, s=(Nx, Ny), axes=(2, 3)) * (Nx * Ny)


def load_moment_ref(ds, nc_var_k, nc_var_xy, tidx=-1):
    """
    Load moment at time index tidx from gx-output.nc.
    k-space dims:  (time, s, ky, kx, theta, ri)
    XY dims:       (time, s, y,  x,  theta)
    Returns:
      mom_k:  complex (Nspecies, Nz, Nkx_sorted, Nky)
      mom_xy: real    (Nspecies, Ny, Nx, Nz)
    """
    d = ds[nc_var_k].isel(time=tidx)
    mom_k = d.isel(ri=0).values + 1j * d.isel(ri=1).values  # (s, ky, kx, theta)
    mom_k = mom_k.transpose(0, 3, 2, 1)  # (s, theta, kx, ky)
    mom_xy = ds[nc_var_xy].isel(time=tidx).values  # (s, y, x, theta)
    return mom_k, mom_xy


def check_moment(name, mom_k_ours, mom_xy_ours, mom_k_ref, mom_xy_ref, iz):
    """Print k-space and real-space agreement stats at z midplane."""
    diff_k = np.abs(np.fft.fftshift(mom_k_ours, axes=2) - mom_k_ref)
    scale_k = np.abs(mom_k_ref).max()
    print(
        f"  🌊 k-space: max|diff| = {diff_k.max():.3e}  rel = {diff_k.max()/scale_k:.3e}"
    )
    if mom_xy_ref is None:
        return
    for is_ in range(mom_xy_ours.shape[0]):
        ref = mom_xy_ref[is_, :, :, iz]  # (Ny, Nx)
        ours = mom_xy_ours[is_, iz, :, :].T  # (Nx, Ny).T → (Ny, Nx)
        diff = np.abs(ref - ours)
        sc = np.abs(ref).max()
        rel = diff.max() / sc if sc > 0 else float("inf")
        print(
            f"  🗺️  XY sp{is_}: max|diff| = {diff.max():.3e}  rel = {rel:.3e}  scale = {sc:.3e}"
        )


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Field helpers
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


def Jflr(l, b):
    """
    Laguerre gyroaveraging factor: (−b/2)^l / l! × exp(−b/2).
    b: float array (kperp2 × rho2_s).  src/device_funcs.cu:131
    """
    if l < 0 or l > 30:
        return np.zeros_like(b)
    return ((-0.5 * b) ** l) / math.factorial(l) * np.exp(-0.5 * b)


def JflrB(l, b):
    """Bpar FLR factor: Jflr(l,b) + Jflr(l−1,b).  src/device_funcs.cu:150"""
    return Jflr(l, b) + Jflr(l - 1, b)


def JflrA(l, b):
    """src/device_funcs.cu:145: l*Jflr(l-1,b) + 2l*Jflr(l,b) + (l+1)*Jflr(l+1,b)"""
    return l * Jflr(l - 1, b) + 2 * l * Jflr(l, b) + (l + 1) * Jflr(l + 1, b)


def Jfac(l, b):
    """Heat-flux FLR weight: 1.5*Jflr(l,b) + JflrA(l,b).  src/device_funcs.cu:155"""
    return 1.5 * Jflr(l, b) + JflrA(l, b)


def heat_flux_parts(G_vals, Phi, Apar, Bpar, kperp2, flux_fac, ky, species, Nl):
    """
    Turbulent heat flux summand per species and field, before the (kx, ky, z) sum.
    Returns (Nspecies, 3, Nz, Nkx, Nky): parts 0/1/2 = ES (Phi) / Apar / Bpar,
    i.e. HeatFluxES / HeatFluxApar / HeatFluxBpar in gx.out.nc; the sum over
    parts and (kx, ky, z) is HeatFlux_st.

    Summand at each (kx, ky, z):
      p_bar  = Σ_l  Jfac(l,b) G[m=0,l] + 1/√2 Jflr(l,b) G[m=2,l]
      q_bar  = Σ_l  Jfac(l,b) G[m=1,l] + Jflr(l,b) (√1.5 G[m=3,l] + G[m=1,l])
      qB_bar = Σ_l (Jfac(l,b)+Jfac(l-1,b)) G[m=0,l] + 1/√2 JflrB(l,b) G[m=2,l]
      Q[s]   = pres_s × Re[conj(i ky Phi) p_bar
                           - vts_s conj(i ky Apar) q_bar
                           + tzs_s conj(i ky Bpar) qB_bar] × 2 × flux_fac[z]
    HeatFlux_st[s] = Σ_{kx,ky,z} Q[s,kx,ky,z]

    The ×2 accounts for the one-sided ky spectrum (reality condition).
    flux_fac[z] = jacobian[z] / Σ_z' jacobian[z'] grho[z']
    src/device_funcs.cu:1927, src/diagnostic_classes.cu:255
    """
    ky_ = ky[np.newaxis, np.newaxis, :]  # (1, 1, Nky)
    ff_ = flux_fac[:, np.newaxis, np.newaxis]  # (Nz, 1, 1)
    ikyPhi = 1j * ky_ * Phi
    ikyApar = 1j * ky_ * Apar
    ikyBpar = 1j * ky_ * Bpar

    parts = np.zeros((len(species), 3) + Phi.shape)
    for s, sp in enumerate(species):
        z, m, n, T = sp["z"], sp["mass"], sp["dens"], sp["temp"]
        b_s = kperp2 * T * m / (z * z)
        pres = n * T  # sp.nt
        vts = math.sqrt(T / m)  # sp.vt
        tzs = T / z  # sp.tz

        p_bar = np.zeros_like(Phi)
        q_bar = np.zeros_like(Phi)
        qB_bar = np.zeros_like(Phi)
        for l in range(Nl):
            Jl = Jflr(l, b_s)
            JlB = JflrB(l, b_s)
            Jl_f = Jfac(l, b_s)
            Jl1_f = Jfac(l - 1, b_s)  # = 0 when l=0 (Jflr(-1,b)=0)
            G0l, G1l = G_vals[s, 0, l], G_vals[s, 1, l]
            G2l, G3l = G_vals[s, 2, l], G_vals[s, 3, l]
            p_bar += Jl_f * G0l + (1 / math.sqrt(2)) * Jl * G2l
            q_bar += Jl_f * G1l + Jl * (math.sqrt(1.5) * G3l + G1l)
            qB_bar += (Jl_f + Jl1_f) * G0l + (1 / math.sqrt(2)) * JlB * G2l

        # ES / Apar / Bpar parts (src/device_funcs.cu heat_flux_{ES,Apar,Bpar}_summand)
        parts[s, 0] = pres * np.real(np.conj(ikyPhi) * p_bar) * 2.0 * ff_
        parts[s, 1] = -pres * vts * np.real(np.conj(ikyApar) * q_bar) * 2.0 * ff_
        parts[s, 2] = pres * tzs * np.real(np.conj(ikyBpar) * qB_bar) * 2.0 * ff_
    return parts


def compute_heat_flux_st(G_vals, Phi, Apar, Bpar, kperp2, flux_fac, ky, species, Nl):
    """
    Compute total turbulent heat flux per species, summed over all (kx, ky, z).
    Returns HeatFlux_st array of shape (Nspecies,) — matches gx.out.nc HeatFlux_st.

    Summand at each (kx, ky, z):
      p_bar  = Σ_l  Jfac(l,b) G[m=0,l] + 1/√2 Jflr(l,b) G[m=2,l]
      q_bar  = Σ_l  Jfac(l,b) G[m=1,l] + Jflr(l,b) (√1.5 G[m=3,l] + G[m=1,l])
      qB_bar = Σ_l (Jfac(l,b)+Jfac(l-1,b)) G[m=0,l] + 1/√2 JflrB(l,b) G[m=2,l]
      Q[s]   = pres_s × Re[conj(i ky Phi) p_bar
                           - vts_s conj(i ky Apar) q_bar
                           + tzs_s conj(i ky Bpar) qB_bar] × 2 × flux_fac[z]
    HeatFlux_st[s] = Σ_{kx,ky,z} Q[s,kx,ky,z]

    The ×2 accounts for the one-sided ky spectrum (reality condition).
    flux_fac[z] = jacobian[z] / Σ_z' jacobian[z'] grho[z']
    src/device_funcs.cu:1927, src/diagnostic_classes.cu:255
    """
    ky_ = ky[np.newaxis, np.newaxis, :]  # (1, 1, Nky)
    ff_ = flux_fac[:, np.newaxis, np.newaxis]  # (Nz, 1, 1)
    ikyPhi = 1j * ky_ * Phi
    ikyApar = 1j * ky_ * Apar
    ikyBpar = 1j * ky_ * Bpar

    HQ = np.zeros(len(species))
    for s, sp in enumerate(species):
        z, m, n, T = sp["z"], sp["mass"], sp["dens"], sp["temp"]
        b_s = kperp2 * T * m / (z * z)
        pres = n * T  # sp.nt
        vts = math.sqrt(T / m)  # sp.vt
        tzs = T / z  # sp.tz

        p_bar = np.zeros_like(Phi)
        q_bar = np.zeros_like(Phi)
        qB_bar = np.zeros_like(Phi)
        for l in range(Nl):
            Jl = Jflr(l, b_s)
            JlB = JflrB(l, b_s)
            Jl_f = Jfac(l, b_s)
            Jl1_f = Jfac(l - 1, b_s)  # = 0 when l=0 (Jflr(-1,b)=0)
            G0l, G1l = G_vals[s, 0, l], G_vals[s, 1, l]
            G2l, G3l = G_vals[s, 2, l], G_vals[s, 3, l]
            p_bar += Jl_f * G0l + (1 / math.sqrt(2)) * Jl * G2l
            q_bar += Jl_f * G1l + Jl * (math.sqrt(1.5) * G3l + G1l)
            qB_bar += (Jl_f + Jl1_f) * G0l + (1 / math.sqrt(2)) * JlB * G2l

        summand = (
            np.real(
                np.conj(ikyPhi) * p_bar
                - vts * np.conj(ikyApar) * q_bar
                + tzs * np.conj(ikyBpar) * qB_bar
            )
            * 2.0
            * ff_
        )
        HQ[s] = pres * float(np.sum(summand))
    return HQ


def particle_flux_parts(G_vals, Phi, Apar, Bpar, kperp2, flux_fac, ky, species, Nl):
    """
    Turbulent particle flux summand per species and field, before the (kx, ky, z)
    sum. Returns (Nspecies, 3, Nz, Nkx, Nky): parts 0/1/2 = ES / Apar / Bpar
    (ParticleFluxES / ParticleFluxApar / ParticleFluxBpar in gx.out.nc).

    Structural sibling of compute_heat_flux_st: same field-combination pattern,
    but using only m=0,1 (density/parallel-flow) moments with the plain Jflr
    weight, instead of heat flux's Jfac-weighted m=0,1,2,3. Species prefactor is
    n_s alone (not n_s*T_s), since this is a particle count flux, not an energy flux.

    Summand at each (kx, ky, z):
      n_bar  = Σ_l  Jflr(l,b)  G[m=0,l]
      u_bar  = Σ_l  Jflr(l,b)  G[m=1,l]
      uB_bar = Σ_l  JflrB(l,b) G[m=0,l]
      Γ[s]   = n_s × Re[conj(i ky Phi) n_bar
                        - vts_s conj(i ky Apar) u_bar
                        + tzs_s conj(i ky Bpar) uB_bar] × 2 × flux_fac[z]
    ParticleFlux_st[s] = Σ_{kx,ky,z} Γ[s,kx,ky,z]

    The ×2 accounts for the one-sided ky spectrum (reality condition).
    flux_fac[z] = jacobian[z] / Σ_z' jacobian[z'] grho[z']
    src/device_funcs.cu:1927 (particle_flux_summand), cross-checked against
    heat_flux_summand (src/device_funcs.cu:1862) in the same file.
    """
    ky_ = ky[np.newaxis, np.newaxis, :]  # (1, 1, Nky)
    ff_ = flux_fac[:, np.newaxis, np.newaxis]  # (Nz, 1, 1)
    ikyPhi = 1j * ky_ * Phi
    ikyApar = 1j * ky_ * Apar
    ikyBpar = 1j * ky_ * Bpar

    parts = np.zeros((len(species), 3) + Phi.shape)
    for s, sp in enumerate(species):
        z, m, n, T = sp["z"], sp["mass"], sp["dens"], sp["temp"]
        b_s = kperp2 * T * m / (z * z)
        vts = math.sqrt(T / m)  # sp.vt
        tzs = T / z  # sp.tz

        n_bar = np.zeros_like(Phi)
        u_bar = np.zeros_like(Phi)
        uB_bar = np.zeros_like(Phi)
        for l in range(Nl):
            Jl = Jflr(l, b_s)
            JlB = JflrB(l, b_s)
            G0l, G1l = G_vals[s, 0, l], G_vals[s, 1, l]
            n_bar += Jl * G0l
            u_bar += Jl * G1l
            uB_bar += JlB * G0l

        parts[s, 0] = n * np.real(np.conj(ikyPhi) * n_bar) * 2.0 * ff_
        parts[s, 1] = -n * vts * np.real(np.conj(ikyApar) * u_bar) * 2.0 * ff_
        parts[s, 2] = n * tzs * np.real(np.conj(ikyBpar) * uB_bar) * 2.0 * ff_
    return parts


def compute_particle_flux_st(G_vals, Phi, Apar, Bpar, kperp2, flux_fac, ky, species, Nl):
    """
    Compute total turbulent particle flux per species, summed over all (kx, ky, z).
    Returns ParticleFlux_st array of shape (Nspecies,) — matches gx.out.nc ParticleFlux_st.

    Structural sibling of compute_heat_flux_st: same field-combination pattern,
    but using only m=0,1 (density/parallel-flow) moments with the plain Jflr
    weight, instead of heat flux's Jfac-weighted m=0,1,2,3. Species prefactor is
    n_s alone (not n_s*T_s), since this is a particle count flux, not an energy flux.

    Summand at each (kx, ky, z):
      n_bar  = Σ_l  Jflr(l,b)  G[m=0,l]
      u_bar  = Σ_l  Jflr(l,b)  G[m=1,l]
      uB_bar = Σ_l  JflrB(l,b) G[m=0,l]
      Γ[s]   = n_s × Re[conj(i ky Phi) n_bar
                        - vts_s conj(i ky Apar) u_bar
                        + tzs_s conj(i ky Bpar) uB_bar] × 2 × flux_fac[z]
    ParticleFlux_st[s] = Σ_{kx,ky,z} Γ[s,kx,ky,z]

    The ×2 accounts for the one-sided ky spectrum (reality condition).
    flux_fac[z] = jacobian[z] / Σ_z' jacobian[z'] grho[z']
    src/device_funcs.cu:1927 (particle_flux_summand), cross-checked against
    heat_flux_summand (src/device_funcs.cu:1862) in the same file.
    """
    ky_ = ky[np.newaxis, np.newaxis, :]  # (1, 1, Nky)
    ff_ = flux_fac[:, np.newaxis, np.newaxis]  # (Nz, 1, 1)
    ikyPhi = 1j * ky_ * Phi
    ikyApar = 1j * ky_ * Apar
    ikyBpar = 1j * ky_ * Bpar

    HP = np.zeros(len(species))
    for s, sp in enumerate(species):
        z, m, n, T = sp["z"], sp["mass"], sp["dens"], sp["temp"]
        b_s = kperp2 * T * m / (z * z)
        vts = math.sqrt(T / m)  # sp.vt
        tzs = T / z  # sp.tz

        n_bar = np.zeros_like(Phi)
        u_bar = np.zeros_like(Phi)
        uB_bar = np.zeros_like(Phi)
        for l in range(Nl):
            Jl = Jflr(l, b_s)
            JlB = JflrB(l, b_s)
            G0l, G1l = G_vals[s, 0, l], G_vals[s, 1, l]
            n_bar += Jl * G0l
            u_bar += Jl * G1l
            uB_bar += JlB * G0l

        summand = (
            np.real(
                np.conj(ikyPhi) * n_bar
                - vts * np.conj(ikyApar) * u_bar
                + tzs * np.conj(ikyBpar) * uB_bar
            )
            * 2.0
            * ff_
        )
        HP[s] = n * float(np.sum(summand))
    return HP


def compute_kperp2(kx_fft, ky, gds2, gds21, gds22, bmag, shat):
    """
    kperp2[iz, ikx, iky] = (ky(ky gds2 + 2(kx/shat) gds21) + (kx/shat)² gds22) / B²
    kx_fft: (Nkx,) FFT order  ky: (Nky,)  gds*/bmag: (Nz,)
    Returns (Nz, Nkx, Nky).  src/device_funcs.cu:955
    """
    kx_ = kx_fft[np.newaxis, :, np.newaxis]
    ky_ = ky[np.newaxis, np.newaxis, :]
    g2 = gds2[:, np.newaxis, np.newaxis]
    g21 = gds21[:, np.newaxis, np.newaxis]
    g22 = gds22[:, np.newaxis, np.newaxis]
    bInv2 = (1.0 / bmag[:, np.newaxis, np.newaxis]) ** 2
    if abs(shat) < 1e-10:
        return (ky_ * (ky_ * g2 + 2.0 * kx_ * g21) + kx_**2 * g22) * bInv2
    si = 1.0 / shat
    return (ky_ * (ky_ * g2 + 2.0 * kx_ * si * g21) + (kx_ * si) ** 2 * g22) * bInv2


def field_solve(
    G_vals, kperp2, bmag, species, beta, Nl, fphi=1.0, fapar=1.0, fbpar=1.0
):
    """
    Compute Phi, Apar, Bpar from G using GX's field equations.
    G_vals:  complex (Nspecies, Nm, Nl, Nz, Nkx, Nky)
    kperp2:  float   (Nz, Nkx, Nky)
    bmag:    float   (Nz,)
    species: list of dicts with keys z, mass, dens, temp
    Returns: Phi, Apar, Bpar each complex (Nz, Nkx, Nky)
    """
    Nz, Nkx, Nky = kperp2.shape
    bInv2 = (1.0 / bmag[:, np.newaxis, np.newaxis]) ** 2

    nbar = np.zeros((Nz, Nkx, Nky), dtype=complex)
    jparbar = np.zeros((Nz, Nkx, Nky), dtype=complex)
    jperpbar = np.zeros((Nz, Nkx, Nky), dtype=complex)
    QPhi = np.zeros((Nz, Nkx, Nky))
    QB = np.zeros((Nz, Nkx, Nky))
    APhi = np.zeros((Nz, Nkx, Nky))
    AB = np.ones((Nz, Nkx, Nky))
    ampFac = kperp2 * bmag[:, np.newaxis, np.newaxis] ** 2

    for s, sp in enumerate(species):
        z, m, n, T = sp["z"], sp["mass"], sp["dens"], sp["temp"]
        rho2 = T * m / (z * z)
        nz_s = n * z
        jparfac = nz_s * math.sqrt(T / m) * beta / 2.0
        jperpfac = -n * T * beta / 2.0
        b_s = kperp2 * rho2
        g0 = np.zeros_like(b_s)
        g01 = np.zeros_like(b_s)
        g11 = np.zeros_like(b_s)
        for l in range(Nl):
            Jl = Jflr(l, b_s)
            JlB = JflrB(l, b_s)
            g0 += Jl * Jl
            g01 += Jl * JlB
            g11 += JlB * JlB
            nbar += nz_s * Jl * G_vals[s, 0, l]
            jparbar += jparfac * Jl * G_vals[s, 1, l]
            jperpbar += jperpfac * JlB * bInv2 * G_vals[s, 0, l]
        QPhi += nz_s * (z / T) * (1.0 - g0)
        ampFac += nz_s * z / m * beta / 2.0 * g0
        if fbpar > 0:
            QB += -nz_s * g01
            APhi += nz_s * beta / 2.0 * bInv2 * g01
            AB += n * T * beta / 2.0 * bInv2 * g11

    def safe_div(num, den):
        ok = np.abs(den) > 0
        return np.where(ok, num / np.where(ok, den, 1), 0)

    if fbpar > 0:
        denom = QPhi * AB - QB * APhi
        Phi = fphi * safe_div(AB * nbar - QB * jperpbar, denom)
        Bpar = fbpar * safe_div(QPhi * jperpbar - APhi * nbar, denom)
    else:
        Phi = fphi * safe_div(nbar, QPhi)
        Bpar = np.zeros((Nz, Nkx, Nky), dtype=complex)

    Apar = (
        fapar * safe_div(jparbar, ampFac)
        if fapar > 0
        else np.zeros((Nz, Nkx, Nky), dtype=complex)
    )

    return Phi, Apar, Bpar


def load_field_ref(ds, nc_var, tidx=-1):
    """
    Load field at time index tidx from gx-output.nc.
    dims in file: (time, ky, kx, theta, ri)
    Returns complex (Nky, Nkx_sorted, Nz).
    """
    d = ds[nc_var].isel(time=tidx)
    return d.isel(ri=0).values + 1j * d.isel(ri=1).values  # (ky, kx, theta)


def check_field(name, ours, ref):
    """
    ours: complex (Nz, Nkx_fft, Nky)
    ref:  complex (Nky, Nkx_sorted, Nz)
    Returns ours reordered to match ref.
    """
    ours_t = np.fft.fftshift(ours, axes=1).transpose(2, 1, 0)  # (Nky, Nkx_sorted, Nz)
    diff = np.abs(ours_t - ref)
    scale = np.abs(ref).max()
    print(f"\n⚡ {name}")
    rel_overall = diff.max() / scale if scale > 0 else float("inf")
    print(
        f"  🔭 overall: max|diff| = {diff.max():.3e}  rel = {rel_overall:.3e}  scale = {scale:.3e}"
    )
    sc0 = np.abs(ref[0]).max()
    sc1 = np.abs(ref[1:]).max()
    if sc0 > 0:
        print(
            f"  〰️  ky=0  : max|diff| = {diff[0].max():.3e}  rel = {diff[0].max()/sc0:.3e}"
        )
    if sc1 > 0:
        print(
            f"  🌀 ky>0  : max|diff| = {diff[1:].max():.3e}  rel = {diff[1:].max()/sc1:.3e}"
        )
    return ours_t


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Loaders
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


def _kx_fft_from_sorted(kx_sorted, Nkx_pos, Nkx_neg):
    X0 = 1.0 / kx_sorted[kx_sorted > 0][0]
    return np.concatenate([np.arange(Nkx_pos), np.arange(-Nkx_neg, 0)]) / X0


def find_gdist_files(expdir):
    """G snapshot files (Campaign #3): gx.gdist.nc and gx.gdist.nc.Time_*.nc."""
    return natsorted(glob.glob(os.path.join(expdir, "gx.gdist.nc*")))


def resolve_source(expdir, source="auto"):
    """'auto' -> 'gdist' if the directory has G snapshot files, else 'restart'."""
    if source == "auto":
        return "gdist" if find_gdist_files(expdir) else "restart"
    return source


def load_G_gdist(expdir, t):
    """Load the G snapshot nearest to time t from gx.gdist.nc*.

    Snapshot files hold G(time, Nspecies, Nm, Nl, Nz, Nkx, Nky, ri) for Hermite
    m < snapshot_nm only (attribute Nm_total = full Nm), same layout and FFT
    kx-order as restart files. Everything this script derives from G (moments,
    fields, heat/particle flux) needs only m <= 3.

    Returns (G_np float64 (Nsp, Nm, Nl, Nz, Nkx, Nky, 2), t_val, file, index, Nm_total).
    """
    files = find_gdist_files(expdir)
    if not files:
        raise FileNotFoundError(f"No gx.gdist.nc* in {expdir}")
    best = None  # (|dt|, file, index, time, all times in file)
    for f in files:
        with xr.open_dataset(f, engine="netcdf4") as ds:
            times = ds["time"].values
        if len(times) == 0:
            continue
        i = int(np.argmin(np.abs(times - t)))
        if best is None or abs(times[i] - t) < best[0]:
            best = (abs(times[i] - t), f, i, float(times[i]), times)
    if best is None:
        raise FileNotFoundError(f"No snapshots in gx.gdist.nc* in {expdir}")
    dist, f, i, t_val, times = best
    if len(times) > 1 and dist > 0.5 * float(np.median(np.diff(times))):
        print(f"  ⚠️  requested t={t} is {dist:.3g} from the nearest snapshot t={t_val:.6f}")
    with xr.open_dataset(f, engine="netcdf4") as ds:
        G = ds["G"].isel(time=i)
        nm_total = int(np.ravel(G.attrs.get("Nm_total", G.sizes["Nm"]))[0])
        G_np = G.values.astype(np.float64)
    return G_np, t_val, f, i, nm_total


def find_time_in_files(files, group, t):
    """Return (file, time index, time) of the entry nearest to t over files' {group}/time."""
    best = None
    for f in files:
        with xr.open_dataset(f, group=group, engine="netcdf4") as dg:
            times = dg["time"].values
        if len(times) == 0:
            continue
        i = int(np.argmin(np.abs(times - t)))
        if best is None or abs(times[i] - t) < best[0]:
            best = (abs(times[i] - t), f, i, float(times[i]))
    if best is None:
        raise FileNotFoundError(f"No time entries in {files}")
    return best[1], best[2], best[3]


def load_from_expdir(expdir, time_str="600", source="auto"):
    """Load from raw GX output files in an experiment directory.

    source='restart': G from gx.restart.nc.Time_{time_str}.* and references from
    the last entry of gx.big.nc.Time_{time_str}.* (files selected by glob,
    expected unique) -- Campaigns #1/#2.
    source='gdist': G from the gx.gdist.nc* snapshot nearest to float(time_str)
    and references from the gx.big.nc* entry at that time -- Campaign #3.
    source='auto' (default): 'gdist' if gx.gdist.nc* exist, else 'restart'.
    """
    d = types.SimpleNamespace()
    d.source = resolve_source(expdir, source)

    def _pick(stem):
        """Return a single file matching {stem}.Time_{time_str}.*"""
        matches = glob.glob(os.path.join(expdir, f"{stem}.Time_{time_str}.*"))
        if not matches:
            raise FileNotFoundError(
                f"No file matching {stem}.Time_{time_str}.* in {expdir}"
            )
        return matches[0]

    # ── Physics params from gx.in ──────────────────────────────────────────
    with open(os.path.join(expdir, "gx.in")) as f:
        content = f.read()
    cfg = configparser.ConfigParser(inline_comment_prefixes=("#", ";"))
    cfg.read_string("[DEFAULT]\n" + content)

    def _lst(val):
        v = eval(val)
        return list(v) if isinstance(v, (list, tuple)) else [v]

    d.beta = float(eval(cfg["Physics"]["beta"]))
    d.fapar = float(eval(cfg["Physics"]["fapar"]))
    d.fbpar = float(eval(cfg["Physics"]["fbpar"]))
    d.fphi = float(eval(cfg.get("Physics", "fphi", fallback="1.0")))
    z_arr = _lst(cfg["species"]["z"])
    mass_arr = _lst(cfg["species"]["mass"])
    dens_arr = _lst(cfg["species"]["dens"])
    temp_arr = _lst(cfg["species"]["temp"])
    d.species_labels = _lst(cfg["species"]["type"])

    geo_path = os.path.join(expdir, eval(cfg["Geometry"]["geo_file"]))

    if d.source == "gdist":
        # ── G from snapshot file (Campaign #3) ─────────────────────────────
        d.G_np, d.t_val, gdist_file, gdist_idx, d.Nm_total = load_G_gdist(expdir, float(time_str))
        d.Nsp, d.Nm, d.Nl, d.Nz, d.Nkx, d.Nky, _ = d.G_np.shape
        print(f"  🧬 gdist   : {os.path.basename(gdist_file)} [index {gdist_idx}]  "
              f"t={d.t_val:.6f}  Nm={d.Nm} of {d.Nm_total}")
    else:
        # ── G from restart file ────────────────────────────────────────────────
        restart_file = _pick("gx.restart.nc")
        print(f"  🧬 restart : {os.path.basename(restart_file)}")
        with xr.open_dataset(restart_file) as ds_r:
            G = ds_r["G"]
            d.Nsp = G.sizes["Nspecies"]
            d.Nm = G.sizes["Nm"]
            d.Nl = G.sizes["Nl"]
            d.Nz = G.sizes["Nz"]
            d.Nkx = G.sizes["Nkx"]
            d.Nky = G.sizes["Nky"]
            # Restart files store G in FFT kx order — no ifftshift needed
            d.G_np = G.values.astype(np.float64)  # (Nsp, Nm, Nl, Nz, Nkx, Nky, 2)
        d.Nm_total = d.Nm

    d.G_vals = d.G_np[..., 0] + 1j * d.G_np[..., 1]
    d.Nkx_pos = (d.Nkx + 1) // 2
    d.Nkx_neg = d.Nkx - d.Nkx_pos

    d.species = [
        dict(z=z_arr[s], mass=mass_arr[s], dens=dens_arr[s], temp=temp_arr[s])
        for s in range(d.Nsp)
    ]

    # ── Grid from gx.out.nc (time-independent; use first file) ───────────
    out_files = natsorted(glob.glob(os.path.join(expdir, "gx.out.nc*")))
    if not out_files:
        raise FileNotFoundError(f"No gx.out.nc* in {expdir}")
    with xr.open_dataset(out_files[0], group="Grids", engine="netcdf4") as dg:
        d.kx_sorted = dg["kx"].values
        d.ky = dg["ky"].values
        d.Nx = len(dg["x"])
        d.Ny = len(dg["y"])
    d.kx_fft = _kx_fft_from_sorted(d.kx_sorted, d.Nkx_pos, d.Nkx_neg)

    # ── Geometry from eik.nc ───────────────────────────────────────────────
    with xr.open_dataset(geo_path, engine="netcdf4") as ds_geo:
        d.gds2 = ds_geo["gds2"].values[: d.Nz]
        d.gds21 = ds_geo["gds21"].values[: d.Nz]
        d.gds22 = ds_geo["gds22"].values[: d.Nz]
        d.bmag = ds_geo["bmag"].values[: d.Nz]
        d.shat = float(ds_geo["shat"])
    d.kperp2 = compute_kperp2(d.kx_fft, d.ky, d.gds2, d.gds21, d.gds22, d.bmag, d.shat)

    # ── References + geometry from gx.big.nc ──────────────────────────────
    if d.source == "gdist":
        big_files = natsorted(glob.glob(os.path.join(expdir, "gx.big.nc*")))
        big_file, big_tidx, big_t = find_time_in_files(big_files, "Grids", d.t_val)
        print(f"  📊 big     : {os.path.basename(big_file)} [index {big_tidx}]  t={big_t:.6f}")
        # gx.big is written only at checkpoints in Campaign #3 (every restart_interval)
        d.has_refs = abs(big_t - d.t_val) < 1e-3
        if not d.has_refs:
            ckpt = [re.search(r"Time_([0-9.]+)\.nc$", f) for f in big_files]
            ckpt = ", ".join(f"{float(m.group(1)):g}" for m in ckpt if m)
            print(f"  ❌ ERROR: no gx.big entry at t={d.t_val:.6f} (nearest t={big_t:.6f}); "
                  f"moment and field comparisons skipped. gx.big exists only at checkpoints: t = {ckpt}")
    else:
        big_file = _pick("gx.big.nc")
        big_tidx = -1
        d.has_refs = True
        print(f"  📊 big     : {os.path.basename(big_file)}")

        with xr.open_dataset(big_file, group="Grids", engine="netcdf4") as bg_grids:
            _big_times = bg_grids["time"].values.flat
            d.t_val = float(_big_times[-1])
            print(f"  🕐 big times : {list(_big_times)}")

    with xr.open_dataset(big_file, group="Geometry", engine="netcdf4") as bg:
        d.jacob = bg["jacobian"].values[: d.Nz]
        d.grho_geo = bg["grho"].values[: d.Nz]

    d.moment_refs, d.field_refs = {}, {}
    with xr.open_dataset(big_file, group="Diagnostics", engine="netcdf4") as bd:

        def _drop_time(da):
            return da.isel(time=big_tidx) if "time" in da.dims else da

        for name, _, _, _, nc_k, nc_xy in (MOMENTS if d.has_refs else []):
            mk = _drop_time(bd[nc_k])
            mk = mk.isel(ri=0).values + 1j * mk.isel(ri=1).values  # (s, ky, kx, theta)
            mk = mk.transpose(0, 3, 2, 1)  # (s, theta, kx, ky)
            xy = (
                _drop_time(bd[nc_xy]).values if nc_xy in bd else None
            )  # (s, y, x, theta)
            d.moment_refs[name] = (mk, xy)

        for fname in ("Phi", "Apar", "Bpar") if d.has_refs else []:
            fv = _drop_time(bd[fname])
            d.field_refs[fname] = (
                fv.isel(ri=0).values + 1j * fv.isel(ri=1).values
            )  # (ky, kx, theta)

    d.has_xy = any(xy is not None for _, (_, xy) in d.moment_refs.items())

    # ── Heat flux time series (all out files via mfdataset) ───────────────
    _dg_all = xr.open_mfdataset(
        out_files,
        combine="nested",
        concat_dim="time",
        engine="netcdf4",
        backend_kwargs={"group": "Grids"},
    )
    _dd_all = xr.open_mfdataset(
        out_files,
        combine="nested",
        concat_dim="time",
        engine="netcdf4",
        backend_kwargs={"group": "Diagnostics"},
    )
    d.time_arr = _dg_all["time"].values  # (Ntime,)
    d.HQ_ref_all = _dd_all["HeatFlux_st"].values  # (Ntime, Nsp)
    # Match HQ reference to the G timestamp (out files may have different range)
    _closest = int(np.argmin(np.abs(d.time_arr - d.t_val)))
    d.HQ_ref = d.HQ_ref_all[_closest]

    return d


def load_from_file(path, time_str="600"):
    """Load from a merged gx-output.nc produced by exp-summarize.py."""
    d = types.SimpleNamespace()
    ds = xr.open_dataset(path)

    tidx = int(np.argmin(np.abs(ds["time"].values - float(time_str))))
    d.t_val = float(ds["time"].isel(time=tidx))

    # ── G (kx sorted → ifftshift to FFT order) ────────────────────────────
    if "G" not in ds:
        raise RuntimeError(
            "G not found in gx-output.nc. "
            "Re-run exp-summarize.py with --include_dist to include G."
        )
    G_da = ds["G"].isel(time=tidx)  # (s, Nm, Nl, theta, kx, ky, ri)
    G_np = G_da.values.astype(np.float64)  # float32 → float64
    G_np = np.fft.ifftshift(G_np, axes=4)  # kx: sorted → FFT order
    d.G_np = G_np
    d.G_vals = G_np[..., 0] + 1j * G_np[..., 1]
    d.Nsp, d.Nm, d.Nl, d.Nz, d.Nkx, d.Nky, _ = G_np.shape
    d.Nkx_pos = (d.Nkx + 1) // 2
    d.Nkx_neg = d.Nkx - d.Nkx_pos

    # ── Grid ──────────────────────────────────────────────────────────────
    d.kx_sorted = ds["kx"].values
    d.ky = ds["ky"].values
    d.kx_fft = _kx_fft_from_sorted(d.kx_sorted, d.Nkx_pos, d.Nkx_neg)

    # ── Geometry ──────────────────────────────────────────────────────────
    d.gds2 = ds["gds2"].values
    d.gds21 = ds["gds21"].values
    d.gds22 = ds["gds22"].values
    d.bmag = ds["bmag"].values
    d.shat = float(ds["shat"])
    d.kperp2 = compute_kperp2(d.kx_fft, d.ky, d.gds2, d.gds21, d.gds22, d.bmag, d.shat)

    # ── Physics ───────────────────────────────────────────────────────────
    d.beta = float(ds["beta"])
    d.fphi = float(ds["fphi"])
    d.fapar = float(ds["fapar"])
    d.fbpar = float(ds["fbpar"])
    d.species = [
        dict(
            z=float(ds["z"].isel(s=s)),
            mass=float(ds["mass"].isel(s=s)),
            dens=float(ds["dens"].isel(s=s)),
            temp=float(ds["temp"].isel(s=s)),
        )
        for s in range(d.Nsp)
    ]
    d.species_labels = list(ds["s"].values)

    # ── Real-space grid sizes ─────────────────────────────────────────────
    d.Ny, d.Nx = ds["DensityXY"].shape[2:4]
    d.has_xy = True

    # ── Moment + field refs ───────────────────────────────────────────────
    d.moment_refs = {
        name: load_moment_ref(ds, nc_k, nc_xy, tidx)
        for name, _, _, _, nc_k, nc_xy in MOMENTS
    }
    d.field_refs = {
        fname: load_field_ref(ds, fname, tidx) for fname in ("Phi", "Apar", "Bpar")
    }

    # ── Heat-flux geometry + time series ─────────────────────────────────
    d.jacob = ds["jacobian"].values
    d.grho_geo = ds["grho_big"].values
    d.HQ_ref_all = ds["HeatFlux_st"].values  # (Ntime, Nsp)
    d.time_arr = ds["time"].values
    d.HQ_ref = d.HQ_ref_all[tidx]
    if "ParticleFlux_st" in ds:
        d.PQ_ref_all = ds["ParticleFlux_st"].values  # (Ntime, Nsp)
        d.PQ_ref = d.PQ_ref_all[tidx]

    ds.close()
    return d


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Main
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Verify moments and fields computed from G. "
        "Pass an experiment directory (raw GX files) or a gx-output.nc file."
    )
    parser.add_argument(
        "input",
        help="experiment directory  OR  gx-output.nc from exp-summarize.py --include_dist",
    )
    parser.add_argument(
        "-t",
        "--time",
        default="600",
        metavar="TIME",
        help="time to select, e.g. '600' (default: '600'); "
        "expdir: matches Time_600.*, file: nearest time index",
    )
    parser.add_argument(
        "--noise",
        type=float,
        default=None,
        metavar="SIGMA",
        help="add Gaussian noise with std=SIGMA to G before computing (default: no noise)",
    )
    parser.add_argument(
        "--source",
        choices=["auto", "gdist", "restart"],
        default="auto",
        help="expdir mode: where G comes from -- 'gdist' (gx.gdist.nc* snapshots, "
        "Campaign #3; -t is a time, nearest snapshot used), 'restart' "
        "(gx.restart.nc.Time_<t>.*, Campaigns #1/#2), or 'auto' (default: gdist "
        "if gx.gdist.nc* exist, else restart)",
    )
    args = parser.parse_args()

    if os.path.isdir(args.input):
        print(f"📂 expdir mode: {args.input}")
        d = load_from_expdir(args.input, time_str=args.time, source=args.source)
        ref_src = "raw files"
    else:
        print(f"📄 file mode: {args.input}")
        d = load_from_file(args.input, time_str=args.time)
        ref_src = "gx-output.nc"

    # ── Unpack namespace ───────────────────────────────────────────────────
    G_np, G_vals = d.G_np, d.G_vals
    Nsp, Nm, Nl, Nz, Nkx, Nky = d.Nsp, d.Nm, d.Nl, d.Nz, d.Nkx, d.Nky
    Nkx_pos, Nkx_neg = d.Nkx_pos, d.Nkx_neg
    kx_fft, kx_sorted, ky = d.kx_fft, d.kx_sorted, d.ky
    Nx, Ny = d.Nx, d.Ny
    gds2, gds21, gds22, bmag, shat = d.gds2, d.gds21, d.gds22, d.bmag, d.shat
    kperp2 = d.kperp2
    beta, fphi, fapar, fbpar = d.beta, d.fphi, d.fapar, d.fbpar
    species, species_labels = d.species, d.species_labels
    jacob, grho_geo = d.jacob, d.grho_geo
    HQ_ref_all, HQ_ref, time_arr = d.HQ_ref_all, d.HQ_ref, d.time_arr
    t_val, has_xy = d.t_val, d.has_xy
    iz = Nz // 2

    if args.noise is not None:
        rng = np.random.default_rng()
        G_np = G_np + rng.standard_normal(G_np.shape) * args.noise
        G_vals = G_np[..., 0] + 1j * G_np[..., 1]
        print(f"🎲 Added Gaussian noise  σ = {args.noise:.3e}")

    print(f"🕐 time = {t_val:.2f}  (requested: {args.time})")
    print(f"🧬 G shape: {G_np.shape}  (Nsp, Nm, Nl, Nz, Nkx, Nky, ri)")
    print(f"🌐 Nz={Nz}  shat={shat:.4f}  bmag=[{bmag.min():.4f}, {bmag.max():.4f}]")
    print(f"📐 Nkx={Nkx}  Nky={Nky}  Nm={Nm}  Nl={Nl}")
    print(f"⚛️  beta={beta:.4e}  fphi={fphi}  fapar={fapar}  fbpar={fbpar}")
    for s, sp in enumerate(species):
        print(
            f"  🔬 species {s}: z={sp['z']}  mass={sp['mass']:.4e}  "
            f"dens={sp['dens']}  temp={sp['temp']:.4f}"
        )

    print("\n📊 ═══ G statistics (|G|) per species ═══")
    for s in range(Nsp):
        g_abs = np.abs(G_vals[s])
        print(
            f"  species {s} ({species_labels[s]}): "
            f"min={g_abs.min():.3e}  max={g_abs.max():.3e}  "
            f"mean={g_abs.mean():.3e}  std={g_abs.std():.3e}"
        )

    has_refs = getattr(d, "has_refs", True)

    # ━━━ Moments ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print("\n🌡️  ═══ Moments ═══")
    moment_results = {}
    if not has_refs:
        print("  ⏭️  skipped: no gx.big reference at this time")
    for name, m, l, scale, nc_k, nc_xy in MOMENTS if has_refs else []:
        mom_k = extract_moment(G_np, m, l, scale)
        mom_xy = moment_to_xy(mom_k, Nx, Ny, Nkx_pos, Nkx_neg)
        ref_k, ref_xy = d.moment_refs[name]
        moment_results[name] = (mom_k, mom_xy, ref_k, ref_xy)
        print(f"\n✨ {name}")
        check_moment(name, mom_k, mom_xy, ref_k, ref_xy, iz)

    # ━━━ Fields ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print("\n🔋 ═══ Fields ═══")
    Phi, Apar, Bpar = field_solve(
        G_vals, kperp2, bmag, species, beta, Nl, fphi, fapar, fbpar
    )
    if has_refs:
        Phi_ref = d.field_refs["Phi"]
        Apar_ref = d.field_refs["Apar"]
        Bpar_ref = d.field_refs["Bpar"]
        Phi_t = check_field("Phi", Phi, Phi_ref)
        Apar_t = check_field("Apar", Apar, Apar_ref)
        Bpar_t = check_field("Bpar", Bpar, Bpar_ref)
    else:
        print("  ⏭️  skipped: no gx.big reference at this time (fields solved for the heat flux below)")

    # ━━━ Heat Flux ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print("\n🔥 ═══ Heat Flux ═══")
    flux_fac = jacob / np.sum(jacob * grho_geo)
    HQ_ours = compute_heat_flux_st(
        G_vals, Phi, Apar, Bpar, kperp2, flux_fac, np.array(ky), species, Nl
    )
    for s in range(Nsp):
        ref_s = float(HQ_ref[s])
        diff = abs(HQ_ours[s] - ref_s)
        rel = diff / abs(ref_s) if ref_s != 0 else float("inf")
        print(
            f"  🌡️  species {s}: ours={HQ_ours[s]:.6e}  ref={ref_s:.6e}  "
            f"|diff|={diff:.3e}  rel={rel:.3e}"
        )

    # ━━━ Plots ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    n_mom = len(MOMENTS)

    # Moment / field comparison plots need the gx.big reference
    if has_refs:
        # Moment k-space
        fig, axes = plt.subplots(n_mom, 2 * Nsp, figsize=(6 * Nsp * 2, 4 * n_mom))
        fig.suptitle(f"|Moment| in (kx, ky) at iz={iz}", fontsize=13)
        for row, (name, *_) in enumerate(MOMENTS):
            mom_k, _, ref_k, _ = moment_results[name]
            shifted = np.fft.fftshift(mom_k, axes=2)
            for is_ in range(Nsp):
                for col, (arr, label) in enumerate(
                    [(shifted[is_, iz], "from G"), (ref_k[is_, iz], ref_src)]
                ):
                    ax = axes[row, is_ * 2 + col]
                    im = ax.imshow(np.abs(arr).T, origin="lower", aspect="auto")
                    ax.set_title(f"|{name}| {species_labels[is_]} — {label}")
                    ax.set_xlabel("kx")
                    ax.set_ylabel("ky")
                    plt.colorbar(im, ax=ax)
        plt.tight_layout()
        plt.savefig("moments_kspace_comparison.png", dpi=120)
        print("\n💾 Saved: moments_kspace_comparison.png")

        # Moment real-space (XY) — only when XY diagnostics are available
        if has_xy:
            fig, axes = plt.subplots(n_mom, 2 * Nsp, figsize=(6 * Nsp * 2, 4 * n_mom))
            fig.suptitle(f"Moment real-space (XY) at iz={iz}", fontsize=13)
            for row, (name, *_) in enumerate(MOMENTS):
                _, mom_xy, _, ref_xy = moment_results[name]
                if ref_xy is None:
                    continue
                for is_ in range(Nsp):
                    ours = mom_xy[is_, iz, :, :].T  # (Nx, Ny).T → (Ny, Nx)
                    ref = ref_xy[is_, :, :, iz]  # (Ny, Nx)
                    vmax = max(np.abs(ours).max(), np.abs(ref).max())
                    kw = dict(
                        origin="lower", aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax
                    )
                    for col, (arr, label) in enumerate([(ours, "from G"), (ref, ref_src)]):
                        ax = axes[row, is_ * 2 + col]
                        im = ax.imshow(arr, **kw)
                        ax.set_title(f"{name}XY {species_labels[is_]} — {label}")
                        ax.set_xlabel("x")
                        ax.set_ylabel("y")
                        plt.colorbar(im, ax=ax)
            plt.tight_layout()
            plt.savefig("moments_xy_comparison.png", dpi=120)
            print("💾 Saved: moments_xy_comparison.png")

        # Field k-space
        FIELD_ITEMS = [
            ("Phi", Phi_t, Phi_ref),
            ("Apar", Apar_t, Apar_ref),
            ("Bpar", Bpar_t, Bpar_ref),
        ]
        fig, axes = plt.subplots(len(FIELD_ITEMS), 2, figsize=(12, 4 * len(FIELD_ITEMS)))
        fig.suptitle(f"|Field| in (kx, ky) at iz={iz}", fontsize=13)
        for row, (name, ours_t, ref) in enumerate(FIELD_ITEMS):
            for col, (arr, label) in enumerate([(ours_t, "from G"), (ref, ref_src)]):
                ax = axes[row, col]
                im = ax.imshow(np.abs(arr[:, :, iz]).T, origin="lower", aspect="auto")
                ax.set_title(f"|{name}| — {label}")
                ax.set_xlabel("kx")
                ax.set_ylabel("ky")
                plt.colorbar(im, ax=ax)
        plt.tight_layout()
        plt.savefig("fields_kspace_comparison.png", dpi=120)
        print("💾 Saved: fields_kspace_comparison.png")

    # Heat flux time series
    fig, axes = plt.subplots(1, Nsp, figsize=(6 * Nsp, 4))
    for s in range(Nsp):
        ax = axes[s] if Nsp > 1 else axes
        ax.plot(time_arr, HQ_ref_all[:, s], label=ref_src)
        ax.axhline(HQ_ours[s], color="r", linestyle="--", label="from G (ours)")
        ax.set_xlabel("time")
        ax.set_ylabel("HeatFlux_st")
        ax.set_title(f"HeatFlux_st {species_labels[s]}")
        ax.legend()
    plt.tight_layout()
    plt.savefig("heatflux_st_comparison.png", dpi=120)
    print("💾 Saved: heatflux_st_comparison.png")
