#!/usr/bin/env -S python3 -u
"""
Derived quantities from the exp4 campaign's G snapshots (gx.gdist.nc*), checked against gx.out.

For every snapshot in a gx.gdist.nc.Time_<t>.nc file (or every file of a run
directory), solve the fields from G and compute the quantities GX writes to
gx.out at the same time step (both are written every snapshot_interval):

  Phi2_{t,kxt,kyt,kxkyt,zt}, Phi2_zonal_{t,kxt,zt}, Apar2_{t,kxt,kyt,kxkyt,zt}
  {HeatFlux,ParticleFlux}{,ES,Apar,Bpar}_{st,kxst,kyst,kxkyst,zst}

Everything needs only Hermite m <= 3, which the snapshots hold. Quantities that
need all m (Wg, free energy) cannot be computed from a snapshot; moments and
fields have no per-snapshot reference (gx.big is written only at checkpoints) --
use --save-fields to keep Phi / Apar / Bpar, and stellargx/compute_moments_and_field.py at
a checkpoint time to verify them against gx.big.

Output (netCDF, same variable names, dimension order and kx order as gx.out's
Diagnostics group): time, the quantities above, and with --save-fields
Phi/Apar/Bpar(time, ky, kx, theta, ri) as in gx.big. Printed: the worst
relative error vs gx.out per quantity, max|ours - gx.out| / max|gx.out| per
snapshot (and species); for the ES / Apar / Bpar parts of a flux the
denominator is the total flux (the Apar part can be 1e-5 of it, below GX's
float32 rounding of the total).

A relative input that does not exist in the current directory is taken relative to $STELLARGX_GX_DATA.

Usage:
  python -m reproduce.pipeline.gdist_derived exp4-w7x_ref_21/exp-.../gx.gdist.nc.Time_450.000208.nc
  python -m reproduce.pipeline.gdist_derived exp4-w7x_ref_21/exp-... -t 400:450      # all files, time window
  python -m reproduce.pipeline.gdist_derived <file> --output derived.nc --save-fields -j 16
"""

import argparse
import glob
import math
import os
import re
import sys
import time as _time
from multiprocessing import Pool

import numpy as np
from netCDF4 import Dataset
from natsort import natsorted

from reproduce.paths import gx_data
from stellargx import compute_moments_and_field as cmf

FLUXES = [f"{b}{c}" for b in ("HeatFlux", "ParticleFlux") for c in ("", "ES", "Apar", "Bpar")]
SPECTRA = ["st", "kxst", "kyst", "kxkyst", "zst"]
TOL = 1e-3  # relative; float32 GX vs float64 here (Phi at ky=0 loses most, ~1e-4)


# ━━━ Setup ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


def load_setup(expdir):
    """Species, physics flags, grids and geometry of a run directory (no G)."""
    import configparser

    with open(os.path.join(expdir, "gx.in")) as f:
        cfg = configparser.ConfigParser(inline_comment_prefixes=("#", ";"))
        cfg.read_string("[DEFAULT]\n" + f.read())

    def _lst(val):
        v = eval(val)
        return list(v) if isinstance(v, (list, tuple)) else [v]

    su = dict(
        beta=float(eval(cfg["Physics"]["beta"])),
        fphi=float(eval(cfg.get("Physics", "fphi", fallback="1.0"))),
        fapar=float(eval(cfg["Physics"]["fapar"])),
        fbpar=float(eval(cfg["Physics"]["fbpar"])),
        labels=_lst(cfg["species"]["type"]),
    )
    su["species"] = [dict(z=z, mass=m, dens=n, temp=T) for z, m, n, T in zip(
        _lst(cfg["species"]["z"]), _lst(cfg["species"]["mass"]),
        _lst(cfg["species"]["dens"]), _lst(cfg["species"]["temp"]))]

    out = natsorted(glob.glob(os.path.join(expdir, "gx.out.nc*")))
    if not out:
        raise FileNotFoundError(f"No gx.out.nc* in {expdir}")
    with Dataset(out[0]) as nc:
        kx_sorted = nc["Grids/kx"][:].data
        su["ky"] = nc["Grids/ky"][:].data.astype(np.float64)
        g = nc["Geometry"]
        geo = {k: g[k][:].data.astype(np.float64) for k in ("gds2", "gds21", "gds22", "bmag", "jacobian", "grho")}
        su["shat"] = float(g["shat"][:])
    Nkx = len(kx_sorted)
    npos = (Nkx + 1) // 2
    su["kx_fft"] = cmf._kx_fft_from_sorted(kx_sorted, npos, Nkx - npos).astype(np.float64)
    su["kx_order"] = np.argsort(su["kx_fft"], kind="stable")  # FFT order -> gx.out (sorted) order
    su["bmag"] = geo["bmag"]
    su["kperp2"] = cmf.compute_kperp2(su["kx_fft"], su["ky"], geo["gds2"], geo["gds21"], geo["gds22"], geo["bmag"], su["shat"])
    su["flux_fac"] = geo["jacobian"] / np.sum(geo["jacobian"] * geo["grho"])
    su["vol_fac"] = geo["jacobian"] / np.sum(geo["jacobian"])
    su["out_files"] = out
    return su


# ━━━ Per snapshot ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

_SU = None


def _init(su):
    global _SU
    _SU = su


def spectra_sp(a, order):
    """(Nsp, Nz, Nkx, Nky) summand -> dict of gx.out spectra (st, kxst, kyst, kxkyst, zst)."""
    return dict(st=a.sum((1, 2, 3)), kxst=a.sum((1, 3))[:, order], kyst=a.sum((1, 2)),
                kxkyst=a.sum(1)[:, order, :].transpose(0, 2, 1), zst=a.sum((2, 3)))


def spectra_t(a, order):
    """(Nz, Nkx, Nky) summand -> dict of gx.out spectra (t, kxt, kyt, kxkyt, zt)."""
    return dict(t=a.sum(), kxt=a.sum((0, 2))[order], kyt=a.sum((0, 1)),
                kxkyt=a.sum(0)[order, :].T, zt=a.sum((1, 2)))


def derive(job):
    """(file, index) -> (time, dict of quantities[, fields])."""
    f, i, save_fields = job
    su = _SU
    with Dataset(f) as nc:
        t = float(nc["time"][i])
        G = nc["G"][i].data.astype(np.float64)
    Gv = G[..., 0] + 1j * G[..., 1]  # (Nsp, Nm, Nl, Nz, Nkx, Nky)
    Nl = Gv.shape[2]
    Phi, Apar, Bpar = cmf.field_solve(Gv, su["kperp2"], su["bmag"], su["species"], su["beta"], Nl,
                                      su["fphi"], su["fapar"], su["fbpar"])
    order = su["kx_order"]
    q = {}
    args = (Gv, Phi, Apar, Bpar, su["kperp2"], su["flux_fac"], su["ky"], su["species"], Nl)
    for base, parts in (("HeatFlux", cmf.heat_flux_parts(*args)), ("ParticleFlux", cmf.particle_flux_parts(*args))):
        for name, a in ((base, parts.sum(1)), (base + "ES", parts[:, 0]),
                        (base + "Apar", parts[:, 1]), (base + "Bpar", parts[:, 2])):
            for k, v in spectra_sp(a, order).items():
                q[f"{name}_{k}"] = v
    # |Phi|^2 as in GX's Phi2_summand: 0.5 |Phi|^2 x (1 at ky=0, 2 otherwise) x vol_fac(z)
    kyfac = np.where(np.arange(len(su["ky"])) == 0, 1.0, 2.0)[None, None, :]
    vf = su["vol_fac"][:, None, None]
    for name, fld, fac in (("Phi2", Phi, kyfac), ("Apar2", Apar, kyfac),
                           ("Phi2_zonal", Phi, (kyfac == 1.0).astype(float))):
        s = spectra_t(0.5 * np.abs(fld) ** 2 * fac * vf, order)
        keep = ("t", "kxt", "zt") if name == "Phi2_zonal" else s.keys()
        for k in keep:
            q[f"{name}_{k}"] = s[k]
    flds = None
    if save_fields:
        # gx.big layout: (ky, kx sorted, theta, ri)
        flds = {n: np.stack([v.real, v.imag], -1)[:, order, :].transpose(2, 1, 0, 3).astype(np.float32)
                for n, v in (("Phi", Phi), ("Apar", Apar), ("Bpar", Bpar))}
    return t, q, flds


# ━━━ Reference (gx.out) ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


def load_ref(out_files, times, names):
    """gx.out values at the given times: dict name -> (Ntimes, ...) with NaN where missing."""
    ref, found = {}, np.zeros(len(times), bool)
    for f in out_files:
        with Dataset(f) as nc:
            tt = nc["Grids/time"][:].data
            j = np.searchsorted(tt, times).clip(0, len(tt) - 1)
            j2 = (j - 1).clip(0)
            j = np.where(np.abs(tt[j2] - times) < np.abs(tt[j] - times), j2, j)
            hit = np.abs(tt[j] - times) < 1e-3
            if not hit.any():
                continue
            found |= hit
            d = nc["Diagnostics"]
            for n in names:
                if n not in d.variables:
                    continue
                v = d[n][:].data
                if n not in ref:
                    ref[n] = np.full((len(times),) + v.shape[1:], np.nan)
                ref[n][hit] = v[j[hit]]
    return ref, found


def rel_err(ours, ref, per_species, scale=None):
    """max|ours-ref| / max|scale| per snapshot (and species, if per_species); scale defaults to ref."""
    scale = ref if scale is None else np.maximum(np.abs(scale), np.abs(ref))
    ax = tuple(range(2 if per_species else 1, ours.ndim))
    num = np.abs(ours - ref).max(axis=ax) if ax else np.abs(ours - ref)
    den = np.abs(scale).max(axis=ax) if ax else np.abs(scale)
    return np.where(den > 0, num / np.where(den > 0, den, 1), np.where(num > 0, np.inf, 0.0))


# ━━━ Main ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1], epilog=__doc__.split("Usage:")[1],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input", help="gx.gdist.nc.Time_<t>.nc file, or a run directory (all its gx.gdist.nc*)")
    p.add_argument("-t", "--time", metavar="T0:T1", help="only snapshots with T0 <= t <= T1")
    p.add_argument("-o", "--output", help="output netCDF (default: gx.derived.nc<suffix of the input file> "
                   "in the current directory, or gx.derived.nc for a run directory)")
    p.add_argument("--save-fields", action="store_true", help="also write Phi, Apar, Bpar per snapshot (~260 MB each per 200 snapshots)")
    p.add_argument("--no-output", action="store_true", help="only check against gx.out, write nothing")
    p.add_argument("-j", "--jobs", type=int, default=16, help="parallel workers (default: %(default)s)")
    a = p.parse_args()
    if not os.path.isabs(a.input) and not os.path.exists(a.input):
        a.input = str(gx_data(a.input))

    if os.path.isdir(a.input):
        expdir, files = a.input, cmf.find_gdist_files(a.input)
        default_out = "gx.derived.nc"
    else:
        expdir, files = os.path.dirname(os.path.abspath(a.input)), [a.input]
        default_out = re.sub(r"^gx\.gdist\.nc", "gx.derived.nc", os.path.basename(a.input))
    if not files:
        sys.exit(f"No gx.gdist.nc* in {expdir}")
    t0, t1 = (-np.inf, np.inf)
    if a.time:
        lo, _, hi = a.time.partition(":")
        t0, t1 = float(lo) if lo else -np.inf, float(hi) if hi else (float(lo) if not _ else np.inf)

    jobs = []
    for f in files:
        with Dataset(f) as nc:
            tt = nc["time"][:].data
            nm, nm_total = nc.dimensions["Nm"].size, int(np.ravel(nc["G"].getncattr("Nm_total"))[0]) if "Nm_total" in nc["G"].ncattrs() else None
        jobs += [(f, i, a.save_fields) for i, t in enumerate(tt) if t0 - 1e-6 <= t <= t1 + 1e-6]
    if not jobs:
        sys.exit("No snapshots in the requested time window")
    if nm < 4:
        sys.exit(f"Snapshots hold Nm={nm}; heat flux needs m <= 3")

    su = load_setup(expdir)
    print(f"📂 {expdir}")
    print(f"🧬 {len(jobs)} snapshots from {len(files)} file(s), Nm={nm} of {nm_total}, species {su['labels']}")
    tic = _time.time()
    with Pool(min(a.jobs, len(jobs)), initializer=_init, initargs=(su,)) as pool:
        res = pool.map(derive, jobs, chunksize=1)
    res.sort(key=lambda r: r[0])
    times = np.array([r[0] for r in res])
    names = list(res[0][1])
    Q = {n: np.stack([r[1][n] for r in res]) for n in names}
    print(f"⏱️  {time_fmt(_time.time() - tic)} ({(_time.time() - tic) / len(res):.2f} s per snapshot, {a.jobs} workers)")

    # ── compare with gx.out ──
    ref, found = load_ref(su["out_files"], times, names)
    print(f"📊 gx.out entries at the snapshot times: {found.sum()} of {len(times)}")
    print(f"\n{'quantity':<26}{'worst rel err':>14}{'at t':>10}   (per snapshot: max|ours-gx.out| / max|gx.out|; flux parts / total flux)")
    worst_all, rows = 0.0, []
    for n in names:
        if n not in ref:
            continue
        m = found & np.all(np.isfinite(ref[n].reshape(len(times), -1)), axis=1)
        if not m.any():
            continue
        # ES / Apar / Bpar parts are measured against the total flux: the Apar part is
        # often 1e-5 of the total, where float32 rounding in GX dominates its own size
        tot = re.sub(r"(ES|Apar|Bpar)_", "_", n) if n.startswith(("HeatFlux", "ParticleFlux")) else n
        sc = ref[tot][m] if tot != n and tot in ref else None
        e = rel_err(Q[n][m], ref[n][m], per_species=n.endswith("st"), scale=sc)
        e_t = e.reshape(len(e), -1).max(1)
        k = int(np.argmax(e_t))
        rows.append((n, e_t[k], times[m][k]))
        worst_all = max(worst_all, e_t[k])
    for n, e, t in rows:
        flag = "" if e < TOL else "  ⚠️"
        if n.endswith(("_st", "_t")) or e >= TOL:
            print(f"{n:<26}{e:>14.2e}{t:>10.2f}{flag}")
    n_spec = sum(1 for n, *_ in rows if not n.endswith(("_st", "_t")))
    print(f"(+ {n_spec} spectra (kx, ky, kxky, z), worst {max((e for n, e, _ in rows if not n.endswith(('_st', '_t'))), default=0):.2e})")
    print(f"\n{'✅' if worst_all < TOL else '⚠️ '} worst over all {len(rows)} quantities: {worst_all:.2e} (tolerance {TOL:g})")
    missing = [n for n in names if n not in ref]
    if missing:
        print(f"ℹ️  not in gx.out (not checked): {', '.join(missing)}")

    # ── write ──
    if a.no_output:
        return 0 if worst_all < TOL else 1
    outp = a.output or default_out
    Nsp = len(su["species"])
    with Dataset(outp, "w") as nc:
        nc.source = f"reproduce/pipeline/gdist_derived.py from {', '.join(os.path.basename(f) for f in files)} in {os.path.abspath(expdir)}"
        nc.createDimension("time", None)
        nc.createDimension("s", Nsp)
        nc.createDimension("kx", len(su["kx_fft"]))
        nc.createDimension("ky", len(su["ky"]))
        nc.createDimension("theta", len(su["bmag"]))
        g = nc.createGroup("Grids")
        g.createVariable("time", "f8", ("time",))[:] = times
        g.createVariable("kx", "f4", ("kx",))[:] = su["kx_fft"][su["kx_order"]]
        g.createVariable("ky", "f4", ("ky",))[:] = su["ky"]
        d = nc.createGroup("Diagnostics")
        dims = {"st": ("s",), "kxst": ("s", "kx"), "kyst": ("s", "ky"), "kxkyst": ("s", "ky", "kx"), "zst": ("s", "theta"),
                "t": (), "kxt": ("kx",), "kyt": ("ky",), "kxkyt": ("ky", "kx"), "zt": ("theta",)}
        for n in names:
            v = d.createVariable(n, "f4", ("time",) + dims[n.rsplit("_", 1)[1]])
            v[:] = Q[n]
            v.description = "computed from G snapshots (gx.gdist)"
        if a.save_fields:
            nc.createDimension("ri", 2)
            for fn in ("Phi", "Apar", "Bpar"):
                v = d.createVariable(fn, "f4", ("time", "ky", "kx", "theta", "ri"))
                for i, r in enumerate(res):
                    v[i] = r[2][fn]
    print(f"💾 wrote {outp}  ({len(names)} quantities{', + Phi/Apar/Bpar' if a.save_fields else ''})")
    return 0 if worst_all < TOL else 1


def time_fmt(s):
    return f"{s:.0f} s" if s < 120 else f"{s / 60:.1f} min"


if __name__ == "__main__":
    sys.exit(main())
