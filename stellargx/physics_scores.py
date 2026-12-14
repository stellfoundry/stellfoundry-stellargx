"""Physics scores of rollout predictions: heat flux and |phi|^2 k_y spectrum.

For every test window of a job-predict.sh (not included in this repository) output directory and every rollout
step, the fields (phi, A_par, B_par) are solved from G with GX's field
equations and the heat flux Q_s (as gx.out HeatFlux_st) and the k_y spectrum
of |phi|^2 (summed over theta and k_x) are computed for
  truth        true_phys at each step
  model        pred_phys
  persistence  the true frame at step 0, held fixed
  climatology  the mean true frame over the window, held fixed
(stellargx/compute_moments_and_field.py does the physics). G in the outputs has
k_x in sorted order (the loader shifts it), so the FFT-order k_x saved in the
metadata is rolled the same way before computing k_perp.

Per directory it writes <dir>/physics.npz (all per-step series) and
<dir>/physics.json (the scores below; read by script/build_run_tracker.py (not included in this repository)), and prints:
  - Q_s averaged over the rollout: relative error vs the truth's average;
  - Q_s fluctuation: std over the rollout, ratio to the truth's std;
  - Q_s per step: mean relative error at steps 10 / 50 / 100;
  - spectrum: mean |log10 S_pred - log10 S_true| over k_y at steps 10 / 50 / 100.

Usage: python -m stellargx.physics_scores predict_outputs/<dir> [...] [--workers 16] [--missing]
           [--max-steps N] [--check-states states.csv]
  --missing    skip directories that already have physics.json
  --reuse      rebuild the scores from an existing physics.npz (no field solves)
Directories without Campaign #3 geometry metadata (meta_kx_fft) are skipped.
  --max-steps  score only the first N steps (printed only; physics.npz/json are not written)
On a compute node: sbatch job-physics.sh (not included in this repository)  (all predict_outputs/exp-* missing physics.json)
"""

import argparse
import glob
import json
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from stellargx.compute_moments_and_field import compute_heat_flux_st, compute_kperp2, field_solve  # noqa: E402


def geometry(z, i=0):
    kx_fft = np.asarray(z["meta_kx_fft"][i], np.float64)
    return dict(
        kx=np.roll(kx_fft, len(kx_fft) // 2),  # same shift the loader applies to G
        ky=np.asarray(z["meta_ky"][i], np.float64),
        gds2=np.asarray(z["meta_gds2"][i], np.float64), gds21=np.asarray(z["meta_gds21"][i], np.float64),
        gds22=np.asarray(z["meta_gds22"][i], np.float64), bmag=np.asarray(z["meta_bmag"][i], np.float64),
        jacobian=np.asarray(z["meta_jacobian"][i], np.float64), grho=np.asarray(z["meta_grho_big"][i], np.float64),
        shat=float(z["meta_shat"][i]), beta=float(z["meta_beta"][i]), fphi=float(z["meta_fphi"][i]),
        fapar=float(z["meta_fapar"][i]), fbpar=float(z["meta_fbpar"][i]),
        species=[dict(z=float(a), mass=float(b), dens=float(c), temp=float(d)) for a, b, c, d in zip(
            z["meta_species_z"][i], z["meta_species_mass"][i], z["meta_species_dens"][i], z["meta_species_temp"][i])],
    )


def physics(G_ri, g, kperp2, flux_fac):
    """G_ri: (Nsp, Nm, Nl, theta, kx, ky, 2) -> (Q per species, |phi|^2 spectrum over ky)."""
    G = G_ri[..., 0].astype(np.float64) + 1j * G_ri[..., 1].astype(np.float64)
    Nl = G.shape[2]
    phi, apar, bpar = field_solve(G, kperp2, g["bmag"], g["species"], g["beta"], Nl, g["fphi"], g["fapar"], g["fbpar"])
    Q = compute_heat_flux_st(G, phi, apar, bpar, kperp2, flux_fac, g["ky"], g["species"], Nl)
    spec = (np.abs(phi) ** 2).sum(axis=(0, 1))
    return np.asarray(Q), spec


def physics_qg(G_ri, g, kperp2, flux_fac):
    """As physics(), plus the particle flux Gamma per species from the same field solve:
    G_ri -> (Q per species, Gamma per species, |phi|^2 spectrum over ky). Gamma uses m = 0, 1
    (compute_moments_and_field.compute_particle_flux_st, checked against GX's ParticleFlux_st)."""
    from stellargx.compute_moments_and_field import compute_particle_flux_st

    G = G_ri[..., 0].astype(np.float64) + 1j * G_ri[..., 1].astype(np.float64)
    Nl = G.shape[2]
    phi, apar, bpar = field_solve(G, kperp2, g["bmag"], g["species"], g["beta"], Nl, g["fphi"], g["fapar"], g["fbpar"])
    Q = compute_heat_flux_st(G, phi, apar, bpar, kperp2, flux_fac, g["ky"], g["species"], Nl)
    P = compute_particle_flux_st(G, phi, apar, bpar, kperp2, flux_fac, g["ky"], g["species"], Nl)
    return np.asarray(Q), np.asarray(P), (np.abs(phi) ** 2).sum(axis=(0, 1))


def one_window(files):
    """files: {step: path} of one window. Returns per-step arrays."""
    K = len(files)
    z0 = np.load(files[0])
    g = geometry(z0)
    kperp2 = compute_kperp2(g["kx"], g["ky"], g["gds2"], g["gds21"], g["gds22"], g["bmag"], g["shat"])
    flux_fac = g["jacobian"] / np.sum(g["jacobian"] * g["grho"])
    out = {n: [] for n in ("Q_true", "Q_model", "S_true", "S_model")}
    mean = None
    for k in range(K):
        z = np.load(files[k])
        t, p = z["true_phys"][0], z["pred_phys"][0]
        mean = t.astype(np.float64) / K if mean is None else mean + t / K
        for name, G in (("true", t), ("model", p)):
            Q, S = physics(G, g, kperp2, flux_fac)
            out[f"Q_{name}"].append(Q)
            out[f"S_{name}"].append(S)
    Qc, Sc = physics(mean, g, kperp2, flux_fac)
    res = {k: np.asarray(v) for k, v in out.items()}
    res.update(Q_clim=Qc, S_clim=Sc, Q_pers=res["Q_true"][0], S_pers=res["S_true"][0],
               t0=float(np.atleast_1d(z0["meta_t_start"])[0]) if "meta_t_start" in z0.files else np.nan,
               Tin=int(np.atleast_1d(z0["meta_Tin"])[0]) if "meta_Tin" in z0.files else 8)
    return res


def windows_of(d, max_steps=None):
    files = {}
    for f in glob.glob(os.path.join(d, "*.npz")):
        m = re.search(r"rank_(\d+)_batch_(\d+)_step_(\d+)\.npz$", f)
        if m:
            files.setdefault((int(m.group(1)), int(m.group(2))), {})[int(m.group(3))] = f
    K = min(len(v) for v in files.values())
    if max_steps is not None:
        K = min(K, max_steps + 1)
    return [{k: v[k] for k in range(K)} for _, v in sorted(files.items())]


def scores(W):
    """W: list of window dicts -> dict of scores (ion = species 0, electron = species 1).
    For model / persistence / climatology:
      Q_err_{ion,el}        |mean_t Q_pred - mean_t Q_true| / |mean_t Q_true|, mean over windows
      Q_std_ratio_{ion,el}  std_t Q_pred / std_t Q_true, mean over windows
      Q_err_ion@s           mean |Q_pred - Q_true| / |Q_true| at step s
      spec_dex@s            mean |log10 S_pred - log10 S_true| over k_y and windows at step s
    (time averages and stds over steps 1..K-1; steps s = 10, 50 if inside the rollout, and K-1)."""
    Qt = np.stack([w["Q_true"] for w in W])          # (nw, K, Nsp)
    K = Qt.shape[1]
    preds = {"model": np.stack([w["Q_model"] for w in W]),
             "persistence": np.stack([np.broadcast_to(w["Q_pers"], w["Q_true"].shape) for w in W]),
             "climatology": np.stack([np.broadcast_to(w["Q_clim"], w["Q_true"].shape) for w in W])}
    St = np.stack([w["S_true"] for w in W])          # (nw, K, Nky)
    specs = {"model": np.stack([w["S_model"] for w in W]),
             "persistence": np.stack([np.broadcast_to(w["S_pers"], w["S_true"].shape) for w in W]),
             "climatology": np.stack([np.broadcast_to(w["S_clim"], w["S_true"].shape) for w in W])}
    steps = sorted({s for s in (10, 50) if s < K - 1} | {K - 1})  # last step = K - 1
    tmean, tstd = Qt[:, 1:].mean(1), Qt[:, 1:].std(1)
    out = {"windows": len(W), "steps": K - 1, "score_steps": steps,
           "true_Q_mean": tmean.mean(0).tolist(), "true_Q_std": tstd.mean(0).tolist()}
    eps = 1e-30
    for n, Qp in preds.items():
        mean_err = (np.abs(Qp[:, 1:].mean(1) - tmean) / np.abs(tmean)).mean(0)
        std_ratio = (Qp[:, 1:].std(1) / tstd).mean(0)
        r = {"Q_err_ion": mean_err[0], "Q_err_el": mean_err[1],
             "Q_std_ratio_ion": std_ratio[0], "Q_std_ratio_el": std_ratio[1]}
        for s in steps:
            r[f"Q_err_ion@{s}"] = np.mean(np.abs(Qp[:, s, 0] - Qt[:, s, 0]) / np.abs(Qt[:, s, 0]))
            r[f"spec_dex@{s}"] = np.mean(np.abs(np.log10(specs[n][:, s] + eps) - np.log10(St[:, s] + eps)))
        out[n] = {k: float(v) for k, v in r.items()}
    return out


def summarize(name, sc):
    steps = sc["score_steps"]
    lines = [f"{name}: {sc['windows']} windows, {sc['steps']} steps",
             f"  true Q (ion, electron): mean {np.round(sc['true_Q_mean'], 3).tolist()}, "
             f"std within window {np.round(sc['true_Q_std'], 3).tolist()}"]
    for n in ("model", "persistence", "climatology"):
        r = sc[n]
        lines.append(
            f"  {n:12s} Q mean err ion/el {r['Q_err_ion']:.0%}/{r['Q_err_el']:.0%} | "
            f"Q std ratio ion/el {r['Q_std_ratio_ion']:.2f}/{r['Q_std_ratio_el']:.2f} | "
            + " ".join(f"Q@{s} err ion {r[f'Q_err_ion@{s}']:.0%}" for s in steps) + " | "
            + " ".join(f"spec@{s} {r[f'spec_dex@{s}']:.2f} dex" for s in steps))
    return "\n".join(lines)


def from_npz(d):
    """Window dicts back from <dir>/physics.npz."""
    z = np.load(os.path.join(d, "physics.npz"))
    W = {}
    for k in z.files:
        i, name = k[1:].split("_", 1)
        W.setdefault(int(i), {})[name] = z[k]
    return [W[i] for i in sorted(W)]


def scorable(d):
    """Has rollout outputs with the geometry metadata the field solve needs."""
    ws = windows_of(d) if glob.glob(os.path.join(d, "*_step_*.npz")) else []
    return bool(ws) and "meta_kx_fft" in np.load(ws[0][0]).files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--max-steps", type=int, default=None, help="score only the first N rollout steps")
    ap.add_argument("--missing", action="store_true", help="skip directories that already have physics.json")
    ap.add_argument("--reuse", action="store_true", help="rebuild scores from an existing physics.npz instead of recomputing")
    ap.add_argument("--check-states", default=None, help="states.csv of the run: compare the truth's Q with gx.out")
    args = ap.parse_args()
    dirs = [d for d in args.dirs if not (args.missing and os.path.exists(os.path.join(d, "physics.json")))]
    dirs = [d for d in dirs if scorable(d)]
    by_dir = {}
    if args.reuse and args.max_steps is None:
        by_dir = {d: from_npz(d) for d in dirs if os.path.exists(os.path.join(d, "physics.npz"))}
    jobs = [(d, w) for d in dirs if d not in by_dir for w in windows_of(d, args.max_steps)]
    reused = set(by_dir)
    with ProcessPoolExecutor(args.workers) as ex:
        results = list(ex.map(one_window, [w for _, w in jobs]))
    for (d, _), r in zip(jobs, results):
        by_dir.setdefault(d, []).append(r)
    for d, W in by_dir.items():
        sc = scores(W)
        if args.max_steps is None and d not in reused:
            np.savez(os.path.join(d, "physics.npz"), **{f"w{i}_{k}": v for i, w in enumerate(W) for k, v in w.items()})
        if args.max_steps is None:
            json.dump(sc, open(os.path.join(d, "physics.json"), "w"), indent=1)
        print(summarize(os.path.basename(d.rstrip("/")), sc), flush=True)
    if args.check_states:
        import pandas as pd
        st = pd.read_csv(args.check_states)
        W = next(iter(by_dir.values()))
        w = W[0]
        dt = 0.5 if "one" in next(iter(by_dir)) else 1.0
        for k in (0, 10, 50):
            t = w["t0"] + (w["Tin"] - 1 + k) * dt
            row = st.iloc[(st.time - t).abs().argmin()]
            print(f"  check t = {t:.2f}: Q_i from truth {w['Q_true'][k][0]:.3f} vs gx.out {row.Q_i:.3f} (t = {row.time:.2f}); "
                  f"Q_e {w['Q_true'][k][1]:.3f} vs {row.Q_e:.3f}")


if __name__ == "__main__":
    main()
