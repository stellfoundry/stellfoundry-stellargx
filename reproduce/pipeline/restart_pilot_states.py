#!/usr/bin/env python3
"""Restart pilot (paper Sec. 4.2, restart from the decoded state), step 1: the G fields that go into GX restart files of heldout-h1.

    python -m reproduce.pipeline.restart_pilot_states [--out hc-gx/restart-pilot-states.npz] [--steps 200]
    (one GPU; runs in the work directory $STELLARGX_WORK; the d512 rollout code of stellargx/long_rollout.py)

Frames of config/review/data-h1-restart.yaml: 149.5, 150.0005 (= t_c, the start of the GX noise branch of heldout-h1), ... (0.5 apart).
  G_true    the stored G (m 0-3) at t_c: equals gx.restart.nc.Time_150.000486.nc G[:, 0:4] bit for bit
  G_dec     the d512 AE (config/eval-launch/arms.txt d512-sst: exp-aes2-XLdec-d512-5880262) on the true latent of that frame: encode, bottleneck
            compress, expand, decode, times the frame's own per-species scale (the decoder on the true latent, as stoch_decoder
            oracle and the rollouts' decode)
  G_step    the stage-4 stochastic stepper d512-sst (seed-0 stepper, true level = oracle centre --ls-center states.npz /
            --ls-truth, member 0, seed 0) started from the frames 149.5 and 150.0005, after --steps steps of 0.5 (t_c + 100),
            decoded by the same frozen decoder
  G_true100 the stored G at t_c + 100 (for the record)
plus Q, Gamma per species of each (stellargx.physics_scores.physics_qg). Writes one npz, float32 G. Never overwrites."""
import argparse
import os
import sys
import types

import numpy as np

from reproduce.paths import chdir_work
from stellargx import long_rollout as LR
from stellargx.physics_scores import physics_qg

ARM = "d512-sst"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="config/review/data-h1-restart.yaml")
    ap.add_argument("--truth", default="long_rollout/heldout-h1-truth")
    ap.add_argument("--t0", type=float, default=150.0)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--out", default="hc-gx/restart-pilot-states.npz")
    a = ap.parse_args()
    chdir_work()
    if os.path.exists(a.out):
        sys.exit(f"{a.out} exists: not overwritten")
    import torch

    row = [l.split() for l in open("config/eval-launch/arms.txt") if l.split() and l.split()[0] == ARM][0]
    _, model, ae, state, ck = row[:5]
    spec = model.split(":", 1)[1]
    dm, ds, dc = LR.data_module(a.preset)
    meta = ds.meta_list[0]
    times = np.asarray(ds.frame_times[0])
    k = int(np.argmin(np.abs(times - a.t0)))
    print(f"frames {times[:3]} ...; start frame {k} t {times[k]:.6f}", flush=True)
    assert abs(times[k] - 150.000486) < 1e-4 and abs(times[k] - times[k - 1] - 0.5) < 0.01
    window, meta_t = ds.read(k - 1, 2)
    LR._S["meta_t"] = {kk: (torch.as_tensor(np.asarray(v))[None] if kk == "geo" else v) for kk, v in meta_t.items()}
    LR._S.update(seed=0, noise_scale=1.0, run_path=meta["path"], geo_raw=meta.get("geo_raw"), window=0, t_end=float(times[k]), latent=None)
    LR.setup_physics(meta)
    g, kp2, ff = LR._S["g"], LR._S["kperp2"], LR._S["flux_fac"]
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    args = types.SimpleNamespace(ae=ae, preset=a.preset, ls_center=state, ls_truth=os.path.join(a.truth, "truth.npz"), ls_window=None,
                                 dec="frozen", check_latent=None, check_tol=1e-3, xi_rho=0.0, noise_scale=1.0)
    G_true = window[-1].numpy().astype(np.float32)
    out = dict(t0=float(times[k]), steps=a.steps, arm=ARM, model=model, ae=ae, state=state, preset=a.preset, G_true=G_true)

    # decoder on the true latent of the t_c frame (lat_stepper's own encode; same normalizer and geometry)
    from stellargx.compute_pca_basis import _load_model_only
    from stellargx.gx_vit import GXNormalizer
    lit = _load_model_only(ae, dev)
    lit.eval()
    m = lit.model
    norm = GXNormalizer(norm_global=dc["norm_global"], norm_per_species=dc["norm_per_species"], norm_min_scale=dc["norm_min_scale"],
                        norm_ref_quantile=dc["norm_ref_quantile"], norm_ref_weight=dc["norm_ref_weight"])
    geo = LR.ae_geo(ae, meta["path"], dev, raw=meta.get("geo_raw")) if (m.geometry_embed is not None or m.bottleneck.geo is not None) else None
    xn, sc = norm(window[-1:])
    with torch.no_grad():
        z, gs, os_ = m.encode(xn[None].to(dev), geo=geo if m.geometry_embed is not None else None)
        u = m.bottleneck.compress(z)
        tok = m.bottleneck.expand(u, geo if m.bottleneck.geo is not None else None)
        det, _ = m.decode(tok, gs, os_)
        G_dec = (det[0] * torch.as_tensor(sc, dtype=det.dtype, device=dev).reshape(-1).view(-1, *([1] * 6))).float().cpu().numpy()
    out["G_dec"] = G_dec

    # stepper: lat_stepper from the frames 149.5 and t_c, member 0, seed 0
    st = LR.lat_stepper(spec, window, dev, a.steps, args, member=0, seed=0)
    Qs = []
    for kk, P in st:
        if (kk + 1) % 10 == 0 or kk == a.steps - 1:
            Qs.append((kk, *physics_qg(P.float().cpu().numpy(), g, kp2, ff)[:2]))
        if kk == a.steps - 1:
            out["G_step"] = P.float().cpu().numpy()
    out["step_k"] = np.array([q[0] for q in Qs])
    out["step_Q"] = np.array([q[1] for q in Qs])
    out["step_P"] = np.array([q[2] for q in Qs])
    out["t_step"] = float(times[k] + 0.5 * a.steps)
    k100 = int(np.argmin(np.abs(times - out["t_step"])))
    out["t_true100"] = float(times[k100])
    out["G_true100"] = ds.read(k100, 1)[0][0].numpy().astype(np.float32)
    for n in ("G_true", "G_dec", "G_step", "G_true100"):
        Q, P, _ = physics_qg(out[n], g, kp2, ff)
        out[f"Q_{n[2:]}"], out[f"P_{n[2:]}"] = Q, P
        print(f"{n}: Q {np.round(Q, 4)}, Gamma {np.round(P, 5)}, rms {np.sqrt((out[n].astype(np.float64) ** 2).mean()):.4e}", flush=True)
    e = out["G_dec"].astype(np.float64) - G_true
    print(f"G_dec vs G_true: NMSE {float((e ** 2).sum() / (G_true.astype(np.float64) ** 2).sum()):.4f}", flush=True)
    np.savez(a.out, **out)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
