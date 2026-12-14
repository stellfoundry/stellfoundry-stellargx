"""Data of the paper's rollout figure (fig_rollout2.py, row 1) and of the density maps (fig_state.py, fig_state_shares.py
--fig8) for one reference run.

From the work directory (STELLARGX_WORK), with the d512 release environment (AE_RUN):
  source reproduce/slurm/release.sh d512
  python -m reproduce.figures.fig_rollout_data --release d512 --ref heldout-h1 \
      --rolls long_rollout/heldout-h1-ae2-d512-ss-stat-xtq3-s0-ep395-aedec-fig8 \
      --oracle stoch_decoder/ae2-d512-oracle-stages/oracle_heldout-h1-untouched_M1_rho0.npz \
      --gen-dec pair2x=stoch_decoder/ae2-d512-pair2x/decoder-final.pt \
      --out logs/fig/d512-ss-stat-s0-ep395-h1-fig8.npz
This is the command of the paper's file: --rolls holds 8 members of the stage-4 stepper (seed 0, epoch 395) from t = 150 on
run H1 to t = 600 (stellargx.long_rollout with snapshots); --oracle is stellargx.stoch_decoder's oracle output of the
untouched decoder on the true latents. Relative paths are taken from the work directory; it also reads
config/stages/bounds.json (ss_start of --ref), long_rollout/<ref>-truth/truth.npz and the preset
config/releases/<release>/st-<ref>.yaml (GX frames of the run, through the autoencoder's data module). Needs the
autoencoder checkpoint and the run's GX distribution files; run it on a compute node (GPU, or --cpu).

Saved (npz, keys):
  gx_t, gx_Q (T, 2: ion, electron), gx_S (T, nky), gx_zonal (T, 2), gx_split   GX, every 0.5 units (long_rollout truth.npz)
  or_t, or_Q, or_S, or_zonal                                                    decoder on the TRUE latents (the oracle file, member 0)
  roll_t (M, n), roll_Q (M, n, 2), roll_S (M, n, nky), roll_zonal_t (M, steps), roll_zonal (M, steps, 2),
  roll_window, roll_member, roll_offset, roll_t0, roll_blowup                   the M rollout files (w<window>_m<member>.npz), absolute time
  ss_start; spec_gx, spec_or (nky), spec_roll (M, nky)                          time-mean k_y spectrum over stage 4 (rolls: all steps after --burn)
  zon_gx, zon_or (2), zon_roll (M, 2)                                           time-mean zonal share of |G|^2 per species, same spans
  snap_t; snap_gx, snap_ae[, snap_<name>] (Nsp, x, y)                           density moment in real space at the outboard midplane
      (theta index th // 2) of one stage-4 GX frame, of the AE decoder on that frame's own latent, and of each --gen-dec decoder (one
      draw) on the same latent; normalized units of the AE's data module (per-frame scale), so the panels share one colour scale
  snap_roll_t, snap_roll (Nsp, x, y)                                            the same field of the first rollout file's snapshot nearest
      snap_t + 100 units; a rollout is not phase-matched to GX, so this panel shows texture only
"""
import argparse
import glob
import json
import os

import numpy as np
import torch

from reproduce import paths
from stellargx.gan_disc import real_space
from stellargx.stoch_decoder import ae_data_module, decode_latent, load_ae, load_stoch_decoder


def density(G):
    """G (Nsp, Nm, Nl, th, kx sorted, ky, 2) -> (Nsp, x, y) density moment at the middle theta."""
    G = torch.as_tensor(np.asarray(G, np.float32))[None]
    f = real_space(G)[0].view(G.shape[1], G.shape[2] * G.shape[3], *real_space(G).shape[2:])[:, 0]  # (Nsp, th, x, y)
    return f[:, f.shape[1] // 2].numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", required=True)
    ap.add_argument("--ref", required=True, help="reference tag (one, c3xs-b, heldout-h1, ...)")
    ap.add_argument("--rolls", required=True, help="roll directory with w*_m*.npz")
    ap.add_argument("--oracle", required=True, help="oracle npz of the decoder on the true latents")
    ap.add_argument("--gen-dec", nargs="*", default=[], help="name=decoder.pt: generative decoders for the snapshot")
    ap.add_argument("--burn", type=float, default=100.0, help="units dropped at the start of each roll for the time means")
    ap.add_argument("--snap-frac", type=float, default=0.5, help="position of the snapshot frame within stage 4 (0-1)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    paths.chdir_work()
    dev = "cpu" if a.cpu or not torch.cuda.is_available() else "cuda"
    AE = os.environ.get("AE_RUN")
    assert AE, "AE_RUN is not set: source reproduce/slurm/release.sh d512 (from the work directory)"
    ss = float(json.load(open("config/stages/bounds.json"))[a.ref]["ss_start"])
    out = {"ss_start": ss}

    T = np.load(f"long_rollout/{a.ref}-truth/truth.npz", allow_pickle=True)
    out.update(gx_t=T["t"], gx_Q=T["Q"], gx_S=T["S"], gx_zonal=T["zonal"], gx_split=T["split"].astype(str))
    m = T["t"] >= ss
    out.update(spec_gx=T["S"][m].mean(0), zon_gx=T["zonal"][m].mean(0))

    O = np.load(a.oracle)
    out.update(or_t=O["t"], or_Q=O["Q"][:, 0], or_S=O["S"][:, 0], or_zonal=O["zon"][:, 0])
    m = O["t"] >= ss
    out.update(spec_or=O["S"][m, 0].mean(0), zon_or=O["zon"][m, 0].mean(0))

    files = sorted(glob.glob(os.path.join(a.rolls, "w*_m*.npz")))
    assert files, a.rolls
    R = {k: [] for k in "t Q S zt z win mem off t0 blow spec zon".split()}
    snap_roll = None
    for i, f in enumerate(files):
        w = np.load(f, allow_pickle=True)
        dt, t0 = float(w["dt"]), float(w["t_end"])
        rel = (w["phys_k"] + 1) * dt
        relz = (np.arange(len(w["zonal"])) + 1) * dt
        R["t"].append(t0 + rel); R["Q"].append(w["Q"]); R["S"].append(w["S"]); R["zt"].append(t0 + relz); R["z"].append(w["zonal"])
        b = os.path.basename(f)[:-4].split("_")
        R["win"].append(int(b[0][1:])); R["mem"].append(int(b[1][1:])); R["off"].append(float(w["offset"])); R["t0"].append(t0)
        R["blow"].append(int(w["blowup"]))
        R["spec"].append(w["S"][rel > a.burn].mean(0)); R["zon"].append(w["zonal"][relz > a.burn].mean(0))
        if i == 0 and len(w["snap_k"]):
            snap_roll = (w, dt, t0)
    n = min(len(x) for x in R["t"])
    nz = min(len(x) for x in R["zt"])
    out.update(roll_t=np.stack([x[:n] for x in R["t"]]), roll_Q=np.stack([x[:n] for x in R["Q"]]), roll_S=np.stack([x[:n] for x in R["S"]]),
               roll_zonal_t=np.stack([x[:nz] for x in R["zt"]]), roll_zonal=np.stack([x[:nz] for x in R["z"]]),
               roll_window=np.array(R["win"]), roll_member=np.array(R["mem"]), roll_offset=np.array(R["off"]), roll_t0=np.array(R["t0"]),
               roll_blowup=np.array(R["blow"]), spec_roll=np.stack(R["spec"]), zon_roll=np.stack(R["zon"]))

    # one stage-4 GX frame through the AE's own data module (its normalization and layout), as decoder_texture.py
    ae = load_ae(AE, dev)
    dm = ae_data_module(AE, f"config/releases/{a.release}/st-{a.ref}.yaml", runs_from_preset=True, num_workers=0)
    dm.prepare_data(); dm.setup("fit")
    ds = dm.train_ds
    # train_ds is not in time order (block split): sample frames, keep stage 4, take the one at --snap-frac of their time span
    cand = [(float(ds[int(i)][2]["t_start"]), int(i)) for i in np.linspace(0, len(ds) - 1, 80).astype(int)]
    cand = sorted(c for c in cand if c[0] >= ss)
    i = cand[int(a.snap_frac * (len(cand) - 1))][1]
    x, y, meta = ds[i]
    geo = torch.as_tensor(np.asarray(meta["geo"]), dtype=torch.float32, device=dev).view(1, -1)
    G = torch.as_tensor(y[:1]).to(dev)
    out.update(snap_t=float(meta["t_start"]), snap_gx=density(G[0].cpu()))
    torch.manual_seed(0)
    decs = [("ae", ae)] + [(s.split("=", 1)[0], load_stoch_decoder(s.split("=", 1)[1], dev, ae_dir=AE)[0]) for s in a.gen_dec]
    for name, lit in decs:
        mdl = lit.model
        with torch.no_grad():
            z, grid, crop = mdl.encode(G[:, None], geo=geo if mdl.geometry_embed is not None else None)
            u = mdl.bottleneck.compress(z)
            nx = getattr(mdl.bottleneck, "xi_head", None)
            xi = torch.randn(1, nx.in_features, device=dev) if nx is not None else None
            o = decode_latent(mdl, u, geo, xi).cpu()
        out[f"snap_{name}"] = density(o[0])
        print(f"snapshot {name}: corr with GX density {np.corrcoef(out[f'snap_{name}'].ravel(), out['snap_gx'].ravel())[0, 1]:.3f}")
    if snap_roll is not None:
        w, dt, t0 = snap_roll
        tk = t0 + (w["snap_k"] + 1) * dt
        j = int(np.argmin(np.abs(tk - (out["snap_t"] + 100.0))))
        d = density(w["snaps"][j].astype(np.float32))
        out.update(snap_roll_t=float(tk[j]), snap_roll=d, snap_roll_rms=float(d.std()), snap_gx_rms=float(out["snap_gx"].std()))
    out["note"] = (f"release {a.release}, ref {a.ref}, rolls {a.rolls}, oracle {a.oracle}, AE {AE}; Q columns ion, electron; "
                   f"time means over t >= {ss:g} (GX, oracle) and after {a.burn:g} units of each roll; snap_roll is in the roll's own "
                   "units (compare after dividing by snap_roll_rms / snap_gx_rms)")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    np.savez_compressed(a.out, **out)
    print(a.out, {k: getattr(v, "shape", v) for k, v in out.items() if k != "note"})


if __name__ == "__main__":
    main()
