"""roll_moment_check.py: velocity-space content of the ROLLED G against GX (paper Sec. 4.2 and fig:state: energy shares of the
(m, l) moments for GX, the decoder on the true latents and the rollout).

For each reference, the G snapshots stored in the gate-4 rolls (long_rollout/<ref>-<model>/w*_m*.npz, 'snaps': every 100 steps,
those later than --burn units) are compared with stage-4 GX frames of the release's single-run preset and with the AE decoder
(and any --gen-dec decoder) on those frames' TRUE latents:
  share   energy share per (species, m, l) WITHIN each species (a roll's snapshot and a data-module frame differ by a scale per
          frame / species, so only within-species shares are compared); printed for the moments holding > 2% of GX's energy
  dist    0.5 * sum |share - share_GX| over the 16 moments of a species (0 = GX's distribution, 1 = disjoint)
  top     the roll's share in the species' highest moment (m 3, l 3)
  cluster share of the species' energy in the fixed mode cluster of the d512 AE decoder (a spurious mode cluster seen in its
          decoded frames): theta index 44-52, k_x index 13-21, k_y index 11-16
Presets config/releases/<release>/st-<ref>.yaml, bounds config/stages/bounds.json, rolls long_rollout/<ref>-<model>/: relative paths are
in the work directory (reproduce/paths.py). AE_RUN = the AE run directory (default logs/gx-vit/exp-aes2-XLdec-d512-5880262). Needs a GPU.
    python -m reproduce.analysis.roll_moment_check --release d512 --models ae2-d512-ss-stat-xtq3-s0-ep395-aedec ae2-d512-ss-stat-xtq3-s0-ep395-dp2xr09 \
        --gen-dec pair2x=stoch_decoder/ae2-d512-pair2x/decoder-final.pt --out logs/eval/roll-moment-d512-s0.json
"""
import argparse
import glob
import json
import os

import numpy as np
import torch

from reproduce import paths
from stellargx.stoch_decoder import ae_data_module, decode_latent, load_ae, load_stoch_decoder

REFS = "one c3xs-b c3xs-c c3xs-d heldout-h1 heldout-h2 heldout-h3".split()
CL = (slice(44, 53), slice(13, 22), slice(11, 17))  # theta, kx, ky


def stats(E):
    """E (Nsp, Nm, Nl, th, kx, ky) energy -> within-species moment shares (Nsp, 16) and cluster share (Nsp,)."""
    E = np.asarray(E, np.float64)
    tot = E.sum((1, 2, 3, 4, 5))
    sh = E.sum((3, 4, 5)).reshape(E.shape[0], -1) / tot[:, None]
    cl = E[:, :, :, CL[0], CL[1], CL[2]].sum((1, 2, 3, 4, 5)) / tot
    return sh, cl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", required=True)
    ap.add_argument("--models", nargs="+", required=True, help="roll dirs are long_rollout/<ref>-<model>")
    ap.add_argument("--gen-dec", nargs="*", default=[], help="name=decoder.pt on the true latents")
    ap.add_argument("--refs", nargs="+", default=REFS)
    ap.add_argument("--frames", type=int, default=8, help="stage-4 GX frames per reference")
    ap.add_argument("--burn", type=float, default=100.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    paths.chdir_work()
    dev = "cuda"
    AE = os.environ.get("AE_RUN", "logs/gx-vit/exp-aes2-XLdec-d512-5880262")
    B = json.load(open("config/stages/bounds.json"))
    decs = {"AE": load_ae(AE, dev)}
    for s in a.gen_dec:
        decs[s.split("=", 1)[0]] = load_stoch_decoder(s.split("=", 1)[1], dev, ae_dir=AE)[0]
    torch.manual_seed(0)
    res = {}
    for r in a.refs:
        dm = ae_data_module(AE, f"config/releases/{a.release}/st-{r}.yaml", runs_from_preset=True, num_workers=0)
        dm.prepare_data(); dm.setup("fit")
        ds = dm.train_ds
        cand = sorted((float(ds[int(i)][2]["t_start"]), int(i)) for i in np.linspace(0, len(ds) - 1, 80).astype(int))
        cand = [c for c in cand if c[0] >= B[r]["ss_start"]]
        cand = cand[:: max(1, len(cand) // a.frames)][: a.frames]
        acc = {}
        for t, i in cand:
            x, y, meta = ds[i]
            G = torch.as_tensor(y[:1]).to(dev)
            geo = torch.as_tensor(np.asarray(meta["geo"]), dtype=torch.float32, device=dev).view(1, -1)
            acc.setdefault("GX", []).append(G[0].double().cpu().square().sum(-1).numpy())
            for n, lit in decs.items():
                mdl = lit.model
                with torch.no_grad():
                    z, grid, crop = mdl.encode(G[:, None], geo=geo if mdl.geometry_embed is not None else None)
                    u = mdl.bottleneck.compress(z)
                    nx = getattr(mdl.bottleneck, "xi_head", None)
                    xi = torch.randn(1, nx.in_features, device=dev) if nx is not None else None
                    d = decode_latent(mdl, u, geo, xi)[0].double().cpu()
                acc.setdefault(f"{n} on true latents", []).append(d.square().sum(-1).numpy())
        for m in a.models:
            files = sorted(glob.glob(f"long_rollout/{r}-{m}/w*_m*.npz"))
            assert files, (r, m)
            for f in files:
                w = np.load(f, allow_pickle=True)
                rel = (w["snap_k"] + 1) * float(w["dt"])
                for j in np.where(rel > a.burn)[0]:
                    acc.setdefault(f"roll {m}", []).append(np.square(w["snaps"][j].astype(np.float64)).sum(-1))
        # per-frame within-species shares, then the mean over frames (each frame weighs the same whatever its scale)
        out = {}
        for n, v in acc.items():
            s = [stats(e) for e in v]
            out[n] = dict(share=np.mean([x[0] for x in s], 0), cluster=np.mean([x[1] for x in s], 0), n=len(v))
        g = out["GX"]["share"]
        big = [(sp, k) for sp in range(g.shape[0]) for k in range(g.shape[1]) if g[sp, k] > 0.02]
        print(f"\n== {r}: moments (species, m, l) with > 2% of GX's species energy: "
              + ", ".join(f"{'ie'[sp]}({k // 4},{k % 4}) {g[sp, k]:.3f}" for sp, k in big))
        print("| G | frames | dist ion / el | top-moment share ion / el | cluster share ion / el | share / GX on GX's large moments |")
        print("|---|---|---|---|---|---|")
        res[r] = {}
        for n, o in out.items():
            dist = 0.5 * np.abs(o["share"] - g).sum(1)
            ratios = " ".join(f"{o['share'][sp, k] / g[sp, k]:.2f}" for sp, k in big)
            print(f"| {n} | {o['n']} | {dist[0]:.2f} / {dist[1]:.2f} | {o['share'][0, -1]:.3f} / {o['share'][1, -1]:.3f} | "
                  f"{o['cluster'][0]:.3f} / {o['cluster'][1]:.3f} | {ratios} |")
            res[r][n] = dict(dist=dist.tolist(), top=o["share"][:, -1].tolist(), cluster=o["cluster"].tolist(),
                             share=o["share"].tolist(), n=o["n"])
    print("\n== all references (mean): dist ion / el, top-moment share ion / el, cluster share ion / el")
    for n in res[a.refs[0]]:
        f = lambda k: np.mean([res[r][n][k] for r in a.refs], 0)  # noqa: E731
        print(f"{n}: {f('dist')[0]:.2f} / {f('dist')[1]:.2f}, {f('top')[0]:.3f} / {f('top')[1]:.3f}, {f('cluster')[0]:.3f} / {f('cluster')[1]:.3f}")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
