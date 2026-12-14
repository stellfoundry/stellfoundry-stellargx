"""latent_lin.py: linear baselines of the latent step on a multi-run state (the frozen-latent and AR baselines, paper Sec. 4.6).

  fit     s_{t+1} = c + A1 s_t [+ A2 s_{t-1}] + G geo + L eps, eps ~ N(0, I)   (stellargx/latent_models.py LatentVAR, kind 'var')
          ridge least squares on the consecutive train frames of the given stages (same run, same train segment, DT apart, finite
          state) of <state>/states.npz; L = Cholesky of the residual covariance (no variance inflation, no pinned mean: the noise is
          the residual's and nothing is tuned on rollouts); geo = the per-run geometry vector the stepper also receives
          (stellargx.latent_step.load_states), so the level enters as in the stepper: through the state's centre only. A1, A2 are shrunk by
          0.999 / radius if the companion radius is >= 1. --order 1: AR(1) (A2 = 0); --order 2: the stepper's inputs (s_t, s_{t-1}).
  frozen  the identity step: s_{t+1} = s_t, no noise (hold the start state; the decoder then runs on one latent for the whole roll)
Both write <out>/last.pt, which stellargx/long_rollout.py rolls as lat:<out>:last.pt (reproduce/slurm/hn-gate4.sh d512 ss-lin1 last.pt lin).

  python -m reproduce.pipeline.latent_lin fit --state latent_step/ae2-d512-state --order 1 --out latent_step/ae2-d512-ss-lin1
  python -m reproduce.pipeline.latent_lin frozen --state latent_step/ae2-d512-state --out latent_step/ae2-d512-ss-frozen
(paths relative to the work directory, $STELLARGX_WORK)
"""
import argparse
import os
import sys

import numpy as np
import torch

from reproduce.paths import chdir_work
from reproduce.pipeline.latent_var import companion_radius
from stellargx.latent_models import LatentVAR, save_latent_model


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("fit", "frozen"))
    ap.add_argument("--state", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--order", type=int, default=1, choices=(1, 2))
    ap.add_argument("--stages", type=int, nargs="+", default=[4])
    ap.add_argument("--lam", type=float, default=1e-3)
    ap.add_argument("--no-geo", action="store_true")
    a = ap.parse_args()
    chdir_work()
    import stellargx.latent_step as LS
    d = LS.load_states(a.state)
    s, t, split, run, stage, geo, dt = d["s"].astype(np.float64), d["t"], d["split"], d["run"], d["stage"], d["geo"], d["dt"]
    dim = s.shape[1]
    n_geo = 0 if (a.no_geo or geo is None) else geo.shape[1]
    os.makedirs(a.out, exist_ok=True)
    model = LatentVAR(dim=dim, n_geo=n_geo)
    extra = {}
    with torch.no_grad():
        if a.stage == "frozen":
            model.A1.copy_(torch.eye(dim)); model.L.zero_()
        else:
            ok = (split == "train") & np.isin(stage, a.stages) & np.isfinite(s).all(1)
            tri = ok[:-2] & ok[1:-1] & ok[2:] & (run[:-2] == run[1:-1]) & (run[1:-1] == run[2:])
            tri &= (np.abs(np.diff(t)[:-1] - dt) < 0.05) & (np.abs(np.diff(t)[1:] - dt) < 0.05)
            i = np.flatnonzero(tri)
            cols = [np.ones((len(i), 1)), s[i + 1]] + ([s[i]] if a.order == 2 else []) + ([geo[i + 1].astype(np.float64)] if n_geo else [])
            X, Y = np.concatenate(cols, 1), s[i + 2]
            pen = np.full(X.shape[1], a.lam); pen[0] = 0.0
            W = np.linalg.solve(X.T @ X + np.diag(pen), X.T @ Y)
            R = Y - X @ W
            c, A1 = W[0], W[1:1 + dim].T
            A2 = W[1 + dim:1 + 2 * dim].T if a.order == 2 else np.zeros((dim, dim))
            G = W[X.shape[1] - n_geo:].T if n_geo else None
            Sigma = R.T @ R / max(len(i) - X.shape[1], 1)
            L = np.linalg.cholesky(Sigma + 1e-10 * np.eye(dim))
            rad = companion_radius(A1, A2); rad0 = rad; n_shrink = 0
            while rad >= 1.0 and n_shrink < 50:
                A1, A2 = A1 * (0.999 / rad), A2 * (0.999 / rad); rad = companion_radius(A1, A2); n_shrink += 1
            pers = np.var(Y - s[i + 1], axis=0)
            print(f"{len(i)} train triples of {len(np.unique(run[i]))} runs (stages {a.stages}), dim {dim}, geo {n_geo}, order {a.order}, dt {dt:.3f}")
            print(f"companion radius {rad0:.6f}" + (f" -> {rad:.6f} after {n_shrink} shrink(s)" if n_shrink else ""))
            print(f"one-step residual std per dim {np.sqrt(np.diag(Sigma)).round(4)}")
            print(f"share of the one-step increment variance explained (vs persistence) {(1 - np.diag(Sigma) / pers).round(3)}")
            model.c.copy_(torch.as_tensor(c, dtype=torch.float32)); model.A1.copy_(torch.as_tensor(A1, dtype=torch.float32))
            model.A2.copy_(torch.as_tensor(A2, dtype=torch.float32)); model.L.copy_(torch.as_tensor(L, dtype=torch.float32))
            if n_geo:
                model.G.copy_(torch.as_tensor(G, dtype=torch.float32))
            # stationary std implied by the fit on a 20,000-step simulation of 8 members from the first triple (one geometry)
            g0 = torch.as_tensor(geo[i[:1] + 1], dtype=torch.float32) if n_geo else None
            gen = torch.Generator().manual_seed(0)
            tr = model.rollout(torch.as_tensor(s[i[:1]], dtype=torch.float32), torch.as_tensor(s[i[:1] + 1], dtype=torch.float32), 20000, 8, gen=gen, geo=g0)[0].numpy()
            sim = tr[:, 2000:].reshape(-1, dim).std(0); emp = s[ok & (run == run[i[0]])].std(0)
            print(f"simulated / data std of that run, first 8 PCs and the level dims: {(sim / emp)[list(range(8)) + list(range(dim - 2, dim))].round(2)}; finite {bool(np.isfinite(tr).all())}")
            extra = dict(radius=rad, n_shrink=n_shrink, n_triples=int(len(i)), sim_over_data_std=(sim / emp).astype(np.float32))
    model.eval()
    save_latent_model(os.path.join(a.out, "last.pt"), model, "var", d["pca"], epoch=0, args=vars(a), state_dir=os.path.abspath(a.state), **extra)
    open(os.path.join(a.out, "ARGS.txt"), "w").write(" ".join(sys.argv[1:]) + "\n")
    print("wrote", os.path.join(a.out, "last.pt"))


if __name__ == "__main__":
    main()
