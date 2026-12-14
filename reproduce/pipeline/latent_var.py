"""VAR(2) reference model of the latent state: the zero-training stochastic step. latent_lin.py uses its companion_radius.

    s_{t+1} = c + A1 s_t + A2 s_{t-1} + L eps,   eps ~ N(0, I)      (stellargx/latent_models.py LatentVAR)

fit: ridge least squares (--lam) for [c, A1, A2] on the consecutive train triples of
latent_step/<run>-state/states.npz (frames DT apart, same run, same train segment); residual covariance ->
L by Cholesky (jitter 1e-8); spectral radius of the companion matrix (A1, A2 shrunk by 0.999 / radius until
the radius is below 1); per-component variance inflation (--inflate, default on): a 20,000-step simulation
with M = 8 members from a train start, each row of L scaled so the simulated std per state dimension matches
the train-frame std, three passes. The intercept c is reset so that the stationary mean (I - A1 - A2)^-1 c equals the train mean
(--pin-mean, default: on a single-run state the raw least-squares c left it 1.2 sigma off in PC1, cond(I - A1 - A2) ~ 850).
Prints simulated vs empirical std per dimension and the integrated ACF
time of the first 4 PCs and the log-scale dimensions vs the data, and saves
<out>/var.pt with latent_models.save_latent_model(kind 'var', pca from <state>/pca.pt).

  python -m reproduce.pipeline.latent_var fit --state latent_step/one-state --out latent_step/one-var [--lam 1e-3] [--no-inflate]
(paths relative to the work directory, $STELLARGX_WORK)
"""

import argparse
import os

import numpy as np
import torch

from stellargx.latent_models import LatentVAR, save_latent_model
from stellargx.latent_state import pca_from_torch_dict

from reproduce.paths import chdir_work

SIM_STEPS = 20000
SIM_MEMBERS = 8
SIM_BURN = 2000


def train_triples(split, t, run, dt):
    """Indices i with frames i, i+1, i+2 consecutive train frames dt apart in the same run."""
    tr = split == "train"
    ok = tr[:-2] & tr[1:-1] & tr[2:]
    ok &= (np.abs(np.diff(t)[:-1] - dt) < 0.05) & (np.abs(np.diff(t)[1:] - dt) < 0.05)
    ok &= (run[:-2] == run[1:-1]) & (run[1:-1] == run[2:])
    return np.flatnonzero(ok)


def companion_radius(A1, A2):
    d = A1.shape[0]
    C = np.zeros((2 * d, 2 * d))
    C[:d, :d], C[:d, d:], C[d:, :d] = A1, A2, np.eye(d)
    return float(np.abs(np.linalg.eigvals(C)).max())


def simulate(model, s_prev, s, steps=SIM_STEPS, M=SIM_MEMBERS, seed=0):
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        traj = model.rollout(s_prev[None], s[None], steps, M, gen=gen)[0]  # (M, steps, dim)
    return traj.numpy()


def acf_time_np(x, dt):
    from stellargx.long_rollout import acf_time
    return acf_time(x, dt)


def fit(args):
    from stellargx.long_rollout import acf_time

    Z = np.load(os.path.join(args.state, "states.npz"), allow_pickle=True)
    pca = pca_from_torch_dict(torch.load(os.path.join(args.state, "pca.pt"), map_location="cpu", weights_only=False))
    s_all = Z["s"].astype(np.float64)
    split, t, run = np.asarray(Z["split"]).astype(str), np.asarray(Z["t"], np.float64), np.asarray(Z["run"], int)
    dt = float(Z["dt"]) if "dt" in Z.files else 0.5
    dim, n_pc = s_all.shape[1], int(pca["n_pc"])
    idx = train_triples(split, t, run, dt)
    tr = split == "train"
    print(f"{len(s_all)} frames, dim {dim} ({n_pc} PCs + {dim - n_pc} log-scale), {len(idx)} train triples, "
          f"{int(tr.sum())} train frames", flush=True)

    # ---- ridge least squares for [c, A1, A2]
    X = np.concatenate([np.ones((len(idx), 1)), s_all[idx + 1], s_all[idx]], axis=1)  # (N, 1 + 2 dim)
    Y = s_all[idx + 2]
    pen = np.full(X.shape[1], args.lam)
    pen[0] = 0.0  # intercept unpenalized
    W = np.linalg.solve(X.T @ X + np.diag(pen), X.T @ Y)  # (1 + 2 dim, dim)
    c, A1, A2 = W[0], W[1 : 1 + dim].T, W[1 + dim :].T
    R = Y - X @ W
    mu_tr = s_all[tr].mean(0)
    Mst = np.eye(dim) - A1 - A2
    mu_stat = np.linalg.solve(Mst, c)
    print(f"stationary mean implied by the fitted c: {mu_stat.round(3)} (train mean {mu_tr.round(3)}; "
          f"cond(I - A1 - A2) {np.linalg.cond(Mst):.0f})")
    if args.pin_mean:
        c = Mst @ mu_tr  # near-unit-root fit: pin the stationary mean to the train mean (A1, A2, residuals unchanged)
        print(f"  --pin-mean: c reset so that the stationary mean is the train mean (max |shift| "
              f"{np.abs(mu_stat - mu_tr).max():.3f} sigma before)")
    Sigma = R.T @ R / max(len(idx) - X.shape[1], 1)
    L = np.linalg.cholesky(Sigma + 1e-8 * np.eye(dim))
    emp_std = s_all[tr].std(0)
    print(f"one-step residual std per dim {np.sqrt(np.diag(Sigma)).round(4)}")
    print(f"  (train-frame std {emp_std.round(3)}; fraction of one-step variance explained vs persistence: "
          f"{(1 - np.diag(Sigma) / np.var(Y - s_all[idx + 1], axis=0)).round(3)})")
    rad = companion_radius(A1, A2)
    print(f"companion spectral radius {rad:.6f}", flush=True)
    n_shrink = 0
    while rad >= 1.0 and n_shrink < 50:
        A1, A2 = A1 * (0.999 / rad), A2 * (0.999 / rad)
        rad = companion_radius(A1, A2)
        n_shrink += 1
    if n_shrink:
        print(f"  radius >= 1: shrank A1, A2 by 0.999/radius ({n_shrink} pass(es)) -> radius {rad:.6f}")

    model = LatentVAR(dim=dim)
    with torch.no_grad():
        model.c.copy_(torch.as_tensor(c, dtype=torch.float32))
        model.A1.copy_(torch.as_tensor(A1, dtype=torch.float32))
        model.A2.copy_(torch.as_tensor(A2, dtype=torch.float32))
        model.L.copy_(torch.as_tensor(L, dtype=torch.float32))
    model.eval()

    # ---- per-component variance inflation on a long simulation
    i0 = int(idx[0])
    s_prev, s0 = (torch.as_tensor(s_all[i0], dtype=torch.float32), torch.as_tensor(s_all[i0 + 1], dtype=torch.float32))
    inflate = np.ones(dim)
    traj = simulate(model, s_prev, s0)
    sim_std = traj[:, SIM_BURN:].reshape(-1, dim).std(0)
    print(f"before inflation: simulated / train std per dim {(sim_std / emp_std).round(3)}", flush=True)
    if args.inflate:
        for it in range(3):
            ratio = emp_std / np.maximum(sim_std, 1e-12)
            inflate *= ratio
            with torch.no_grad():
                model.L.mul_(torch.as_tensor(ratio[:, None], dtype=torch.float32))
            traj = simulate(model, s_prev, s0, seed=it + 1)
            if not np.all(np.isfinite(traj)):
                raise SystemExit("non-finite simulation after inflation")
            sim_std = traj[:, SIM_BURN:].reshape(-1, dim).std(0)
            print(f"  inflation pass {it + 1}: row scale {ratio.round(3)} -> simulated / train std {(sim_std / emp_std).round(3)}",
                  flush=True)
        print(f"total per-row inflation of L {inflate.round(3)}")
    sim_mean = traj[:, SIM_BURN:].reshape(-1, dim).mean(0)
    print("dim | train std | simulated std | ratio | train mean | simulated mean")
    for d in range(dim):
        name = f"PC{d + 1}" if d < n_pc else f"ls{d - n_pc}"
        print(f"{name:4s} | {emp_std[d]:9.3f} | {sim_std[d]:13.3f} | {sim_std[d] / emp_std[d]:5.3f} | "
              f"{s_all[tr, d].mean():10.3f} | {sim_mean[d]:14.3f}")

    # ---- ACF times: first 4 PCs and the log-scale dims, data (the first run's whole series) vs the simulation
    one = run == run[0]
    dims = list(range(min(4, n_pc))) + list(range(n_pc, dim))
    acf_rows = {}
    for d in dims:
        name = f"PC{d + 1}" if d < n_pc else f"ls{d - n_pc}"
        a_data = acf_time(s_all[one, d], dt)
        a_sim = np.array([acf_time(traj[m, SIM_BURN : SIM_BURN + 4000, d], dt) for m in range(traj.shape[0])])
        acf_rows[name] = (a_data, float(np.nanmean(a_sim)))
        print(f"ACF time {name:4s}: data {a_data:6.1f} units | simulated {np.nanmean(a_sim):6.1f} units "
              f"(members {np.nanmin(a_sim):.1f}-{np.nanmax(a_sim):.1f}, 2000-unit windows)")

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "var.pt")
    save_latent_model(path, model, "var", pca, epoch=0, args=vars(args), radius=rad, n_shrink=n_shrink,
                      inflate=inflate.astype(np.float32), sim_std=sim_std.astype(np.float32),
                      train_std=emp_std.astype(np.float32), acf_time={k: v for k, v in acf_rows.items()},
                      n_triples=int(len(idx)), state_dir=os.path.abspath(args.state))
    print(f"wrote {path}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("fit",))
    ap.add_argument("--state", required=True, help="prep_one_latent.py output directory (states.npz, pca.pt)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--lam", type=float, default=1e-3)
    ap.add_argument("--inflate", dest="inflate", action="store_true", default=True)
    ap.add_argument("--no-inflate", dest="inflate", action="store_false")
    ap.add_argument("--pin-mean", dest="pin_mean", action="store_true", default=True,
                    help="set c so the stationary mean equals the train mean (default)")
    ap.add_argument("--no-pin-mean", dest="pin_mean", action="store_false")
    args = ap.parse_args()
    chdir_work()
    fit(args)


if __name__ == "__main__":
    main()
