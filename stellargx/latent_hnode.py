"""Stage 2: HNODE (or NODE) on the latent of a frozen bottleneck autoencoder.

The latents come from stellargx/latent_probe.py encode on the autoencoder
(latent_probe/<name>/run_XX.npz: the bottleneck state u for every frame of every
run, the frame's per-species normalization scale, and its train/val/test block).
Because the autoencoder sees one frame at a time, normalized by its own RMS, u
carries no amplitude; the propagated state is therefore

    s(t) = [u(t) / su, (log scale(t) - mean) / sl]     (bottleneck_dim + Nsp numbers)

with one shared scale su for u and one sl for the log-scales (EXP55: shared
normalization gave better long-rollout statistics). The geometry vector of each
run conditions N_theta (--geo), as propagator_geo_cond.

  fit       rollout training on train-block windows (train_steps steps; loss on all
            steps), as script/pod_hnode.py (not included in this repository); each epoch, the validation loss and a
            long-rollout statistics score (mean over state dimensions of
            |log std_pred/std_true| + |mean_pred - mean_true| / std_true, over
            stats_steps-step free rollouts from validation starts) are computed;
            best.pt (val loss) and best_stats.pt (statistics) are kept.
  predict   free rollouts of eval_steps from test starts (true s(t-1), s(t)), decoded
            by the autoencoder (D(u) x exp(log scale)), optionally plus a flow-matching
            residual sample (--flow flow/<name>, AR(1) noise), written in
            job-predict.sh (not included in this repository)'s file format next to the true frames, so
            stellargx/physics_scores.py and the run tracker score them.

Usage:
  python -m stellargx.latent_hnode fit --probe latent_probe/<name> --ae logs/gx-vit/<run> --out latent_hnode/<name>
  python -m stellargx.latent_hnode predict --probe ... --ae ... --out latent_hnode/<name> --pred-out predict_outputs/<name>
"""

import argparse
import glob
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
import numpy as np  # noqa: E402
import torch  # noqa: E402

META_KEYS = ("q", "shat", "beta", "fphi", "fapar", "fbpar", "nfp", "rmaj", "zeta_center",
             "desired_normalized_toroidal_flux", "gds2", "gds21", "gds22", "bmag", "gbdrift", "cvdrift",
             "jacobian", "grho_big", "ky", "gradpar", "kx_fft", "species_z", "species_mass", "species_dens",
             "species_temp", "geo")


def segments(split, which):
    m = np.concatenate([[False], split == which, [False]])
    d = np.diff(m.astype(int))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def load(probe):
    """Per run: state s (T, D + Nsp) unnormalized parts, split, t, run index, path."""
    runs = []
    dirs = probe.split(",")  # several probe directories (step 3b: one per reference) -> run indices renumbered in order
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, "run_*.npz"))):
            z = np.load(f, allow_pickle=True)
            if "scale" not in z.files:
                raise SystemExit(f"{f} has no per-frame scale: rerun latent_probe.py encode (it saves it since 2026-10-05)")
            runs.append(dict(u=z["L"].astype(np.float32), ls=np.log(z["scale"].astype(np.float64)).astype(np.float32),
                             split=z["split"], t=z["t"], run=int(z["run"]) if len(dirs) == 1 else len(runs), path=str(z["path"]),
                             geo=(np.asarray(z["geo"], np.float32) if "geo" in z.files else np.zeros(0, np.float32))))
    return runs


def normalizer(runs):
    tr_u = np.concatenate([r["u"][r["split"] == 0] for r in runs])
    tr_l = np.concatenate([r["ls"][r["split"] == 0] for r in runs])
    return dict(u_mean=tr_u.mean(0), su=float(tr_u.std()), l_mean=tr_l.mean(0), sl=float(tr_l.std() + 1e-6))


def state(r, nz):
    return np.concatenate([(r["u"] - nz["u_mean"]) / nz["su"], (r["ls"] - nz["l_mean"]) / nz["sl"]], axis=1)


def starts(r, which, length, dt):
    """Starts (index of frame t-1) of windows of `length` frames inside one split segment, uniformly spaced in t."""
    out = []
    for a, b in segments(r["split"], which):
        for s in range(a, b - length + 1):
            if abs(r["t"][s + length - 1] - r["t"][s] - (length - 1) * dt) < 1e-3:
                out.append(s)
    return out


def make_prop(kind, dim, dt, n_geo, out):
    from stellargx.gx_vit import HNODEPropagator, NODEPropagator
    basis = os.path.join(out, f"identity{dim}.pt")
    if not os.path.exists(basis):
        torch.save({"mean": torch.zeros(dim), "components": torch.eye(dim)}, basis)
    kw = dict(embed_dim=dim, hnode_dim=dim, dt=dt, pca_lift_path=basis, pca_lift_scope="token", z_dim=n_geo or None)
    if kind == "hnode":
        p = HNODEPropagator(cells_per_window=5, max_iters=20, **kw)
        p.stiffness_reg = True
        return p
    return NODEPropagator(**kw)


def rollout(prop, S, idx, n_steps, cond):
    """S: (T, D) state of one run on device; idx: starts (frame t-1). (B, n_steps + 1, D), step 0 = frame t."""
    z_prev, z = S[idx].unsqueeze(1), S[idx + 1].unsqueeze(1)
    c = cond.expand(len(idx), -1) if cond is not None else None
    out, st = [z], None
    for _ in range(n_steps):
        z, st = prop(z, st, z_prev=z_prev, cond=c)
        out.append(z)
    return torch.cat(out, 1)


def rollout_batch(prop, S, items, n_steps, geos):
    """items: (run, start) pairs from any runs, rolled out together in one solver call.
    Returns predictions (B, n_steps, D) of frames t+1..t+n_steps and the truth."""
    z_prev = torch.stack([S[i][s] for i, s in items]).unsqueeze(1)
    z = torch.stack([S[i][s + 1] for i, s in items]).unsqueeze(1)
    c = torch.cat([geos[i] for i, _ in items]) if geos else None
    out, st = [], None
    for _ in range(n_steps):
        z, st = prop(z, st, z_prev=z_prev, cond=c)
        out.append(z)
    pred = torch.cat(out, 1)
    true = torch.stack([S[i][s + 2 : s + 2 + n_steps] for i, s in items])
    return pred, true


def geo_of(ae_dir, runs):
    """Run index -> geometry vector (z-scored as in the autoencoder's data module)."""
    import yaml
    from stellargx.gx_vit import GXDataModule
    cfg = yaml.safe_load(open(os.path.join(ae_dir, "config.yaml")))
    dc = dict(cfg["data"])
    dc.update(use_ddstore=False, num_workers=0)
    dm = GXDataModule(**dc)
    dm.prepare_data()
    dm.setup("fit")
    ds = dm.train_ds.dataset
    return ds, {r["run"]: np.asarray(ds.meta_list[r["run"]]["geo"], np.float32) for r in runs}


def fit(args):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runs = load(args.probe)
    nz = normalizer(runs)
    dt = float(np.median(np.diff(runs[0]["t"])))
    S = [torch.as_tensor(state(r, nz), device=dev) for r in runs]
    D = S[0].shape[1]
    geos = None
    if args.geo:
        _, g = geo_of(args.ae, runs)
        geos = [torch.as_tensor(g[r["run"]], device=dev)[None] for r in runs]
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(0)
    prop = make_prop(args.prop, D, args.dt, 12 if args.geo else 0, args.out).to(dev)
    opt = torch.optim.Adam([p for p in prop.parameters() if p.requires_grad], lr=args.lr)
    L = args.train_steps + 2
    tr = [(i, s) for i, r in enumerate(runs) for s in starts(r, 0, L, dt)]
    va = [(i, s) for i, r in enumerate(runs) for s in starts(r, 1, L, dt)]
    vs = [(i, s) for i, r in enumerate(runs) for s in starts(r, 1, args.stats_steps + 2, dt)][:: max(1, len(runs))][:16]
    print(f"{len(runs)} runs, state {D} ({D - runs[0]['ls'].shape[1]} u + {runs[0]['ls'].shape[1]} log-scale), dt {dt:g}; "
          f"{len(tr)} train / {len(va)} val windows of {args.train_steps} steps; {len(vs)} statistics windows of "
          f"{args.stats_steps} steps", flush=True)

    def loss_on(batch):
        pred, true = rollout_batch(prop, S, batch, args.train_steps, geos)
        return (pred - true).square().mean()

    def stats_score():
        sc = []
        with torch.no_grad():
            P, T = rollout_batch(prop, S, vs, args.stats_steps, geos)
            for p, t in zip(P, T):
                sd_t = t.std(0) + 1e-6
                sc.append(((p.std(0) + 1e-6) / sd_t).log().abs().mean() + ((p.mean(0) - t.mean(0)).abs() / sd_t).mean())
        return float(torch.stack(sc).mean())

    best = dict(val=float("inf"), stats=float("inf"))
    ep0 = 0
    last = os.path.join(args.out, "last.pt")
    if os.path.exists(last):  # resume
        ck = torch.load(last, map_location="cpu", weights_only=False)
        prop.load_state_dict(ck["state"])
        if "opt" in ck:
            opt.load_state_dict(ck["opt"])
        best = ck.get("best", best)
        ep0 = ck["epoch"] + 1
        print(f"resumed from {last} at epoch {ep0} (best val {best['val']:.4f}, stats {best['stats']:.3f})", flush=True)
    va_sub = [va[j] for j in np.random.default_rng(1).permutation(len(va))[: args.val_windows]]
    t0 = time.time()
    ep_time = 0.0
    for ep in range(ep0, args.epochs):
        te = time.time()
        rng = np.random.default_rng(ep)
        prop.train()
        perm = rng.permutation(len(tr))[: args.epoch_windows]
        tl = []
        for b in range(0, len(perm), args.batch):
            l = loss_on([tr[j] for j in perm[b : b + args.batch]])
            pen = prop.pop_window_stats()[1] if args.prop == "hnode" else None
            tot = l + (args.stiffness * pen if pen is not None else 0.0)
            opt.zero_grad()
            tot.backward()
            opt.step()
            tl.append(l.item())
        prop.eval()
        with torch.no_grad():
            vl = float(np.mean([loss_on(va_sub[b : b + args.batch]).item() for b in range(0, len(va_sub), args.batch)]))
        st = stats_score()
        if args.prop == "hnode":
            prop.pop_window_stats()
        for key, v in (("val", vl), ("stats", st)):
            if v < best[key]:
                best[key] = v
                torch.save({"state": prop.state_dict(), "nz": nz, "args": vars(args), "epoch": ep, "dim": D},
                           os.path.join(args.out, f"best{'' if key == 'val' else '_stats'}.pt"))
        torch.save({"state": prop.state_dict(), "opt": opt.state_dict(), "best": best, "nz": nz, "args": vars(args),
                    "epoch": ep, "dim": D}, last)
        print(f"epoch {ep:4d}  train {np.mean(tl):.4f}  val {vl:.4f}  stats {st:.3f}  (best val {best['val']:.4f}, "
              f"stats {best['stats']:.3f})  {time.time() - t0:.0f} s", flush=True)
        ep_time = time.time() - te
        if (time.time() - t0 + 1.5 * ep_time) / 60 > args.max_minutes:
            print("stopping for the time limit", flush=True)
            break


@torch.no_grad()
def predict(args):
    from stellargx.flow_decoder import ae_decode, from_chan, load_ae, to_chan
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runs = load(args.probe)
    ck = torch.load(os.path.join(args.out, args.ckpt), map_location="cpu", weights_only=False)
    nz, D = ck["nz"], ck["dim"]
    dt = float(np.median(np.diff(runs[0]["t"])))
    a = ck["args"]
    prop = make_prop(a["prop"], D, a["dt"], 12 if a["geo"] else 0, args.out).to(dev)
    prop.load_state_dict(ck["state"])
    prop.eval()
    ae = load_ae(args.ae, dev)
    ds, geo = geo_of(args.ae, runs)
    flow = None
    if args.flow:
        from stellargx.flow_decoder import LitFlow
        flow = LitFlow.load_from_checkpoint(os.path.join(args.flow, "last.ckpt"), map_location="cpu", ae_dir=args.ae)
        flow.ae = ae
        flow.to(dev).eval()
    nsp = runs[0]["ls"].shape[1]
    os.makedirs(args.pred_out, exist_ok=True)
    K = args.eval_steps
    cand = [(i, s) for i, r in enumerate(runs) for s in starts(r, 2, K + 2, dt)]
    pick = [cand[j] for j in np.linspace(0, len(cand) - 1, min(args.windows, len(cand))).astype(int)]
    print(f"{len(cand)} test starts of {K} steps; writing {len(pick)} windows from {args.ckpt} (epoch {ck['epoch']})", flush=True)
    for b, (i, s) in enumerate(pick):
        r = runs[i]
        S = torch.as_tensor(state(r, nz), device=dev)
        g = torch.as_tensor(geo[r["run"]], device=dev)[None]
        traj = rollout(prop, S, torch.as_tensor([s], device=dev), K, g if a["geo"] else None)[0]  # (K+1, D)
        u = traj[:, : D - nsp] * nz["su"] + torch.as_tensor(nz["u_mean"], device=dev)
        lsc = traj[:, D - nsp :] * nz["sl"] + torch.as_tensor(nz["l_mean"], device=dev)
        meta = ds.meta_list[r["run"]]
        base = ds.cum_frames[r["run"] - 1] if r["run"] > 0 else 0
        eps = None
        for k in range(K + 1):
            G_true = ds.read(base + s + 1 + k, 1)[0][0].numpy()
            uk = u[k : k + 1].float()
            m = ae.model
            crop = tuple(G_true.shape[3:6])  # (theta, kx, ky)
            grid = tuple(math.ceil(n / p_) for n, p_ in zip(crop, m.patch_embed.patch_size))
            det, _ = m.decode(m.bottleneck.expand(uk, g if m.bottleneck.geo is not None else None), grid, crop)
            if flow is not None:
                if flow.hparams.get("no_det", False):  # whole-frame flow: the sample replaces D(u)
                    det = torch.zeros_like(det)
                n = torch.randn_like(to_chan(det))
                eps = n if eps is None else args.rho * eps + math.sqrt(1 - args.rho ** 2) * n
                det = from_chan(to_chan(det) + flow.sample(to_chan(det), uk, g if flow.use_geo else None,
                                                            guidance=args.guidance, noise=eps), flow.shape)
            sc = lsc[k].exp().view(nsp, *([1] * 6))
            G_pred = (det[0].float() * sc).cpu().numpy()
            extra = {f"meta_{key}": np.asarray(meta[key])[None] for key in META_KEYS if key in meta}
            np.savez(os.path.join(args.pred_out, f"predict_epoch_0000_rank_0000_batch_{b:05d}_step_{k:02d}.npz"),
                     pred=G_pred[None], true=G_true[None], pred_phys=G_pred[None], true_phys=G_true[None],
                     meta_path=np.array([meta["path"]]), meta_t_start=np.array([float(r["t"][s])]),
                     meta_Tin=np.array([2]), meta_rollout_step=np.array([k]), **extra)
        print(f"  window {b}: run {r['run']}, t0 = {r['t'][s + 1]:.2f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("fit", "predict"))
    ap.add_argument("--probe", required=True, help="latent_probe output directory of the autoencoder")
    ap.add_argument("--ae", required=True, help="autoencoder run directory")
    ap.add_argument("--out", required=True)
    ap.add_argument("--prop", choices=("hnode", "node"), default="hnode")
    ap.add_argument("--geo", action="store_true", help="condition N_theta on the run's geometry vector")
    ap.add_argument("--train-steps", type=int, default=40)
    ap.add_argument("--stats-steps", type=int, default=100)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--epoch-windows", type=int, default=2048, help="training windows per epoch (random subset)")
    ap.add_argument("--val-windows", type=int, default=256, help="fixed random subset of validation windows")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--stiffness", type=float, default=0.1)
    ap.add_argument("--dt", type=float, default=0.1, help="integrator time step per frame (as node_dt)")
    ap.add_argument("--max-minutes", type=float, default=110)
    ap.add_argument("--ckpt", default="best_stats.pt")
    ap.add_argument("--pred-out")
    ap.add_argument("--eval-steps", type=int, default=99)
    ap.add_argument("--windows", type=int, default=5)
    ap.add_argument("--flow", default=None, help="flow decoder directory (flow_decoder.py fit --out)")
    ap.add_argument("--rho", type=float, default=0.8)
    ap.add_argument("--guidance", type=float, default=1.5)
    args = ap.parse_args()
    {"fit": fit, "predict": predict}[args.stage](args)


if __name__ == "__main__":
    main()
