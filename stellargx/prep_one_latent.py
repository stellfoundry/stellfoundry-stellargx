"""Latent state of run ONE for the probabilistic pipeline (PROB-PLAN.md 2.1, 3 row 1).

Reads the probe latents of the frozen bottleneck AE (latent_probe/<name>/run_01.npz: u = L (T, 256),
per-species scale (T, 2), t), gives every frame ONE's OWN block split (long_rollout/one-truth/truth.npz;
the probe's split column is the C3XS split), fits the state map of stellargx/latent_state.py on the train-block
frames and writes

  <out>/pca.pt           latent_state pca dict (u_bar, V (n_pc, 256), sigma_pc, l_bar, sigma_l, sigma_inc, n_pc, nsp)
  <out>/states.npz       s (T, n_pc + 2) f32, u (T, 256) f32, ls (T, 2) f32 (log scale), t (T,) f64,
                         split (T,) 'train'/'val'/'test', run (T,) int, block (T,) int, path, pca_energy
  <out>/truth_stats.npz  statistics of the TRAIN frames of truth.npz: Q (n, 2), Q_mean, Q_std, logS (n, 42) =
                         log10 S per k_y, logS_mean, logS_std, rms_mean (2,) (per-species RMS of G, the
                         AE's amplitude), log_rms_mean, zonal_mean (2,), acf_Qi / acf_lags_units (ACF of Q_i
                         at 8/16/24/40 units from the whole stage), acf_time_Qi, t_train.

Checks (--check-frames N > 0, N frames spread over the run, each read from the GX files): (a) the GyroSwin
PhysOps einsums (stellargx/gx_layout.py, operators gyroswin/one/physops.npz, complex G in FFT k_x order)
reproduce truth.npz Q and S to 1e-4 relative; (b) the torch field-solve chain of stellargx/gx_vit.py
(_torch_kperp2 / _torch_field_solve / _torch_heat_and_particle_flux with the k_x roll, as
script/ae_recon_check.py (not included in this repository)) reproduces truth.npz Q to 1e-6 relative.

--all-runs: all 16 probe runs (ONE first with its own split, the others with the probe's split), 32 PCs of
all train frames, log scale centered per run (l_bar_run (16, 2) in states.npz; s uses ls - l_bar_run[run] +
l_bar so that latent_state.from_state_np gives the per-run-centered ls), pooled within-run sigma_l, and the
runs' 12-vector geometry geo (16, 12) (latent_hnode.geo_of, needs --ae).

  python -m stellargx.prep_one_latent --probe latent_probe/aebn-bn256-cb-fluxfix2 --run-file run_01.npz \
      --truth long_rollout/one-truth/truth.npz --out latent_step/one-state [--n-pc 16] [--check-frames 20]
  python -m stellargx.prep_one_latent --probe ... --truth ... --out latent_step/c3xs-state --all-runs \
      --ae logs/gx-vit/<fluxfix2 run> --check-frames 0
"""

import argparse
import glob
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.environ.get("STELLARGX_WORK", os.getcwd()))  # work directory (reproduce/paths.py)
import numpy as np  # noqa: E402
import torch  # noqa: E402

from stellargx.latent_state import fit_pca, one_split, pca_from_torch_dict, pca_to_torch_dict, set_sigma_inc, to_state_np  # noqa: E402

DT = 0.5  # frame spacing of the probe / truth (time units)
SPLIT_NAMES = np.array(["train", "val", "test"])


# ---------------------------------------------------------------- loading
def load_run(path):
    """One probe file -> dict(u (T, 256), ls (T, Nsp) log scale, split (T,) int, t, run, path)."""
    z = np.load(path, allow_pickle=True)
    if "scale" not in z.files:
        raise SystemExit(f"{path} has no per-frame scale: rerun latent_probe.py encode")
    return dict(u=z["L"].astype(np.float32), ls=np.log(z["scale"].astype(np.float64)).astype(np.float32),
                split=np.asarray(z["split"]).astype(int), t=np.asarray(z["t"], np.float64), run=int(z["run"]),
                path=str(z["path"]), geo=(np.asarray(z["geo"], np.float32) if "geo" in z.files else np.zeros(0, np.float32)))


def blocks_of(t, block_len=60.0):
    return np.floor((t - t[0]) / block_len + 1e-6).astype(int)


def valid_pairs(split, t, run=None):
    """(T-1,) mask of pairs (i, i+1) that are consecutive train frames DT apart in the same run / split segment."""
    same = (split[:-1] == "train") & (split[1:] == "train") & (np.abs(np.diff(t) - DT) < 0.05)
    if run is not None:
        same &= run[:-1] == run[1:]
    return same


# ---------------------------------------------------------------- statistics
def acf_at_frames(x, lags):
    x = np.asarray(x, np.float64) - np.mean(x)
    v = (x ** 2).mean()
    return np.array([(x[: len(x) - k] * x[k:]).mean() / v for k in lags])


def ridge_block_cv(s, y, blocks, lam=10.0):
    """Leave-one-block-out ridge of y (n,) from s (n, d) (intercept unpenalized, fitted on the fold's train).
    Returns per-block R2 (against the held-out block's own mean) and the pooled out-of-fold R2."""
    s = np.asarray(s, np.float64)
    y = np.asarray(y, np.float64)
    ub = np.unique(blocks)
    pred = np.zeros_like(y)
    per = {}
    for b in ub:
        te = blocks == b
        tr = ~te
        mu_s, mu_y = s[tr].mean(0), y[tr].mean()
        X = s[tr] - mu_s
        w = np.linalg.solve(X.T @ X + lam * np.eye(s.shape[1]), X.T @ (y[tr] - mu_y))
        pred[te] = (s[te] - mu_s) @ w + mu_y
        sse = ((y[te] - pred[te]) ** 2).sum()
        # R2 against the block's own mean, and skill against the fold's train mean (the climatology forecast)
        per[int(b)] = (1.0 - sse / ((y[te] - y[te].mean()) ** 2).sum(), 1.0 - sse / ((y[te] - mu_y) ** 2).sum())
    pooled = 1.0 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return per, pooled


def truth_stats(truth, split_name, lags_units=(8, 16, 24, 40)):
    from stellargx.long_rollout import acf_time

    T = np.load(truth)
    tr = split_name == "train"
    Q, S = T["Q"], T["S"]
    rms_sp = np.sqrt((T["rms"] ** 2).mean(axis=(2, 3)))  # per-species RMS of G (the AE's amplitude)
    lags = [int(round(u / DT)) for u in lags_units]
    logS = np.log10(np.maximum(S[tr], 1e-300))
    return dict(Q=Q[tr], Q_mean=Q[tr].mean(0), Q_std=Q[tr].std(0), logS=logS, logS_mean=logS.mean(0),
                logS_std=logS.std(0), rms_mean=rms_sp[tr].mean(0), log_rms_mean=np.log(rms_sp[tr]).mean(0),
                zonal_mean=T["zonal"][tr].mean(0), acf_Qi=acf_at_frames(Q[:, 0], lags), acf_Qe=acf_at_frames(Q[:, 1], lags),
                acf_lags_units=np.asarray(lags_units, np.float64), acf_time_Qi=acf_time(Q[:, 0], DT),
                acf_time_Qe=acf_time(Q[:, 1], DT), t_train=T["t"][tr], n_train=int(tr.sum())), rms_sp


# ---------------------------------------------------------------- physics checks
def physics_checks(frames, truth, physops):
    """Read `frames` of run ONE from the GX files and compare PhysOps and the torch field-solve chain with truth.npz."""
    from stellargx.gx_vit import _torch_field_solve, _torch_heat_and_particle_flux, _torch_kperp2
    from stellargx.gx_layout import PhysOps
    from stellargx.long_rollout import data_module

    T = np.load(truth)
    t0 = time.time()
    dm, ds, dc = data_module("config/data-ONE.yaml", 0, 1)
    ops = PhysOps(physops, torch.device("cpu"), dtype=torch.float64)
    print(f"[check] data module + PhysOps (float64) ready in {time.time() - t0:.0f} s", flush=True)
    dt = torch.float64

    def batched(v):
        v = torch.as_tensor(np.asarray(v), dtype=dt)
        return v.reshape(1) if v.ndim == 0 else v[None]

    rows = []
    worst_bins = np.zeros(T["S"].shape[1])
    for k in frames:
        window, meta = ds.read(k, 1)
        G = window[0]  # (Nsp, Nm, Nl, Nz, Nkx sorted, Nky, 2)
        assert abs(float(meta["t_start"]) - float(T["t"][k])) < 1e-6, (k, meta["t_start"], T["t"][k])
        Gc = torch.view_as_complex(G.contiguous()).to(torch.complex128)
        # (a) GyroSwin PhysOps: complex G in FFT k_x order (gyroswin_gx.physops: np.fft.ifftshift along kx)
        with torch.no_grad():
            Qa, Sa = ops(torch.fft.ifftshift(Gc, dim=4)[None])
        Qa, Sa = Qa[0].numpy(), Sa[0].numpy()
        # (b) torch field-solve chain of the AE loss (kx_fft rolled to sorted order, as _compute_flux_loss)
        g = {kk: batched(meta[kk]) for kk in ("gds2", "gds21", "gds22", "bmag", "jacobian", "grho_big", "kx_fft", "ky",
                                              "shat", "beta", "species_z", "species_mass", "species_dens", "species_temp")}
        fphi, fapar, fbpar = (float(np.asarray(meta[kk]).reshape(-1)[0]) for kk in ("fphi", "fapar", "fbpar"))
        kx_sorted = torch.roll(g["kx_fft"], g["kx_fft"].shape[-1] // 2, dims=-1)
        kperp2 = _torch_kperp2(kx_sorted, g["ky"], g["gds2"], g["gds21"], g["gds22"], g["bmag"], g["shat"])
        flux_fac = g["jacobian"] / (g["jacobian"] * g["grho_big"]).sum(dim=1, keepdim=True)
        nsp = G.shape[0]
        species = [dict(z=g["species_z"][:, s], mass=g["species_mass"][:, s], dens=g["species_dens"][:, s],
                        temp=g["species_temp"][:, s]) for s in range(nsp)]
        Nl = G.shape[2]
        with torch.no_grad():
            Phi, Apar, Bpar = _torch_field_solve(Gc[None], kperp2, g["bmag"], species, g["beta"], Nl, fphi, fapar, fbpar)
            HQ, _ = _torch_heat_and_particle_flux(Gc[None], Phi, Apar, Bpar, kperp2, flux_fac, g["ky"], species, Nl)
            Sb = (Phi[0].abs() ** 2).sum(dim=(0, 1)).numpy()
        Qb = HQ[0].numpy()
        Qt, St = T["Q"][k], T["S"][k]
        ok = St > 0
        ea_q = np.abs(Qa / Qt - 1)
        ea_s = np.abs(Sa[ok] / St[ok] - 1)
        eb_q = np.abs(Qb / Qt - 1)
        eb_s = np.abs(Sb[ok] / St[ok] - 1)
        worst_bins[ok] = np.maximum(worst_bins[ok], ea_s)
        rows.append((k, float(T["t"][k]), str(T["split"][k]), Qt, Qa, ea_q.max(), ea_s.max(), Qb, eb_q.max(), eb_s.max()))
        print(f"[check] frame {k:4d} t {T['t'][k]:7.2f} {str(T['split'][k]):5s}: truth Q {Qt.round(4)} | PhysOps Q {Qa.round(4)}"
              f" relerr Q {ea_q.max():.1e} S {ea_s.max():.1e} | torch Q {Qb.round(4)} relerr Q {eb_q.max():.1e} S {eb_s.max():.1e}",
              flush=True)
    a_q = max(r[5] for r in rows)
    a_s = max(r[6] for r in rows)
    b_q = max(r[8] for r in rows)
    b_s = max(r[9] for r in rows)
    print(f"[check] (a) PhysOps vs truth.npz over {len(rows)} frames: max relerr Q {a_q:.2e}, S {a_s:.2e}")
    print(f"[check] (b) torch field solve vs truth.npz: max relerr Q {b_q:.2e}, S {b_s:.2e}")
    if a_s > 1e-4:
        print("[check] PhysOps S per-k_y-bin max relative error (bins exceeding 1e-4):")
        for j in np.flatnonzero(worst_bins > 1e-4):
            print(f"        bin {j:2d}: {worst_bins[j]:.2e}")
    assert a_q < 1e-4, f"PhysOps Q disagrees with truth.npz: {a_q:.2e}"
    assert b_q < 1e-6, f"torch field solve Q disagrees with truth.npz: {b_q:.2e}"
    if a_s > 1e-4:
        print(f"[check] WARNING: PhysOps S exceeds 1e-4 relative ({a_s:.2e}); see per-bin table (not asserted)")
    else:
        print("[check] PhysOps S within 1e-4 on all bins")
    return rows


# ---------------------------------------------------------------- main
def _bounds_of(bb_all, path, tag=None, tag_of=None):
    """The stage bounds of a run: by its <ref dir>/<run> path in the entries' 'run' field (config/stages/bounds-c3-all.json, every C3
    run; -ae2 2026-10-23, the S / L / XL tiers), else by key (bounds.json: tag, or tag_of(run name) for ref 21)."""
    key = "/".join(os.path.normpath(str(path)).split(os.sep)[-2:])
    hits = [v for v in bb_all.values() if isinstance(v, dict) and v.get("run") == key]
    if len(hits) == 1:
        return hits[0]
    k = tag if tag is not None else tag_of(os.path.basename(str(path)))
    if k in bb_all:
        return bb_all[k]
    raise SystemExit(f"no stage bounds for {key} ({len(hits)} matches by path, key {k!r})")


def _stage_edges(bb):
    """(t_init_end, t_lin_end, ss_start) with a missing edge (a stable or unsaturated run never reaches that stage) as +inf."""
    return tuple(float(bb[k]) if bb.get(k) is not None else float("inf") for k in ("t_init_end", "t_lin_end", "ss_start"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--probe", required=True, help="probe directory, or several separated by commas (step 3b: one per reference; run indices renumbered in order)")
    ap.add_argument("--run-file", default="run_01.npz", help="run ONE's probe file")
    ap.add_argument("--truth", default="long_rollout/one-truth/truth.npz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-pc", type=int, default=None, help="default 16 (ONE) / 32 (--all-runs)")
    ap.add_argument("--common-scale", action="store_true", help="one scale (PC 1 std) for every PC instead of whitening each")
    ap.add_argument("--no-pca", action="store_true", help="no rotation: the state is the AE's 256 values, each centred and divided by its train std (with --n-pc 256)")
    ap.add_argument("--all-runs", action="store_true")
    ap.add_argument("--ae", default=None, help="AE run directory (geometry vectors for --all-runs)")
    ap.add_argument("--pca-from", default=None, help="reuse this pca.pt's basis (and, for a ONE state, its amplitude normalization and sigma_inc) instead of fitting one")
    ap.add_argument("--train-until", type=float, default=None, help="ONE state: frames before this time are all train (STAGES-PLAN transient windows)")
    ap.add_argument("--stage-bounds", default=None, help="config/stages/bounds.json: write per-frame stage labels (1-4) and the stage-4 start t4 into states.npz (ONE state)")
    ap.add_argument("--tag", default="one", help="--stage-bounds key of run ONE")
    ap.add_argument("--runs-list", default=None, help="--all-runs: file of run directory names to keep (ONE must be among them)")
    ap.add_argument("--truth-splits", default=None, help="--all-runs: glob of the other runs' truth.npz (e.g. 'long_rollout/*-truth/truth.npz'): "
                                                        "take each run's train/val/test split from its truth instead of the probe's module")
    ap.add_argument("--physops", default="gyroswin/one/physops.npz")
    ap.add_argument("--check-frames", type=int, default=20)
    ap.add_argument("--ridge-lam", type=float, default=10.0)
    ap.add_argument("--norm-stage4", action="store_true", help="--all-runs with --stage-bounds, no --pca-from: fit the basis on every "
                    "stage but take its centre and whitening (u_bar, sigma_pc, sigma_l) from the stage-4 train frames (AE2-LOG 2026-10-18)")
    args = ap.parse_args()
    if args.norm_stage4 and not (args.all_runs and args.stage_bounds and not args.pca_from):
        ap.error("--norm-stage4 needs --all-runs and --stage-bounds, without --pca-from")
    for k in ("probe", "truth", "out", "ae", "physops"):
        if getattr(args, k):
            setattr(args, k, ",".join(os.path.abspath(x) for x in getattr(args, k).split(",")))
    os.chdir(ROOT)
    n_pc = args.n_pc or (32 if args.all_runs else 16)
    os.makedirs(args.out, exist_ok=True)

    # ---- run ONE with its own split
    one = load_run(os.path.join(args.probe.split(",")[0], args.run_file))  # several probe dirs: ONE's file is in the first
    split1, t_truth = one_split(args.truth)
    if args.train_until is not None:  # STAGES-PLAN: the transient windows must not cross a split block, so the early
        # blocks (stages 1-3 and the first stage-4 units) are all train; validation keeps the later val / test blocks
        n_re = int(((t_truth < args.train_until) & (split1 != "train")).sum())
        split1 = np.where(t_truth < args.train_until, "train", split1)
        print(f"--train-until {args.train_until:g}: {n_re} val / test frames before it relabelled train; splits now " + str({k: int((split1 == k).sum()) for k in ("train", "val", "test")}))
    assert len(one["t"]) == len(t_truth), (len(one["t"]), len(t_truth))  # 1028 stage-4 frames, or 1200 from t = 0 (STAGES-PLAN)
    # ---- stage labels (STAGES-PLAN): per frame 1-4 from the run's bounds; t4 = the stage-4 start time (per frame)
    stage1 = t4_1 = None
    if args.stage_bounds:
        import json
        bb = _bounds_of(json.load(open(args.stage_bounds)), one["path"], args.tag)
        e = _stage_edges(bb)
        stage1 = (1 + (one["t"] >= e[0]) + (one["t"] >= e[1]) + (one["t"] >= e[2])).astype(np.int8)
        t4_1 = np.full(len(one["t"]), e[2])
        print(f"stages of {args.tag}: " + ", ".join(f"{k}: {int((stage1 == k).sum())} frames" for k in (1, 2, 3, 4)) + f"; stage 4 from {e[2]:.2f}")
    assert np.allclose(one["t"], t_truth, atol=1e-6), "probe t does not align with truth t"
    one["split_name"] = split1
    one["block"] = blocks_of(one["t"])
    tr1 = split1 == "train"
    train_blocks = np.unique(one["block"][tr1])
    print(f"ONE: {len(one['t'])} frames t {one['t'][0]:.2f}-{one['t'][-1]:.2f}; split counts "
          f"{ {k: int((split1 == k).sum()) for k in ('train', 'val', 'test')} }; train blocks {train_blocks.tolist()} "
          f"(probe split column would give { {k: int((one['split'] == i).sum()) for i, k in enumerate(SPLIT_NAMES)} })")

    if not args.all_runs:
        runs = [one]
        run_ids = np.zeros(len(one["t"]), int)
    else:
        from stellargx.latent_hnode import load as load_all
        allr = load_all(args.probe)
        if "," in args.probe:  # renumbered run indices: ONE is the entry with its path
            one["run"] = [r["run"] for r in allr if r["path"] == one["path"]][0]
        others = [r for r in allr if r["run"] != one["run"]]
        if args.runs_list:  # a subset of the probe's runs (step 3a, 2026-10-11: the 48 training runs of an 80-run probe)
            # entries are run directory names, or <reference dir>/<run> since step 3b (the same run name exists under
            # every reference): an entry with a slash is matched on the last two path components
            keep = {l.strip().rstrip("/") for l in open(args.runs_list) if l.strip()}
            keep = {("/".join(k.split("/")[-2:]) if "/" in k else k) for k in keep}

            def key_of(path):
                parts = os.path.normpath(path).split(os.sep)
                return "/".join(parts[-2:]) if any("/" in k for k in keep) else parts[-1]
            if key_of(one["path"]) not in keep:
                raise SystemExit(f"run ONE {key_of(one['path'])} is not in {args.runs_list}")
            others = [r for r in others if key_of(r["path"]) in keep]
            print(f"runs list {args.runs_list}: {len(others) + 1} of the probe's {len(allr)} runs kept")
        n_from_truth = 0
        truth_paths = {}  # truth file -> recorded run path, read once (hundreds of truths since step 3b)
        if args.truth_splits:
            for f in glob.glob(args.truth_splits):
                try:
                    truth_paths[f] = os.path.normpath(str(np.load(f, allow_pickle=True)["path"]))
                except Exception:  # noqa: BLE001  (a truth still being written)
                    pass
        for r in others:
            r["split_name"] = SPLIT_NAMES[r["split"]]
            if args.truth_splits:  # each run's own truth split (a multi-run module splits blocks over all its runs at
                # random, so a run may have no val / test block there; the truth and the harness use the run's own)
                hits = [f for f, pth in truth_paths.items() if pth == os.path.normpath(r["path"])]
                if len(hits) != 1:
                    raise SystemExit(f"{args.truth_splits}: {len(hits)} truth files for {r['path']}")
                T = np.load(hits[0], allow_pickle=True)
                if len(T["t"]) != len(r["t"]) or not np.allclose(T["t"], r["t"]):
                    raise SystemExit(f"{hits[0]} ({len(T['t'])} frames) is not aligned with the probe of {r['path']} ({len(r['t'])})")
                r["split_name"] = np.asarray(T["split"]).astype(str)
                n_from_truth += 1
            r["block"] = blocks_of(r["t"])
        if args.truth_splits:
            print(f"splits of {n_from_truth} runs taken from their truth files ({args.truth_splits})")
        runs = [one] + others
        run_ids = np.concatenate([np.full(len(r["t"]), r["run"], int) for r in runs])
        if args.stage_bounds:  # per-frame stage labels and stage-4 start of every run (STAGES-PLAN)
            import json
            import re
            bb_all = json.load(open(args.stage_bounds))

            def tag_of(name):
                m = re.match(r"exp-n125-s([\d.]+)-z([\d.]+)-fp([\d.]+)-[\d.]+-tp([\d.]+)-[\d.]+$", name)
                return "ref21-s{}z{}fp{}tp{}".format(*(v.replace(".", "") for v in m.groups()))
            no4 = []
            for r in runs:
                bb = _bounds_of(bb_all, r["path"], None, tag_of)
                e = _stage_edges(bb)
                if not np.isfinite(e[2]):
                    no4.append(f"{os.path.basename(os.path.dirname(r['path']))}/{os.path.basename(r['path'])} ({bb.get('cls')})")
                r["stage"] = (1 + (r["t"] >= e[0]) + (r["t"] >= e[1]) + (r["t"] >= e[2])).astype(np.int8)
                r["t4"] = np.full(len(r["t"]), e[2], np.float32)
            if no4:
                print(f"{len(no4)} runs never reach stage 4 (stable / unsaturated; no stage-4 frames, kept for stages 1-3): " + ", ".join(no4))
            print("stage labels from", args.stage_bounds, "; ONE: " + ", ".join(f"{k}: {int((one['stage'] == k).sum())}" for k in (1, 2, 3, 4)))
            stage1 = one["stage"]  # ONE's truth statistics below use its stage-4 frames only
        print(f"all runs: {len(runs)} runs, {len(run_ids)} frames, ONE = probe run {one['run']} first")

    u = np.concatenate([r["u"] for r in runs])
    ls = np.concatenate([r["ls"] for r in runs])
    t = np.concatenate([r["t"] for r in runs])
    split = np.concatenate([r["split_name"] for r in runs])
    block = np.concatenate([r["block"] for r in runs])
    tr = split == "train"

    # ---- PCA / log-scale normalizer on train frames
    if not args.all_runs:
        if args.pca_from:  # keep the record's basis and amplitude normalization (STAGES-PLAN step 3: the all-stage state of ONE
            # equals the record's state on stage-4 frames, so the record warm-starts exactly; sigma_inc kept too)
            pca = pca_from_torch_dict(torch.load(args.pca_from, map_location="cpu", weights_only=False))
            print(f"PC basis, amplitude normalization and sigma_inc from {args.pca_from} (n_pc {pca['n_pc']})")
        else:
            pca = fit_pca(u[tr], ls[tr], n_pc=n_pc)
        ls_for_state = ls
        l_bar_run = None
    else:
        if args.pca_from:  # keep an existing basis (step 3b: the 45-run basis of the record latent, so the latent definition
            # and a warm start of the record are kept; sigma_inc and the per-run centering are still those of this state)
            pca = pca_from_torch_dict(torch.load(args.pca_from, map_location="cpu", weights_only=False))
            print(f"PC basis from {args.pca_from} (n_pc {pca['n_pc']}); energy on these train frames computed below")
        else:
            pca = fit_pca(u[tr], ls[tr], n_pc=n_pc, within_run_ids=run_ids[tr])
            if args.norm_stage4:  # AE2: basis V of every stage, units of the stage-4 cloud (as the record's --pca-from state)
                stage_all = np.concatenate([r["stage"] for r in runs])
                m4 = tr & (stage_all == 4)
                p4 = fit_pca(u[m4], ls[m4], n_pc=n_pc, within_run_ids=run_ids[m4])
                pca["u_bar"], pca["l_bar"], pca["sigma_l"] = p4["u_bar"], p4["l_bar"], p4["sigma_l"]
                pca["sigma_pc"] = (((u[m4].astype(np.float64) - p4["u_bar"]) @ pca["V"].T).std(0)).astype(np.float32)
                print(f"--norm-stage4: u_bar, sigma_pc, sigma_l from {int(m4.sum())} stage-4 train frames "
                      f"(sigma_pc {pca['sigma_pc'].min():.3f}-{pca['sigma_pc'].max():.3f}, sigma_l {pca['sigma_l']})")
        n_runs = max(r["run"] for r in runs) + 1
        l_bar_run = np.zeros((n_runs, ls.shape[1]), np.float32)
        for r in runs:
            m4 = (r["split_name"] == "train") & ((r["stage"] == 4) if "stage" in r else True)  # the stage-4 level (STAGES-PLAN)
            # a run with no stage-4 train frame (stable / unsaturated, or stage 4 only in its held-out blocks) has no stage-4 level:
            # the global l_bar (no per-run shift) instead of the mean of nothing (NaN log-scale columns and NaN sigma_inc, -ae2 2026-10-24)
            l_bar_run[r["run"]] = r["ls"][m4].mean(0) if m4.any() else pca["l_bar"]
        ls_for_state = ls - l_bar_run[run_ids] + pca["l_bar"]  # per-run centering; to_state_np subtracts l_bar
    if args.common_scale and not args.pca_from:  # -ae2 2026-11-05 (full-latent test): every PC in PC 1's units, so a PC keeps its share of the variance
        pca["sigma_pc"] = np.full_like(pca["sigma_pc"], pca["sigma_pc"][0])
        print(f"--common-scale: sigma_pc = PC 1's std {float(pca['sigma_pc'][0]):.4f} for all {len(pca['sigma_pc'])} PCs (no whitening)")
    if args.no_pca:  # no PCA: the bottleneck values are used directly: V = identity, so state dim i is the AE's u_i,
        # centred and divided by its own train std (no mixing of the values); every lift back to u (u_bar + (s sigma_pc) V) is unchanged
        if args.pca_from or n_pc != u.shape[1]:
            raise SystemExit(f"--no-pca needs --n-pc {u.shape[1]} and no --pca-from")
        pca["V"] = np.eye(n_pc, dtype=np.float32)
        pca["sigma_pc"] = u[tr].astype(np.float64).std(0).astype(np.float32)
        print(f"--no-pca: state = u_i standardized per value, std {pca['sigma_pc'].min():.4f}-{pca['sigma_pc'].max():.4f} (median {np.median(pca['sigma_pc']):.4f})")
    s = to_state_np(u, ls_for_state, pca)
    valid = valid_pairs(split, t, run_ids)
    if args.pca_from and "sigma_inc" in pca:
        print(f"sigma_inc kept from {args.pca_from}")
    else:
        set_sigma_inc(pca, s, valid)
    # PC energy at 4 / 8 / 16 (and n_pc) of the train frames
    _, sv, _ = np.linalg.svd(u[tr].astype(np.float64) - pca["u_bar"], full_matrices=False)
    cum = np.cumsum(sv ** 2) / (sv ** 2).sum()
    energies = {k: float(cum[k - 1]) for k in sorted({4, 8, 16, n_pc}) if k <= len(cum)}
    print(f"PC energy {', '.join(f'{k}: {v:.4f}' for k, v in energies.items())}  (pca.pc_energy {pca['pc_energy']:.4f})")
    print(f"sigma_l (within-run std of log scale) {pca['sigma_l']}, l_bar {pca['l_bar']}")
    print(f"sigma_inc per dim: min {pca['sigma_inc'].min():.4f} max {pca['sigma_inc'].max():.4f} "
          f"(PCs {pca['sigma_inc'][:n_pc].min():.4f}-{pca['sigma_inc'][:n_pc].max():.4f}, log-scale "
          f"{pca['sigma_inc'][n_pc:]}); {int(valid.sum())} valid train pairs")
    print(f"state s: {s.shape}, train std per dim {s[tr].std(0).round(3)}")

    # ---- block-cross-validated ridge of Q_i / Q_e from s on ONE's train blocks
    T = np.load(args.truth)
    n1 = len(one["t"])
    s1, b1 = s[:n1][tr1], one["block"][tr1]
    for j, name in enumerate(("Q_i", "Q_e")):
        per, pooled = ridge_block_cv(s1, T["Q"][tr1, j], b1, lam=args.ridge_lam)
        print(f"ridge {name} from s, leave-one-train-block-out over {len(per)} ONE train blocks (lam {args.ridge_lam:g}): "
              f"per-block R2 vs own mean / skill vs train mean "
              f"{{{', '.join(f'{k}: {a:+.2f}/{b:+.2f}' for k, (a, b) in per.items())}}}, pooled out-of-fold R2 {pooled:+.3f}")

    # ---- truth statistics (train frames of ONE)
    # the truth statistics (flux proxy targets) come from the stage-4 train frames only: stages 1-3 are transients
    ts, rms_sp = truth_stats(args.truth, np.where(stage1 == 4, split1, "pre") if stage1 is not None else split1)
    sc_rel = np.abs(np.exp(one["ls"]) / rms_sp - 1).max()
    print(f"truth train frames {ts['n_train']}: Q mean {ts['Q_mean'].round(4)} std {ts['Q_std'].round(4)}; rms_mean "
          f"{ts['rms_mean'].round(5)}; zonal_mean {ts['zonal_mean'].round(4)}; ACF(Q_i) at {ts['acf_lags_units']} units "
          f"= {ts['acf_Qi'].round(3)}; ACF time Q_i {ts['acf_time_Qi']:.1f} Q_e {ts['acf_time_Qe']:.1f} units; "
          f"probe scale vs truth per-species RMS max rel diff {sc_rel:.1e}")
    np.savez(os.path.join(args.out, "truth_stats.npz"), **ts, split=split1, source=args.truth)

    # ---- outputs
    torch.save(pca_to_torch_dict(pca), os.path.join(args.out, "pca.pt"))
    extra = {}
    if args.all_runs:
        extra["l_bar_run"] = l_bar_run
        extra["run_path"] = np.array([r["path"] for r in runs])
        extra["run_index"] = np.array([r["run"] for r in runs])
        if all(len(np.atleast_1d(r.get("geo", []))) == 12 for r in runs):  # probes made with latent_probe --preset
            # (2026-10-11) carry the vector the encoder saw, for runs inside or outside the AE's own set
            geo = np.zeros((len(l_bar_run), 12), np.float32)
            for r in runs:
                geo[int(r["run"])] = np.asarray(r["geo"], np.float32)
            extra["geo"] = geo
            print(f"geo (len {len(geo)}, 12) from the probe files; ONE geo {geo[one['run']].round(3)}")
        elif args.ae:
            try:
                from stellargx.latent_hnode import geo_of
                t0 = time.time()
                _, gmap = geo_of(args.ae, runs)
                geo = np.zeros((len(l_bar_run), 12), np.float32)
                for k, v in gmap.items():
                    geo[k] = v
                extra["geo"] = geo
                print(f"geo (len {len(geo)}, 12) from {args.ae} in {time.time() - t0:.0f} s; ONE geo {geo[one['run']].round(3)}")
            except Exception as e:  # noqa: BLE001
                print(f"WARNING: geo_of failed ({type(e).__name__}: {e}); states.npz written without 'geo'")
        else:
            print("WARNING: --all-runs without --ae: no 'geo' in states.npz")
    if stage1 is not None and not args.all_runs:
        extra["stage"], extra["t4"] = stage1, t4_1.astype(np.float32)
    elif args.all_runs and args.stage_bounds:
        extra["stage"] = np.concatenate([r["stage"] for r in runs])
        extra["t4"] = np.concatenate([r["t4"] for r in runs])
        stage1 = one["stage"]
    np.savez(os.path.join(args.out, "states.npz"), s=s.astype(np.float32), u=u.astype(np.float32), ls=ls.astype(np.float32),
             t=t, split=split.astype(str), run=run_ids, block=block, path=np.array(one["path"]),
             pca_energy=float(pca["pc_energy"]), n_pc=n_pc, dt=DT, **extra)
    print(f"wrote {args.out}/pca.pt, states.npz ({s.shape}), truth_stats.npz", flush=True)

    # ---- physics checks on frames of ONE
    if args.check_frames > 0:
        frames = np.unique(np.linspace(0, n1 - 1, args.check_frames).astype(int))
        physics_checks(frames, args.truth, args.physops)


if __name__ == "__main__":
    main()
