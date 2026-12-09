"""Stochastic latent step (PROB-PLAN.md sections 2.2, 2.5, 3 and 5 / E2a): training of
src/latent_models.StochStep on the whitened latent state of latent_step/<arm>-state/states.npz with
fair CRPS / energy scores over members, selected by 1000-step latent statistics.

  fit    windows of H + 2 consecutive frames inside one TRAIN segment (same run, same split block, 0.5 units
         apart); M members from the true (s_{t0-1}, s_{t0}); H curriculum 16 (epochs 0-4) -> 64 (5-29) -> 128
         (30+), or --H-max when that is larger (512 = 256 units, arms stat15); full autograd through all H steps.
           L = L_state + lambda_T L_temp
           L_state = mean_{b,k,d} fCRPS(s_hat_{b,k,d}^(1..M); s_{b,k,d}) + lambda_ES mean_{b,k} fES(s_hat_{b,k}; s_{b,k}) / sqrt(dim)
           L_temp  = mean_{b,f} fCRPS(T_f(s_hat_b^(m)); T_f(s_b)),  T = per-member time mean, time std and lag
                     autocorrelations (lags 8, 32 frames; 4, 8 when H = 16) of every state dimension.
         --det: eps = 0 and M = 1 with L = MSE (same network, same schedule).
         --phys-dec <decoder.pt> (phase 2, the decoded-flux statistics term): every --phys-every batches a free rollout
         of --phys-batch ONE train starts x --phys-members members for --stat-steps steps (autograd through the
         steps); K = --phys-steps evenly spaced states after --stat-burn are mapped to (u, ls), decoded through the
         frozen generative decoder with a fresh xi ~ N(0, I) each (torch.utils.checkpoint per chunk of --phys-chunk
         frames), multiplied by exp(ls) per species and sent through the PhysOps einsums -> signed Q (float32);
           L_phys = mean_sp [((mean_{b,m,k} Q - Q_mean) / Q_std)^2 + log^2(mean_{b,m} std_k Q / Q_std_win)]
         with Q_mean, Q_std the train-frame statistics of truth_stats.npz and Q_std_win the truth's std over
         windows of stat_steps - stat_burn contiguous train frames; L += lambda_phys L_phys, logged as 'phys'.
         --phys-grad-rel r > 0: the phys term gets its own backward pass and its gradient is scaled to at most r times
         the norm of the other terms' gradient (the 1000-step gradient explodes to ~1e13 and is otherwise the whole
         update after clipping; the scale is logged as 'phys_gscale'); --phys-tbptt n > 0: the phys rollout is
         detached every n steps (truncated backpropagation; --stat-tbptt n does the same for the stat rollouts: with full
         backpropagation through 1000 steps both gradients explode, 1e13-1e19 at epoch 140, overflowing the float32 norm,
         so clip_grad_norm_ zeroed those batches and the rest were updates along the most unstable direction).
         --stat-ls-mean w: weight of the mean-matching part of
         the stat term on the log-scale dims (0 leaves the amplitude level to the decoded flux: with the stat term
         pinning exp(ls) within 5% of the truth, the decoded flux stayed 5-10% low).
         --stat-trend-ls w: pooled amplitude drift term, mean_sp [(mean ls over the first 200 units - mean ls over the
         last 200 units of the stat window, pooled over starts and members) / std_ls]^2, logged as 'stat_tls': the
         in-loop 'trend' (exp(ls) first / last 200 units) tracks the harness trend (Q of the first 200 units over the
         last 200), and with the stat / phys means matched over a window that still holds the relaxation from the
         truth starts, the stationary level comes out low (trend 1.12-1.18 ten epochs into truncated-backprop
         training). --stat-trend w is the older per-trajectory all-dimension half-window version, whose value is
         dominated by the finite-window noise of the 16 PC dims (0.16-0.36 at weight 0.3-1 while the trend stayed).
         --stat-spread w: ensemble-spread term, mean_d log(std over the M members of one start / marginal std_d)^2 averaged
         over starts and steps after the burn (100 units = 2.5 correlation times, where independent members have the
         marginal spread). Finding (2026-10-09 19:00, stat10a epoch 179): the two members of one start stay correlated
         at 0.7-0.9 over units 100-500 (0.2-0.7 at stat7 epoch 139) and their 50-unit flux means agree to 1-5%: the
         step is nearly deterministic on the slow scales, every member follows the same start-locked ~300-unit
         oscillation (the truth has that oscillation too, ACF -0.47 at 150 units, the model's is less damped, -0.67),
         and the stat term's per-trajectory moments and ACF are satisfied by that coherent motion. Nothing in the
         other terms asks members to decorrelate beyond the H = 128-step CRPS window. Note the EMA (0.999 over ~70
         batches per epoch) makes every evaluation lag the training model by ~15 epochs.
         --stat-decorr w: scale-free decorrelation term, mean_d [0.5 log((var over the members / per-trajectory time
         variance) / (marginal std / window std)^2 of the truth)]^2 after the burn. Why: with --stat-spread (stat13b,
         weight 0.3, 2026-10-09 21:1x) the member spread rose to 0.6-0.8 of the marginal but through the per-trajectory
         amplitude std (1.25-1.45 of the truth) and a trend of 1.15-1.20: a term normalized to the truth's std is
         satisfied by inflating the variance of still-correlated members; the ratio to the model's own time variance
         is not (weight 0.1 did nothing: the member spread collapsed to 0.2 by epoch 170 as in the base run).
         --stat-corr w: signed member correlation of the fluctuations per dim (own time mean removed), squared, half
         the weight on the amplitude dims. Why (2026-10-09 23:4x, per-dimension analysis of the gate trajectories):
         --stat-decorr 1.0 (stat14b) was satisfied by decorrelating the 16 PCs further (spread 0.6-0.95 of the
         marginal, correlation 0.1-0.6) while the two amplitude dims stayed locked (correlation 0.81/0.72, spread
         0.48/0.56; stat10a 179: 0.95/0.90, 0.34/0.40), and --stat-spread 0.3 (stat13b) raised the amplitude spread
         to 0.64/0.70 through per-member LEVEL offsets (fluctuation correlation still 0.87/0.79, ls_mean_err 0.4).
         The amplitude dims carry the ~300-unit flux cycle and the harness flux; their fluctuation correlation is
         the quantity to drive to 0.
         --stat-corr-q w: the same on the ridge flux proxy Q_hat (2 species) instead of the latent dims. Why (2026-10-10
         03:5x): with the amplitude std pinned the latent term reached a training-model amplitude correlation of 0.2
         (stat18a) by shifting the amplitude level and shortening the electron memory, and the decoded ion flux stayed
         phase-locked on the harness (member corr 0.61, the 300-unit cycle larger than before): the ion flux depends on
         the leading PCs as much as on the amplitude. The proxy (R2 0.95 / 0.86) is the harness quantity itself; with
         --stat-q holding its per-trajectory mean and window std the exits on the flux side are closed where it counts.
         With --phys-dec the evaluation also decodes the EMA model's rollouts (--phys-eval-starts ONE starts x
         --phys-eval-members x --phys-eval-steps, --phys-eval-decodes decodes each, fixed xi stream): the line
         gains 'decQ mean_ratio a/b std_ratio c/d' and the stats score gains sum_sp |log std_ratio| + |mean_ratio - 1|.
         Per epoch (EMA weights, no_grad): (a) val loss on fixed val/test-block windows at H = 64, (b) time-matched
         fair CRPS per lead 1..100 from ONE's val/test-block starts divided by the climatology CRPS (64 random
         train frames), (c) the latent statistics score of 1000-step rollouts from ONE's val/test blocks (selection).
         Checkpoints: last.pt (with optimizer state), best_stats.pt (score c), best_val.pt (loss a); log.txt.
  gate   load a checkpoint, run (c) and (b) and print the E2a gate table of PROB-PLAN.md section 5.

Data (written by script/prep_one_latent.py): <data>/states.npz with s (T, dim) float32, u, ls, t (T,) float64,
split (T,) str in {train, val, test}, run (T,) int, optionally geo (n_runs, n_geo) with run_index (n_runs,) and
run_path (ONE is the run whose run_path equals `path`; in a single-run file it is that run);
<data>/pca.pt = torch.save(latent_state.pca_to_torch_dict(pca)). dim = n_pc + nsp; the last nsp dimensions are
the standardized log scales.

Usage:
  python script/latent_step.py fit  --out latent_step/one-crps
  python script/latent_step.py fit  --out latent_step/one-det  --det
  python script/latent_step.py fit  --out latent_step/c3xs-crps --all-runs
  python script/latent_step.py gate --out latent_step/one-crps --ckpt best_stats.pt --starts 16 --members 4 --steps 1000
"""

import argparse
import collections
import glob
import copy
import functools
import math
import os
import re
import sys
import time

T_START = time.time()  # --max-minutes counts from process start (setup took 2-24 min on Lustre)
HERE = os.path.dirname(os.path.abspath(__file__))
import numpy as np  # noqa: E402
import torch  # noqa: E402

from stellargx.latent_models import HNODEOUStep, HNODEStep, HybridStep, StochStep, gamma_column, insert_geo_column, load_latent_model, members_to_numpy, save_latent_model  # noqa: E402
from stellargx.latent_state import pca_from_torch_dict, set_sigma_inc  # noqa: E402
from stellargx.long_rollout import acf_time  # noqa: E402
from stellargx.stat_losses import acf_cum, acf_at_lags, fcrps, fes, truth_functionals, window_functionals  # noqa: E402

SKILL_PRINT_LEADS = (1, 10, 40, 100)
TOL = 0.25  # frames are consecutive when their spacing is within TOL * dt (truth.npz's t jitters by ~0.003 dt)


# ----------------------------------------------------------------------------------------------- data

def load_states(data_dir, one_run=1):
    """states.npz + pca.pt -> dict(s, t, split, run, geo (T, n_geo) or None, pca, dt, one (T,) mask of run ONE)."""
    z = np.load(os.path.join(data_dir, "states.npz"), allow_pickle=True)
    s = np.asarray(z["s"], np.float32)
    t = np.asarray(z["t"], np.float64)
    split = np.asarray(z["split"]).astype(str)
    bad = ~np.isfinite(s).all(1)  # -ae2 2026-10-24: a run that never reaches stage 4 has no stage-4 log-scale centre (l_bar_run NaN),
    if bad.any():                 # so its 2 log-scale columns are NaN (XL3 111 runs, L 36, S 7); no window, skill start or climatology
        split = split.copy()      # frame may touch them (their own split value ends every segment there)
        split[bad] = "nonfin"
        print(f"load_states: {int(bad.sum())} frames of {len(np.unique(np.asarray(z['run'])[bad]))} run(s) have a non-finite state "
              f"(no stage-4 log-scale centre); split 'nonfin', left out of every window", flush=True)
    run = np.asarray(z["run"]).astype(np.int64) if "run" in z.files else np.full(len(t), one_run, np.int64)
    if run.ndim == 0:
        run = np.full(len(t), int(run), np.int64)
    pca = pca_from_torch_dict(torch.load(os.path.join(data_dir, "pca.pt"), map_location="cpu", weights_only=False))
    dt = float(np.median(np.diff(t)))
    stage = np.asarray(z["stage"]).astype(np.int8) if "stage" in z.files else np.full(len(t), 4, np.int8)  # STAGES-PLAN: 1-4 per frame (4 = quasi-steady)
    t4 = np.asarray(z["t4"], np.float64) if "t4" in z.files else None
    ids = None  # run id of every geo row
    for key in ("run_index", "run_ids"):
        if key in z.files:
            ids = np.asarray(z[key]).astype(np.int64)
    geo = None
    if "geo" in z.files:
        g = np.asarray(z["geo"], np.float32)
        g = g.reshape(1, -1) if g.ndim == 1 else g
        if g.shape[0] == len(t):  # one vector per frame
            geo = g
        elif g.shape[0] > int(run.max()):  # one row per run id (prep_one_latent --all-runs writes geo[run id] = vector)
            geo = g[run]  # NOT by run_index (file order): that mapping swapped the geometry of ONE (run 1) and run 0 in every
            # 16-run arm up to 2026-10-10 23:30 (the harness, which looks the geometry up by path, was right; the in-loop
            # training and evaluation conditioned ONE on run 0's vector, hence the ONE-only disagreement)
        else:
            if ids is None or len(ids) != g.shape[0]:
                ids = np.unique(run) if len(np.unique(run)) == g.shape[0] else np.arange(g.shape[0])
            row = {int(r): i for i, r in enumerate(ids)}
            geo = g[[row[int(r)] for r in run]]
    # run ONE: the run whose path is the file's `path` (prep writes both), else the only run, else --one-run
    uniq = np.unique(run)
    if "run_path" in z.files and "path" in z.files and ids is not None and len(ids) == len(z["run_path"]):
        hit = [int(r) for r, pth in zip(ids, np.asarray(z["run_path"]).astype(str)) if pth == str(z["path"])]
        one_run = hit[0] if hit else one_run
    elif len(uniq) == 1:
        one_run = int(uniq[0])
    one = run == one_run
    # HNODE-STAGES-PLAN option 2: the shifted copies of ONE (`one_alias` run ids) join ONE's share of the training windows
    # only; every evaluation and statistics target keeps `one` (the unshifted run)
    one_train = one | np.isin(run, np.asarray(z["one_alias"]).astype(np.int64)) if "one_alias" in z.files else one
    if pca.get("sigma_inc") is None:  # the prep writes it; fallback from the train pairs of this file
        valid = (split[1:] == split[:-1]) & (run[1:] == run[:-1]) & (np.abs(np.diff(t) - dt) < TOL * dt) & (split[:-1] == "train")
        set_sigma_inc(pca, s, valid)
    run_paths = {int(r): str(pth) for r, pth in zip(ids, np.asarray(z["run_path"]).astype(str))} if ("run_path" in z.files and ids is not None and len(ids) == len(z["run_path"])) else ({int(run[0]): str(z["path"])} if "path" in z.files else {})
    return dict(s=s, t=t, split=split, run=run, geo=geo, pca=pca, dt=dt, one=one, one_train=one_train, stage=stage, t4=t4, one_run=int(one_run), run_paths=run_paths)


def segments(d):
    """Maximal runs of consecutive frames with the same run id, the same split block and spacing dt -> [(a, b)]."""
    split, run, t, dt = d["split"], d["run"], d["t"], d["dt"]
    out, a = [], 0
    for i in range(1, len(t) + 1):
        if i == len(t) or split[i] != split[i - 1] or run[i] != run[i - 1] or abs(t[i] - t[i - 1] - dt) > TOL * dt:
            out.append((a, i))
            a = i
    return out


def starts(d, which, length, mask=None):
    """Start indices (frame t0 - 1) of windows of `length` frames inside one segment whose split is in `which`;
    `mask` (T,) optionally restricts the start frame (e.g. run ONE)."""
    out = []
    for a, b in segments(d):
        if d["split"][a] not in which:
            continue
        for s0 in range(a, b - length + 1):
            if mask is None or mask[s0]:
                out.append(s0)
    return np.asarray(out, np.int64)


def windows(S, st, length):
    """S (T, dim) tensor, st (B,) start indices -> (B, length, dim)."""
    idx = torch.as_tensor(st, device=S.device)[:, None] + torch.arange(length, device=S.device)[None]
    return S[idx]


# ----------------------------------------------------------------------------------------------- loss

def lags_for(H):
    lags = (4, 8) if H <= 16 else (8, 32)
    return tuple(k for k in lags if k < H)


GEO_JITTER = 0.0  # --geo-jitter: sd of the Gaussian jitter added to the geometry vector in training, in units of its cross-run sd
GEO_STD = None  # per-column cross-run sd of the geometry vector (set by main when --geo-jitter > 0)


LS_OFF = None  # --ls-offset-sd: (dim,) sd of the per-trajectory level offset in state units (zero on the PC dims); set by fit
LS_SCOPE = "all"  # --ls-offset-terms: "all" (every training rollout, R3) or "stage4" (only the stage-4 statistics and phys terms)
LS_IN_S4 = False  # set while a stage-4 term rolls (stat_part tag 2, phys_loss); read by ls_offset under --ls-offset-terms stage4


def ls_offset(B, S):
    """-ae2 b9c9edf (card 2026-11-16 item 4), ported -ae3 2026-11-19 (card 11-16 third round, R3): a random constant per training
    trajectory on the amplitude dims of the state, N(0, sd^2) per species with sd = --ls-offset-sd log units (/ sigma_l in state
    units), as a centre wrong by that much gives the stepper. The rollout starts from the shifted frames and its output is shifted
    back before every loss, so each target keeps its physical value. Here it covers every training rollout: the stage-4 and early
    (stage 1-3 start) statistics terms, the transient term and the window term (all through rollout_loss / stat_loss / phys_loss).
    Training only (gradients on)."""
    if LS_OFF is None or not torch.is_grad_enabled() or (LS_SCOPE == "stage4" and not LS_IN_S4):
        return None
    return LS_OFF.to(S.device, S.dtype)[None] * torch.randn(B, S.shape[1], device=S.device, dtype=S.dtype)


def jitter_geo(geo):
    """Training-time augmentation of the conditioning vector (2026-10-13 02:2x): N(0, (GEO_JITTER * sd_col)^2) per sample,
    only while gradients are enabled (the EMA validation and the gate see the exact vectors). Why: the step is trained on
    six shear values (45 runs) and under-excites on the four unseen shears between them (rolled-latent flux variance 0.60
    of truth on ion-driven held-out runs vs 0.73 on training shears, memory likewise); the per-run statistic terms cannot
    reach that since they only see training runs. A jitter smooths the step's response across the conditioning manifold."""
    if geo is None or GEO_JITTER <= 0 or GEO_STD is None or not torch.is_grad_enabled():
        return geo
    return geo + GEO_JITTER * GEO_STD.to(geo.device, geo.dtype) * torch.randn_like(geo)


def rollout_loss(model, S, G, st, H, M, det, lam_es, lam_t, eps_fn=None, return_traj=False):
    """Windows at starts st (frame t0-1): members from the true (s_{t0-1}, s_{t0}), H steps, loss vs frames t0+1..t0+H.
    Returns (loss, dict of terms), plus the trajectory (B, M, H, dim) with return_traj (the flux-space transient term)."""
    w = windows(S, st, H + 2)
    s_prev, s0, true = w[:, 0], w[:, 1], w[:, 2:]
    geo = jitter_geo(G[torch.as_tensor(st, device=S.device)]) if G is not None else None
    sh = ls_offset(s0.shape[0], S)
    if sh is not None:
        traj = model.rollout(s_prev + sh, s0 + sh, H, M, geo=geo, eps_fn=eps_fn) - sh[:, None, None]
    else:
        traj = model.rollout(s_prev, s0, H, M, geo=geo, eps_fn=eps_fn)  # (B, M, H, dim)
    if det:
        mse = (traj[:, 0] - true).square().mean()
        return (mse, dict(mse=mse.item()), traj) if return_traj else (mse, dict(mse=mse.item()))
    dim = S.shape[1]
    crps = fcrps(traj.permute(0, 2, 3, 1), true).mean()
    es = fes(traj.permute(0, 2, 1, 3), true).mean() / math.sqrt(dim)
    lags = lags_for(H)
    temp = fcrps(window_functionals(traj, lags).permute(0, 2, 1), truth_functionals(true, lags)).mean()
    loss = crps + lam_es * es + lam_t * temp
    terms = dict(crps=crps.item(), es=es.item(), temp=temp.item())
    return (loss, terms, traj) if return_traj else (loss, terms)


def growth_loss(traj, true, m2, n_min, col, s0):
    """-hnode-ae3 growth term (user 2026-11-01 "A + B"): per transient window, the least-squares slope of state column col (the ion
    log scale, ln RMS up to sigma_l) over its stage-2 target frames m2 (B, H), for every member and for the truth, as gate 5
    measures growth (stage_score.py: slope of ln RMS of the ion field over the linear phase). Loss: mean |s_member - s_true| /
    (|s_true| + s0) over windows with >= n_min stage-2 frames. Returns (loss, mean member / truth slope ratio) or (None, None)."""
    m = m2.to(traj.dtype)
    n = m.sum(1)
    ok = n >= n_min
    if not bool(ok.any()):
        return None, None
    t = torch.arange(true.shape[1], device=traj.device, dtype=traj.dtype)
    tb = (m * t).sum(1) / n.clamp(min=1)
    dtc = (t[None] - tb[:, None]) * m  # centred time on the stage-2 frames, 0 elsewhere
    den = dtc.square().sum(1).clamp(min=1e-6)
    s_t = (dtc * true[..., col]).sum(1) / den  # (B,)
    s_m = (dtc[:, None] * traj[..., col]).sum(-1) / den[:, None]  # (B, M)
    rel = (s_m - s_t[:, None]).abs() / (s_t.abs()[:, None] + s0)
    ratio = (s_m.mean(1) / s_t.clamp(min=s0))[ok].mean().item()
    return rel[ok].mean(), ratio


def zeros_eps(k, shape, device=None, dtype=torch.float32):
    return torch.zeros(shape, device=device, dtype=dtype)


def stat_targets(d, S, lags, win, data_dir=None, q_lam=10.0):
    """Invariant-measure targets for stat_loss: per-dim mean/std of the TRAIN states, the per-dim
    autocorrelation of the ONE series at the given lags (frames), and std_win: the truth's own per-dim
    std over windows of `win` consecutive train frames (what one trajectory of that length should show;
    the pooled std across starts would be matched even by frozen trajectories). Tensors on S.device."""
    split = np.asarray(d["split"])
    st4 = np.asarray(d.get("stage", np.full(len(split), 4))) == 4  # invariant-measure targets from the quasi-steady stage only
    tr = torch.as_tensor((split == "train") & st4, device=S.device)
    one = torch.as_tensor(np.asarray(d["one"]) & st4, device=S.device)
    s_tr = S[tr]
    mean_true, std_true = s_tr.mean(0), s_tr.std(0) + 1e-6
    acf_true = acf_at_lags_safe(S[one].T, lags)  # (dim, n_lags), the whole ONE series (NaN at lags beyond a short run)
    ws = []
    for a, b in segments(d):
        if split[a] != "train" or not st4[a]:
            continue
        for s0 in range(a, b - win + 1, max(1, win // 8)):
            ws.append(S[s0 : s0 + win].std(0))
    if not ws:  # no train segment of that length: fall back to the pooled std
        ws = [std_true]
    std_win = torch.stack(ws).mean(0) + 1e-6
    out = dict(mean=mean_true, std=std_true, std_win=std_win, acf=acf_true, lags=tuple(lags), win=win, n_win=len(ws))
    if data_dir is not None and os.path.exists(os.path.join(data_dir, "truth_stats.npz")):
        # ridge readout s -> heat flux on the train frames (a cheap proxy of the decoded flux): its per-trajectory
        # mean and window std are matched to the same functionals of the true state series
        ts = np.load(os.path.join(data_dir, "truth_stats.npz"))
        t_all = np.asarray(d["t"], np.float64)
        j = np.array([int(np.argmin(np.abs(t_all - tq))) for tq in np.asarray(ts["t_train"], np.float64)])
        ok = np.abs(t_all[j] - np.asarray(ts["t_train"], np.float64)) < 0.3
        X = S[torch.as_tensor(j[ok], device=S.device)].double()
        y = torch.as_tensor(np.asarray(ts["Q"], np.float64)[ok], device=S.device)
        yb = y.mean(0)
        W = torch.linalg.solve(X.T @ X + q_lam * torch.eye(X.shape[1], device=S.device, dtype=X.dtype), X.T @ (y - yb))
        qh = X @ W + yb
        r2 = 1 - ((y - qh) ** 2).sum(0) / ((y - yb) ** 2).sum(0)
        qs = []
        for a, b in segments(d):
            if split[a] != "train":
                continue
            for s0 in range(a, b - win + 1, max(1, win // 8)):
                qs.append((S[s0 : s0 + win].double() @ W + yb).std(0))
        q_acf = acf_at_lags(qh.T[None, None].float(), lags)[0, 0]  # (Nsp, n_lags): the proxy's own memory on the train frames
        out.update(q_W=W.float(), q_b=yb.float(), q_std=y.std(0).float(), q_acf=q_acf, q_std_win=(torch.stack(qs).mean(0).float() if qs else y.std(0).float()),
                   q_r2=[round(float(v), 3) for v in r2], q_n=int(ok.sum()))
    return out


def acf_at_lags_safe(x, lags):
    """acf_at_lags with NaN at the lags that do not fit the window (x (..., H)); the losses mask NaN targets, so a
    short run (the shortest C3XS run has 256 steady frames against stat lags up to 400) contributes its shorter lags."""
    H = x.shape[-1]
    ok = [k for k in lags if k < H]
    out = torch.full(x.shape[:-1] + (len(lags),), float("nan"), device=x.device, dtype=x.dtype)
    if ok:
        out[..., [i for i, k in enumerate(lags) if k < H]] = acf_at_lags(x, ok)
    return out


_PHYSOPS_SRC = {}


@functools.cache  # one glob per process: re-globbing for each of 1,167 runs cost ~15 min of an XL setup (-ae2 2026-10-30)
def _physops_index():
    return sorted(glob.glob(os.path.join("gyroswin", "*", "physops.npz")))


def _physops_source(c):
    """The recorded source run of an operator file, read once (a tier has ~1,000 files and asks once per run)."""
    if c not in _PHYSOPS_SRC:
        _PHYSOPS_SRC[c] = str(np.load(c, allow_pickle=True).get("source", ""))
    return _PHYSOPS_SRC[c]


def physops_file_for(run_path):
    """gyroswin/<tag>/physops.npz of a run (script/physops_run.py; ONE's is gyroswin/one), or None."""
    name = os.path.basename(str(run_path))
    tag = name.replace("exp-n125-", "").replace("-", "").replace(".", "")
    c3xs = [os.path.join("gyroswin", f"c3xs-{tag}", "physops.npz")] if _ref_of(run_path) in (None, 21) else []  # the 16-run set is ref 21
    cands = c3xs + _physops_index()
    # by name (c3xs-<tag>, the 16-run convention) or by the file's recorded source run (ref21-*, heldout-*, one); since
    # step 3b the same run name exists under every reference, so a recorded source must match the reference too
    by_name = None
    for c in cands:
        if os.path.exists(c):
            src = _physops_source(c)
            if (c3xs and c.endswith(f"c3xs-{tag}/physops.npz")) or _same_run(src, run_path):
                return c
            if os.path.basename(src) == name and by_name is None:
                by_name = c
    return by_name if not _has_ref(run_path) else None


def _has_ref(run_path):
    return "exp4-w7x_ref_" in str(run_path)


def _ref_of(run_path):
    m = re.search(r"exp4-w7x_ref_(\d+)", str(run_path))
    return int(m.group(1)) if m else None


def _same_run(src, run_path):
    """Same run directory: reference and run name when both paths carry the reference, else the run name."""
    a, b = os.path.normpath(str(src)), os.path.normpath(str(run_path))
    if _has_ref(a) and _has_ref(b):
        return a.split(os.sep)[-2:] == b.split(os.sep)[-2:]
    return os.path.basename(a) == os.path.basename(b)


_TRUTH_SRC = {}


@functools.cache  # one glob per process (2 lookups per run: ~35 min of an XL setup uncached)
def _truth_index():
    return sorted(glob.glob(os.path.join("long_rollout", "*-truth", "truth.npz")))


def _truth_source(f):
    """The run path a truth records, read once (a tier asks for ~1,000 runs over ~1,500 truth files)."""
    if f not in _TRUTH_SRC:
        _TRUTH_SRC[f] = str(np.load(f)["path"])
    return _TRUTH_SRC[f]


def truth_file_for(run_path):
    """long_rollout/<...>-truth/truth.npz of a run (by its exp dir name), or None."""
    name = os.path.basename(str(run_path))
    tag = name.replace("exp-n125-", "").replace("-", "").replace(".", "")
    cands = [os.path.join("long_rollout", f"c3xs-{tag}-truth", "truth.npz")] if _ref_of(run_path) in (None, 21) else []
    by_name = []
    for f in _truth_index():
        try:
            src = _truth_source(f)
            if _same_run(src, run_path):
                cands.append(f)
            elif os.path.basename(src) == name:
                by_name.append(f)
        except Exception:
            pass
    if not _has_ref(run_path):
        cands += by_name
    for c in cands:
        if os.path.exists(c):
            return c
    return None


def stat_targets_per_run(d, S, lags, win, q_lam=10.0):
    """stat_targets for every run of a multi-run state file, each from the run's OWN train frames and truth
    (long_rollout/<run>-truth/truth.npz: the ridge flux readout, its std, window std and memory), stacked along a
    run axis: dict(per_run=True, run_row {run id: row}, mean/std/std_win (R, dim), acf (R, dim, L), q_W (R, dim, Nsp),
    q_b/q_std/q_std_win (R, Nsp), q_acf (R, Nsp, L), lags, win). Runs without a truth file get no proxy targets
    (their rows hold NaN, and the proxy terms skip them). Why (2026-10-10, E3 step 1b): with --all-runs the pooled
    targets and ONE's readout scored a run with Q_i 0.03 against ONE's 9.4."""
    runs = [int(r) for r in np.unique(d["run"])]
    rows, out = {}, {}
    keys_s = ("mean", "std", "std_win", "acf")
    keys_q = ("q_W", "q_b", "q_std", "q_std_win", "q_acf", "q_tau")
    per = []
    for r in runs:
        m = d["run"] == r
        dr = dict(d, s=d["s"][m], t=d["t"][m], split=d["split"][m], run=d["run"][m], one=np.ones(int(m.sum()), bool))
        if "stage" in d:  # STAGES-PLAN all-stage state: the per-frame stage labels of this run (45-run state, 2026-10-14)
            dr["stage"] = np.asarray(d["stage"])[m]
        Sr = S[torch.as_tensor(m, device=S.device)]
        tf = truth_file_for(d["run_paths"][r]) if r in d.get("run_paths", {}) else None
        tg = stat_targets(dr, Sr, lags, win, None, q_lam)
        if tf is not None:
            tr = np.load(tf)
            tt, Q, sp = np.asarray(tr["t"], np.float64), np.asarray(tr["Q"], np.float64), np.asarray(tr["split"]).astype(str)
            keep = sp == "train"
            if d.get("t4") is not None:  # STAGES-PLAN: the run's quasi-steady frames only
                keep &= tt >= float(np.asarray(d["t4"])[np.asarray(d["run"]) == r][0])
            if not keep.any():  # a run without stage-4 train frames (t4 NaN; XL3 111 runs, 2026-10-24): no proxy, as a run without truth
                tf = None
        if tf is not None:
            tmp = dict(t_train=tt[keep], Q=Q[keep])
            tg.update(_proxy_targets(dr, Sr, tmp, lags, win, q_lam))
            tg["truth"] = tf
        per.append(tg)
        rows[r] = len(per) - 1
    R, dim = len(per), S.shape[1]
    nsp = next((int(t["q_b"].numel()) for t in per if "q_b" in t), 2)
    for k in keys_s:
        out[k] = torch.stack([t[k] for t in per])
    for k, shape in zip(keys_q, ((dim, nsp), (nsp,), (nsp,), (nsp,), (nsp, len(lags)), (nsp,))):
        out[k] = torch.stack([t[k] if k in t else torch.full(shape, float("nan"), device=S.device) for t in per])
    out.update(per_run=True, run_row=rows, lags=tuple(lags), win=win, n_win=sum(t["n_win"] for t in per),
               q_r2={r: per[i].get("q_r2") for r, i in rows.items()}, truths={r: per[i].get("truth") for r, i in rows.items()},
               q_has=torch.tensor([("q_b" in t) for t in per], device=S.device))
    return out


TAU_LAG = 0  # --stat-tau-lag: lags summed by the cumulative-ACF memory term (0: no q_tau target)
PHYS_XI_TRAJ = False  # --phys-xi-traj: one decoder xi per phys trajectory instead of one per decoded frame


def _proxy_targets(d, S, ts, lags, win, q_lam=10.0):
    """The ridge flux-proxy targets of stat_targets from ts = dict(t_train, Q) (shared by the per-run version)."""
    split = np.asarray(d["split"])
    t_all = np.asarray(d["t"], np.float64)
    j = np.array([int(np.argmin(np.abs(t_all - tq))) for tq in np.asarray(ts["t_train"], np.float64)])
    ok = np.abs(t_all[j] - np.asarray(ts["t_train"], np.float64)) < 0.3
    X = S[torch.as_tensor(j[ok], device=S.device)].double()
    y = torch.as_tensor(np.asarray(ts["Q"], np.float64)[ok], device=S.device)
    yb = y.mean(0)
    W = torch.linalg.solve(X.T @ X + q_lam * torch.eye(X.shape[1], device=S.device, dtype=X.dtype), X.T @ (y - yb))
    qh = X @ W + yb
    r2 = 1 - ((y - qh) ** 2).sum(0) / ((y - yb) ** 2).sum(0)
    qs = []
    for a, b in segments(d):
        if split[a] != "train":
            continue
        for s0 in range(a, b - win + 1, max(1, win // 8)):
            qs.append((S[s0 : s0 + win].double() @ W + yb).std(0))
    q_acf = acf_at_lags_safe(qh.T[None, None].float(), lags)[0, 0]
    out = dict(q_W=W.float(), q_b=yb.float(), q_std=y.std(0).float(), q_acf=q_acf,
               q_std_win=(torch.stack(qs).mean(0).float() if qs else y.std(0).float()), q_r2=[round(float(v), 3) for v in r2], q_n=int(ok.sum()))
    if TAU_LAG > 0:  # cumulative ACF of the proxy on the run's train frames, lags 1..TAU_LAG (NaN on a shorter span)
        out["q_tau"] = acf_cum(qh.T[None].float(), TAU_LAG)[0]
    return out


def stat_loss(model, S, G, st, steps, M, burn, tg, eps_fn=None, w_dim=None, w_trend=0.0, w_q=0.0, w_mean=None, tbptt=0,
              w_trend_ls=0.0, n_ls=0, trend_win=0, w_spread=0.0, w_decorr=0.0, w_corr=0.0, w_acf_dim=False, w_corr_q=0.0,
              w_q_acf=0.0, run_of=None, w_q_tau=0.0, tau_lag=0, w_std=1.0, w_acf=1.0, w_q_std=1.0, w_late=0.0):
    """Long free rollouts (PROB-PLAN.md E2b branch 'latent drifts'): from starts st (frame t0-1), M members,
    `steps` steps with full autograd; after `burn` steps the pooled per-dimension mean and std over
    (starts, members, steps) and the per-member autocorrelation at tg['lags'] are matched to the train
    statistics: mean_d[(log std_pred/std_true)^2 + ((mean_pred - mean_true)/std_true)^2] + mean[(acf_pred - acf_true)^2]."""
    idx = torch.as_tensor(st, device=S.device)
    geo = jitter_geo(G[idx]) if G is not None else None
    sh = ls_offset(len(idx), S)
    if sh is not None:
        traj = (model.rollout(S[idx] + sh, S[idx + 1] + sh, steps, M, geo=geo, eps_fn=eps_fn, detach_every=tbptt) - sh[:, None, None])[:, :, burn:]
    else:
        traj = model.rollout(S[idx], S[idx + 1], steps, M, geo=geo, eps_fn=eps_fn, detach_every=tbptt)[:, :, burn:]  # (B, M, N, dim)
    kw = dict(w_dim=w_dim, w_trend=w_trend, w_q=w_q, w_mean=w_mean, w_trend_ls=w_trend_ls, n_ls=n_ls, trend_win=trend_win,
              w_spread=w_spread, w_decorr=w_decorr, w_corr=w_corr, w_acf_dim=w_acf_dim, w_corr_q=w_corr_q, w_q_acf=w_q_acf,
              w_q_tau=w_q_tau, tau_lag=tau_lag, w_std=w_std, w_acf=w_acf, w_q_std=w_q_std, w_late=w_late)
    if not tg.get("per_run"):
        return _stat_terms(traj, M, tg, **kw)
    runs = np.asarray(run_of)[np.asarray(st)] if run_of is not None else np.zeros(len(st), np.int64)
    loss, out, cnt, n = 0.0, {}, {}, 0
    for r in np.unique(runs):
        g = torch.as_tensor(np.flatnonzero(runs == r), device=traj.device)
        row = tg["run_row"][int(r)]
        tgr = {k: (v[row] if torch.is_tensor(v) and v.ndim >= 1 and v.shape[0] == len(tg["run_row"]) else v) for k, v in tg.items() if k not in ("per_run", "run_row", "q_r2", "truths", "q_has")}
        if not bool(tg["q_has"][row]):
            for k in ("q_W", "q_b", "q_std", "q_std_win", "q_acf", "q_tau"):
                tgr.pop(k, None)
        l_r, o_r = _stat_terms(traj[g], M, tgr, **kw)
        loss = loss + l_r
        for k, v in o_r.items():
            if k == "tau_ratio" and not np.isfinite(v):  # runs without a q_tau target (short train span) report NaN
                continue
            out[k] = out.get(k, 0.0) + v
            cnt[k] = cnt.get(k, 0) + 1
        n += 1
    return loss / n, {k: v / cnt[k] for k, v in out.items()}


def _stat_terms(traj, M, tg, w_dim=None, w_trend=0.0, w_q=0.0, w_mean=None, w_trend_ls=0.0, n_ls=0, trend_win=0,
                w_spread=0.0, w_decorr=0.0, w_corr=0.0, w_acf_dim=False, w_corr_q=0.0, w_q_acf=0.0, w_q_tau=0.0, tau_lag=0,
                w_std=1.0, w_acf=1.0, w_q_std=1.0, w_late=0.0):
    """The stat-term body on rolled trajectories traj (B, M, N, dim) against one set of targets tg. w_std / w_acf / w_q_std
    (--stat-w-std / --stat-w-acf-term / --stat-q-std, default 1) scale the std, ACF and proxy-std parts: 0 / 0 / 0 leaves the
    mean-matching parts alone (-hnode-ae3's mean-only recipe)."""
    mean_pred = traj.mean((0, 1, 2))
    std_traj = traj.std(2).mean((0, 1)) + 1e-2 * tg["std_win"]  # per-trajectory std over time (floored at 1% of the target)
    mean_term = ((mean_pred - tg["mean"]) / tg["std"]).square()
    per_dim = w_std * (std_traj / tg["std_win"]).log().square() + (mean_term * w_mean if w_mean is not None else mean_term)
    l_mom = (per_dim * w_dim).mean() if w_dim is not None else per_dim.mean()
    acf_pred = acf_at_lags_safe(traj.transpose(-1, -2), tg["lags"]).mean((0, 1))  # (dim, n_lags)
    fin = torch.isfinite(tg["acf"]) & torch.isfinite(acf_pred)  # lags that fit the run's window and the rollout window
    d_acf = torch.where(fin, torch.nan_to_num(acf_pred) - torch.nan_to_num(tg["acf"]), torch.zeros_like(acf_pred)).square()
    if w_acf_dim and w_dim is not None:  # --stat-w-acf: the per-dim weights (amplitude dims x w) on the ACF term too
        l_acf = ((d_acf.sum(1) / fin.sum(1).clamp_min(1)) * w_dim).mean()
    else:
        l_acf = d_acf.sum() / fin.sum().clamp_min(1)
    out = dict(stat_mom=l_mom.item(), stat_acf=l_acf.item())
    loss = l_mom + w_acf * l_acf
    N = traj.shape[2]
    if w_late > 0 and trend_win > 0:  # late-window level (-hnode-ae3, mean focus): per trajectory, the mean over its last trend_win
        W = min(int(trend_win), N)      # steps (and its members) against the run's mean, in std units, every dim; the proxy flux too.
        late = traj[:, :, -W:].mean((1, 2))  # (B, dim): a slow drift that the pooled mean of the window averages away shows here
        l_late = ((late - tg["mean"]) / tg["std"]).square().mean()
        if "q_W" in tg:
            ql = (traj[:, :, -W:] @ tg["q_W"] + tg["q_b"]).mean((1, 2))  # (B, Nsp)
            l_late = l_late + ((ql - tg["q_b"]) / tg["q_std"]).square().mean()
        loss = loss + w_late * l_late
        out["stat_late"] = l_late.item()
    if w_trend > 0:  # no drift between the two halves of the window (per trajectory, in std units)
        half = (traj[:, :, : N // 2].mean(2) - traj[:, :, N // 2 :].mean(2)) / tg["std"]
        l_tr = half.square().mean()
        loss = loss + w_trend * l_tr
        out["stat_trend"] = l_tr.item()
    if w_trend_ls > 0 and n_ls > 0:  # pooled amplitude drift: the log-scale dims' mean over the first vs the last trend_win
        W = min(int(trend_win), N // 2)  # steps of the window, pooled over starts, members and steps, in std units
        ls = traj[..., -n_ls:]            # (the in-loop 'trend' diagnostic, exp(ls) first / last 200 units, squared in log units)
        d_ls = (ls[:, :, :W].mean((0, 1, 2)) - ls[:, :, -W:].mean((0, 1, 2))) / tg["std"][-n_ls:]
        l_tls = d_ls.square().mean()
        loss = loss + w_trend_ls * l_tls
        out["stat_tls"] = l_tls.item()
    if w_spread > 0 and M > 1:  # ensemble spread: the M members of one start, 2.5 correlation times after it, should be as
        var_m = traj.var(1, unbiased=True).mean((0, 1))  # different as independent draws of the invariant measure, i.e. their
        l_sp = (0.5 * (var_m / tg["std"].square()).log()).square().mean()  # variance per dim = the marginal one; log(spread / std)^2
        loss = loss + w_spread * l_sp
        out["stat_spread"] = l_sp.item()
    if w_decorr > 0 and M > 1:  # scale-free decorrelation: member variance over the model's OWN per-trajectory time variance,
        var_m = traj.var(1, unbiased=True).mean((0, 1))   # per dim; independent members give var_m / var_t = (marginal std /
        var_t = traj.var(2, unbiased=True).mean((0, 1))   # window std)^2 of the truth, a locked ensemble gives ~0. Inflating the
        r_true = (tg["std"] / tg["std_win"]).square()     # amplitude does not help (both variances grow), only decorrelating does.
        l_dc = (0.5 * ((var_m + 1e-4 * tg["std"].square()) / (var_t + 1e-4 * tg["std_win"].square()) / r_true).log()).square().mean()
        loss = loss + w_decorr * l_dc
        out["stat_decorr"] = l_dc.item()
    if w_corr > 0 and M > 1 and n_ls > 0:  # member correlation of the FLUCTUATIONS (each member's own time mean removed, so
        Xc = traj - traj.mean(2, keepdim=True)  # level offsets between members do not count), per dim, signed, averaged over
        Xc = Xc / (Xc.square().mean(2, keepdim=True) + (1e-3 * tg["std_win"]).square()).sqrt()  # starts, member pairs and steps; the floor inside the sqrt keeps the gradient finite at a constant trajectory
        sm, sq = Xc.sum(1), Xc.square().sum(1)  # (B, N, dim); sum over pairs i != j of x_i x_j = (sum x)^2 - sum x^2
        rho = ((sm.square() - sq) / (M * (M - 1))).mean((0, 1))  # (dim,) independent members ~0, a locked ensemble ~1
        n_pc = rho.shape[0] - n_ls  # the two amplitude dims carry half the weight (the mean over 18 dims is PC-dominated)
        l_cr = 0.5 * rho[:n_pc].square().mean() + 0.5 * rho[n_pc:].square().mean()
        loss = loss + w_corr * l_cr
        out["stat_corr"] = l_cr.item()
        out["corr_ls"] = rho[n_pc:].mean().item()
    if w_q > 0 and "q_W" in tg:  # ridge flux proxy: per-trajectory mean and window std of Q_hat vs the truth's
        qh = traj @ tg["q_W"] + tg["q_b"]  # (B, M, N, Nsp)
        l_q = (((qh.mean(2) - tg["q_b"]) / tg["q_std"]).square().mean()
               + w_q_std * ((qh.std(2).mean((0, 1)) + 1e-2 * tg["q_std_win"]) / tg["q_std_win"]).log().square().mean())
        loss = loss + w_q * l_q
        out["stat_q"] = l_q.item()
    if w_q_acf > 0 and "q_acf" in tg:  # proxy-flux memory: per-member ACF of Q_hat at the stat lags vs the truth's (the
        qh = traj @ tg["q_W"] + tg["q_b"]  # harness ACF time; --stat-q holds the proxy's mean and std but not its memory)
        acf_q = acf_at_lags_safe(qh.transpose(-1, -2), tg["lags"]).mean((0, 1))  # (Nsp, n_lags)
        finq = torch.isfinite(tg["q_acf"]) & torch.isfinite(acf_q)
        l_qa = torch.where(finq, torch.nan_to_num(acf_q) - torch.nan_to_num(tg["q_acf"]), torch.zeros_like(acf_q)).square().sum() / finq.sum().clamp_min(1)
        loss = loss + w_q_acf * l_qa
        out["stat_qacf"] = l_qa.item()
    if w_q_tau > 0 and tau_lag > 0 and "q_tau" in tg:  # proxy-flux integrated memory: sum of the member-averaged ACF over lags
        qh = traj @ tg["q_W"] + tg["q_b"]  # 1..tau_lag vs the same sum on the run's train frames; (difference / tau_lag)^2
        tau = acf_cum(qh.transpose(-1, -2), tau_lag).mean((0, 1))  # (Nsp,)
        fint = torch.isfinite(tg["q_tau"]) & torch.isfinite(tau)
        l_qt = torch.where(fint, (torch.nan_to_num(tau) - torch.nan_to_num(tg["q_tau"])) / tau_lag, torch.zeros_like(tau)).square().sum() / fint.sum().clamp_min(1)
        loss = loss + w_q_tau * l_qt
        out["stat_qtau"] = l_qt.item()
        out["tau_ratio"] = float((torch.nan_to_num(tau) / tg["q_tau"].clamp_min(1.0)).mean().item()) if fint.any() else float("nan")
    if w_corr_q > 0 and M > 1 and "q_W" in tg:  # member correlation of the proxy FLUX fluctuations (the harness quantity):
        qh = traj @ tg["q_W"] + tg["q_b"]  # (B, M, N, Nsp); own time mean removed, unit variance per member, signed,
        Qc = qh - qh.mean(2, keepdim=True)  # averaged over starts, pairs and steps; squared per species
        Qc = Qc / (Qc.square().mean(2, keepdim=True) + (1e-3 * tg["q_std_win"]).square()).sqrt()  # floor inside the sqrt: finite gradient at a constant trajectory
        sm, sq = Qc.sum(1), Qc.square().sum(1)
        rho_q = ((sm.square() - sq) / (M * (M - 1))).mean((0, 1))  # (Nsp,)
        l_cq = rho_q.square().mean()
        loss = loss + w_corr_q * l_cq
        out["stat_corrq"] = l_cq.item()
        out["corr_q"] = rho_q[0].item()
    return loss, out


# ----------------------------------------------------------------------------------------------- decoded-flux term (phase 2)

def truth_window_std(Q, t, dt, win, tol=TOL):
    """Q (T, Nsp), t (T,) of the truth's train frames -> (mean over windows of `win` CONTIGUOUS frames (spacing dt,
    stride win // 8) of the per-window std (Nsp,), number of windows); (None, 0) when no segment holds `win` frames."""
    Q, t = np.asarray(Q, np.float64), np.asarray(t, np.float64)
    segs, a = [], 0
    for i in range(1, len(t) + 1):
        if i == len(t) or abs(t[i] - t[i - 1] - dt) > tol * dt:
            segs.append((a, i))
            a = i
    ws = [Q[s0 : s0 + win].std(0) for a, b in segs for s0 in range(a, b - win + 1, max(1, win // 8))]
    return (np.mean(ws, 0), len(ws)) if ws else (None, 0)


def phys_setup(args, d, pca, dev):
    """Everything the decoded-flux term needs (--phys-dec): the frozen generative decoder (src/stoch_decoder.py
    contract, eval, no gradients) on dev, run ONE's geometry vector as the AE saw it, the PhysOps einsums of
    gyroswin/<run>/physops.npz (float32), the state -> (u, ls) map and the truth's flux targets from
    <data>/truth_stats.npz: Q_mean, Q_std (train frames) and Q_std_win, the truth's std over windows of
    stat_steps - stat_burn contiguous train frames (fallback Q_std). Returns a dict, or None without --phys-dec."""
    if not args.phys_dec:
        return None
    from stellargx.latent_state import StateMap
    from stellargx.stat_losses import PhysOpsSorted
    from stellargx.stoch_decoder import ae_geo_for, decode_latent, load_stoch_decoder
    if not args.phys_ae:
        raise SystemExit("--phys-dec needs the AE: --phys-ae <release run dir> or AE_RUN (script/stages-launch/release.sh <R>)")
    t0 = time.time()
    lit, ck = load_stoch_decoder(args.phys_dec, dev, ae_dir=args.phys_ae)
    m = lit.model
    n_xi = int(ck.get("n_xi", 0))
    z = np.load(os.path.join(args.data, "states.npz"), allow_pickle=True)
    if "path" in z.files:
        run_path = str(z["path"])
    else:
        run_path = str(np.load(args.phys_truth, allow_pickle=True)["path"])
    geo = torch.as_tensor(ae_geo_for(args.phys_ae, run_path), dtype=torch.float32, device=dev)[None]
    ops = PhysOpsSorted(args.phys_ops, dev, torch.float32)
    smap = StateMap(pca, dev)
    if smap.V.shape[1] != m.bottleneck.from_u.in_features or smap.nsp != int(m.n_species):
        raise SystemExit(f"--phys-dec: the state's u ({smap.V.shape[1]}) / species ({smap.nsp}) do not match the decoder "
                         f"({m.bottleneck.from_u.in_features} / {int(m.n_species)})")
    ts = np.load(os.path.join(args.data, "truth_stats.npz"))
    Q_mean, Q_std = np.asarray(ts["Q_mean"], np.float64), np.asarray(ts["Q_std"], np.float64)
    win = args.stat_steps - args.stat_burn
    Q_std_win, n_win = truth_window_std(ts["Q"], ts["t_train"], d["dt"], win)
    if Q_std_win is None:
        Q_std_win = Q_std
    f = lambda a: torch.as_tensor(np.asarray(a, np.float32), device=dev)  # noqa: E731
    ph = dict(lit=lit, model=m, n_xi=n_xi, geo=geo, ops=ops, smap=smap, decode=decode_latent, chunk=int(args.phys_chunk),
              Q_mean=f(Q_mean), Q_std=f(Q_std), Q_std_win=f(Q_std_win), n_win=n_win, win=win)
    if getattr(args, "per_run_targets", False) and d.get("run_paths"):  # E3: geometry, operators and flux targets per run
        runs = {}
        zs = np.load(os.path.join(args.data, "states.npz"), allow_pickle=True)
        lbr = {int(r): np.asarray(zs["l_bar_run"], np.float32)[int(r)] for r in np.unique(d["run"])} if "l_bar_run" in zs.files else {}  # rows in run-id order (prep_one_latent: l_bar_run[r["run"]])
        geo_rows = np.asarray(zs["geo"], np.float32) if "geo" in zs.files else None  # by run id (prep_one_latent), the vectors the
        # encoder saw; a run outside the AE's own set (step 3, 2026-10-11) has no entry in the AE's module for ae_geo_for

        def run_geo(r, rp):
            if geo_rows is not None and int(r) < len(geo_rows) and np.abs(geo_rows[int(r)]).sum() > 0:
                return torch.as_tensor(geo_rows[int(r)], dtype=torch.float32, device=dev)[None]
            return torch.as_tensor(ae_geo_for(args.phys_ae, rp), dtype=torch.float32, device=dev)[None]

        t4_of = None
        if "t4" in zs.files and "run" in zs.files:
            _rr, _t4 = np.asarray(zs["run"]), np.asarray(zs["t4"], np.float64)
            t4_of = {int(q): float(_t4[_rr == q][0]) for q in np.unique(_rr)}
        n_cache = int(getattr(args, "ops_cache", 0) or 0) or (len(d["run_paths"]) if len(d["run_paths"]) <= 64 else 16)
        ops_of = _ops_loader(dev, n_cache)  # per-run operators (258 MB each) loaded on first use, at most n_cache on the GPU (-ae2 2026-10-23)
        for r, rp in d["run_paths"].items():
            tf = truth_file_for(rp)
            pf = physops_file_for(rp) or (args.phys_ops if int(r) == int(d.get("one_run", -1)) else None)
            if tf is None or pf is None:
                continue
            tr = np.load(tf)
            keep = np.asarray(tr["split"]).astype(str) == "train"
            if t4_of is not None and int(r) in t4_of:  # stage-4 frames only: a run may have only an all-stage truth (refs other than
                keep &= np.asarray(tr["t"], np.float64) >= t4_of[int(r)] - 1e-6  # 21, -ae2 2026-10-23); a stage-4 truth is unchanged
            if keep.sum() < 2:  # a stable / unsaturated run never reaches stage 4: no stage-4 targets
                continue
            Qr, tr_t = np.asarray(tr["Q"], np.float64)[keep], np.asarray(tr["t"], np.float64)[keep]
            sw, nw = truth_window_std(Qr, tr_t, d["dt"], win)
            runs[int(r)] = _RunEntry(ops_of, geo=run_geo(r, rp), Q_mean=f(Qr.mean(0)), Q_std=f(Qr.std(0)),
                                Q_std_win=f(sw if sw is not None else Qr.std(0)), truth=tf, physops=pf,
                                dls=f(lbr[int(r)] - np.asarray(pca["l_bar"], np.float32)) if int(r) in lbr else None)  # the run's log-scale centering (prep --all-runs) over the global one
        ph["runs"] = runs
        ph["eval_run"] = int(d.get("one_run", -1))
        print(f"per-run operators: loaded on first use, at most {n_cache} on {dev} (--ops-cache)", flush=True)
        print(f"decoded-flux term per run: {len(runs)} of {len(d['run_paths'])} runs have a truth and operators "
              f"({', '.join(os.path.basename(os.path.dirname(v['physops'])) for v in runs.values())})", flush=True)
    print(f"decoded-flux term: decoder {args.phys_dec} (epoch {ck.get('epoch')}, ema {ck.get('ema')}, n_xi {n_xi}) on {dev}, "
          f"AE {args.phys_ae}, geo of {os.path.basename(run_path)} {np.round(geo[0, :4].cpu().numpy(), 2).tolist()}..., "
          f"PhysOps {args.phys_ops} (float32); truth targets (train frames): Q_mean {fmt(Q_mean)}, Q_std {fmt(Q_std, 3)}, "
          f"window std {fmt(Q_std_win, 3)} ({n_win} windows of {win} frames{'' if n_win else ': none, pooled std used'}); "
          f"{time.time() - t0:.0f} s", flush=True)
    return ph


def _ops_loader(dev, n_cache):
    """physops path -> PhysOpsSorted on dev, an LRU of n_cache entries (each ~258 MB: L / XL tiers hold 431 / 1,167 runs)."""
    import functools
    from stellargx.stat_losses import PhysOpsSorted

    @functools.lru_cache(maxsize=max(1, int(n_cache)))
    def load(pf):
        return PhysOpsSorted(pf, dev, torch.float32)
    return load


class _RunEntry(dict):
    """A per-run entry of ph['runs'] whose 'ops' is loaded on access (from entry['physops']) through the shared LRU."""

    def __init__(self, ops_of, **kw):
        super().__init__(**kw)
        self._ops_of = ops_of

    def __getitem__(self, k):
        return self._ops_of(dict.__getitem__(self, "physops")) if k == "ops" else dict.__getitem__(self, k)

    def get(self, k, default=None):
        return self[k] if (k == "ops" or k in self) else default

    def __contains__(self, k):
        return k == "ops" or dict.__contains__(self, k)


def decode_Q(ph, u, ls, xi, chunk=8, geo=None, ops=None):
    """u (n, 256), ls (n, Nsp), xi (n, n_xi) or None -> signed heat flux Q (n, Nsp) float32 of the decoded frames:
    normalized decode of (u, geo, xi) x exp(ls) per species -> PhysOps. Chunks of at most `chunk` frames, each
    under torch.utils.checkpoint when gradients are needed (the decoder's activations are recomputed in the
    backward pass, so only one chunk's are alive at a time). Differentiable in u and ls."""
    from torch.utils.checkpoint import checkpoint
    m, dec = ph["model"], ph["decode"]
    ops = ph["ops"] if ops is None else ops
    geo = ph["geo"] if geo is None else geo
    nsp = ls.shape[1]

    def one(u_c, ls_c, xi_c):
        frame = dec(m, u_c, geo.expand(u_c.shape[0], -1), xi_c)  # (n, Nsp, Nm, Nl, th, kx, ky, 2), unit RMS per species
        q, _ = ops(frame * ls_c.exp().view(-1, nsp, 1, 1, 1, 1, 1, 1))
        return q.float()

    grad = torch.is_grad_enabled() and (u.requires_grad or ls.requires_grad)
    out = []
    for i in range(0, u.shape[0], chunk):
        a = (u[i : i + chunk], ls[i : i + chunk], None if xi is None else xi[i : i + chunk])
        out.append(checkpoint(one, *a, use_reentrant=False) if grad else one(*a))
    return torch.cat(out, 0)


def phys_loss(model, S, G, st, steps, M, burn, K, ph, eps_fn=None, tbptt=0, run_of=None):
    """Decoded-flux statistics of free rollouts (PROB-PLAN.md 2.5 L_phys in its statistics form): from starts st
    (frame t0-1), M members, `steps` steps with autograd; K evenly spaced steps after `burn` -> (u, ls) -> decoded
    with a fresh xi each (--phys-xi-traj: one xi per trajectory, shared by its K frames) -> signed Q (B, M, K, Nsp).
        L_phys = mean_sp [((mean_{b,m,k} Q - Q_mean) / Q_std)^2 + log^2((mean_{b,m} std_k Q + 1% floor) / Q_std_win)]
    Returns (loss, dict(phys=...), info dict with Q (detached), the decode time and the number of decodes)."""
    if K < 2:
        raise ValueError("--phys-steps must be >= 2 (the per-trajectory std needs two samples)")
    idx = torch.as_tensor(st, device=S.device)
    geo = G[idx] if G is not None else None
    sh = ls_offset(len(idx), S)
    if sh is not None:
        traj = model.rollout(S[idx] + sh, S[idx + 1] + sh, steps, M, geo=geo, eps_fn=eps_fn, detach_every=tbptt) - sh[:, None, None]
    else:
        traj = model.rollout(S[idx], S[idx + 1], steps, M, geo=geo, eps_fn=eps_fn, detach_every=tbptt)  # (B, M, steps, dim)
    B = len(st)
    ks = burn + torch.linspace(0, steps - burn - 1, K, device=S.device).round().long()
    u, ls = ph["smap"].from_state(traj[:, :, ks].reshape(B * M * K, -1))
    xi = torch.randn(u.shape[0], ph["n_xi"], device=S.device, dtype=u.dtype) if ph["n_xi"] else None
    if xi is not None and PHYS_XI_TRAJ:  # -ae2 2026-10-31: with a fresh xi per frame the decoder's own noise supplies part of the
        # std over k and the stepper's ensemble narrows (aesdf-L spread test); one xi per (b, m) leaves that std to the latent dynamics
        xi = torch.randn(B * M, 1, ph["n_xi"], device=S.device, dtype=u.dtype).expand(B * M, K, ph["n_xi"]).reshape(B * M * K, -1)
    t0 = time.time()
    if ph.get("runs") and run_of is not None:  # per run: that run's geometry, operators and flux targets
        runs = np.asarray(run_of)[np.asarray(st)]
        loss, Qs, mts, sts, n = 0.0, [], [], [], 0
        for r in np.unique(runs):
            pr = ph["runs"][int(r)]
            g = torch.as_tensor(np.flatnonzero(runs == r), device=S.device)
            sel = (g[:, None, None] * (M * K) + torch.arange(M * K, device=S.device)[None]).reshape(-1)
            lsr = ls[sel] + pr["dls"] if pr.get("dls") is not None else ls[sel]  # back to the run's own log scale
            Qr = decode_Q(ph, u[sel], lsr, None if xi is None else xi[sel], ph["chunk"], geo=pr["geo"], ops=pr["ops"]).view(len(g), M, K, -1)
            mt = ((Qr.mean((0, 1, 2)) - pr["Q_mean"]) / pr["Q_std"]).square()
            stt = ((Qr.std(2).mean((0, 1)) + 1e-2 * pr["Q_std_win"]) / pr["Q_std_win"]).log().square()
            loss = loss + (mt + stt).mean(); n += 1
            Qs.append(Qr.detach()); mts.append(mt.detach()); sts.append(stt.detach())
        loss = loss / n
        info = dict(Q=torch.cat(Qs), t_decode=time.time() - t0, n_decodes=int(u.shape[0]), mean_term=torch.stack(mts).mean(0), std_term=torch.stack(sts).mean(0))
        return loss, dict(phys=loss.item()), info
    Q = decode_Q(ph, u, ls, xi, ph["chunk"]).view(B, M, K, -1)
    t_dec = time.time() - t0
    mean_term = ((Q.mean((0, 1, 2)) - ph["Q_mean"]) / ph["Q_std"]).square()
    std_term = ((Q.std(2).mean((0, 1)) + 1e-2 * ph["Q_std_win"]) / ph["Q_std_win"]).log().square()
    loss = (mean_term + std_term).mean()
    info = dict(Q=Q.detach(), t_decode=t_dec, n_decodes=int(u.shape[0]), mean_term=mean_term.detach(), std_term=std_term.detach())
    return loss, dict(phys=loss.item()), info


@torch.no_grad()
def decoded_eval(model, S, G, st, steps, M, burn, K, ph, eps_fn, gen):
    """Decoded flux of free rollouts under no_grad (the EMA model at evaluation): starts st, M members, `steps`
    steps (noise from gen), K evenly spaced states after `burn` decoded with xi from the same generator ->
    dict(mean_ratio (Nsp,) = mean decoded Q / Q_mean, std_ratio (Nsp,) = mean over trajectories of the std over the
    K samples / Q_std, term = sum_sp |log std_ratio| + |mean_ratio - 1| (inf when non-finite), Q (B, M, K, Nsp))."""
    if len(st) == 0:
        nan = np.full(int(ph["Q_mean"].numel()), np.nan)
        return dict(mean_ratio=nan, std_ratio=nan, term=float("inf"), Q=None)
    idx = torch.as_tensor(st, device=S.device)
    geo = G[idx] if G is not None else None
    traj = model.rollout(S[idx], S[idx + 1], steps, M, gen=gen, geo=geo, eps_fn=eps_fn)
    burn = min(burn, steps // 2)
    B = len(st)
    ks = burn + torch.linspace(0, steps - burn - 1, K, device=S.device).round().long()
    u, ls = ph["smap"].from_state(traj[:, :, ks].reshape(B * M * K, -1))
    xi = torch.randn(u.shape[0], ph["n_xi"], generator=gen, device=S.device, dtype=u.dtype) if ph["n_xi"] else None
    pr = ph.get("runs", {}).get(int(ph.get("eval_run", -1)))  # per-run mode: the evaluation starts are ONE's, decode as ONE
    if pr is not None:
        Q = decode_Q(ph, u, ls + pr["dls"] if pr.get("dls") is not None else ls, xi, ph["chunk"], geo=pr["geo"], ops=pr["ops"]).view(B, M, K, -1)
        Q_mean, Q_std = pr["Q_mean"], pr["Q_std"]
    else:
        Q = decode_Q(ph, u, ls, xi, ph["chunk"]).view(B, M, K, -1)
        Q_mean, Q_std = ph["Q_mean"], ph["Q_std"]
    mean_ratio = (Q.mean((0, 1, 2)) / Q_mean).double().cpu().numpy()
    std_ratio = (Q.std(2).mean((0, 1)) / Q_std).double().cpu().numpy()
    term = float(np.sum(np.abs(np.log(std_ratio)) + np.abs(mean_ratio - 1)))
    if not np.isfinite(term):
        term = float("inf")
    return dict(mean_ratio=mean_ratio, std_ratio=std_ratio, term=term, Q=Q.cpu().numpy())


def full_truth_file_for(run_path):
    """The full-run truth of a run (STAGES-PLAN step 0: long_rollout/st-<tag>-truth/truth.npz, from t = 0), or None."""
    for f in sorted(glob.glob(os.path.join("long_rollout", "st-*-truth", "truth.npz"))):
        try:
            if _same_run(str(np.load(f, allow_pickle=True)["path"]), run_path):
                return f
        except Exception:
            pass
    return None


def trans_phys_setup(d, ph, dev, tol=0.3):
    """Per-frame truth flux for the flux-space transient term (--trans-phys): Q_true (T, Nsp) float32 tensor on dev,
    the run's full-run truth flux at the nearest truth time of every state frame (NaN where the run has no full-run
    truth, no decoded-flux targets, or no truth frame within tol units). Why (2026-10-14 21:5x): the latent transient
    term lowers the transient CRPS but draws no overshoot on the 45-run state (0.9-1.1 against 1.2-1.4 in 27 of the 45
    training runs); the peak lives in the flux, two amplitude dims among 34 whitened ones."""
    T = len(d["t"])
    nsp = int(ph["Q_mean"].numel())
    Qf = np.full((T, nsp), np.nan, np.float32)
    run = np.asarray(d["run"])
    n_runs, n_frames = 0, 0
    for r, pr in ph.get("runs", {}).items():
        rp = d["run_paths"].get(int(r))
        tf = full_truth_file_for(rp) if rp is not None else None
        if tf is None:
            continue
        z = np.load(tf, allow_pickle=True)
        tt, Qt = np.asarray(z["t"], np.float64), np.asarray(z["Q"], np.float64)
        m = np.flatnonzero(run == int(r))
        j = np.searchsorted(tt, d["t"][m]).clip(1, len(tt) - 1)
        j = np.where(np.abs(tt[j - 1] - d["t"][m]) < np.abs(tt[j] - d["t"][m]), j - 1, j)
        ok = np.abs(tt[j] - d["t"][m]) < tol
        Qf[m[ok]] = Qt[j[ok], :nsp]
        n_runs += 1
        n_frames += int(ok.sum())
    print(f"flux-space transient term: full-run truth flux on {n_frames} of {T} frames from {n_runs} runs", flush=True)
    return torch.as_tensor(Qf, device=dev)


def trans_phys_loss(traj, st, K, ph, Qf, run_of, floor=0.01):
    """Flux-space transient term: fair CRPS of log10 Q per species between the decoded members and the run's truth at
    K evenly spaced steps of the transient windows (traj (B, M, H, dim) from rollout_loss at starts st, frame t0-1;
    step j is frame st + 2 + j), each run decoded with its own geometry, operators and log-scale centering
    (phys_loss's per-run path); fluxes floored at `floor` x the run's stage-4 mean. Frames without truth are skipped.
    Returns (loss, n_scored)."""
    B, M, H, _ = traj.shape
    ks = torch.linspace(0, H - 1, K, device=traj.device).round().long()
    u, ls = ph["smap"].from_state(traj[:, :, ks].reshape(B * M * K, -1))
    xi = torch.randn(u.shape[0], ph["n_xi"], device=traj.device, dtype=u.dtype) if ph["n_xi"] else None
    frames = torch.as_tensor(st, device=traj.device)[:, None] + 2 + ks[None]  # (B, K)
    Qt_all = Qf[frames]  # (B, K, Nsp)
    runs = np.asarray(run_of)[np.asarray(st)]
    loss, n = 0.0, 0
    for r in np.unique(runs):
        pr = ph["runs"].get(int(r))
        if pr is None:
            continue
        g = torch.as_tensor(np.flatnonzero(runs == r), device=traj.device)
        Qt = Qt_all[g]
        ok = torch.isfinite(Qt).all(-1)  # (nb, K)
        if not ok.any():
            continue
        sel = (g[:, None, None] * (M * K) + torch.arange(M * K, device=traj.device)[None]).reshape(-1)
        lsr = ls[sel] + pr["dls"] if pr.get("dls") is not None else ls[sel]
        Qr = decode_Q(ph, u[sel], lsr, None if xi is None else xi[sel], ph["chunk"], geo=pr["geo"], ops=pr["ops"]).view(len(g), M, K, -1)
        fl = floor * pr["Q_mean"].abs() + 1e-6  # (Nsp,)
        x = Qr.clamp_min(fl.view(1, 1, 1, -1)).log10().permute(0, 2, 3, 1)  # (nb, K, Nsp, M)
        y = Qt.clamp_min(fl.view(1, 1, -1)).log10()
        c = fcrps(x, y)[ok]  # (n_ok, Nsp)
        loss = loss + c.sum()
        n += int(c.numel())
    if n == 0:
        return torch.zeros((), device=traj.device), 0
    return loss / n, n


# ----------------------------------------------------------------------------------------------- evaluation

@torch.no_grad()
def skill_vs_climatology(model, S, G, st, leads, M, eps_fn, clim_idx):
    """Time-matched fair CRPS per lead (mean over starts and dims) and the climatology CRPS at the same lead
    (ensemble = the fixed train frames clim_idx). Returns (crps (leads,), clim (leads,)) numpy."""
    if len(st) == 0:
        return np.full(leads, np.nan), np.full(leads, np.nan)
    w = windows(S, st, leads + 2)
    geo = G[torch.as_tensor(st, device=S.device)] if G is not None else None
    traj = model.rollout(w[:, 0], w[:, 1], leads, M, geo=geo, eps_fn=eps_fn)  # (B, M, L, dim)
    true = w[:, 2:]
    c = fcrps(traj.permute(0, 2, 3, 1), true).mean((0, 2))  # (L,)
    clim = S[torch.as_tensor(clim_idx, device=S.device)]  # (K, dim)
    x = clim.T[None, None].expand(true.shape[0], leads, -1, -1)  # (B, L, dim, K)
    cc = fcrps(x, true).mean((0, 2))
    return c.cpu().numpy(), cc.cpu().numpy()


@torch.no_grad()
def rollout_stats(model, S, G, st, steps, M, eps_fn, gen=None, chunk=8):
    """Free rollouts (len(st), M, steps, dim) numpy from the true (s_{t0-1}, s_{t0}) at starts st."""
    outs = []
    for i in range(0, len(st), chunk):
        b = st[i : i + chunk]
        geo = G[torch.as_tensor(b, device=S.device)] if G is not None else None
        tr = model.rollout(S[torch.as_tensor(b, device=S.device)], S[torch.as_tensor(b + 1, device=S.device)],
                           steps, M, gen=gen, geo=geo, eps_fn=eps_fn)
        outs.append(members_to_numpy(tr))
    return np.concatenate(outs, 0)


def latent_statistics(traj, s_true, pca, dt, burn=100):
    """Latent statistics score of free rollouts traj (S, M, N, dim) against the truth states s_true (T, dim)
    (all ONE frames). Pooled over members and starts over steps burn..N:
        score = mean_d(|log(std_pred_d / std_true_d)| + |mean_pred_d - mean_true_d| / std_true_d)
              + sum_{ls dims} |log(ACF_time_pred / ACF_time_true)|      (acf_time of exp(ls) per member)
              + sum_{ls dims} |log(mean exp(ls) first 200 units / last 200 units)|   (trend)
    Returns a dict with the score and every printed / gated quantity."""
    n_pc, nsp = int(pca["n_pc"]), int(pca["nsp"])
    S_, M, N, dim = traj.shape
    burn = min(burn, N // 2)
    finite = np.isfinite(traj).all((2, 3))  # (S, M)
    n_bad = int((~finite).sum())
    out = dict(n_bad=n_bad, n_members=int(S_ * M), burn=burn)
    mean_true, std_true = s_true.mean(0), s_true.std(0) + 1e-8
    if not finite.any():
        out.update(score=float("inf"), max_abs=float("nan"))
        return out
    post = traj[:, :, burn:]  # (S, M, N - burn, dim)
    X = post[finite].reshape(-1, dim)
    mean_pred, std_pred = X.mean(0), X.std(0) + 1e-8
    std_ratio = std_pred / std_true
    mean_err = np.abs(mean_pred - mean_true) / std_true
    marginal = float(np.mean(np.abs(np.log(std_ratio)) + mean_err))
    # log scale channel in physical units
    sl, lb = np.asarray(pca["sigma_l"], np.float64), np.asarray(pca["l_bar"], np.float64)
    e_pred = np.exp(post[..., n_pc:] * sl + lb)  # (S, M, N - burn, nsp)
    e_true = np.exp(s_true[:, n_pc:] * sl + lb)  # (T, nsp)
    acf_true = np.array([acf_time(e_true[:, j], dt) for j in range(nsp)])
    acf_pred = np.full(nsp, np.nan)
    for j in range(nsp):
        vals = [acf_time(e_pred[a, m, :, j], dt) for a in range(S_) for m in range(M) if finite[a, m]]
        acf_pred[j] = np.nanmean(vals) if len(vals) else np.nan
    acf_term = np.abs(np.log(acf_pred / acf_true))
    W = min(int(round(200.0 / dt)), (N - burn) // 2)
    Ef = e_pred[finite]  # (K, N - burn, nsp)
    trend = Ef[:, :W].mean((0, 1)) / Ef[:, -W:].mean((0, 1))
    trend_term = np.abs(np.log(trend))
    e_mean_ratio = Ef.reshape(-1, nsp).mean(0) / e_true.mean(0)
    e_std_ratio = Ef.reshape(-1, nsp).std(0) / e_true.std(0)
    # member spread of ls at the last step relative to the truth std (state units)
    last = traj[:, :, -1, n_pc:]  # (S, M, nsp)
    spread = []
    for a in range(S_):
        if finite[a].sum() >= 2:
            spread.append(last[a][finite[a]].std(0))
    spread = (np.mean(spread, 0) / std_true[n_pc:]) if spread else np.full(nsp, np.nan)
    score = marginal + float(np.nansum(acf_term)) + float(np.nansum(trend_term))
    if not np.isfinite(score):
        score = float("inf")
    out.update(score=score, marginal=marginal, std_ratio=std_ratio, mean_err=mean_err,
               pc_std_ratio=std_ratio[:n_pc], ls_std_ratio=std_ratio[n_pc:], ls_mean_err=mean_err[n_pc:],
               acf_pred=acf_pred, acf_true=acf_true, trend=trend, e_mean_ratio=e_mean_ratio, e_std_ratio=e_std_ratio,
               spread=spread, max_abs=float(np.abs(traj[finite]).max()),
               max_z=float((np.abs(traj[finite] - mean_true) / std_true).max()))
    return out


def fmt(a, p=2):
    if torch.is_tensor(a):
        a = a.detach().cpu().numpy()
    a = np.atleast_1d(np.asarray(a, np.float64))
    return "/".join(f"{v:.{p}f}" for v in a)


def stats_line(r):
    if not np.isfinite(r.get("score", np.inf)) and "pc_std_ratio" not in r:
        return f"stats inf (all {r['n_members']} members non-finite)"
    return (f"stats {r['score']:.3f} [marg {r['marginal']:.3f}]  pc_std[1-8] {fmt(r['pc_std_ratio'][:8])}  "
            f"ls_std {fmt(r['ls_std_ratio'])}  ls_mean_err {fmt(r['ls_mean_err'])}  acf {fmt(r['acf_pred'], 1)} "
            f"(true {fmt(r['acf_true'], 1)})  trend {fmt(r['trend'])}  spread {fmt(r['spread'])}  "
            f"max|s| {r['max_abs']:.2f}  bad {r['n_bad']}/{r['n_members']}")


# ----------------------------------------------------------------------------------------------- setup shared by the stages

def build(args, dev):
    d = load_states(args.data, args.one_run)
    if getattr(args, "run_match", ""):  # --run-match: only the runs whose path holds the string keep their split; the others get 'other' (no window, start or target)
        keep = np.isin(d["run"], [r for r, pth in d["run_paths"].items() if args.run_match in pth])
        d["split"] = np.where(keep, d["split"], "other")
        print(f"--run-match {args.run_match}: {len(np.unique(d['run'][keep]))} runs, {int((keep & (d['split'] == 'train')).sum())} train frames kept "
              f"of {len(np.unique(d['run']))} runs", flush=True)
        if not keep.any():
            raise SystemExit("--run-match: no run matches")
    S = torch.as_tensor(d["s"], device=dev)
    G = torch.as_tensor(d["geo"], device=dev) if (d["geo"] is not None and not args.no_geo) else None
    if getattr(args, "gamma_input", None):  # -hnode-ae3 option 2: the run's growth rate as one more conditioning column
        if G is None:
            raise SystemExit("--gamma-input needs the state file's geo vectors")
        z = np.load(os.path.join(args.data, "states.npz"), allow_pickle=True)
        col, args.gamma_mu, args.gamma_sd = gamma_column(args.gamma_input, z["run_path"])
        by_id = np.zeros(int(max(int(np.max(z["run_index"])), int(d["run"].max()))) + 1, np.float32)
        by_id[np.asarray(z["run_index"], np.int64)] = col
        G = torch.cat([G, torch.as_tensor(by_id[d["run"]], device=dev)[:, None]], 1)
        print(f"gamma input from {args.gamma_input}: {len(col)} runs, z-scored with mu {args.gamma_mu:.4f} sd {args.gamma_sd:.4f} "
              f"({int((col == 0).sum())} without gamma -> 0); geo {G.shape[1] - 1} + 1", flush=True)
    n_geo = G.shape[1] if G is not None else 0
    return d, S, G, n_geo


def eval_sets(args, d, S):
    """Fixed evaluation index sets: skill starts (val/test), climatology frames (train), stats starts (ONE val/test)."""
    held = ("val", "test")
    leads = args.skill_leads
    smask = None if args.skill_all_runs else d["one"]  # ONE's held-out blocks by default, so arms (i) and (ii) compare
    sk = starts(d, held, leads + 2, mask=smask)
    while len(sk) == 0 and leads > 2:
        leads //= 2
        sk = starts(d, held, leads + 2, mask=smask)
    rng = np.random.default_rng(2)
    if len(sk) > args.skill_starts:
        sk = sk[np.linspace(0, len(sk) - 1, args.skill_starts).astype(int)]
    tr_frames = np.flatnonzero(d["split"] == "train")
    clim = rng.choice(tr_frames, size=min(args.clim_members, len(tr_frames)), replace=False)
    one_pairs = starts(d, held, 2, mask=d["one"])
    return dict(skill_starts=sk, skill_leads=leads, clim_idx=clim, one_pairs=one_pairs)


def pick_starts(pairs, n):
    if len(pairs) == 0:
        return pairs
    return pairs[np.linspace(0, len(pairs) - 1, min(n, len(pairs))).astype(int)]


def make_model(args, d, n_geo):
    """--kind stoch_step (default), hnode_step (the deterministic HNODE drift alone, HNODE-EXT-PLAN step 1) or
    hybrid_step (HNODE drift + StochStep residual, option B); --drift-* are the drift's hyperparameters, --drift-ckpt
    loads a pretrained drift (an hnode_step or hybrid_step checkpoint), --res-ckpt a stoch_step checkpoint's network
    as the residual."""
    dim = d["s"].shape[1]
    kind = getattr(args, "kind", "stoch_step")
    if kind == "stoch_step":
        model = StochStep(dim=dim, n_eps=args.n_eps, n_geo=n_geo, width=args.width, hidden=args.hidden, depth=args.depth,
                          max_step=args.max_step, n_slow=args.n_slow, tau_slow=args.tau_slow)
        model.sigma_inc.copy_(torch.as_tensor(np.asarray(d["pca"]["sigma_inc"], np.float32)))
        return model
    drift = dict(dt=args.drift_dt, cells=args.drift_cells, rhs_latent_dim=args.drift_width, rhs_num_blocks=args.drift_blocks,
                 rhs_num_heads=args.drift_heads, max_iters=args.drift_iters, tol=args.drift_tol,
                 linear_solver=args.drift_solver if args.drift_solver != "auto" else ("block" if dim > 64 else "dense"))
    if kind == "hnode_step":  # n_eps 0: the deterministic drift (pretrain with --det); n_eps > 0: option A, noise tokens in N_theta
        model = HNODEStep(dim=dim, n_geo=n_geo, n_eps=(0 if args.det else args.n_eps), drift=dict(drift, eps_init=args.drift_eps_init))
    elif kind == "hybrid_step":
        if args.n_slow:
            raise SystemExit("--kind hybrid_step: the slow channel is not wired through the hybrid step")
        model = HybridStep(dim=dim, n_eps=args.n_eps, n_geo=n_geo, drift=drift,
                           res=dict(width=args.width, hidden=args.hidden, depth=args.depth, max_step=args.max_step))
        model.res.sigma_inc.copy_(torch.as_tensor(np.asarray(d["pca"]["sigma_inc"], np.float32)))
    elif kind == "hnode_ou":  # -hnode-ae3 AE3-NOTE-hnode-ou: drift + learned AR(1) acceleration forcing (train with --drift-lr-mult 0)
        model = HNODEOUStep(dim=dim, n_geo=n_geo, drift=drift, init_a=args.ou_init_a, tau=args.ou_tau, amax=args.ou_amax, taumax=args.ou_taumax)
        acc = []  # sd_a: the one-step acceleration (s_{t+1} - 2 s_t + s_{t-1}) / dt^2 (drift time units) of the training frames
        for a, b in segments(d):
            if d["split"][a] == "train" and b - a >= 3:
                x = d["s"][a:b].astype(np.float64)
                keep = np.isin(np.asarray(d["stage"])[a + 1:b - 1], args.train_stages) if args.train_stages else slice(None)
                acc.append(((x[2:] - 2 * x[1:-1] + x[:-2]) / args.drift_dt ** 2)[keep])
        sd_a = np.concatenate(acc).std(0)
        model.sd_a.copy_(torch.as_tensor(sd_a, dtype=torch.float32))
        print(f"hnode_ou: sd_a from {sum(len(x) for x in acc)} training frames: median {np.median(sd_a):.3g} [{sd_a.min():.3g}, {sd_a.max():.3g}]; "
              f"a/sd_a {args.ou_init_a:g} (cap {args.ou_amax:g}), tau {args.ou_tau:g} frames (cap {args.ou_taumax:g})", flush=True)
    else:
        raise SystemExit(f"unknown --kind {kind}")
    if args.drift_ckpt:
        ck = torch.load(args.drift_ckpt, map_location="cpu", weights_only=False)
        if ck["kind"] not in ("hnode_step", "hybrid_step"):
            raise SystemExit(f"--drift-ckpt {args.drift_ckpt}: kind {ck['kind']} has no drift")
        src = {k[len("drift."):]: v for k, v in ck["state"].items() if k.startswith("drift.")}
        skipped = model.drift.load_pretrained(src)
        print(f"drift loaded from {args.drift_ckpt} (kind {ck['kind']}, epoch {ck.get('epoch')}, {sum(v.numel() for v in src.values()) / 1e6:.2f}M params)"
              + (f"; kept at initialisation (shape differs or absent): {skipped}" if skipped else ""), flush=True)
    if getattr(args, "res_ckpt", None):
        if kind != "hybrid_step":
            raise SystemExit("--res-ckpt applies to --kind hybrid_step")
        ck = torch.load(args.res_ckpt, map_location="cpu", weights_only=False)
        if ck["kind"] != "stoch_step":
            raise SystemExit(f"--res-ckpt {args.res_ckpt}: kind {ck['kind']} is not a stoch_step")
        model.res.load_state_dict(ck["state"])
        print(f"residual loaded from {args.res_ckpt} (epoch {ck.get('epoch')})", flush=True)
    return model


def param_groups(model, args):
    """AdamW parameter groups: the drift of an hnode_step / hybrid_step model at lr x --drift-lr-mult (0: frozen, left
    out of the optimizer with requires_grad False), everything else at lr; each group carries its lr_mult for the
    cosine schedule."""
    kind = getattr(args, "kind", "stoch_step")
    mult = float(getattr(args, "drift_lr_mult", 1.0))
    if kind == "stoch_step" or not hasattr(model, "drift"):
        return [dict(params=list(model.parameters()), lr_mult=1.0)]
    drift_ids = {id(p) for p in model.drift.parameters()}
    rest = [p for p in model.parameters() if id(p) not in drift_ids]
    groups = [dict(params=rest, lr_mult=1.0)] if rest else []
    if mult > 0:
        groups.append(dict(params=list(model.drift.parameters()), lr_mult=mult))
    else:
        for p in model.drift.parameters():
            p.requires_grad_(False)
    return groups


def curriculum_H(ep, H_max, off=False):
    if off:  # --no-curriculum: H_max from the first epoch (pretrained networks, hybrid arms with few epochs per link)
        return H_max
    return min(16 if ep < 5 else (64 if ep < 30 else max(128, H_max)), H_max)  # from epoch 30: H_max (128 by default)


# ----------------------------------------------------------------------------------------------- fit

class Prof:
    """-hnode-ae3 GPU-use plan step 1 (--profile-steps): CUDA / HIP events around named regions of the training step and the
    epoch-end evaluation (no synchronize inside the step; the events are resolved once at the end), and the unsynchronised wall time
    per step. Regions nest; the tag separates light / heavy steps and the evaluation."""

    def __init__(self, dev):
        self.ev, self.pend, self.wall = collections.defaultdict(list), collections.defaultdict(list), collections.defaultdict(list)
        self.tag, self.active, self.cuda = "", False, dev.type == "cuda"

    def start(self, name):
        if self.active and self.cuda:
            e = torch.cuda.Event(enable_timing=True)
            e.record()
            self.pend[name].append(e)

    def stop(self, name):
        if self.active and self.cuda and self.pend[name]:
            e = torch.cuda.Event(enable_timing=True)
            e.record()
            self.ev[(self.tag, name)].append((self.pend[name].pop(), e))

    def report(self):
        torch.cuda.synchronize()
        out = []
        for (tag, name), lst in sorted(self.ev.items()):
            ms = np.array([a.elapsed_time(b) for a, b in lst])
            out.append(f"  profile {tag:5s} {name:30s} n {len(ms):6d}  median {np.median(ms):10.2f} ms  mean {ms.mean():10.2f} ms  total {ms.sum() / 1000:8.2f} s")
        for tag, w in sorted(self.wall.items()):
            out.append(f"  profile {tag:5s} {'wall per step (unsynchronised)':30s} n {len(w):6d}  median {1000 * np.median(w):10.2f} ms  mean {1000 * np.mean(w):10.2f} ms")
        return out


def dist_setup(args):
    """-hnode-ae3 (user 2026-10-30, "use DDP ... all 8 GPUs"): one process per GPU under `srun -n8 --gpu-bind=closest`.
    Returns (rank, world, dev). world 1 (no srun step of several tasks) is the old single-GPU path, unchanged."""
    world = int(os.environ.get("SLURM_STEP_NUM_TASKS", 1))
    if world == 1 or args.cpu:
        return 0, 1, torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    import datetime
    import torch.distributed as dist
    rank, local = int(os.environ["SLURM_PROCID"]), int(os.environ.get("SLURM_LOCALID", 0))
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29511")
    dev = torch.device("cuda", 0 if torch.cuda.device_count() == 1 else local)  # --gpu-bind=closest: one visible GPU per rank
    torch.cuda.set_device(dev)
    dist.init_process_group("nccl", rank=rank, world_size=world, timeout=datetime.timedelta(minutes=60))  # long timeout: the epoch-end evaluation (run by every rank) and the saves sit between collectives
    if rank:
        sys.stdout = open(os.devnull, "w")  # rank 0 prints; errors still reach stderr
    print(f"DDP: {world} ranks (rank 0 on {os.uname().nodename}); --batch / --epoch-windows / --stat-batch / --trans-batch / "
          f"--phys-batch are per rank, so {world} x per step", flush=True)
    return rank, world, dev


def sync_grads(model, bad, lv, world, mean=True):
    """Average the gradients over the ranks that finished their batch (bad: this rank's solve was singular, it sends zeros).
    A parameter keeps grad None when no rank produced one (as AdamW sees it on one GPU). Returns (n_ok, mean loss).
    mean=False (--global-batch): each rank's loss is already weighted by its share of the global batch, so the gradients and
    the loss are summed, not averaged."""
    import torch.distributed as dist
    ps = [p for p in model.parameters() if p.requires_grad]
    dev = ps[0].device
    has = torch.tensor([0.0 if (bad or p.grad is None) else 1.0 for p in ps] + [0.0 if bad else 1.0, 0.0 if bad else lv], device=dev, dtype=torch.float64)
    flat = torch.cat([p.grad.reshape(-1) if (not bad and p.grad is not None) else torch.zeros(p.numel(), device=dev, dtype=p.dtype) for p in ps])
    dist.all_reduce(has)
    dist.all_reduce(flat)
    n_ok = int(round(float(has[-2])))
    if n_ok == 0:
        return 0, float("nan")
    k, div = 0, (n_ok if mean else 1)
    for p, h in zip(ps, has[:-2].tolist()):
        n = p.numel()
        p.grad = (flat[k : k + n] / div).view_as(p).clone() if h > 0 else None
        k += n
    return n_ok, float(has[-1]) / div


def fit(args):
    rank, world, dev = dist_setup(args)
    d, S, G, n_geo = build(args, dev)
    dim = S.shape[1]
    pca, dt = d["pca"], d["dt"]
    M = 1 if args.det else args.M
    eps_fn = zeros_eps if args.det else None
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    model = make_model(args, d, n_geo).to(dev)
    if world > 1:  # the same seed gives the same initial weights; broadcast anyway, then a noise stream of its own per rank
        for t_ in list(model.parameters()) + list(model.buffers()):
            dist.broadcast(t_.data, 0)
        torch.manual_seed(args.seed + 1000003 * (rank + 1))
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    groups = param_groups(model, args)
    opt = torch.optim.AdamW(groups, lr=args.lr, weight_decay=args.wd)
    n_par = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for g in groups for p in g["params"])
    if getattr(args, "kind", "stoch_step") != "stoch_step":
        print(f"--kind {args.kind}: drift {sum(p.numel() for p in model.drift.parameters()) / 1e6:.2f}M params at lr x {args.drift_lr_mult:g}"
              f"{' (frozen)' if args.drift_lr_mult <= 0 else ''}, {n_train / 1e6:.2f}M trainable of {n_par / 1e6:.2f}M; drift {model.drift.kwargs}", flush=True)

    ev = eval_sets(args, d, S)
    H_val = min(64, args.H_max)
    va = starts(d, ("val", "test"), H_val + 2)
    va = va[np.random.default_rng(1).permutation(len(va))[: args.val_windows]]
    st_starts = pick_starts(ev["one_pairs"], args.stats_starts)
    s_one = d["s"][d["one"]]
    tr_cache = {}
    stat_lags = [k for k in args.stat_lags if k < args.stat_steps - args.stat_burn]
    global TAU_LAG, GEO_JITTER, GEO_STD, PHYS_XI_TRAJ, LS_OFF, LS_SCOPE, LS_IN_S4
    LS_SCOPE = getattr(args, "ls_offset_terms", "all")
    if float(getattr(args, "ls_offset_sd", 0.0)) > 0:
        LS_OFF = torch.zeros(d["s"].shape[1])
        LS_OFF[int(pca["n_pc"]):] = torch.as_tensor(float(args.ls_offset_sd) / np.asarray(pca["sigma_l"], np.float32))
        print(f"--ls-offset-terms {LS_SCOPE}", flush=True)
        print(f"--ls-offset-sd {args.ls_offset_sd}: per-trajectory level offset, sd {LS_OFF[int(pca['n_pc']):].tolist()} in state units (sigma_l {np.round(np.asarray(pca['sigma_l']), 3).tolist()})", flush=True)
    TAU_LAG = int(args.stat_tau_lag) if args.stat_q_tau > 0 else 0
    PHYS_XI_TRAJ = bool(args.phys_xi_traj)
    GEO_JITTER = float(getattr(args, "geo_jitter", 0.0))
    if GEO_JITTER > 0 and G is not None:
        GEO_STD = torch.unique(G, dim=0).std(0).clamp_min(1e-6)  # over the distinct run vectors, not the frames
        print(f"geo jitter {GEO_JITTER} x cross-run sd {np.round(GEO_STD.cpu().numpy(), 3).tolist()}", flush=True)
    stat_tg = (stat_targets_per_run(d, S, stat_lags, args.stat_steps - args.stat_burn) if args.per_run_targets else stat_targets(d, S, stat_lags, args.stat_steps - args.stat_burn, args.data if (args.stat_q > 0 or args.stat_corr_q > 0 or args.stat_q_acf > 0) else None) if args.lambda_stat > 0 and not args.det else None)
    if stat_tg is not None and stat_tg.get("per_run"):
        print(f"per-run targets: {len(stat_tg['run_row'])} runs, truths {sum(v is not None for v in stat_tg['truths'].values())}, proxy R2 per run {stat_tg['q_r2']}", flush=True)
    elif stat_tg is not None and "q_W" in stat_tg:
        print(f"flux proxy: ridge s -> Q on {stat_tg['q_n']} train frames, R2 {stat_tg['q_r2']}, window std target {[round(float(v), 3) for v in stat_tg['q_std_win']]} vs pooled {[round(float(v), 3) for v in stat_tg['q_std']]}", flush=True)
    st4_mask = np.asarray(d["stage"]) == 4
    stat_starts_all = starts(d, ("train",), 2, mask=st4_mask if args.stat_stage4_only else None) if stat_tg is not None else None
    early_starts = None
    if stat_tg is not None and args.stat_early_batch > 0:  # -hnode-ae3 step-5 fix (user 2026-10-30): the stage-4 level after saturation from
        stg_, run_ = np.asarray(d["stage"]), np.asarray(d["run"])  # stage 1-3 starts (the rolls kept a memory of their start)
        first4 = {}
        for i in np.flatnonzero(stg_ == 4)[::-1]:
            first4[run_[i]] = i
        cand = starts(d, ("train",), 2, mask=np.isin(stg_, (1, 2, 3)))
        lead = np.asarray([first4.get(run_[i], -1) - i for i in cand])
        keep = (lead > 0) & (lead <= args.stat_early_lead) & np.isin(run_[cand], np.unique(run_[stat_starts_all]))
        early_starts = cand[keep]
        if len(early_starts) == 0 or args.stat_early_burn >= args.stat_steps:
            raise SystemExit("--stat-early-batch: no stage 1-3 train starts within --stat-early-lead of stage 4, or burn >= --stat-steps")
        print(f"early level term: {len(early_starts)} stage 1-3 starts in {len(np.unique(run_[early_starts]))} runs, <= {args.stat_early_lead} steps before "
              f"stage 4 (median {int(np.median(lead[keep]))}); {args.stat_early_batch} x {args.stat_members} rolls of {args.stat_steps} steps, "
              f"burn {args.stat_early_burn}, every {args.stat_every}, weight {args.lambda_stat_early}; the stage-4 terms of --lambda-stat", flush=True)
    trans_starts = None
    if args.trans_H > 0:  # STAGES-PLAN: long-window proper scores from starts inside stages 2-3 (the transient term)
        tr_st = [k for k in (1, 2, 3) if k in args.train_stages]  # stages 1-4 (2026-10-15): stage-1 starts admitted when stage 1 is trained
        trans_starts = starts(d, ("train",), args.trans_H + 2, mask=np.isin(np.asarray(d["stage"]), tr_st))
        print(f"transient term: {len(trans_starts)} starts in stages {tr_st}, H {args.trans_H}, M {args.trans_members}, every {args.trans_every} batches, weight {args.lambda_trans}", flush=True)
        if len(trans_starts) == 0:
            raise SystemExit(f"--trans-H: no train windows inside stages {tr_st}")
    stat_starts_one = stat_starts_all[d["one"][stat_starts_all]] if (stat_tg is not None and args.all_runs and args.stat_one_frac > 0) else None  # --stat-one-frac
    if stat_starts_one is not None and args.stat_over_match:  # --stat-over-match: oversample the runs whose path holds the string instead of run ONE
        sel = [r for r, pth in d["run_paths"].items() if args.stat_over_match in pth]
        stat_starts_one = stat_starts_all[np.isin(np.asarray(d["run"])[stat_starts_all], sel)]
        print(f"--stat-over-match {args.stat_over_match}: fraction {args.stat_one_frac} of every stat / decoded-flux batch from {len(stat_starts_one)} starts of "
              f"{len(np.unique(np.asarray(d['run'])[stat_starts_one]))} runs (instead of run ONE)", flush=True)
        if len(stat_starts_one) == 0:
            raise SystemExit("--stat-over-match: no train start matches")
    trans_starts_one = None
    if trans_starts is not None and args.all_runs and args.trans_one_frac > 0:  # --trans-one-frac: the transient batch drawn (in part) from run ONE's starts
        trans_starts_one = trans_starts[d["one"][trans_starts]]
        print(f"transient term: {len(trans_starts_one)} of the starts are run ONE's; fraction {args.trans_one_frac} of every transient batch drawn from them", flush=True)
        if len(trans_starts_one) == 0:
            raise SystemExit("--trans-one-frac: run ONE has no train windows inside stages 2-3")
    stat_w = None
    if stat_tg is not None and args.stat_ls_weight != 1.0:  # extra weight on the log-scale (amplitude) dims, mean weight 1
        stat_w = torch.ones(dim, device=dev)
        stat_w[pca["n_pc"]:] = float(args.stat_ls_weight)
        stat_w = stat_w / stat_w.mean()
    trend_win = int(round(200.0 / dt))  # frames of the first / last window of the pooled amplitude drift term (--stat-trend-ls)
    stat_wm = None
    if stat_tg is not None and args.stat_ls_mean != 1.0:  # mean-matching weight of the log-scale dims (0: the decoded flux sets the amplitude)
        stat_wm = torch.ones(dim, device=dev)
        stat_wm[pca["n_pc"]:] = float(args.stat_ls_mean)

    ph = phys_setup(args, d, pca, dev)  # None without --phys-dec
    if ph is not None and ph.get("runs"):  # per-run decoded-flux term: starts of every run that has targets and operators
        phys_mask = np.isin(d["run"], list(ph["runs"].keys())) & (st4_mask if args.stat_stage4_only else True)
        phys_starts_all = starts(d, ("train",), 2, mask=phys_mask)
    else:
        phys_starts_all = starts(d, ("train",), 2, mask=np.asarray(d["one"]) & (st4_mask if args.stat_stage4_only else True)) if ph is not None else None  # ONE only
    dec_starts = pick_starts(ev["one_pairs"], args.phys_eval_starts) if ph is not None else None
    use_phys = ph is not None and args.lambda_phys > 0
    if ph is not None and (len(phys_starts_all) == 0 or len(dec_starts) == 0):
        raise SystemExit("--phys-dec: no ONE train starts / val-test starts for the decoded-flux term")
    m2_all = None
    if args.trans_growth > 0:  # -hnode-ae3 growth term on the transient windows
        if trans_starts is None:
            raise SystemExit("--trans-growth needs --trans-H")
        stg_ = np.asarray(d["stage"])
        m2_all = torch.as_tensor(stg_ == 2, device=dev)
        g_col = dim - int(pca["nsp"])  # the ion log scale (species 0)
        sl = []  # per-run truth slope over its stage-2 train frames, for the floor s0
        run_ = np.asarray(d["run"])
        for r in np.unique(run_[stg_ == 2]):
            ix = np.where((run_ == r) & (stg_ == 2) & (np.asarray(d["split"]) == "train"))[0]
            if len(ix) >= args.trans_growth_min:
                sl.append(abs(np.polyfit(np.arange(len(ix)), S[torch.as_tensor(ix, device=dev), g_col].cpu().numpy(), 1)[0]))
        g_s0 = 0.1 * float(np.median(sl)) if sl else 1e-3
        nw = int((m2_all[torch.as_tensor(trans_starts, device=dev)[:, None] + 2 + torch.arange(args.trans_H, device=dev)].sum(1) >= args.trans_growth_min).sum())
        print(f"growth term: slope of state column {g_col} (ion log scale) over the stage-2 target frames of each transient window "
              f"(>= {args.trans_growth_min} frames: {nw} of {len(trans_starts)} starts), |rel. error| with floor {g_s0:.2e} per step "
              f"(0.1 x the median train-run slope of {len(sl)} runs), weight {args.trans_growth}", flush=True)
    Qf_trans = None
    if args.trans_phys > 0:  # STAGES-PLAN: the transient term on the decoded flux
        if trans_starts is None or ph is None or not ph.get("runs"):
            raise SystemExit("--trans-phys needs --trans-H, --phys-dec and --per-run-targets (per-run geometry, operators and truths)")
        Qf_trans = trans_phys_setup(d, ph, dev)
        print(f"flux-space transient term: {args.trans_phys} decoded steps per window x {args.trans_members} members, weight {args.lambda_trans_phys}, floor {args.trans_phys_floor} x the run's stage-4 mean", flush=True)
    n_phys = 0

    sp_cache = {}

    def stage_pools(H):
        """--stage-mix: the train window starts of length H split by the stage of the first predicted frame (start + 1);
        with --all-runs, (ONE's pools, the other runs' pools), so the batch keeps --one-frac from ONE as without the mix."""
        if H not in sp_cache:
            tr = starts(d, ("train",), H + 2)
            sg = np.asarray(d["stage"])[np.minimum(tr + 1, len(d["stage"]) - 1)]
            o = np.asarray(d["one_train"])[tr] if args.all_runs else np.zeros(len(tr), bool)
            sp_cache[H] = ([tr[(sg == k) & o] for k in (1, 2, 3, 4)], [tr[(sg == k) & ~o] for k in (1, 2, 3, 4)])
            print(f"--stage-mix {args.stage_mix} at H {H}: train starts per stage, ONE {[len(x) for x in sp_cache[H][0]]}, "
                  f"other runs {[len(x) for x in sp_cache[H][1]]}", flush=True)
        return sp_cache[H]

    def mix_draw(pools, n):
        w = np.asarray(args.stage_mix, np.float64) * np.asarray([len(p) > 0 for p in pools])
        k = rng.multinomial(n, w / w.sum())
        return np.concatenate([rng.choice(p, m) for p, m in zip(pools, k) if m > 0])

    def train_starts(H):
        if H not in tr_cache:
            tr = starts(d, ("train",), H + 2, mask=np.isin(np.asarray(d["stage"]), args.train_stages))  # STAGES-PLAN --train-stages
            tr_cache[H] = (tr[d["one_train"][tr]], tr[~d["one_train"][tr]]) if args.all_runs else (tr, tr[:0])
        return tr_cache[H]

    print(f"{args.data}: {len(d['s'])} frames, {len(np.unique(d['run']))} run(s), ONE = run {d['one_run']} "
          f"({int(d['one'].sum())} frames), state {dim} ({pca['n_pc']} PCs + "
          f"{pca['nsp']} log-scale), geo {n_geo}, dt {dt:g}; model {n_par / 1e6:.2f}M params, M {M}, B {args.batch}, "
          f"{'det MSE' if args.det else f'fCRPS + {args.lambda_es:g} fES + {args.lambda_t:g} temporal'}"
          f"{f' + {args.lambda_stat:g} stat ({args.stat_steps} steps, burn {args.stat_burn}, {args.stat_batch} x {args.stat_members}, every {args.stat_every}, tbptt {args.stat_tbptt}, trend {args.stat_trend:g} / ls {args.stat_trend_ls:g}, spread {args.stat_spread:g}, decorr {args.stat_decorr:g}, corr {args.stat_corr:g}, lags {stat_lags}, per-trajectory std target from {stat_tg["n_win"]} truth windows of {stat_tg["win"]} frames: {[round(float(x), 2) for x in stat_tg["std_win"].reshape(-1, stat_tg["std_win"].shape[-1])[0][:4]]}... vs pooled {[round(float(x), 2) for x in stat_tg["std"].reshape(-1, stat_tg["std"].shape[-1])[0][:4]]})' if args.lambda_stat > 0 and not args.det else ''}; "
          f"train windows H=16/64/128: {[len(np.concatenate(train_starts(h))) for h in (16, 64, 128) if h <= args.H_max]}; "
          f"{len(va)} val windows (H {H_val}); skill {len(ev['skill_starts'])} starts x {ev['skill_leads']} leads; "
          f"stats {len(st_starts)} ONE starts x {args.stats_members} x {args.stats_steps} steps"
          f"{f'; phys term {args.lambda_phys:g} x L_phys ({args.phys_batch} ONE starts x {args.phys_members} members x {args.stat_steps} steps, {args.phys_steps} decodes each after {args.stat_burn}, every {args.phys_every}, chunks of {args.phys_chunk}, tbptt {args.phys_tbptt}, grad-rel {args.phys_grad_rel:g})' if use_phys else ''}"
          f"{f'; decQ eval {len(dec_starts)} ONE starts x {args.phys_eval_members} x {args.phys_eval_steps} steps, {args.phys_eval_decodes} decodes each' if ph is not None else ''}", flush=True)

    best = dict(val=float("inf"), stats=float("inf"))
    best_reset = False  # --reset-best acts once per out directory: the later chain links keep this directory's best
    ep0 = 0
    last = os.path.join(args.out, "last.pt")
    if os.path.exists(last):
        ck = torch.load(last, map_location="cpu", weights_only=False)
        if getattr(args, "gamma_input", None) and int(ck["model"].get("n_geo", 0)) == n_geo - 1:  # option 2 from a no-gamma checkpoint
            insert_geo_column(ck, dim)
            print(f"{last}: input layer widened by the gamma column (zero weights), geo {n_geo - 1} -> {n_geo}", flush=True)
        model.load_state_dict(ck.get("raw_state", ck["state"]))
        ema.load_state_dict(ck["state"])
        if "opt" in ck:
            if len(ck["opt"]["param_groups"]) == len(opt.param_groups):
                mults = [g.get("lr_mult", 1.0) for g in opt.param_groups]
                opt.load_state_dict(ck["opt"])
                for g, m_ in zip(opt.param_groups, mults):  # the multipliers are this run's, not the checkpoint's
                    g["lr_mult"] = m_
            else:
                print(f"optimizer state not resumed: {len(ck['opt']['param_groups'])} parameter groups in {last}, {len(opt.param_groups)} now (--drift-lr-mult changed?)", flush=True)
        best_reset = bool(ck.get("best_reset", False))
        if args.reset_best and not best_reset:  # a copied checkpoint, or the score definition changed
            best_reset = True
        else:
            best = ck.get("best", best)
        ep0 = ck["epoch"] + 1
        print(f"resumed from {last} at epoch {ep0} (best val {best['val']:.4f}, stats {best['stats']:.3f})", flush=True)

    if world > 1:  # every rank starts from rank 0's weights; then each rank draws its own noise
        import torch.distributed as dist
        for m_ in (model, ema):
            for t_ in m_.state_dict().values():
                dist.broadcast(t_, 0)
        if rank and not args.global_batch:
            torch.manual_seed(args.seed + 7919 * rank)

    # --global-batch (-hnode-ae3, user 2026-11-01): every rank draws the whole global batch of each term from one shared stream
    # (windows from rng, noise from a per-call generator seeded by (seed, epoch, step, term)), keeps its slice [a, b), and weights
    # its loss by its share; the gradients are summed. World 1 runs the same path, so 1 and 8 GPUs see the same samples and noise.
    GB = bool(args.global_batch)
    if GB:
        if getattr(args, "kind", "stoch_step") != "stoch_step" or use_phys or args.trans_phys > 0 or GEO_JITTER > 0:
            raise SystemExit("--global-batch: stoch_step only, without --phys-dec terms or --geo-jitter")

    TP = bool(args.term_parallel)
    if TP and (not GB or world < 4):
        raise SystemExit("--term-parallel needs --global-batch and at least 4 ranks")
    ES = bool(args.eval_shard) and world > 1
    if ES and not args.det:
        raise SystemExit("--eval-shard: --det arms only (a stochastic arm's evaluation noise stream would change)")
    tp_heavy = [False]  # this step runs the long terms (set at each step from the every-schedules, the same on every rank)

    def tp_group(term):
        """--term-parallel (-hnode-ae3 GPU-use plan step 3): on a heavy step the first world/4 ranks take the short windows and the
        transient term, the rest split into a stage-4 stat group and an early-start group; a light step (short windows only) uses
        every rank. Within a group the term's items are sliced as under --global-batch."""
        if not tp_heavy[0]:
            return list(range(world))
        q = max(1, world // 4)
        h = q + (world - q) // 2
        return {"short": list(range(q)), "trans": list(range(q)), "stat": list(range(q, h)), "early": list(range(h, world))}[term]

    def part(n, term=None):  # this rank's items [a, b) of a global draw of n (term: its group under --term-parallel)
        if TP and term is not None:
            grp = tp_group(term)
            if rank not in grp:
                return 0, 0
            i, k = grp.index(rank), len(grp)
            return n * i // k, n * (i + 1) // k
        return n * rank // world, n * (rank + 1) // world

    def part_e(n):  # --eval-shard: this rank's evaluation items
        return n * rank // world, n * (rank + 1) // world

    def gnoise(tag, n, a, b):
        if args.det:
            return eps_fn
        g_ = torch.Generator(device=dev)
        g_.manual_seed((args.seed * 1000003 + ep * 10007 + step * 31 + tag) % (2 ** 62))

        def f(k, shape):
            m_ = shape[0] // (b - a)
            return torch.randn(n * m_, shape[1], generator=g_, device=dev)[a * m_ : b * m_]
        return f

    prof = Prof(dev)
    if args.profile_steps and getattr(args, "kind", "stoch_step") in ("hnode_step", "hybrid_step", "hnode_ou"):
        from stellargx.gx_vit import HybridNODESolver  # time the solver's parts by wrapping its methods in this process (its code is read-only)
        for nm_ in ("_timestep", "_compute_J_and_residual", "_solve", "_dense_solve"):
            def wrap_(f_, n_=nm_):
                def w_(self_, *a_, **k_):
                    prof.start("solver" + n_)
                    try:
                        return f_(self_, *a_, **k_)
                    finally:
                        prof.stop("solver" + n_)
                return w_
            setattr(HybridNODESolver, nm_, wrap_(getattr(HybridNODESolver, nm_)))

    def stat_part(st_g, burn, tag, *rest):  # tag 2: stage-4 stat term, 3: early-start term
        """stat_loss on this rank's slice of the global starts st_g under --global-batch (weighted by its share of the global
        batch's distinct runs, as stat_loss averages over runs), else on all of st_g. Level offsets under --ls-offset-terms
        stage4: on for tag 2 only."""
        global LS_IN_S4
        LS_IN_S4 = tag == 2
        try:
            return _stat_part(st_g, burn, tag, *rest)
        finally:
            LS_IN_S4 = False

    def _stat_part(st_g, burn, tag, *rest):
        if not GB:
            return stat_loss(model, S, G, st_g, args.stat_steps, args.stat_members, burn, stat_tg, eps_fn, *rest)
        a, b = part(len(st_g), {2: "stat", 3: "early"}[tag])
        if b == a:
            return 0.0, {}
        runs_ = np.asarray(d["run"])
        l_, t_ = stat_loss(model, S, G, st_g[a:b], args.stat_steps, args.stat_members, burn, stat_tg, gnoise(tag, len(st_g), a, b), *rest)
        return l_ * (len(np.unique(runs_[st_g[a:b]])) / len(np.unique(runs_[st_g]))), t_

    def save(path, ep, metrics, with_opt=False):
        if rank:
            return
        extra = dict(best=best, best_reset=best_reset, metrics=metrics, raw_state=model.state_dict())
        if with_opt:
            extra["opt"] = opt.state_dict()
        save_latent_model(path, ema, getattr(args, "kind", "stoch_step"), pca, epoch=ep, args=vars(args), **extra)

    gen = torch.Generator(device=dev)
    gen_dec = torch.Generator(device=dev)
    dumps = []
    log = open(os.path.join(args.out, "log.txt") if rank == 0 else os.devnull, "a")
    t0 = time.time()
    ep_time = 0.0
    step = 0
    ep_end = args.epochs if args.stop_epoch < 0 else min(args.epochs, args.stop_epoch + 1)  # --stop-epoch: the cosine stays over --epochs
    if ep0 >= ep_end:
        print(f"nothing to do: resumed at epoch {ep0}, end {ep_end} (--epochs {args.epochs}, --stop-epoch {args.stop_epoch})", flush=True)
    for ep in range(ep0, ep_end):
        te = time.time()
        H = curriculum_H(ep, args.H_max, getattr(args, "no_curriculum", False))
        lr = args.lr * 0.5 * (1 + math.cos(math.pi * ep / max(args.epochs, 1)))
        for g in opt.param_groups:
            g["lr"] = lr * g.get("lr_mult", 1.0)
        tr_one, tr_oth = train_starts(H)
        if len(tr_one) + len(tr_oth) == 0:
            raise SystemExit(f"no train windows of H = {H}")
        rng = np.random.default_rng(1000 + ep) if rank == 0 else np.random.default_rng([1000 + ep, rank])  # rank 0: the 1-GPU stream
        if args.seed and args.seed_windows:  # --seed-windows: --seed != 0 also changes the windows (seed 0 keeps the default stream)
            rng = np.random.default_rng([1000 + ep, rank, args.seed])
        if GB:  # one stream for every rank (and for world 1 under --global-batch)
            rng = np.random.default_rng([1000 + ep, args.seed])
        n_batches = 0 if args.eval_only else max(1, args.epoch_windows // args.batch)
        model.train()
        tl, terms, bt = [], {}, []
        # -ae2 2026-10-25: a batch whose HNODE solve is singular (dfxs4 H-a0) is skipped; more than 5% of an epoch's batches aborts

        def skip_batch(e):
            nonlocal_skip[0] += 1
            print(f"  epoch {ep}: batch skipped on a singular solve ({e}); {nonlocal_skip[0]} this epoch", flush=True)
            if nonlocal_skip[0] > max(1, n_batches // 20):
                raise SystemExit(f"epoch {ep}: {nonlocal_skip[0]} of {n_batches} batches hit a singular solve")
            opt.zero_grad(set_to_none=True)
        nonlocal_skip = [0]
        for _ in range(n_batches):
            if args.profile_steps:  # --profile-steps: record steps [warmup, warmup + n), then evaluate once and stop
                if step >= args.profile_warmup + args.profile_steps:
                    break
                prof.active = step >= args.profile_warmup
            if args.stage_mix:  # HNODE-STAGES-PLAN decision 7: window starts drawn per stage of the first predicted frame
                p1, p0 = stage_pools(H)
                n1 = int(round(args.batch * args.one_frac)) if (args.all_runs and sum(map(len, p1)) and sum(map(len, p0))) else 0
                st = np.concatenate([mix_draw(p1, n1)] * (n1 > 0) + [mix_draw(p0 if n1 else [np.concatenate(x) for x in zip(p1, p0)], args.batch - n1)])
            elif args.all_runs and len(tr_oth) and len(tr_one):
                n1 = int(round(args.batch * args.one_frac))
                st = np.concatenate([rng.choice(tr_one, n1), rng.choice(tr_oth, args.batch - n1)])
            else:
                st = rng.choice(np.concatenate([tr_one, tr_oth]), args.batch)
            tb = time.time()
            prof.tag = "heavy" if ((trans_starts is not None and len(tl) % args.trans_every == 0)
                                   or (stat_tg is not None and len(tl) % args.stat_every == 0)) else "light"
            tp_heavy[0] = prof.tag == "heavy"
            prof.start("step")
            prof.start("short")
            bad = False  # DDP: this rank's solve was singular; it still joins the gradient average (with zeros)
            try:
                if GB:
                    a, b = part(len(st), "short")
                    if b > a:
                        loss, tm = rollout_loss(model, S, G, st[a:b], H, M, args.det, args.lambda_es, args.lambda_t, gnoise(0, len(st), a, b))
                        loss = loss * ((b - a) / len(st))
                    else:  # --term-parallel: this rank computes other terms this step
                        loss, tm = torch.zeros((), device=dev), {}
                else:
                    loss, tm = rollout_loss(model, S, G, st, H, M, args.det, args.lambda_es, args.lambda_t, eps_fn)
            except torch.linalg.LinAlgError as e:
                if world == 1:
                    skip_batch(e)
                    continue
                bad, tm, bad_e = True, {}, e
            prof.stop("short")
            if not bad and trans_starts is not None and (len(tl) % args.trans_every == 0):
                prof.start("trans")
                st_tr = rng.choice(trans_starts, args.trans_batch)
                if trans_starts_one is not None:
                    n1 = int(round(args.trans_batch * args.trans_one_frac))
                    st_tr = np.concatenate([rng.choice(trans_starts_one, n1), rng.choice(trans_starts, args.trans_batch - n1)])
                if Qf_trans is not None:
                    l_tr, tmt, traj_tr = rollout_loss(model, S, G, st_tr, args.trans_H, args.trans_members, args.det, args.lambda_es, args.lambda_t, eps_fn, return_traj=True)
                    l_tp, n_tp = trans_phys_loss(traj_tr, st_tr, args.trans_phys, ph, Qf_trans, d["run"], args.trans_phys_floor)
                    loss = loss + args.lambda_trans_phys * l_tp
                    tmt["phys"] = l_tp.item()
                elif GB:
                    a, b = part(len(st_tr), "trans")
                    l_tr, tmt = 0.0, {}
                    if b > a:
                        l_tr, tmt, traj_tr = rollout_loss(model, S, G, st_tr[a:b], args.trans_H, args.trans_members, args.det, args.lambda_es, args.lambda_t, gnoise(1, len(st_tr), a, b), return_traj=True)
                        l_tr = l_tr * ((b - a) / len(st_tr))
                        if m2_all is not None:
                            ixg = torch.as_tensor(st_tr, device=dev)[:, None] + 2 + torch.arange(args.trans_H, device=dev)
                            okg = m2_all[ixg].sum(1) >= args.trans_growth_min  # windows of the global batch the growth term counts
                            l_g, g_ratio = growth_loss(traj_tr, S[ixg[a:b]], m2_all[ixg[a:b]], args.trans_growth_min, g_col, g_s0)
                            if l_g is not None:
                                loss = loss + args.trans_growth * l_g * (float(okg[a:b].sum()) / float(okg.sum()))
                                tmt.update(growth=l_g.item(), gratio=g_ratio)
                elif m2_all is not None:
                    l_tr, tmt, traj_tr = rollout_loss(model, S, G, st_tr, args.trans_H, args.trans_members, args.det, args.lambda_es, args.lambda_t, eps_fn, return_traj=True)
                    ix_ = torch.as_tensor(st_tr, device=dev)[:, None] + 2 + torch.arange(args.trans_H, device=dev)
                    l_g, g_ratio = growth_loss(traj_tr, S[ix_], m2_all[ix_], args.trans_growth_min, g_col, g_s0)
                    if l_g is not None:
                        loss = loss + args.trans_growth * l_g
                        tmt.update(growth=l_g.item(), gratio=g_ratio)
                else:
                    l_tr, tmt = rollout_loss(model, S, G, st_tr, args.trans_H, args.trans_members, args.det, args.lambda_es, args.lambda_t, eps_fn)
                loss = loss + args.lambda_trans * l_tr
                tm.update({"trans_" + k: v * args.trans_every for k, v in tmt.items()})
                prof.stop("trans")
            if not bad and stat_tg is not None and (len(tl) % args.stat_every == 0):
                prof.start("stat")
                st_stat = rng.choice(stat_starts_all, args.stat_batch)
                if stat_starts_one is not None and len(stat_starts_one):  # oversample run ONE's starts in the long-rollout batch
                    n1 = int(round(args.stat_batch * args.stat_one_frac))
                    st_stat = np.concatenate([rng.choice(stat_starts_one, n1), rng.choice(stat_starts_all, args.stat_batch - n1)])
                ls_, tms = stat_part(st_stat, args.stat_burn, 2,
                                     stat_w, args.stat_trend, args.stat_q, stat_wm,
                                     args.stat_tbptt, args.stat_trend_ls, dim - pca["n_pc"], trend_win, args.stat_spread,
                                     args.stat_decorr, args.stat_corr, args.stat_w_acf, args.stat_corr_q, args.stat_q_acf,
                                     d["run"], args.stat_q_tau, args.stat_tau_lag, args.stat_w_std, args.stat_w_acf_term,
                                     args.stat_q_std, args.stat_late)
                loss = loss + args.lambda_stat * ls_
                tm.update({k: v * args.stat_every for k, v in tms.items()})  # epoch average over the batches it ran on
                prof.stop("stat")
                if early_starts is not None:  # the same mean-only terms on rolls from stage 1-3 starts, after --stat-early-burn steps
                    prof.start("early")
                    le_, tme = stat_part(rng.choice(early_starts, args.stat_early_batch), args.stat_early_burn, 3,
                                         stat_w, args.stat_trend, args.stat_q, stat_wm,
                                         args.stat_tbptt, args.stat_trend_ls, dim - pca["n_pc"], trend_win, args.stat_spread,
                                         args.stat_decorr, args.stat_corr, args.stat_w_acf, args.stat_corr_q, args.stat_q_acf,
                                         d["run"], args.stat_q_tau, args.stat_tau_lag, args.stat_w_std, args.stat_w_acf_term,
                                         args.stat_q_std, args.stat_late)
                    loss = loss + args.lambda_stat_early * le_
                    tm.update({"early_" + k: v * args.stat_every for k, v in tme.items()})
                    prof.stop("early")
            gq, lp = None, None
            sep = use_phys and args.phys_grad_rel > 0  # the phys term gets its own backward and a capped gradient norm
            if not bad and use_phys and (len(tl) % args.phys_every == 0):
                tp = time.time()
                st_phys = rng.choice(phys_starts_all, args.phys_batch)
                if stat_starts_one is not None and ph.get("runs") and len(stat_starts_one):  # the same oversampling for the decoded-flux batch
                    n1 = int(round(args.phys_batch * args.stat_one_frac))
                    st_phys = np.concatenate([rng.choice(stat_starts_one, n1), rng.choice(phys_starts_all, args.phys_batch - n1)])
                LS_IN_S4 = True  # the decoded-flux term rolls from stage-4 starts (--ls-offset-terms stage4)
                try:
                    lp, tmp, info = phys_loss(model, S, G, st_phys, args.stat_steps,
                                              args.phys_members, args.stat_burn, args.phys_steps, ph, eps_fn, args.phys_tbptt, d["run"])
                finally:
                    LS_IN_S4 = False
                if n_phys == 0 and not sep and hasattr(model, "out"):  # once: the gradient the phys term alone sends to the last layer (before the joint backward)
                    gq = torch.autograd.grad(args.lambda_phys * lp, model.out.weight, retain_graph=True)[0]
                if not sep:
                    loss = loss + args.lambda_phys * lp
                tm.update({k: v * args.phys_every for k, v in tmp.items()})
                n_phys += 1
            opt.zero_grad(set_to_none=True)
            try:
                if not bad and (loss.requires_grad or not TP):  # --term-parallel: a rank may hold no term on a step
                    prof.start("backward")
                    loss.backward()
                    prof.stop("backward")
            except torch.linalg.LinAlgError as e:
                if world == 1:
                    skip_batch(e)
                    continue
                bad, bad_e = True, e
                opt.zero_grad(set_to_none=True)
            lv = float("nan") if bad else loss.item()
            if lp is not None and sep:
                # per-term gradient scaling: g = g_other + min(1, rel |g_other| / |g_phys|) g_phys
                g_other = [None if p.grad is None else p.grad.detach().clone() for p in model.parameters()]
                n_other = math.sqrt(sum(float(g.double().square().sum()) for g in g_other if g is not None))  # float64: the full-BPTT norms overflow float32
                opt.zero_grad(set_to_none=True)
                (args.lambda_phys * lp).backward()
                n_ph = math.sqrt(sum(float(p.grad.double().square().sum()) for p in model.parameters() if p.grad is not None))
                sc = min(1.0, args.phys_grad_rel * n_other / (n_ph + 1e-30))
                for p, g in zip(model.parameters(), g_other):
                    if p.grad is not None:
                        p.grad.mul_(sc)
                        if g is not None:
                            p.grad.add_(g)
                    elif g is not None:
                        p.grad = g
                tm["phys_gscale"] = sc * args.phys_every
                lv += args.lambda_phys * lp.item()
                if n_phys == 1:
                    Qd = info["Q"]
                    print(f"  phys batch 1: L_phys {lp.item():.4f} (mean term {fmt(info['mean_term'], 3)}, std term {fmt(info['std_term'], 3)}); "
                          f"decoded Q mean {fmt(Qd.mean((0, 1, 2)))} (target {fmt(ph['Q_mean'])}), per-trajectory std {fmt(Qd.std(2).mean((0, 1)), 3)} "
                          f"(target {fmt(ph['Q_std_win'], 3)}); {info['n_decodes']} decodes in {info['t_decode']:.1f} s forward, "
                          f"batch {time.time() - tp:.1f} s with both backwards; |grad| over all parameters: phys term {n_ph:.3e} "
                          f"(tbptt {args.phys_tbptt}), other terms {n_other:.3e}, phys scale {sc:.3e}"
                          + (f"; max_memory_allocated {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB" if dev.type == "cuda" else ""), flush=True)
            if world > 1:
                prof.start("allreduce")
                n_ok, lv = sync_grads(model, bad, lv, world, mean=not GB)
                prof.stop("allreduce")
                if n_ok == 0:  # singular on every rank: skipped everywhere, so the counters stay in step
                    skip_batch(bad_e if bad else "every rank")
                    continue
                if bad:
                    print(f"  epoch {ep}: rank {rank} singular solve ({bad_e}); step from {n_ok} of {world} ranks", file=sys.stderr, flush=True)
            if gq is not None:
                Qd = info["Q"]
                print(f"  phys batch 1: L_phys {lp.item():.4f} (mean term {fmt(info['mean_term'], 3)}, std term {fmt(info['std_term'], 3)}); "
                      f"decoded Q mean {fmt(Qd.mean((0, 1, 2)))} (target {fmt(ph['Q_mean'])}), per-trajectory std {fmt(Qd.std(2).mean((0, 1)), 3)} "
                      f"(target {fmt(ph['Q_std_win'], 3)}); {info['n_decodes']} decodes in {info['t_decode']:.1f} s forward "
                      f"({info['t_decode'] / info['n_decodes']:.2f} s each), batch {time.time() - tp:.1f} s with backward; "
                      f"|grad out.weight| from the phys term {gq.norm().item():.3e} (finite {bool(torch.isfinite(gq).all())}), "
                      f"total {model.out.weight.grad.norm().item():.3e}"
                      + (f"; max_memory_allocated {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB" if dev.type == "cuda" else ""), flush=True)
            if args.grad_dump:  # verification: each of the first --dump-steps steps' synced gradient, loss and post-update parameters
                dump_cur = dict(grad=torch.cat([p.grad.reshape(-1) if p.grad is not None else torch.zeros(p.numel(), device=dev)
                                                for p in model.parameters()]).double().cpu(), loss=lv, st=st, heavy=tp_heavy[0])
            prof.start("clip_opt_ema")
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            opt.step()
            if hasattr(model, "clamp_"):
                model.clamp_()
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(args.ema).add_(pm.detach(), alpha=1 - args.ema)
            prof.stop("clip_opt_ema")
            prof.stop("step")
            if args.grad_dump:
                dump_cur["param"] = torch.cat([p.detach().reshape(-1) for p in model.parameters()]).double().cpu()
                dumps.append(dump_cur)
                if rank == 0:
                    print(f"grad dump step {len(dumps)} ({'heavy' if dump_cur['heavy'] else 'light'}): loss {lv:.8f}, |grad| "
                          f"{float(dump_cur['grad'].norm()):.8e}, |param| {float(dump_cur['param'].norm()):.10e}", flush=True)
                if len(dumps) >= args.dump_steps:
                    if rank == 0:
                        torch.save(dict(steps=dumps, world=world), args.grad_dump)
                        print(f"grad dump: {args.grad_dump} (world {world}, {len(dumps)} steps)", flush=True)
                    if world > 1:
                        import torch.distributed as dist
                        dist.barrier()
                        dist.destroy_process_group()
                    return
            if prof.active:
                prof.wall[prof.tag].append(time.time() - tb)
            bt.append(time.time() - tb)
            tl.append(lv)
            for k, v in tm.items():
                terms[k] = terms.get(k, 0.0) + v / n_batches
            step += 1
            if step <= 20 and dev.type == "cuda":
                print(f"  step {step} H {H} loss {lv:.4f} {time.time() - tb:.2f} s "
                      f"max_memory_allocated {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)
        t_train = time.time() - te
        prof.active, prof.tag = bool(args.profile_steps), "eval"
        prof.start("eval_total")
        # ---- evaluation with the EMA weights
        ema.eval()
        if rank:
            stop = torch.zeros(1, device=dev)
            dist.broadcast(stop, 0)
            if stop.item():
                break
            continue
        with torch.no_grad():
            prof.start("eval_val")
            if len(va) and ES:  # --eval-shard: this rank's windows; the window-weighted mean over all ranks (= the batch mean
                import torch.distributed as dist  # of the unsharded loop when its batches are equal, as 64 / 32 and 256 / 32 are)
                a_, b_ = part_e(len(va))
                sub = va[a_:b_]
                acc = sum(rollout_loss(ema, S, G, sub[b : b + args.batch], H_val, M, args.det, args.lambda_es, args.lambda_t,
                                       eps_fn)[0].item() * len(sub[b : b + args.batch]) for b in range(0, len(sub), args.batch))
                t_ = torch.tensor([acc, float(len(sub))], device=dev, dtype=torch.float64)
                dist.all_reduce(t_)
                vl = float(t_[0] / t_[1])
            elif len(va):
                vls = [rollout_loss(ema, S, G, va[b : b + args.batch], H_val, M, args.det, args.lambda_es, args.lambda_t,
                                    eps_fn)[0].item() for b in range(0, len(va), args.batch)]
                vl = float(np.mean(vls))
            else:
                vl = float("nan")
            prof.stop("eval_val")
            prof.start("eval_skill")
            if ES:  # the start-weighted sums of the per-lead CRPS, reduced over the ranks
                sk_ = ev["skill_starts"]
                a_, b_ = part_e(len(sk_))
                L_ = int(ev["skill_leads"])
                c_, cc_ = (skill_vs_climatology(ema, S, G, sk_[a_:b_], L_, M, eps_fn, ev["clim_idx"]) if b_ > a_
                           else (np.zeros(L_), np.zeros(L_)))
                t_ = torch.tensor(np.concatenate([c_ * (b_ - a_), cc_ * (b_ - a_), [b_ - a_]]), device=dev, dtype=torch.float64)
                dist.all_reduce(t_)
                c, cc = (t_[:L_] / t_[-1]).cpu().numpy(), (t_[L_ : 2 * L_] / t_[-1]).cpu().numpy()
            else:
                c, cc = skill_vs_climatology(ema, S, G, ev["skill_starts"], ev["skill_leads"], M, eps_fn, ev["clim_idx"])
            prof.stop("eval_skill")
            ratio = c / cc
            gen.manual_seed(args.seed + ep)
            prof.start("eval_stats_roll")
            if ES:  # this rank's starts; trajectories gathered in start order, the pooled statistics computed on the whole set
                a_, b_ = part_e(len(st_starts))
                tr_ = rollout_stats(ema, S, G, st_starts[a_:b_], args.stats_steps, args.stats_members, eps_fn, gen) if b_ > a_ else None
                parts_ = [None] * world
                dist.all_gather_object(parts_, tr_)
                traj = np.concatenate([x for x in parts_ if x is not None], 0)
            else:
                traj = rollout_stats(ema, S, G, st_starts, args.stats_steps, args.stats_members, eps_fn, gen)
            prof.stop("eval_stats_roll")
            prof.start("eval_stats_calc")
            r = latent_statistics(traj, s_one, pca, dt, args.stats_burn)
            prof.stop("eval_stats_calc")
            dq_line = ""
            if ph is not None:  # decoded flux of the EMA model: fixed noise stream, so epochs compare
                gen_dec.manual_seed(args.seed + 7919)
                dq = decoded_eval(ema, S, G, dec_starts, args.phys_eval_steps, args.phys_eval_members, args.stats_burn,
                                  args.phys_eval_decodes, ph, eps_fn, gen_dec)
                r.update(decQ_mean_ratio=dq["mean_ratio"], decQ_std_ratio=dq["std_ratio"], decQ_term=dq["term"], latent_score=r["score"])
                r["score"] = r["score"] + dq["term"] if np.isfinite(r["score"]) and np.isfinite(dq["term"]) else float("inf")
                dq_line = f"  decQ mean_ratio {fmt(dq['mean_ratio'])} std_ratio {fmt(dq['std_ratio'])}"
        prof.stop("eval_total")
        if TP and world > 1:  # each rank logged only the terms it computed: merge the epoch's term averages over the ranks that have them
            import torch.distributed as dist
            all_ = [None] * world
            dist.all_gather_object(all_, terms)
            terms = {k: float(np.mean([t[k] for t in all_ if k in t])) for k in sorted({k for t in all_ for k in t})}
        if args.eval_only:  # report the evaluation of the loaded checkpoint and stop, writing nothing
            if rank == 0:
                print(f"eval-only (world {world}, shard {ES}): val {vl:.8f}  skill/clim {' '.join(f'{L}:{ratio[L - 1]:.6f}' for L in (1, 10, 40, 100) if L <= len(ratio))}"
                      f"  stats score {r['score']:.8f}  {stats_line(r)}  "
                      f"evaluation {time.time() - te - t_train:.1f} s", flush=True)
                if args.profile_steps:
                    print("\n".join(prof.report()), flush=True)
            if world > 1:
                import torch.distributed as dist
                dist.barrier()
                dist.destroy_process_group()
            return
        if args.profile_steps:  # report, write nothing, stop
            if rank == 0:
                print(f"profile: steps {args.profile_warmup}..{args.profile_warmup + args.profile_steps - 1} of epoch {ep} (H {H}), world {world}, "
                      f"rank 0's events; epoch-end evaluation {time.time() - te - t_train:.1f} s wall", flush=True)
                print("\n".join(prof.report()), flush=True)
            if world > 1:
                import torch.distributed as dist
                dist.barrier()
                dist.destroy_process_group()
            return
        sk = "  ".join(f"{L}:{ratio[L - 1]:.3f}" for L in SKILL_PRINT_LEADS if L <= len(ratio))
        metrics = dict(train=float(np.mean(tl)), terms=terms, val=vl, skill_crps=c, clim_crps=cc, stats=r, H=H, lr=lr)
        for key, v in (("val", vl), ("stats", r["score"])):
            if np.isfinite(v) and v < best[key]:
                best[key] = v
                save(os.path.join(args.out, f"best_{key}.pt"), ep, metrics)
        save(last, ep, metrics, with_opt=True)
        line = (f"epoch {ep:4d}  H {H:3d}  lr {lr:.2e}  train {np.mean(tl):.4f} "
                f"({' '.join(f'{k} {v:.4f}' for k, v in terms.items())})  val {vl:.4f}  skill/clim {sk}  "
                f"{stats_line(r)}{dq_line}  (best val {best['val']:.4f}, stats {best['stats']:.3f})  "
                f"{np.mean(bt):.2f} s/batch  {time.time() - t0:.0f} s  (epoch: train {t_train:.0f} s, eval {time.time() - te - t_train:.0f} s)" + (f"  {ema.summary()}" if hasattr(ema, "summary") else ""))
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()
        ep_time = time.time() - te
        stop = (time.time() - T_START + 1.5 * ep_time) / 60 > args.max_minutes
        if world > 1:  # rank 0's clock decides; the weights are re-sent from rank 0 (the checksum shows any drift first)
            import torch.distributed as dist
            ck_ = torch.tensor([float(sum(p.detach().double().sum() for p in model.parameters()))], device=dev, dtype=torch.float64)
            cks = [torch.zeros_like(ck_) for _ in range(world)]
            dist.all_gather(cks, ck_)
            cks = torch.cat(cks)
            print(f"  DDP epoch {ep}: parameter checksum spread over {world} ranks {float(cks.max() - cks.min()):.3e} (sum {float(cks[0]):.6e})", flush=True)
            for m_ in (model, ema):
                for t_ in m_.state_dict().values():
                    dist.broadcast(t_, 0)
            fl = torch.tensor([1.0 if stop else 0.0], device=dev)
            dist.broadcast(fl, 0)
            stop = bool(fl.item())
        if stop:
            print("stopping for the time limit", flush=True)
            break
    log.close()
    if world > 1:
        import torch.distributed as dist
        dist.barrier()
        dist.destroy_process_group()


# ----------------------------------------------------------------------------------------------- gate

GATE_BANDS = [  # (name, extractor -> array of values, lower, upper, note)
    ("exp(ls) mean ratio (per species)", lambda r: r["e_mean_ratio"], 0.9, 1.1, ""),
    ("exp(ls) std ratio (per species)", lambda r: r["e_std_ratio"], 0.6, 1.5, ""),
    ("ls ACF time [units] (per species)", lambda r: r["acf_pred"], 25.0, 80.0, "truth {acf_true}"),
    ("per-PC std ratio, PCs 1-8", lambda r: r["pc_std_ratio"][:8], 0.7, 1.4, ""),
    ("trend exp(ls) first/last 200 units", lambda r: r["trend"], 0.9, 1.1, ""),
    ("member spread of ls at the last step / truth std", lambda r: r["spread"], 0.5, np.inf, ""),
    ("max |s| over the rollout (std units)", lambda r: [r["max_abs"]], -np.inf, 6.0, ""),
    ("non-finite members", lambda r: [r["n_bad"]], -np.inf, 0.0, ""),
]


def gate(args):
    dev = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    d, S, G, n_geo = build(args, dev)
    pca, dt = d["pca"], d["dt"]
    path = args.ckpt if os.path.isabs(args.ckpt) or os.path.exists(args.ckpt) else os.path.join(args.out, args.ckpt)
    model, pca_ck, ck = load_latent_model(path, dev)
    fa = ck.get("args", {})
    det = bool(fa.get("det", False))
    eps_fn = zeros_eps if det else None
    M = 1 if det else args.members
    ev = eval_sets(args, d, S)
    st = pick_starts(ev["one_pairs"], args.starts)
    print(f"gate: {path} (epoch {ck.get('epoch')}, {'det' if det else 'stochastic'}), {len(st)} ONE val/test starts x "
          f"{M} members x {args.steps} steps; dim {model.dim}, geo {n_geo}", flush=True)
    gen = torch.Generator(device=dev)
    gen.manual_seed(args.seed)
    t1 = time.time()
    traj = rollout_stats(model, S, G, st, args.steps, M, eps_fn, gen)
    r = latent_statistics(traj, d["s"][d["one"]], pca, dt, args.stats_burn)
    print(f"rollout {time.time() - t1:.1f} s;  {stats_line(r)}", flush=True)
    c, cc = skill_vs_climatology(model, S, G, ev["skill_starts"], ev["skill_leads"], 1 if det else args.M, eps_fn,
                                 ev["clim_idx"])
    ratio = c / cc
    print(f"time-matched fCRPS / climatology per lead: " +
          "  ".join(f"{L}:{ratio[L - 1]:.3f}" for L in (1, 5, 10, 20, 40, 60, 80, 100) if L <= len(ratio)), flush=True)
    if args.save_traj:
        np.savez(args.save_traj, traj=traj, starts=st, skill_ratio=ratio, skill_crps=c, clim_crps=cc)

    print("\nE2a gate (PROB-PLAN.md section 5), latent only:")
    print(f"{'quantity':52s} {'value':30s} {'band':14s} result")
    n_pass = n_fail = 0
    rows = []
    if "pc_std_ratio" in r:
        for name, f, lo, hi, note in GATE_BANDS:
            vals = np.atleast_1d(np.asarray(f(r), np.float64))
            ok = bool(np.all(np.isfinite(vals)) and np.all((vals >= lo) & (vals <= hi)))
            band = f"[{lo:g}, {hi:g}]" if np.isfinite(lo) and np.isfinite(hi) else (f">= {lo:g}" if np.isfinite(lo) else f"<= {hi:g}")
            rows.append((name + ((" " + note.format(acf_true=fmt(r["acf_true"], 1))) if note else ""), fmt(vals), band, ok))
    else:
        rows.append(("all members non-finite", str(r["n_bad"]), "0", False))
    n40 = int(round(40.0 / dt))
    near = ratio[: min(n40, len(ratio))]
    far = ratio[min(n40, len(ratio)) :]
    rows.append((f"fCRPS/clim, leads <= 40 units (max of {len(near)})", f"{np.nanmax(near):.3f}" if len(near) else "n/a",
                 "< 1", bool(len(near) and np.nanmax(near) < 1.0)))
    if len(far):
        rows.append((f"fCRPS/clim, leads > 40 units (max of {len(far)})", f"{np.nanmax(far):.3f}", "~1 (<= 1.05)",
                     bool(np.nanmax(far) <= 1.05)))
    for name, val, band, ok in rows:
        print(f"{name:52s} {val:30s} {band:14s} {'PASS' if ok else 'FAIL'}")
        n_pass += ok
        n_fail += not ok
    print(f"{'CRPS arm vs MSE control stats score >= 2x':52s} {'n/a (compare the two arms)':30s}")
    print(f"\nstats score {r['score']:.3f}; {n_pass} pass, {n_fail} fail -> {'GO' if n_fail == 0 else 'NO-GO'}", flush=True)


# ----------------------------------------------------------------------------------------------- CLI

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("fit", "gate"))
    ap.add_argument("--data", default=None, help="state directory (default latent_step/one-state, or c3xs-state with --all-runs)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stat-w-std", type=float, default=1.0, help="-hnode-ae3: weight of the log-std part of the stat term's per-dim moments (0: mean only)")
    ap.add_argument("--stat-w-acf-term", type=float, default=1.0, help="-hnode-ae3: weight of the stat term's latent ACF part (0: off)")
    ap.add_argument("--stat-q-std", type=float, default=1.0, help="-hnode-ae3: weight of the window-std part of --stat-q (0: the proxy flux mean alone)")
    ap.add_argument("--stat-early-batch", type=int, default=0, help="-hnode-ae3 step-5 fix: starts per batch of a second mean-term roll from stage 1-3 train starts (<= --stat-early-lead steps before their run's stage 4), scored after --stat-early-burn steps against the run's stage-4 targets (0: off)")
    ap.add_argument("--stat-early-lead", type=int, default=400)
    ap.add_argument("--stat-early-burn", type=int, default=500)
    ap.add_argument("--lambda-stat-early", type=float, default=1.0)
    ap.add_argument("--stat-late", type=float, default=0.0, help="-hnode-ae3: weight of the late-window level term: per trajectory, the mean over the last 200 units of the stat rollout (all dims, and the flux proxy when --stat-q targets exist) against the run's mean, in std units; aims at the slow level drift")
    ap.add_argument("--stat-one-frac", type=float, default=0.0, help="16-run arm: fraction of the stat and decoded-flux batch starts drawn from run ONE (0: uniform over runs); ONE is the run the 16-run step does worst on while being the acceptance run")
    ap.add_argument("--run-match", default="", help="train, validate and take targets only on the runs whose path holds this string (e.g. exp4-w7x_ref_21/: one reference geometry; task card 2026-11-16 R7 fairness control)")
    ap.add_argument("--stat-over-match", default="", help="with --stat-one-frac: the oversampled starts are those of the runs whose path holds this string (e.g. tp1.0-3.0, the electron-driven runs) instead of run ONE (task card 2026-11-16 R5)")
    ap.add_argument("--per-run-targets", action="store_true", help="16-run arm: stat / proxy targets per run from each run's own train frames and long_rollout/<run>-truth (E3 step 1b); the stat batch is scored run by run")
    ap.add_argument("--all-runs", action="store_true", help="16-run arm: latent_step/c3xs-state, ONE oversampled to --one-frac")
    ap.add_argument("--one-run", type=int, default=1, help="run id of ONE in states.npz when it cannot be inferred (run_path == path, or a single run)")
    ap.add_argument("--one-frac", type=float, default=0.5)
    ap.add_argument("--no-geo", action="store_true", help="ignore the geo vectors of the state file")
    ap.add_argument("--global-batch", action="store_true", help="-hnode-ae3: batch sizes are global; every rank draws the whole batch of each term from one shared stream and takes its slice, gradients summed (world 1: the same samples and noise as any world size)")
    ap.add_argument("--profile-steps", type=int, default=0, help="-hnode-ae3: profile this many training steps (after --profile-warmup), then the epoch-end evaluation once, print per-region GPU times and stop without saving (0: off)")
    ap.add_argument("--profile-warmup", type=int, default=2)
    ap.add_argument("--term-parallel", action="store_true", help="-hnode-ae3: with --global-batch and >= 4 ranks, each term of a heavy step on its own rank group (short + transient, stage-4 stat, early start); light steps on every rank")
    ap.add_argument("--eval-shard", action="store_true", help="-hnode-ae3: --det arms on several ranks: the epoch-end evaluation's val windows, skill starts and stats starts split over the ranks (trajectories gathered, pooled statistics on the whole set)")
    ap.add_argument("--eval-only", action="store_true", help="evaluate the loaded checkpoint once (no training batches), print the scores and stop without saving")
    ap.add_argument("--dump-steps", type=int, default=1, help="--grad-dump: number of steps to record (each with its post-update parameters)")
    ap.add_argument("--grad-dump", help="verification: save the first step's synced gradient and loss to this file and stop")
    ap.add_argument("--gamma-input", help="-hnode-ae3 step-5 option 2: a stage-bounds json (config/stages/bounds-c3-all.json); each run's stage-2 growth rate gamma, z-scored, is appended to the conditioning vector (stoch_step; a checkpoint without it is widened with a zero-weight column)")
    ap.add_argument("--det", action="store_true", help="deterministic MSE control: eps = 0, M = 1")
    # step kind (HNODE-EXT-PLAN.md): the HNODE drift alone (hnode_step, trained with --det) or the hybrid step (hybrid_step)
    ap.add_argument("--kind", choices=("stoch_step", "hnode_step", "hybrid_step", "hnode_ou"), default="stoch_step")
    ap.add_argument("--ou-init-a", type=float, default=0.1, help="hnode_ou: initial forcing amplitude a per dimension, in units of sd_a")
    ap.add_argument("--ou-tau", type=float, default=4.0, help="hnode_ou: initial AR(1) memory time (frames)")
    ap.add_argument("--ou-amax", type=float, default=1.0, help="hnode_ou: cap of a (sd_a units; EXP62's first cap)")
    ap.add_argument("--ou-taumax", type=float, default=64.0, help="hnode_ou: cap of tau (frames)")
    ap.add_argument("--drift-ckpt", default=None, help="hnode_step / hybrid_step checkpoint whose drift initialises this model's drift")
    ap.add_argument("--drift-lr-mult", type=float, default=1.0, help="learning-rate multiplier of the drift's parameters (0: frozen, B-frozen; 0.1: B-tuned)")
    ap.add_argument("--res-ckpt", default=None, help="hybrid_step: stoch_step checkpoint whose network initialises the residual (default: from scratch, zero output layer)")
    ap.add_argument("--drift-dt", type=float, default=0.1, help="HNODE integrator time step per frame (as latent_hnode.py --dt)")
    ap.add_argument("--drift-cells", type=int, default=2, help="cells per HNODE window (>= 2; cell 1 is frame t+1)")
    ap.add_argument("--drift-width", type=int, default=128, help="N_theta latent width")
    ap.add_argument("--drift-blocks", type=int, default=2)
    ap.add_argument("--drift-heads", type=int, default=4)
    ap.add_argument("--drift-iters", type=int, default=20, help="Newton iterations per window")
    ap.add_argument("--drift-eps-init", type=float, default=0.3, help="hnode_step with noise (option A): std of the noise columns of N_theta's z embedding at initialisation; 0.3 makes the noise ~10%% of the one-step increment on the pretrained drift (0.03: 0.3%%, 1.0: 50%%); not zero, a zero coupling is a saddle")
    ap.add_argument("--drift-solver", choices=("auto", "dense", "block"), default="auto", help="HNODE Newton linear solve: dense (one batched LU of the full window system) or block (the HNODE repo's slab-by-slab solve, same result to round-off; for large states, e.g. the no-PCA 258 / 514 numbers); auto (user 2026-11-08: \"using dense as default. use block for dim > 64\") = block when the state has more than 64 numbers, else dense")
    ap.add_argument("--drift-tol", type=float, default=1e-8, help="Newton residual tolerance, relative to max(1, max|state|) (float64; 1e-10 absolute hit the rounding floor and ran every window to 20 iterations)")
    # model
    ap.add_argument("--n-eps", type=int, default=16)
    ap.add_argument("--n-slow", type=int, default=0, help="dims of the slow Ornstein-Uhlenbeck noise channel of StochStep (0: none); a checkpoint trained without one resumes after latent_models.widen_slow (zero input columns, same function)")
    ap.add_argument("--tau-slow", type=float, default=100.0, help="correlation time of the slow channel in steps (100 = 50 units, the flux memory)")
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--max-step", type=float, default=0.0, help="> 0: clamp the normalized increment per step")
    # training
    ap.add_argument("--M", type=int, default=8)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--H-max", type=int, default=128, help="CRPS / energy-score window from epoch 30 on (16 before 5, 64 before 30). 512 = 256 units: leads beyond the flux memory, where the fair CRPS asks for the climatological ensemble spread that the 128-step window never sees (ensemble-collapse finding)")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--no-curriculum", action="store_true", help="train at --H-max from the first epoch (the 16 / 64 / 128 curriculum is keyed on the epoch number; a hybrid arm from pretrained parts runs ~30 epochs in all)")
    ap.add_argument("--epoch-windows", type=int, default=2048)
    ap.add_argument("--val-windows", type=int, default=256)
    ap.add_argument("--lambda-es", type=float, default=1.0)
    ap.add_argument("--lambda-t", type=float, default=1.0)
    ap.add_argument("--lambda-stat", type=float, default=0.0,
                    help="> 0: long-rollout invariant-measure term (per-dim mean/std + ACF matching), stat_loss")
    ap.add_argument("--stat-steps", type=int, default=400)
    ap.add_argument("--stat-burn", type=int, default=100)
    ap.add_argument("--stat-batch", type=int, default=8, help="starts per stat rollout")
    ap.add_argument("--stat-members", type=int, default=4)
    ap.add_argument("--stat-every", type=int, default=2, help="apply the stat term every n-th batch")
    ap.add_argument("--stat-lags", type=int, nargs="+", default=[16, 32, 64, 128], help="ACF lags in frames")
    ap.add_argument("--stat-ls-weight", type=float, default=1.0, help="relative weight of the log-scale dims in the stat term")
    ap.add_argument("--stat-trend", type=float, default=0.0, help="weight of the half-window drift term of the stat rollouts")
    ap.add_argument("--stat-q", type=float, default=0.0, help="weight of the ridge flux-proxy term (per-trajectory mean and window std of Q_hat = s W + b)")
    ap.add_argument("--stat-tbptt", type=int, default=0, help="> 0: truncated backpropagation of the stat rollouts, the state detached every n steps")
    ap.add_argument("--stat-ls-mean", type=float, default=1.0, help="weight of the mean-matching part of the stat term on the log-scale dims (0: the decoded flux alone sets the amplitude)")
    ap.add_argument("--stat-spread", type=float, default=0.0, help="weight of the ensemble-spread term of the stat rollouts: per dim log(std over the members of one start / marginal std)^2, averaged over starts and steps after the burn (independent members have the marginal spread)")
    ap.add_argument("--stat-decorr", type=float, default=0.0, help="weight of the scale-free decorrelation term of the stat rollouts: per dim [0.5 log((var over the members of one start / per-trajectory time variance) / (marginal std / window std)^2 of the truth)]^2 after the burn; unlike --stat-spread it cannot be satisfied by inflating the amplitude")
    ap.add_argument("--stat-w-acf", action="store_true", help="apply the --stat-ls-weight per-dim weights to the ACF term as well (otherwise the amplitude dims' ACF counts 2/18; arms stat20)")
    ap.add_argument("--stat-q-acf", type=float, default=0.0, help="weight of the proxy-flux memory term: per-member ACF of Q_hat at the --stat-lags vs the truth's, squared (the harness ACF time; stat21a 208 lost it, 31 vs 40, while --stat-q held the proxy mean and std)")
    ap.add_argument("--stat-q-tau", type=float, default=0.0, help="weight of the proxy-flux INTEGRATED memory term: sum over lags 1..--stat-tau-lag of the member-averaged ACF of Q_hat vs the same sum on the run's train frames, (difference / tau_lag)^2 (2026-10-12: the per-lag term sits at its estimation floor while the rolled memory is 0.7-0.9 of truth)")
    ap.add_argument("--stat-tau-lag", type=int, default=128, help="lags summed by --stat-q-tau (steps; 128 = 64 units)")
    ap.add_argument("--stage-mix", type=float, nargs=4, default=None, help="HNODE-STAGES-PLAN: weights of the window starts in stages 1-4 (e.g. 0.1 0.3 0.3 0.3; a stage without starts drops out); default: uniform over the --train-stages frames")
    ap.add_argument("--train-stages", type=int, nargs="+", default=[1, 2, 3, 4], help="STAGES-PLAN: stages whose frames may start the short-window and transient rollouts (e.g. 3 4 for the stages-3+4 step)")
    ap.add_argument("--stat-stage4-only", action="store_true", help="STAGES-PLAN: the long-rollout statistical and decoded-flux terms draw their starts from quasi-steady (stage-4) frames only")
    ap.add_argument("--trans-H", type=int, default=0, help="STAGES-PLAN: transient term - fair CRPS / energy score / temporal term over windows of this many steps from starts inside stages 2-3 (0: off)")
    ap.add_argument("--trans-every", type=int, default=4)
    ap.add_argument("--trans-batch", type=int, default=2)
    ap.add_argument("--trans-members", type=int, default=4)
    ap.add_argument("--lambda-trans", type=float, default=1.0)
    ap.add_argument("--trans-growth", type=float, default=0.0, help="-hnode-ae3: weight of the growth term: per transient window, the slope of the ion log scale over its stage-2 target frames, members against the truth, |relative error| (0: off; needs --trans-H)")
    ap.add_argument("--trans-growth-min", type=int, default=20, help="stage-2 target frames a transient window needs for the growth term (20 = 10 units, gate 5's minimum)")
    ap.add_argument("--trans-one-frac", type=float, default=0.0, help="STAGES-PLAN diagnostic: fraction of every transient batch drawn from run ONE's stage-2/3 starts (0: uniform over runs; 1: ONE only, as the ONE-only arm A)")
    ap.add_argument("--trans-phys", type=int, default=0, help="STAGES-PLAN: flux-space transient term - fair CRPS of log10 Q per species between the decoded members and the run's full-run truth at this many evenly spaced steps of every transient window (0: off; needs --phys-dec and --per-run-targets)")
    ap.add_argument("--lambda-trans-phys", type=float, default=1.0)
    ap.add_argument("--trans-phys-floor", type=float, default=0.01, help="flux floor for the log, as a fraction of the run's stage-4 mean flux")
    ap.add_argument("--ls-offset-sd", type=float, default=0.0, help="sd (log units, per species) of a random per-trajectory offset on the amplitude dims of every training rollout's start frames, shifted back before every loss (-ae2 b9c9edf; -ae3 R3)")
    ap.add_argument("--ls-offset-terms", choices=["all", "stage4"], default="all", help="which training rollouts get --ls-offset-sd: all (R3) or only the stage-4 statistics / phys terms (stage 1-3 starts, transient and window terms unshifted; -ae3 2026-11-20)")
    ap.add_argument("--geo-jitter", type=float, default=0.0, help="sd of a Gaussian jitter on the geometry vector in training (units of its cross-run sd; 2026-10-13: the step under-excites on unseen shears, rolled flux variance 0.60 vs 0.73 of truth)")
    ap.add_argument("--stat-corr-q", type=float, default=0.0, help="weight of the member-correlation term on the ridge flux proxy Q_hat = s W + b (R2 0.95 / 0.86 for the decoded flux): signed pairwise correlation of the members' Q_hat fluctuations after the burn, squared, per species; logged as 'stat_corrq' with 'corr_q' (ion). Targets the harness member-correlation column directly; pair with --stat-q to hold the proxy flux mean and std")
    ap.add_argument("--stat-corr", type=float, default=0.0, help="weight of the member-correlation term of the stat rollouts: the signed pairwise correlation of the members' fluctuations (own time mean removed) per dim after the burn, squared; half the weight on the 16 PCs, half on the 2 amplitude dims. Unlike --stat-spread / --stat-decorr it is blind to level offsets and to the amplitude, and the amplitude dims are not diluted by the PCs")
    ap.add_argument("--stat-trend-ls", type=float, default=0.0, help="weight of the pooled amplitude drift term: the log-scale dims' mean over the first vs the last 200 units of the stat window (pooled over starts and members), squared in std units; the in-loop 'trend'")
    # decoded-flux statistics term (phase 2): the frozen generative decoder + PhysOps inside the latent trainer
    ap.add_argument("--phys-dec", default=None, help="decoder.pt of src/stoch_decoder.py: lambda_phys x L_phys (decoded-flux mean / per-trajectory std "
                    "of free rollouts vs the truth) and the decoded Q of the EMA model in the evaluation line and the stats score")
    ap.add_argument("--lambda-phys", type=float, default=0.0)
    ap.add_argument("--phys-steps", type=int, default=8, help="decoded time samples per trajectory, evenly spaced after --stat-burn")
    ap.add_argument("--phys-members", type=int, default=2)
    ap.add_argument("--phys-batch", type=int, default=4, help="starts per phys rollout")
    ap.add_argument("--phys-every", type=int, default=2, help="apply the phys term every n-th batch")
    ap.add_argument("--phys-xi-traj", action="store_true", help="decode each phys trajectory's K frames with one shared decoder xi "
                    "(default: a fresh xi per frame, whose noise then supplies part of the per-trajectory std)")
    ap.add_argument("--ops-cache", type=int, default=0, help="--per-run-targets: per-run operators kept on the GPU (LRU; 0: all "
                    "up to 64 runs, else 16); each ~258 MB, loaded on first use")
    ap.add_argument("--phys-ae", default=os.environ.get("AE_RUN"), help="AE run directory of the decoder (default: $AE_RUN, the release of script/stages-launch/release.sh)")
    ap.add_argument("--phys-ops", default="gyroswin/one/physops.npz")
    ap.add_argument("--phys-truth", default="long_rollout/one-truth/truth.npz", help="run path fallback when states.npz has none")
    ap.add_argument("--phys-chunk", type=int, default=8, help="frames per decode call (each under torch.utils.checkpoint)")
    ap.add_argument("--phys-tbptt", type=int, default=0, help="> 0: truncated backpropagation of the phys rollouts, the state detached every n steps")
    ap.add_argument("--phys-grad-rel", type=float, default=0.0,
                    help="> 0: the phys term gets its own backward pass and its gradient norm is capped at this multiple of the other terms' (0: joint backward)")
    ap.add_argument("--phys-eval-starts", type=int, default=4, help="decQ evaluation: ONE val/test starts")
    ap.add_argument("--phys-eval-members", type=int, default=2)
    ap.add_argument("--phys-eval-steps", type=int, default=1000)
    ap.add_argument("--phys-eval-decodes", type=int, default=16, help="decoded states per trajectory (after --stats-burn)")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seed-windows", action="store_true", help="with --seed != 0, also draw different training windows (default: the windows do not depend on --seed)")
    ap.add_argument("--max-minutes", type=float, default=110)
    ap.add_argument("--stop-epoch", type=int, default=-1, help="AE2-PLAN step 5: stop after this epoch (saved) while the cosine schedule and the window curriculum stay keyed on --epochs (-prob's s1234b, stopped at epoch 25 before the H-128 phase); a resume past it is a no-op; -1: off")
    ap.add_argument("--reset-best", action="store_true", help="on resume, do not inherit the checkpoint's best val/stats (a copied checkpoint, or the score "
                    "definition changed); acts once per out directory, so the flag can stay in the chain's arguments")
    ap.add_argument("--cpu", action="store_true", help="force CPU (tests on the login node)")
    # evaluation
    ap.add_argument("--skill-leads", type=int, default=100)
    ap.add_argument("--skill-starts", type=int, default=64)
    ap.add_argument("--skill-all-runs", action="store_true", help="skill (b) from every run's val/test starts, not only ONE's")
    ap.add_argument("--clim-members", type=int, default=64)
    ap.add_argument("--stats-starts", type=int, default=16)
    ap.add_argument("--stats-members", type=int, default=4)
    ap.add_argument("--stats-steps", type=int, default=1000)
    ap.add_argument("--stats-burn", type=int, default=100)
    # gate
    ap.add_argument("--ckpt", default="best_stats.pt")
    ap.add_argument("--starts", type=int, default=16)
    ap.add_argument("--members", type=int, default=4)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--save-traj", default=None, help="gate: save the rollouts (npz)")
    args = ap.parse_args()
    if args.data is None:
        args.data = os.path.join("latent_step", "c3xs-state" if args.all_runs else "one-state")
    {"fit": fit, "gate": gate}[args.stage](args)


if __name__ == "__main__":
    main()
