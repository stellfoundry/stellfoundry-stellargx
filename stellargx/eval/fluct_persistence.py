#!/usr/bin/env python3
"""Persistence baseline for the fluctuation statistics (paper session 2026-11-15): does the GX past predict the future's variance
and memory, next to the d512 rollouts? Target B (geo_baselines.py): each start window's future span (t_end, min(t_end + 500, end of
truth)], the same 188 held-out runs and the same start windows as the rolls.

    python -m stellargx.eval.fluct_persistence [--md docs/eval/fluct-persistence-2026-11-15.md]

Per run and window, the statistics of the target span from the GX truth: Q_i / Q_e mean and std, Q_i ACF time
(long_rollout.py acf_time: integrated to the first zero crossing), time-mean k_y spectrum. Predictions of them:
  persistence W (W = 25 / 50 / 100): the same statistics of the GX truth over the W units before the start (t_end - W, t_end];
  rollouts d512-sst oracle / win25: of each member's own series over the same span (members of a window averaged).
All series on the rollouts' flux spacing (1 unit: the truth's 0.5-unit frames are taken every other frame) so that ACF times compare.
Run value = geometric mean over the windows of the per-window ratio prediction / target (means, stds, ACF), mean over windows of the
spectrum's mean |log10 S - log10 S_target| over k_y. Strict (eval_suite.py rule on target B): both mean ratios within 10%, both std
ratios 0.6-1.5, ACF ratio 0.6-1.5, spectrum < 0.3 dex. Medians and shares with 90% bootstrap CIs over runs; ion- / electron-driven."""
import argparse
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.environ.get("STELLARGX_WORK", os.getcwd()))  # work directory (reproduce/paths.py)
from stellargx.eval import geo_baselines as GB  # noqa: E402

H = 500.0
WS = (25, 50, 100)
ARMS = {"d512-sst oracle": ("d512-sst-oracle", "ep395"), "d512-sst win25": ("d512-sst-win25", "ep395")}


def acf_time(x, dt):  # long_rollout.py score
    x = np.asarray(x, np.float64)
    x = x[np.isfinite(x)] - np.nanmean(x)
    n = len(x)
    if n < 4 or not np.any(x):
        return np.nan
    f = np.fft.rfft(x, 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:n]
    ac = ac / ac[0]
    cut = int(np.argmax(ac <= 0)) if np.any(ac <= 0) else n
    return dt * (0.5 + ac[1:cut].sum())


def st(Q, S, dt):
    return dict(m=Q.mean(0), s=Q.std(0), acf=acf_time(Q[:, 0], dt), lS=np.log10(np.clip(S.mean(0), 1e-300, None)))


def compare(p, t):
    with np.errstate(all="ignore"):
        m = t["lS"] > -299
        return dict(mr=p["m"] / t["m"], sr=p["s"] / t["s"], ar=p["acf"] / t["acf"], dex=float(np.mean(np.abs(p["lS"][m] - t["lS"][m]))))


def run_rows(row):
    w = np.load(os.path.join(row["truth"], "truth.npz"))
    t, Q, S = np.asarray(w["t"], np.float64), np.asarray(w["Q"], np.float64), np.asarray(w["S"], np.float64)
    out = {k: [] for k in [f"persistence {W}" for W in WS] + list(ARMS)}
    for i, te in enumerate(row["t_end"]):
        b = min(te + H, t[-1])
        fut = np.where((t > te + 1e-6) & (t <= b + 1e-6))[0][1::2]  # every other 0.5-unit frame: 1-unit spacing
        if len(fut) < 8:
            continue
        dt = float(np.median(np.diff(t[fut])))
        T = st(Q[fut], S[fut], dt)
        for W in WS:
            past = np.where((t > te - W) & (t <= te + 1e-6))[0][::-1][::2][::-1]  # ends at the start frame, 1-unit spacing
            out[f"persistence {W}"].append(compare(st(Q[past], S[past], dt), T))
        for name, (arm, ck) in ARMS.items():
            mem = []
            for f in sorted(glob.glob(f"{ROOT}/long_rollout/hc/{arm}/{row['tag']}-{ck}-aedec/w{i}_m*.npz")):
                z = np.load(f)
                if abs(float(z["t_end"]) - te) > 1e-3:
                    raise SystemExit(f"{f}: t_end {float(z['t_end'])} is not the window start {te}")
                tq = float(z["t_end"]) + np.asarray(z["phys_k"]) * float(z["dt"])
                k = tq <= b + 1e-6
                Qr, Sr = np.asarray(z["Q"], np.float64)[k], np.asarray(z["S"], np.float64)[k]
                ok = np.isfinite(Qr).all(1) & np.isfinite(Sr).all(1)
                mem.append(compare(st(Qr[ok], Sr[ok], float(np.median(np.diff(tq)))), T))
            if mem:  # members of one window: mean of the log ratios
                out[name].append({k_: (np.exp(np.mean([np.log(np.maximum(np.abs(x[k_]), 1e-12)) for x in mem], 0)) if k_ != "dex"
                                       else np.mean([x[k_] for x in mem])) for k_ in mem[0]})
    res = {}
    for k, L in out.items():
        if not L:
            continue
        g = lambda key: np.exp(np.nanmean([np.log(np.maximum(np.abs(x[key]), 1e-12)) for x in L], 0))
        r = dict(mr=g("mr"), sr=g("sr"), ar=float(g("ar")), dex=float(np.mean([x["dex"] for x in L])))
        r["std_ok"] = bool(np.all((0.6 <= r["sr"]) & (r["sr"] <= 1.5)))
        r["acf_ok"] = bool(0.6 <= r["ar"] <= 1.5)
        r["mean_ok"] = bool(np.all(np.abs(r["mr"] - 1) <= 0.10))
        r["strict"] = r["std_ok"] and r["acf_ok"] and r["mean_ok"] and r["dex"] < 0.3
        r["fluct"] = r["std_ok"] and r["acf_ok"]
        res[k] = r
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", default="docs/eval/fluct-persistence-2026-11-15.md")
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    E = GB.eval_set()
    R = [run_rows(r) for r in E]
    rng = np.random.default_rng(0)
    methods = [f"persistence {W}" for W in WS] + list(ARMS)
    groups = [("all", lambda r: True), ("ion-driven", lambda r: r["tp_i"] == 3.0), ("electron-driven", lambda r: r["tp_i"] == 1.0)]

    def ci(x, f):
        x = np.asarray(x, float)
        bs = [f(x[rng.integers(0, len(x), len(x))]) for _ in range(a.boot)]
        return f(x), np.percentile(bs, 5), np.percentile(bs, 95)

    L = ["# Persistence baseline for the fluctuation statistics, target B (188 held-out runs)\n",
         "`stellargx/eval/fluct_persistence.py` (-hnode-common). Target: GX over each start window's future span (t_end, min(t_end + "
         "500, end of truth)], the rolls' own windows. Persistence W: the same statistic of GX over the W units before the start. "
         "All series at 1-unit spacing. Ratios prediction / target, geometric mean over a run's windows; medians [90% bootstrap over "
         "runs]. Strict = mean within 10% and std 0.6-1.5 (both species), Q_i ACF 0.6-1.5, spectrum < 0.3 dex; 'std + ACF' = the "
         "fluctuation part alone.\n"]
    for g, f in groups:
        idx = [i for i, r in enumerate(E) if f(r)]
        L.append(f"## {g} ({len(idx)} runs)\n")
        L.append("| method | Q_i std ratio | Q_e std ratio | Q_i ACF ratio | std in 0.6-1.5 (both) | ACF in 0.6-1.5 | std + ACF | spectrum dex | strict |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        for m in methods:
            rr = [R[i][m] for i in idx if m in R[i]]
            if not rr:
                continue
            c = lambda v: "{:.2f} [{:.2f}, {:.2f}]".format(*ci(v, np.median))
            p = lambda key: "{:.0f}% [{:.0f}, {:.0f}]".format(*(100 * np.array(ci([x[key] for x in rr], np.mean))))
            L.append(f"| {m} | {c([x['sr'][0] for x in rr])} | {c([x['sr'][1] for x in rr])} | {c([x['ar'] for x in rr])} | "
                     f"{p('std_ok')} | {p('acf_ok')} | {p('fluct')} | {np.median([x['dex'] for x in rr]):.3f} | {p('strict')} |")
        L.append("")
    txt = "\n".join(L)
    print(txt)
    open(os.path.join(ROOT, a.md), "w").write(txt + "\n")
    print(f"wrote {a.md}")


if __name__ == "__main__":
    main()
