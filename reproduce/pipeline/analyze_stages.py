#!/usr/bin/env -S python3 -u
"""
Detect the four stages of GX simulations and analyse the steady state, from
gx.out time series (Phi2_t, Phi2_zonal_t, HeatFlux_st) of each run directory.

Stages (paper Sec. 2, Fig. 2):
  1 initialization      t = 0 -> minimum of log Phi2 before its steepest rise
  2 linear growth       -> growth rate d(ln Phi2)/dt falls below 20% of its peak;
                           gamma from a line fit of ln Phi2 (Phi2 ~ exp(2 gamma t))
  3 nonlinear saturation -> start of stage 4
  4 quasi-steady state  start by MSER-5 on Q_i and Q_e after the linear phase

Run classes:
  stable       Phi2 never grows, or |<Q_i>| < 1e-3 in stage 4 (no turbulence)
  unsaturated  still in linear growth at the end of the run, or saturating too
               late (< 80 time units left) to analyse stage 4
  four-stage   all four stages present

Steady-state quality (stage 4):
  drift    |mean(2nd half) - mean(1st half)| / |mean|; "steady" if < 10% for Q_i and Q_e
  z40      batch-means z of the half-to-half difference, 40-unit batches
  ACF      autocorrelation of Q; tau_e (first lag < 1/e), tau_int = dt (1/2 + sum rho_k)
           up to the first zero; N_eff = T / (2 tau_int)
Autocorrelation is also computed per stage and over the whole run (raw and
detrended; stage 2 detrended in log Q).

Outputs (in --out-dir, default the GX campaign directory $STELLARGX_GX_DATA, where paths.stages_csv() reads it):
  <prefix>-stages.csv   one row per run
  <prefix>-acf.csv      median autocorrelation vs lag, per window and per case
  <plots>/<prefix>-stages-*.png, <prefix>-acf-*.png   (--plots, default <work>/plots)

gx.out is thinned to a spacing of OUT_DT = 2.0 (the output interval of an earlier campaign, exp3), so
the paper's campaign (exp4, written every 0.25) is analysed exactly like it.

Usage:
  python -m reproduce.pipeline.analyze_stages --glob 'exp4-w7x_ref_*/exp-*' --prefix exp4     # exp4-stages.csv of the paper
  python -m reproduce.pipeline.analyze_stages                                                  # default: exp3-w7x_ref_*
"""

import argparse
import glob
import os
import re
from multiprocessing import Pool

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from natsort import natsorted

from reproduce.paths import gx_data, work

COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#e87ba4"]  # categorical slots 1-4
STAGE_COLORS = ["#9aa0a8", "#1baf7a", "#eb6834", "#2a78d6"]
MAXLAG = 60  # samples
OUT_DT = 2.0  # gx.out is thinned to this spacing so sample-based settings (MSER-5, MAXLAG) mean the same time


# ━━━ Loading ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


def load(d):
    """(t, Phi2, Phi2_zonal, Q_i, Q_e) from gx.out.nc.Time_* (and gx.out.nc), duplicate times removed."""
    files = natsorted(glob.glob(os.path.join(d, "gx.out.nc.Time_*"))) + (
        [os.path.join(d, "gx.out.nc")] if os.path.exists(os.path.join(d, "gx.out.nc")) else []
    )
    rows = []
    for f in files:
        try:
            with h5py.File(f, "r") as h:
                g = h["Diagnostics"]
                rows.append(np.column_stack([h["Grids/time"][:], g["Phi2_t"][:], g["Phi2_zonal_t"][:],
                                             g["HeatFlux_st"][:, 0], g["HeatFlux_st"][:, 1]]))
        except (OSError, KeyError):
            continue
    if not rows:
        return None
    a = np.concatenate(rows)
    _, i = np.unique(a[:, 0].round(6), return_index=True)
    a = a[i]
    # the exp4 campaign writes gx.out every 0.25 (with each snapshot); exp3 every 2.0
    step = max(1, int(round(OUT_DT / np.median(np.diff(a[:, 0]))))) if len(a) > 1 else 1
    return a[::step]


def params(d):
    m = re.search(r"ref_(\w+)/exp-n\d+-s([\d.]+)-z([\d.]+)-fp([\d.]+)-[\d.]+-tp([\d.]+)-([\d.]+)", d)
    if not m:
        return {}
    return dict(ref=m.group(1), s=float(m.group(2)), z=float(m.group(3)), fp=float(m.group(4)),
                tp_i=float(m.group(5)), tp_e=float(m.group(6)))


# ━━━ Statistics ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


def mser(x, batch=5):
    """MSER-5 truncation (samples): minimise var(rest)/n_rest^2 over the first half."""
    nb = len(x) // batch
    if nb < 8:
        return None
    b = x[: nb * batch].reshape(nb, batch).mean(1)
    scores = [b[d:].var() / len(b[d:]) ** 2 for d in range(nb // 2)]
    return int(np.argmin(scores)) * batch


def drift(x):
    h = len(x) // 2
    mu = x.mean()
    return abs(x[h:].mean() - x[:h].mean()) / abs(mu) if mu != 0 else np.nan


def z_batch(x, batch):
    nb = len(x) // batch
    if nb < 4:
        return np.nan
    b = x[: nb * batch].reshape(nb, batch).mean(1)
    k = nb // 2
    se = np.sqrt(b[:k].var(ddof=1) / k + b[k:].var(ddof=1) / (nb - k))
    return abs(b[:k].mean() - b[k:].mean()) / se if se > 0 else np.inf


def acf(x):
    x = x - x.mean()
    v = np.dot(x, x)
    n = len(x)
    if v == 0 or n < 6:
        return None
    return np.array([np.dot(x[: n - k], x[k:]) / v for k in range(min(MAXLAG, n // 2))])


def acf_times(r, dt):
    """(tau_e, first zero, tau_int) of an autocorrelation r sampled at dt."""
    if r is None:
        return np.nan, np.nan, np.nan
    below = np.where(r < np.exp(-1))[0]
    zero = np.where(r <= 0)[0]
    k = zero[0] if len(zero) else len(r)
    return (below[0] * dt if len(below) else np.nan, zero[0] * dt if len(zero) else np.nan,
            (0.5 + r[1:k].sum()) * dt)


def detrend(t, x):
    return x - np.polyval(np.polyfit(t, x, 1), t)


# ━━━ Per run ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


def analyze(args):
    d, root = args
    r = dict(exp_dir=os.path.relpath(d, root), **params(os.path.relpath(d, root)))
    a = load(d)
    if a is None or len(a) < 20:
        r["class"] = "nodata"
        return r, None
    t, p2, pz, qi, qe = a.T
    dt = float(np.median(np.diff(t)))
    r["t_end"] = t[-1]
    lp = np.log(np.maximum(p2, 1e-300))
    slope = np.gradient(lp, t)
    ipk = int(np.argmax(slope))
    imin = int(np.argmin(lp[: ipk + 1]))
    if slope[ipk] <= 0:
        r["class"] = "stable"
        return r, None
    after = np.where(slope[ipk:] < 0.2 * slope[ipk])[0]
    ilin = ipk + int(after[0]) if len(after) else len(t) - 1
    seg = slice(imin, max(ilin, imin + 2))
    r.update(t_init_end=t[imin], t_lin_end=t[ilin], gamma=np.polyfit(t[seg], lp[seg], 1)[0] / 2,
             lin_decades=(lp[ilin] - lp[imin]) / np.log(10))
    if ilin >= len(t) - 2:
        r["class"] = "unsaturated"
        return r, None
    acfs = {}
    for sp, q in (("i", qi), ("e", qe)):
        x = q[ilin:]
        k = mser(x)
        if k is None:
            continue
        ts = t[ilin + k]
        y = q[t >= ts]
        r[f"ss_start_{sp}"] = ts
        r[f"len_{sp}"] = t[-1] - ts
        r[f"Qmean_{sp}"], r[f"Qstd_{sp}"] = y.mean(), y.std()
        r[f"drift_{sp}"], r[f"z40_{sp}"] = drift(y), z_batch(y, max(1, int(round(40 / dt))))
        rho = acf(y)
        r[f"tau_e_{sp}"], r[f"acf_zero_{sp}"], r[f"tau_int_{sp}"] = acf_times(rho, dt)
        if sp == "i":
            acfs["4 steady|raw"] = rho
    if "Qmean_i" not in r:   # saturates too late to leave an analysable stage 4
        r["class"] = "unsaturated"
        return r, None
    if abs(r["Qmean_i"]) < 1e-3:
        r["class"] = "stable"
        return r, None
    r["class"] = "four-stage"
    r["steady"] = bool(r.get("drift_i", 1) < 0.10 and r.get("drift_e", 1) < 0.10)
    r["N_eff_i"] = r["len_i"] / (2 * r["tau_int_i"]) if r.get("tau_int_i", 0) > 0 else np.nan
    # autocorrelation per stage and over the whole run (Q_i)
    ts = r["ss_start_i"]
    wins = {"1 init": t <= r["t_init_end"], "2 linear": (t >= r["t_init_end"]) & (t <= r["t_lin_end"]),
            "3 saturation": (t >= r["t_lin_end"]) & (t <= ts), "4 steady": t >= ts, "all": np.ones_like(t, bool)}
    for name, mk in wins.items():
        tt, x = t[mk], qi[mk]
        if len(x) < 6:
            continue
        acfs[f"{name}|raw"] = acf(x)
        y = np.log(np.maximum(x, 1e-300)) if name == "2 linear" else x
        acfs[f"{name}|detrended"] = acf(detrend(tt, y))
        r[f"win_len_{name[0] if name[0].isdigit() else 'all'}"] = tt[-1] - tt[0]
    return r, acfs


# ━━━ Plots ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


def shade(ax, r):
    b = [0, r["t_init_end"], r["t_lin_end"], r["ss_start_i"], r["t_end"]]
    for i in range(4):
        ax.axvspan(b[i], b[i + 1], color=STAGE_COLORS[i], alpha=0.12, lw=0)


def plot_examples(df, root, path):
    four = (df["class"] == "four-stage") & df.steady.fillna(False).astype(bool)
    picks = []
    for cond in [four & (df.tp_i == 3) & (df.z == 0), four & (df.tp_i == 3) & (df.z == 0.63),
                 four & (df.tp_i == 1), df["class"] == "unsaturated"]:
        sub = df[cond]
        if len(sub):
            picks.append(sub.iloc[len(sub) // 2])
    fig, ax = plt.subplots(len(picks), 2, figsize=(13, 2.7 * len(picks)), squeeze=False)
    for k, r in enumerate(picks):
        a = load(os.path.join(root, r.exp_dir))
        t = a[:, 0]
        if r["class"] == "four-stage":
            shade(ax[k, 0], r)
            shade(ax[k, 1], r)
        ax[k, 0].semilogy(t, a[:, 1], color="#16181b", lw=1.2, label="Φ²")
        ax[k, 0].semilogy(t, np.maximum(a[:, 2], 1e-30), color=COLORS[1], lw=1.2, label="Φ² zonal")
        ax[k, 1].plot(t, a[:, 3], color=COLORS[0], lw=1.2, label="Q_i")
        ax[k, 1].plot(t, a[:, 4], color=COLORS[1], lw=1.2, label="Q_e")
        ax[k, 0].set_title(f"{r.exp_dir}  [{r['class']}]", fontsize=8, loc="left")
        ax[k, 1].set_title(f"γ = {r.gamma:.3f}" + (f", drift Q_i = {r.drift_i:.1%}" if r["class"] == "four-stage" else ""),
                           fontsize=8, loc="left")
        for axx in ax[k]:
            axx.legend(fontsize=7, loc="lower right")
            axx.set_xlabel("t v_th,i / a", fontsize=8)
    ax[0, 0].set_ylabel("Φ²")
    ax[0, 1].set_ylabel("Q / Q_GB")
    fig.suptitle("Stages: grey initialization · green linear growth · orange saturation · blue quasi-steady", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_timing(df, path):
    four = df[df["class"] == "four-stage"]
    fig, ax = plt.subplots(1, 2, figsize=(13, 3.8))
    bins = np.arange(0, 620, 20)
    for col, lab, c in [("t_init_end", "initialization ends", "#7a7e86"), ("t_lin_end", "linear growth ends", COLORS[2]),
                        ("ss_start_i", "stage 4 starts (Q_i)", COLORS[0])]:
        ax[0].hist(four[col].clip(0, 599), bins=bins, histtype="step", lw=2, color=c, label=lab)
    ax[0].axvline(150, color="#7a7e86", ls="--", lw=1, label="fixed cutoff t = 150 (Churchill et al.)")
    ax[0].set_xlabel("t v_th,i / a")
    ax[0].set_ylabel("runs")
    ax[0].legend(fontsize=8)
    ax[1].hist(four.gamma.clip(0, 0.3), bins=np.arange(0, 0.31, 0.01), color=COLORS[2], rwidth=0.9)
    ax[1].set_xlabel("linear growth rate γ a / v_th,i")
    ax[1].set_ylabel("runs")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_drift(df, path):
    four = df[(df["class"] == "four-stage") & df.drift_i.notna()]
    if "quends_steady" not in four or four.quends_steady.isna().all():
        return
    x = np.linspace(0, 0.5, 101)
    fig, ax = plt.subplots(figsize=(7, 4))
    for v, lab, c in [(True, "quends: steady", COLORS[0]), (False, "quends: not steady", COLORS[1])]:
        d = four.drift_i[four.quends_steady == v]
        ax.plot(x * 100, [(d <= xx).mean() for xx in x], color=c, lw=2, label=f"{lab} (n = {len(d)})")
    ax.axvline(10, color="#7a7e86", ls="--", lw=1)
    ax.set_xlabel("relative drift of Q_i between the halves of stage 4 (%)")
    ax.set_ylabel("share of runs")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ━━━ Main ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


def main():
    p = argparse.ArgumentParser(description="Detect GX simulation stages and analyse the steady state "
                                "(see the module docstring).",
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--glob", default="exp3-w7x_ref_*/exp-*", help="run directories (default: %(default)s)")
    p.add_argument("--root", default=None, help="directory the glob is relative to (default: $STELLARGX_GX_DATA)")
    p.add_argument("--prefix", default="exp3", help="output prefix (default: %(default)s)")
    p.add_argument("--out-dir", default=None, help="directory for the csv files (default: $STELLARGX_GX_DATA)")
    p.add_argument("--plots", default=None, help="directory for figures (default: <work>/plots)")
    p.add_argument("-j", "--jobs", type=int, default=32, help="parallel workers (default: %(default)s)")
    a = p.parse_args()

    root = os.path.abspath(a.root) if a.root else str(gx_data())
    out_dir = a.out_dir or str(gx_data())
    plots = a.plots or str(work("plots"))
    dirs = natsorted(d for d in glob.glob(os.path.join(root, a.glob)) if os.path.isdir(d))
    print(f"{len(dirs)} run directories")
    with Pool(a.jobs) as pool:
        res = pool.map(analyze, [(d, root) for d in dirs], chunksize=4)
    df = pd.DataFrame([r for r, _ in res])

    # quends verdicts from uq.csv, where present
    uq = [pd.read_csv(f) for f in glob.glob(os.path.join(root, a.glob, "uq.csv"))]
    if uq:
        uq = pd.concat(uq)
        uq["quends_steady"] = (uq.ion_ss == "Y") & (uq.elec_ss == "Y")
        df = df.merge(uq[["exp_dir", "quends_steady", "ion_ss_start", "elec_ss_start"]].rename(
            columns={"ion_ss_start": "quends_ss_start_i", "elec_ss_start": "quends_ss_start_e"}), on="exp_dir", how="left")
    df.to_csv(os.path.join(out_dir, f"{a.prefix}-stages.csv"), index=False)
    print(f"wrote {out_dir}/{a.prefix}-stages.csv   classes: {df['class'].value_counts().to_dict()}")

    # median autocorrelation vs lag: per window, and steady state per (tp_i, zeta0) for steady runs
    four = df["class"] == "four-stage"
    dt = 2.0
    rows = []
    keys = sorted({k for _, c in res if c for k in c})
    for k in keys:
        A = np.full((len(res), MAXLAG), np.nan)
        for i, (_, c) in enumerate(res):
            if c and c.get(k) is not None:
                A[i, : len(c[k])] = c[k]
        n = np.sum(~np.isnan(A), 0)
        for lag in range(MAXLAG):
            if n[lag] >= 20:
                rows.append(dict(window=k, case="all", lag=lag * dt, n=int(n[lag]), median=np.nanmedian(A[:, lag]),
                                 p25=np.nanpercentile(A[:, lag], 25), p75=np.nanpercentile(A[:, lag], 75)))
    good = four & df.steady.fillna(False) & (df.len_i >= 200) & (df.len_e >= 200)
    for (tp, z), idx in df[good].groupby(["tp_i", "z"]).groups.items():
        A = np.full((len(idx), MAXLAG), np.nan)
        for j, i in enumerate(idx):
            c = res[i][1].get("4 steady|raw") if res[i][1] else None
            if c is not None:
                A[j, : len(c)] = c
        for lag in range(MAXLAG):
            rows.append(dict(window="4 steady|raw", case=f"tp_i={tp:g},z={z:g}", lag=lag * dt, n=int(np.sum(~np.isnan(A[:, lag]))),
                             median=np.nanmedian(A[:, lag]), p25=np.nanpercentile(A[:, lag], 25), p75=np.nanpercentile(A[:, lag], 75)))
    acf_df = pd.DataFrame(rows)
    acf_df.to_csv(os.path.join(out_dir, f"{a.prefix}-acf.csv"), index=False)
    print(f"wrote {out_dir}/{a.prefix}-acf.csv")

    # figures
    os.makedirs(plots, exist_ok=True)
    plot_examples(df, root, os.path.join(plots, f"{a.prefix}-stages-examples.png"))
    plot_timing(df, os.path.join(plots, f"{a.prefix}-stages-timing.png"))
    plot_drift(df, os.path.join(plots, f"{a.prefix}-stages-drift-vs-quends.png"))
    fig, ax = plt.subplots(1, 2, figsize=(13, 3.8))
    cases = acf_df[(acf_df.window == "4 steady|raw") & (acf_df.case != "all")]
    for c, (case, g) in zip(COLORS, cases.groupby("case")):
        ax[0].plot(g.lag, g["median"], color=c, lw=2, label=case)
        ax[0].fill_between(g.lag, g.p25, g.p75, color=c, alpha=0.12, lw=0)
    ax[0].axhline(np.exp(-1), color="#7a7e86", ls="--", lw=1)
    ax[0].axhline(0, color="#7a7e86", lw=0.5)
    ax[0].set(xlim=(0, 120), xlabel="lag Δt v_th,i / a", ylabel="autocorrelation of Q_i", title="Stage 4, steady runs (median, 25-75%)")
    ax[0].legend(fontsize=8)
    for c, w in zip(["#7a7e86", COLORS[2], COLORS[1], COLORS[0], "#16181b"], ["1 init", "2 linear", "3 saturation", "4 steady", "all"]):
        g = acf_df[(acf_df.window == f"{w}|raw") & (acf_df.case == "all")]
        if len(g):
            ax[1].plot(g.lag, g["median"], color=c, lw=2, label=w)
    ax[1].axhline(np.exp(-1), color="#7a7e86", ls="--", lw=1)
    ax[1].axhline(0, color="#7a7e86", lw=0.5)
    ax[1].set(xlim=(0, 120), xlabel="lag Δt v_th,i / a", ylabel="autocorrelation of Q_i", title="Per stage and whole run (median, raw)")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(plots, f"{a.prefix}-acf.png"), dpi=110)
    plt.close(fig)
    print(f"wrote figures to {plots}/{a.prefix}-*.png")


if __name__ == "__main__":
    main()
