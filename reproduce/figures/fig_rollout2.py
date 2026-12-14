"""Figure 7 (fig:rollout, paper/fig/rollout-short.pdf), full width, two rows: GX and surrogate heat fluxes of run H1,
stage-4 potential spectra, and predicted against GX stage-4 mean fluxes on the 188 held-out runs.

usage: GH=0.46 GL=0.06 GR=0.995 FIGH=2.2 WR=2.6,1.3,0.85 python -m reproduce.figures.fig_rollout2 \
           [--fig8 <npz>] [--trace <npz>] [--members <glob>] [--parity <csv>] [--out <pdf>]
  --fig8     default $STELLARGX_WORK/logs/fig/d512-ss-stat-s0-ep395-h1-fig8.npz (fig_rollout_data.py)
  --trace    default $STELLARGX_WORK/figdata/gx-trace-h1.npz, written by
             python -m reproduce.figures.gx_trace --run exp4-w7x_ref_21/exp-n125-s0.463-z0.0-fp0.5-0.5-tp3.0-3.0 \
                 --output figdata/gx-trace-h1.npz
  --members  default $STELLARGX_WORK/long_rollout/st-heldout-h1-ae3-d512-s5L5n-ep59La-aedecm8f-s2/w*_m*.npz (rollouts of
             the all-stage stepper ae3-d512-s5L5n, epoch 59, from the stage-2 start of run H1; keys Q, S, offset, phys_k, dt)
  --parity   default $STELLARGX_WORK/figdata/parity-d512-sst-oracle.csv, written by
             python -m reproduce.figures.parity_csv (stage-4 mean fluxes of GX and the predicted/GX ratios of the
             d512-sst-oracle rollouts on the 188 held-out runs)
  --out      default $STELLARGX_WORK/fig/rollout-short.pdf
The paper figure used GH=0.46 GL=0.06 GR=0.995 FIGH=2.2 WR=2.6,1.3,0.85 (printed 2.28 in tall at text width).

Row 1: run H1, rollouts of the stage-4 stepper started at the onset of stage 4 (fig8 data: GX, decoder on GX latents,
       8 members), spectrum, and the parity of Q_i on the 188 held-out runs.
Row 2: the same run, rollouts of the all-stage stepper started in linear growth against the GX trace of the whole run,
       spectrum over stage 4, and the parity of Q_e.
Environment: BOUNDS (stage boundaries of the run, default "4.25,44.25,144.25"), FIGW, FIGH (figure size, in), WR (width
ratios trace : spectrum : parity), GH (row gap), GL, GR (left and right edges of the grid).
"""
import argparse
import csv
import glob
import os
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter

from reproduce import paths
from reproduce.figures import plotstyle

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--fig8", default=str(paths.work("logs", "fig", "d512-ss-stat-s0-ep395-h1-fig8.npz")),
                help="fig_rollout_data.py output (npz)")
ap.add_argument("--trace", default=str(paths.work("figdata", "gx-trace-h1.npz")), help="GX heat-flux trace of the run (npz: t, Q)")
ap.add_argument("--members", default=str(paths.work("long_rollout", "st-heldout-h1-ae3-d512-s5L5n-ep59La-aedecm8f-s2",
                                                    "w*_m*.npz")), help="glob of the all-stage rollout member files")
ap.add_argument("--parity", default=str(paths.work("figdata", "parity-d512-sst-oracle.csv")), help="parity_csv.py output")
ap.add_argument("--out", default=str(paths.work("fig", "rollout-short.pdf")), help="output figure")
args = ap.parse_args()
d = np.load(args.fig8, allow_pickle=True)
g = np.load(args.trace)
files = sorted(glob.glob(args.members))
assert files, args.members
rows = list(csv.DictReader(open(args.parity)))
out = Path(args.out)
out.parent.mkdir(parents=True, exist_ok=True)
bounds = [float(x) for x in os.environ.get("BOUNDS", "4.25,44.25,144.25").split(",")]
t4 = bounds[-1]

plt.rcParams.update({"font.size": 7, "font.family": "serif"})
plotstyle.apply()   # sans-serif (Linux Biolinum) for text and math
C_GX, C_OR, C_RO = "black", "#ff7f0e", "#1f77b4"
C_ION, C_EL = "#1f77b4", "#d62728"
BND = dict(color="#7b3294", lw=1.0, ls=(0, (3, 1.5)), zorder=1.5)  # stage boundaries
QN = [r"$Q_\mathrm{i}$", r"$Q_\mathrm{e}$"]
# FIGW, FIGH and WR (trace : spectrum : parity width ratios) from the environment. With the defaults the tight crop
# trims the figure to 5.8 in, so LaTeX scales it up to the text width (3.1 in tall); the paper's settings
# GH=0.46 GL=0.06 GR=0.995 FIGH=2.2 WR=2.6,1.3,0.85 fill the width (printed 2.28 in tall).
FIGW, FIGH = float(os.environ.get("FIGW", 7.0)), float(os.environ.get("FIGH", 2.55))
WR = [float(x) for x in os.environ.get("WR", "2.5,1,1").split(",")]
fig = plt.figure(figsize=(FIGW, FIGH))
outer = fig.add_gridspec(2, 1, hspace=float(os.environ.get("GH", 0.34)), left=float(os.environ.get("GL", 0.125)), right=float(os.environ.get("GR", 0.9)))


def style(ax):
    # on every log axis, light lines at 1-9 x each decade (minor ticks, unlabelled), so decades skipped by the major
    # labels also get a line
    ax.grid(True, which="major", color="0.8", lw=0.4)
    for axis, a in (("x", ax.xaxis), ("y", ax.yaxis)):
        if a.get_scale() == "log":
            a.set_minor_locator(LogLocator(base=10, subs=np.arange(1, 10), numticks=100))
            a.set_minor_formatter(NullFormatter())
            ax.grid(True, which="minor", axis=axis, color="0.9", lw=0.3)
            ax.tick_params(axis=axis, which="minor", length=0)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def spectrum(ax, members, ref, oracle=None, xlabel=True):
    ky = np.arange(len(ref))
    for s in members:
        ax.plot(ky[1:], s[1:], color=C_RO, lw=0.5, alpha=0.6)
    if oracle is not None:
        ax.plot(ky[1:], oracle[1:], color=C_OR, lw=0.8)
    ax.plot(ky[1:], ref[1:], color=C_GX, lw=0.9)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_ylabel(r"$|\Phi|^2$ spectrum", labelpad=1)
    if xlabel:
        ax.set_xlabel(r"$k_y$ index", labelpad=1)
    else:
        ax.tick_params(labelbottom=False)
    ax.tick_params(pad=1)
    style(ax)


def parity(ax, j, legend):
    kq, kr = (("Qi_gx", "ratio_i"), ("Qe_gx", "ratio_e"))[j]
    x = np.array([float(r[kq]) for r in rows]); y = x * np.array([float(r[kr]) for r in rows])
    ion = np.array([r["regime"] == "ion" for r in rows])
    lo, hi = min(x.min(), y.min()) / 1.6, max(x.max(), y.max()) * 1.6
    ax.plot([lo, hi], [lo, hi], color="black", lw=0.6, zorder=1)
    ax.scatter(x[ion], y[ion], s=6, marker="o", color=C_ION, lw=0, zorder=3, label="Ion-dominated")
    ax.scatter(x[~ion], y[~ion], s=7, marker="^", facecolors="none", edgecolors=C_EL, lw=0.6,
               zorder=2, label="Electron-dominated")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(f"GX {QN[j]}", labelpad=1); ax.set_ylabel(f"Surrogate {QN[j]}", labelpad=1)
    ax.tick_params(pad=1)
    style(ax)
    if legend:
        ax.legend(frameon=False, fontsize=6.2, ncol=1, loc="lower left", bbox_to_anchor=(-0.05, 0.98),
                  handletextpad=0.1, borderpad=0.1, borderaxespad=0.1, labelspacing=0.2)


# ---- row 1: start at the onset of stage 4, stage-4 stepper
r1 = outer[0].subgridspec(2, 3, width_ratios=WR, hspace=0.12, wspace=0.30)
t0 = float(d["ss_start"]); tmax = 600.0
for j in range(2):
    ax = fig.add_subplot(r1[j, 0])
    for m in range(d["roll_Q"].shape[0]):
        ax.plot(d["roll_t"][m], d["roll_Q"][m, :, j], color=C_RO, lw=0.5, alpha=0.6,
                label="Rollouts (8)" if m == 0 else None)
    ax.plot(d["or_t"], d["or_Q"][:, j], color=C_OR, lw=0.6, label="Decoder")
    ax.plot(d["gx_t"], d["gx_Q"][:, j], color=C_GX, lw=0.8, label="GX")
    ax.axvline(t0, **BND)
    ax.set_yscale("log"); ax.set_ylabel(QN[j], labelpad=1)
    hi = np.percentile(d["gx_Q"][d["gx_t"] > t0, j], 99) * 2.5
    ax.set_ylim(hi / 12, hi); ax.set_xlim(0, tmax)
    ax.yaxis.set_minor_formatter(NullFormatter())
    style(ax)
    ax.tick_params(labelbottom=False, pad=1)
    if j == 0:
        ax.set_title("Start in stage 4", loc="left", fontsize=7, pad=2)
        ax.legend(frameon=False, ncol=3, loc="lower left", bbox_to_anchor=(0.36, 0.95), fontsize=6.2,
                  handlelength=1.2, columnspacing=0.8, handletextpad=0.3, borderpad=0.1)
spectrum(fig.add_subplot(r1[:, 1]), d["spec_roll"], d["spec_gx"], d["spec_or"], xlabel=False)
parity(fig.add_subplot(r1[:, 2]), 0, True)

# ---- row 2: start in linear growth, all-stage stepper
r2 = outer[1].subgridspec(2, 3, width_ratios=WR, hspace=0.12, wspace=0.30)
mem = []
for f in files:
    z = np.load(f)
    t = float(z["offset"]) + (z["phys_k"] + 1) * float(z["dt"])
    mem.append((t, z["Q"], z["S"]))
t_start = float(np.load(files[0])["offset"])
for j in range(2):
    ax = fig.add_subplot(r2[j, 0])
    for t, Q, S in mem:
        k = t <= tmax
        ax.plot(t[k], np.where(Q[k, j] > 0, Q[k, j], np.nan), color=C_RO, lw=0.5, alpha=0.6)
    q = np.where(g["Q"][:, j] > 0, g["Q"][:, j], np.nan)
    ax.plot(g["t"], q, color=C_GX, lw=0.8)
    for b in bounds:
        ax.axvline(b, **BND)
    ax.set_yscale("log"); ax.set_ylabel(QN[j], labelpad=1)
    hi = np.nanpercentile(q[g["t"] > t4], 99) * 2.5
    ax.set_ylim(hi / 3000, hi); ax.set_xlim(0, tmax)
    ax.yaxis.set_minor_formatter(NullFormatter())
    style(ax); ax.tick_params(pad=1)
    if j == 0:
        ax.set_title("Start in stage 2 (linear growth)", loc="left", fontsize=7, pad=2)
        ax.tick_params(labelbottom=False)
    else:
        ax.set_xlabel("Time", labelpad=1)
    # read-outs for the text
    lvl = float(np.nanmean(q[g["t"] >= t4]))
    t_gx = float(g["t"][np.argmax(np.nan_to_num(q) >= 0.5 * lvl)])
    t_ro = [float(t[np.argmax(Q[:, j] >= 0.5 * lvl)]) for t, Q, S in mem]
    print(QN[j], "GX stage-4 mean", round(lvl, 3), "rollouts",
          round(float(np.mean([Q[(t >= t4) & (t <= tmax), j].mean() for t, Q, S in mem])), 3),
          "| first time at half the stage-4 level: GX", round(t_gx, 1), "rollouts median", round(float(np.median(t_ro)), 1),
          "range", round(min(t_ro), 1), round(max(t_ro), 1), "| start", t_start)
spectrum(fig.add_subplot(r2[:, 1]), [S[(t >= t4) & (t <= tmax)].mean(0) for t, Q, S in mem], d["spec_gx"])
parity(fig.add_subplot(r2[:, 2]), 1, False)
fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
