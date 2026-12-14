"""Figure 2 (fig:stages, paper/fig/stages-fig1h.pdf), single column: the four stages of a GX run on its heat-flux trace.

usage: HEIGHT=1.253 python -m reproduce.figures.fig_stages [--trace <npz>] [--out <pdf>]
  --trace  default $STELLARGX_WORK/figdata/gx-trace-ref3-s0547.npz, written by
           python -m reproduce.figures.gx_trace --run exp4-w7x_ref_3/exp-n125-s0.547-z0.0-fp0.5-0.5-tp3.0-3.0 \
               --output figdata/gx-trace-ref3-s0547.npz
           (t, Q (time, 2: ion, electron): HeatFlux_st of the run's gx.out.nc segments, every 0.25 units)
  --out    default $STELLARGX_WORK/fig/stages-fig1h.pdf
The paper figure used HEIGHT=1.253 (same printed height as Fig. 1 at column width); the other settings are defaults.

Run exp4-w7x_ref_3/exp-n125-s0.547-z0.0-fp0.5-0.5-tp3.0-3.0 (training geometry 3), chosen from 339 ion-dominated runs
with a steady stage 4 for its clear overshoot (Q_i peak 2.9x the stage-4 mean at t ~ 57, dip to 0.61x). Linear y axis.
Stage boundaries of that run (exp4-stages.csv): 2.25, 40.25, 110.25 (BOUNDS).
Stage spans in light tints of four hues, Q_i dark red, Q_e blue (GREY=1: grey spans, black/blue lines). Over stage 4
(onset to the end of the run, as the paper's mean and standard deviation) a dotted line at each species' mean and a band
of +-1 standard deviation, labelled at the right edge, and the overshoot peak labelled (GUIDES=0 omits them).
Environment: BOUNDS (stage boundaries), STARTS (rollout-start triangles), LOG=1 (log y axis), GREY=1, GUIDES=0|1,
HEIGHT (figure height, in), SHORT=0 (1.75 in instead of the default 1.35 in).
The earlier version (run H1 = exp4-w7x_ref_21/exp-n125-s0.463-z0.0-fp0.5-0.5-tp3.0-3.0, log axis, triangles at the two
rollout starts 24.25 and 144.25) is drawn with
  GREY=1 LOG=1 BOUNDS=4.25,44.25,144.25 STARTS=24.25,144.25 python -m reproduce.figures.fig_stages \
      --trace figdata/gx-trace-h1.npz --out out.pdf
"""
import argparse
import os
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from reproduce import paths
from reproduce.figures import plotstyle

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--trace", default=str(paths.work("figdata", "gx-trace-ref3-s0547.npz")), help="GX heat-flux trace (npz: t, Q)")
ap.add_argument("--out", default=str(paths.work("fig", "stages-fig1h.pdf")), help="output figure")
args = ap.parse_args()
g = np.load(args.trace); out = Path(args.out)
out.parent.mkdir(parents=True, exist_ok=True)
b = [float(x) for x in os.environ.get("BOUNDS", "2.25,40.25,110.25").split(",")]
starts = [float(x) for x in os.environ.get("STARTS", "").split(",") if x]
LOG = os.environ.get("LOG") == "1"
GREY = os.environ.get("GREY") == "1"
GUIDES = os.environ.get("GUIDES", "0" if LOG else "1") == "1"
t, Q = g["t"], g["Q"]
TMAX = 400.0
plt.rcParams.update({"font.size": 8, "font.family": "serif"})
plotstyle.apply()   # sans-serif (Linux Biolinum) for text and math
# figure height: 1.35 in (SHORT=0: 1.75 in); HEIGHT overrides it in inches (paper: 1.253, the height of Fig. 1)
FIG_H = float(os.environ["HEIGHT"]) if "HEIGHT" in os.environ else (1.75 if os.environ.get("SHORT") == "0" else 1.35)
fig, ax = plt.subplots(figsize=(3.0 if GUIDES else 3.35, FIG_H))   # guide labels ~0.35 in
edges = [0.0] + b + [TMAX]
shade = ["0.84", "0.95", "0.84", "0.95"] if GREY else ["#e0e0e0", "#dce9f5", "#fbe0c6", "#e1f0dc"]
names = ["1", "2: linear growth", "3: saturation", "4: quasi-steady"]
if not GREY:   # wording of Churchill et al., PPCF 68 105043, Fig. 1; mechanism-neutral
    names[2] = "3: nonlinear saturation"
for i in range(4):
    ax.axvspan(edges[i], edges[i + 1], color=shade[i], lw=0, zorder=0)
k = t <= TMAX
LINES = ((0, r"$Q_\mathrm{i}$", "black", "-"), (1, r"$Q_\mathrm{e}$", "#1f77b4", "--")) if GREY else \
        ((0, r"$Q_\mathrm{i}$", "#b2182b", "-"), (1, r"$Q_\mathrm{e}$", "#2166ac", "--"))
for s, lab, col, ls in LINES:
    q = np.where(Q[k, s] > 0, Q[k, s], np.nan) if LOG else Q[k, s]
    ax.plot(t[k], q, color=col, ls=ls, lw=1.0, label=lab)
ax.set_xlim(0, TMAX)
if LOG:
    ax.set_yscale("log"); ax.set_ylim(1e-4, 2e3); ax.set_yticks([1e-4, 1e-2, 1e0, 1e2])
else:
    ax.set_ylim(0, np.nanmax(Q[k, 0]) * 1.25)
ytxt = 0.965
for i in (2, 3):
    if i == 2 and not LOG:   # short figure: start "3: saturation" at its band so it clears the vertical stage-1/2 labels
        ax.text(edges[i] + 3, ytxt, names[i], transform=ax.get_xaxis_transform(), ha="left", va="top", fontsize=6.8)
        continue
    if i == 3 and not LOG:   # right of the longer stage-3 label
        ax.text(edges[i] + 0.72 * (edges[i + 1] - edges[i]), ytxt, names[i], transform=ax.get_xaxis_transform(), ha="center",
                va="top", fontsize=6.8)
        continue
    ax.text((edges[i] + edges[i + 1]) / 2, ytxt, names[i], transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=6.8)
if LOG:
    ax.text(edges[1] + 0.3 * (edges[2] - edges[1]), ytxt, names[1], transform=ax.get_xaxis_transform(), ha="center", va="top",
            fontsize=6.8, rotation=90)
    ax.annotate("1: initial\ntransient", xy=(b[0] / 2, 3e-4), xytext=(62, 6e-4), fontsize=6.8, ha="left", va="center",
                linespacing=0.9, arrowprops=dict(arrowstyle="-", lw=0.5, color="0.2", shrinkA=1, shrinkB=0))
else:
    # stage 1 is a sliver at t < 2.25: label it vertically just right of it, stage 2 further right, both from the bottom
    # (Q_i stays below 0.1 of the axis there) so they clear the stage-3 label at the top
    ax.text(edges[1] + 0.72 * (edges[2] - edges[1]), 0.16, names[1], transform=ax.get_xaxis_transform(), ha="center",
            va="bottom", fontsize=6.2, rotation=90)
    ax.annotate("1: initial transient", xy=(b[0] / 2, 0.02), xycoords=ax.get_xaxis_transform(),
                xytext=(edges[1] + 0.27 * (edges[2] - edges[1]), 0.16), textcoords=ax.get_xaxis_transform(),
                fontsize=6.2, ha="center", va="bottom", rotation=90,
                arrowprops=dict(arrowstyle="-", lw=0.5, color="0.2", shrinkA=0, shrinkB=0))
if GUIDES:
    k4 = t >= b[2]
    for s, (_, _, col, _) in enumerate(LINES):
        m, sd = Q[k4, s].mean(), Q[k4, s].std()
        print(f"stage-4 mean {'ie'[s]}: {m:.2f} +- {sd:.2f}")
        ax.axhspan(m - sd, m + sd, xmin=b[2] / TMAX, xmax=1, color=col, alpha=0.13, lw=0, zorder=1)
        ax.hlines(m, b[2], TMAX, colors=col, lw=0.8, ls=":", zorder=2)
        sub = "i" if s == 0 else "e"
        ax.text(TMAX * 1.01, m, rf"$\overline{{Q}}_\mathrm{{{sub}}}\pm\sigma$", fontsize=6.5, color=col, va="center",
                ha="left", clip_on=False)
if GUIDES and not LOG:
    j = int(np.argmax(np.where(k, Q[:, 0], -np.inf)))
    ax.annotate("overshoot", xy=(t[j], Q[j, 0]), xytext=(t[j] + 22, Q[j, 0] * 0.93), fontsize=6.5, ha="left", va="center",
                arrowprops=dict(arrowstyle="-", lw=0.5, color="0.2", shrinkA=1, shrinkB=1.5))
if starts:
    ax.plot(starts, [ax.get_ylim()[0]] * len(starts), marker="^", ls="", ms=5, color="#D55E00", clip_on=False, zorder=5)
ax.set_xlabel("Time", labelpad=1); ax.set_ylabel("Heat flux", labelpad=1)
ax.legend(frameon=False, fontsize=7, loc="lower right" if LOG else "center right", handlelength=1.8, borderaxespad=0.3,
          labelspacing=0.2)
ax.spines[["top", "right"]].set_visible(False); ax.tick_params(pad=1.5, length=2.5)
fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
