"""Figure 6 (fig:state, paper/fig/state-shares-short.pdf), single column: velocity-space energy shares of run H1 (share
of each species' energy per Hermite-Laguerre coefficient (m, l), l = 0, 1) for GX, the decoder on the true latents and
the rollouts of seed 0 (72 frames). The density maps described in the text are drawn by fig_state.py.

usage: FIGH=1.0 python -m reproduce.figures.fig_state_shares [--moments <json>] [--fig8 <npz>] [--out <pdf>]
  --moments  default $STELLARGX_WORK/logs/eval/roll-moment-d512-ep395.json (python -m reproduce.analysis.roll_moment_check);
             key "heldout-h1": "GX", "AE on true latents", "roll ae2-d512-ss-stat-xtq3-s0-ep395-aedec", each with "share"
             (species, coefficient)
  --fig8     optional: logs/fig/d512-ss-stat-s0-ep395-h1-fig8.npz (fig_rollout_data.py). Adds a top row with the ion
             density of run H1 at t = 392 from GX and from the decoder on the latent of that snapshot (snap_gx, snap_ae),
             each in units of its own RMS, as in fig_state.py (not used in the paper)
  --out      default $STELLARGX_WORK/fig/state-shares-short.pdf
The paper figure used FIGH=1.0 (figure height in inches; default 1.20) and no --fig8.
"""
import argparse
import json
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
ap.add_argument("--moments", default=str(paths.work("logs", "eval", "roll-moment-d512-ep395.json")),
                help="roll_moment_check.py output (json)")
ap.add_argument("--fig8", help="optional fig_rollout_data.py npz: adds the GX / decoder density maps")
ap.add_argument("--out", default=str(paths.work("fig", "state-shares-short.pdf")), help="output figure")
args = ap.parse_args()
M = json.load(open(args.moments))["heldout-h1"]
out = Path(args.out)
out.parent.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 8, "font.family": "serif"})
plotstyle.apply()   # sans-serif (Linux Biolinum) for text and math
C_GX, C_OR, C_RO = "black", "#ff7f0e", "#1f77b4"

keys = [("GX", "GX", C_GX, "o", 4.2), ("AE on true latents", "Decoder", C_OR, "s", 3.4),
        ("roll ae2-d512-ss-stat-xtq3-s0-ep395-aedec", "Rollouts", C_RO, "x", 3.6)]
lab = [f"{mm},{l}" for mm in range(4) for l in range(2)]
idx = [4 * mm + l for mm in range(4) for l in range(2)]  # Laguerre l = 0, 1 hold nearly all of the energy
xs = np.arange(len(idx))
if args.fig8:   # top row: GX and decoder density maps; bottom row: energy shares
    d = np.load(args.fig8, allow_pickle=True)
    W, H = 3.33, 3.02
    fig = plt.figure(figsize=(W, H))
    mside, my = 1.12, 1.66                                   # map side and bottom edge, inches
    mx = [0.42, 0.42 + mside + 0.10]
    for j, (k, title) in enumerate((("snap_gx", "GX"), ("snap_ae", "Decoder"))):
        ax = fig.add_axes([mx[j] / W, my / H, mside / W, mside / H])
        x = d[k][0]; x = x / x.std()
        im = ax.imshow(x.T, origin="lower", cmap="RdBu_r", vmin=-3, vmax=3, interpolation="nearest", aspect="auto")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"{title}, $t = {float(d['snap_t']):.0f}$", fontsize=7.5, pad=3)
        ax.set_xlabel("$x$", labelpad=1)
        if j == 0:
            ax.set_ylabel("$y$", labelpad=1)
    cax = fig.add_axes([(mx[1] + mside + 0.07) / W, my / H, 0.06 / W, mside / H])
    cb = fig.colorbar(im, cax=cax, ticks=[-3, 0, 3]); cb.ax.tick_params(labelsize=6.5, length=2, pad=1.5)
    cb.set_label("Ion density / RMS", fontsize=7, labelpad=1)
    fig.text(0.01, 1.0, "(a)", fontsize=8, va="top")
    fig.text(0.01, 1.60 / H, "(b)", fontsize=8, va="top")
    axes = [fig.add_axes([0.42 / W, 0.42 / H, 1.40 / W, 0.95 / H])]
    axes.append(fig.add_axes([(0.42 + 1.40 + 0.08) / W, 0.42 / H, 1.40 / W, 0.95 / H], sharey=axes[0]))
else:
    # figure height FIGH in inches (default 1.20; paper: 1.0)
    fig, axes = plt.subplots(1, 2, figsize=(3.33, float(os.environ.get("FIGH", 1.20))), sharey=True, gridspec_kw=dict(wspace=0.06))
for s, (ax, name) in enumerate(zip(axes, ["Ions", "Electrons"])):
    for key, lb, c, mk, ms in keys:
        y = np.array(M[key]["share"][s])[idx]
        ax.plot(xs, 100 * y, ls="", marker=mk, ms=0.85 * ms, color=c, mfc="none" if mk != "x" else c, mew=0.9, label=lb, zorder=3)
        if lb == "GX":
            print(name, "GX", np.round(100 * y, 1))
        if lb == "Decoder":
            print(name, "decoder", np.round(100 * y, 1))
    ax.set_yscale("log"); ax.set_ylim(0.08, 100); ax.set_xlim(-0.6, len(idx) - 0.4)
    ax.set_yticks([0.1, 1, 10, 100])
    ax.set_xticks(xs); ax.set_xticklabels(lab, fontsize=5.0, rotation=0)
    ax.set_xlabel("Coefficient $(m, l)$", labelpad=1)
    ax.set_title(name, fontsize=7.5, pad=3)
    ax.grid(True, which="major", axis="y", color="0.85", lw=0.4); ax.set_axisbelow(True)
    ax.yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(1, 10), numticks=100))
    ax.yaxis.set_minor_formatter(NullFormatter()); ax.tick_params(axis="y", which="minor", length=0)
    ax.grid(True, which="minor", axis="y", color="0.92", lw=0.3)
    ax.grid(True, which="major", axis="x", color="0.92", lw=0.3)
    ax.spines[["top", "right"]].set_visible(False); ax.tick_params(pad=1.5, length=2.5)
    if s == 0:
        ax.set_ylabel("Share of energy (%)", labelpad=1)
    else:
        ax.tick_params(labelleft=False)
        ax.legend(frameon=False, fontsize=6.5, loc="lower left", handletextpad=0.1, labelspacing=0.2, borderaxespad=0.1)
fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
