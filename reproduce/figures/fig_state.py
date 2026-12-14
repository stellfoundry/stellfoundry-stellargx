"""State figure, full width (paper/fig/state.pdf; not in the submitted paper, which shows only the energy shares,
fig_state_shares.py, and describes these maps in the text of Sec. 4.2): what the decoded distribution function looks like.

usage: python -m reproduce.figures.fig_state [--fig8 <npz>] [--moments <json>] [--gx500 <npz>] [--out <pdf>]
  --fig8     default $STELLARGX_WORK/logs/fig/d512-ss-stat-s0-ep395-h1-fig8.npz (fig_rollout_data.py): ion density in
             real space at the outboard midplane of run H1, from GX (snap_gx), from the decoder on the latent of the
             same snapshot (snap_ae) and from a rollout about 100 time units later (snap_roll). Each panel is in units
             of its own RMS.
  --moments  default $STELLARGX_WORK/logs/eval/roll-moment-d512-ep395.json (python -m reproduce.analysis.roll_moment_check):
             share of the energy of each species per Hermite-Laguerre coefficient (m, l), run H1, for GX, the decoder on
             the true latents and the rollouts of seed 0 (72 frames).
  --gx500    optional, e.g. figdata/gx-h1-dens-t500.npz (gx_density_frame.py): GX's own density at t = 500.00, the frame
             nearest the rollout snapshot. With it the left half has four square maps (titles on two lines) and the
             right half moves right; without it the three-map layout is drawn.
  --out      default $STELLARGX_WORK/fig/state.pdf
"""
import argparse
import json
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
ap.add_argument("--moments", default=str(paths.work("logs", "eval", "roll-moment-d512-ep395.json")),
                help="roll_moment_check.py output (json)")
ap.add_argument("--gx500", help="optional gx_density_frame.py output (npz): a fourth map")
ap.add_argument("--out", default=str(paths.work("fig", "state.pdf")), help="output figure")
args = ap.parse_args()
d = np.load(args.fig8, allow_pickle=True)
M = json.load(open(args.moments))["heldout-h1"]
out = Path(args.out)
out.parent.mkdir(parents=True, exist_ok=True)
G5 = np.load(args.gx500) if args.gx500 else None
plt.rcParams.update({"font.size": 8, "font.family": "serif"})
plotstyle.apply()   # sans-serif (Linux Biolinum) for text and math
C_GX, C_OR, C_RO = "black", "#ff7f0e", "#1f77b4"
# Layout in inches (colour bar as tall as the maps, the two halves of equal width). Left half: three square maps and the
# colour bar; right half: two coefficient panels of the same height.
W, m = 7.0, 0.90                       # figure width, side of a map
MW4 = 0.72                             # four-map layout: side of a map
if G5 is not None:
    m = MW4  # square maps in the four-map layout
BOT, TOP = 0.42, (0.30 if G5 is not None else 0.17)   # room for tick labels / titles
Hh = BOT + m + TOP
fig = plt.figure(figsize=(W, Hh))
ax_at = lambda x, w: fig.add_axes([x / W, BOT / Hh, w / W, m / Hh])
panels = [("snap_gx", f"GX, $t = {float(d['snap_t']):.0f}$"), ("snap_ae", f"Decoder, $t = {float(d['snap_t']):.0f}$"),
          ("snap_roll", f"Rollout, $t = {float(d['snap_roll_t']):.0f}$")]
maps = {k: d[k][0] for k, _ in panels}
mw = m                                 # width of a map
if G5 is not None:
    panels.append(("gx500", f"GX, $t = {float(G5['t']):.0f}$"))
    maps["gx500"] = G5["dens"][0]
    panels = [(k, t.replace(", ", "\n")) for k, t in panels]
    mw = MW4
x0, gap = 0.15, 0.06
for j, (k, title) in enumerate(panels):
    ax = ax_at(x0 + j * (mw + gap), mw)
    x = maps[k]; x = x / x.std()
    im = ax.imshow(x.T, origin="lower", cmap="RdBu_r", vmin=-3, vmax=3, interpolation="nearest", aspect="auto")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title, fontsize=7.5, pad=3, **({} if G5 is None else dict(linespacing=1.0)))
    ax.set_xlabel("$x$", labelpad=2)
    if j == 0:
        ax.set_ylabel("$y$", labelpad=2)
    print(k, "kurtosis", float((x ** 4).mean() / (x ** 2).mean() ** 2))
n = len(panels)
cax = ax_at(x0 + n * mw + (n - 1) * gap + 0.05, 0.06)
cb = fig.colorbar(im, cax=cax, ticks=[-3, 0, 3]); cb.ax.tick_params(labelsize=6.5, length=2, pad=1.5)
cb.set_label("Ion density / RMS", fontsize=7, labelpad=1)

keys = [("GX", "GX", C_GX, "o", 4.2), ("AE on true latents", "Decoder", C_OR, "s", 3.4),
        ("roll ae2-d512-ss-stat-xtq3-s0-ep395-aedec", "Rollouts", C_RO, "x", 3.6)]
lab = [f"{mm},{l}" for mm in range(4) for l in range(2)]
xr, pg = (W / 2 + 0.45 if G5 is None else 4.22), 0.08   # left edge of the right half's axes, gap between its panels
pw = (W - xr - pg - 0.02) / 2
for s, name in enumerate(["Ions", "Electrons"]):
    ax = ax_at(xr + s * (pw + pg), pw)
    idx = [4 * mm + l for mm in range(4) for l in range(2)]  # Laguerre l = 0, 1 hold nearly all of the energy
    xs = np.arange(len(idx))
    for key, lb, c, mk, ms in keys:
        y = np.array(M[key]["share"][s])[idx]
        ax.plot(xs, 100 * y, ls="", marker=mk, ms=ms, color=c, mfc="none" if mk != "x" else c, mew=0.9, label=lb, zorder=3)
    ax.set_yscale("log"); ax.set_ylim(0.08, 100); ax.set_xlim(-0.6, len(idx) - 0.4)
    ax.set_yticks([0.1, 1, 10, 100])  # every decade labelled (the square-map layout makes the panels shorter)
    ax.set_xticks(xs); ax.set_xticklabels(lab, fontsize=6, rotation=90)
    ax.set_xlabel("Coefficient $(m, l)$", labelpad=1)
    ax.set_title(name, fontsize=7.5, pad=3)
    ax.grid(True, which="major", axis="y", color="0.85", lw=0.4); ax.set_axisbelow(True)
    # light grid lines at 1-9 x each decade, and at each coefficient
    ax.yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(1, 10), numticks=100))
    ax.yaxis.set_minor_formatter(NullFormatter()); ax.tick_params(axis="y", which="minor", length=0)
    ax.grid(True, which="minor", axis="y", color="0.92", lw=0.3)
    ax.grid(True, which="major", axis="x", color="0.92", lw=0.3)
    ax.spines[["top", "right"]].set_visible(False); ax.tick_params(pad=1.5, length=2.5)
    if s == 0:
        ax.set_ylabel("Share of energy (%)", labelpad=1)
    else:
        ax.tick_params(labelleft=False)
        # lower left, clear of the (2,0) markers
        ax.legend(frameon=False, fontsize=6.5, loc="lower left", handletextpad=0.1, labelspacing=0.2, borderaxespad=0.1)
fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
