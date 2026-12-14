"""Figure 5 (fig:data, paper/fig/data-overview-col-short.pdf), single column: campaign coverage and stage-4 heat fluxes.

usage: python -m reproduce.figures.fig_data_overview_col [--dataset <csv>] [--out <pdf>]
  --dataset  default $STELLARGX_WORK/figdata/dataset.csv, written by python -m reproduce.figures.figdata dataset
             (one row per GX run of the campaign: geometry, radial position, split, stage class, stage-4 mean fluxes)
  --out      default $STELLARGX_WORK/fig/data-overview-col-short.pdf
The paper figure used the defaults (3.35 x 2.30 in).

(a) One cell = one geometry at one radial position = 8 runs. Fill: number of the 8 runs that reach stage 4 (class
    "four-stage" of exp4-stages.csv), one sequential hue. Split: held-out cells outlined in the colours of panel (b);
    the dot marks the cell of the further reference run excluded from training (H2: geometry 21, s = 0.379).
(b) Stage-4 mean Q_i and Q_e of the 1,186 four-stage runs, hollow circles coloured by split; the two heat-flux regimes
    are labelled in place (ion-dominated runs have Q_i > Q_e on all 1,186 runs).
"""
import argparse
import collections
import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.patches import Rectangle
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D

from reproduce import paths
from reproduce.figures import plotstyle

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--dataset", default=str(paths.work("figdata", "dataset.csv")), help="dataset.csv (figdata.py dataset)")
ap.add_argument("--out", default=str(paths.work("fig", "data-overview-col-short.pdf")), help="output figure")
args = ap.parse_args()
D = list(csv.DictReader(open(args.dataset))); out = Path(args.out)
out.parent.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 7, "font.family": "serif"})
plotstyle.apply()   # sans-serif (Linux Biolinum) for text and math
SPLITS = [("training", "Training", "0.45"),
          ("held-out radius", "Held-out radial positions", "#D55E00"),
          ("held-out geometry", "Held-out geometries", "#1f77b4")]
PT = {k: c for k, _, c in SPLITS}
# sequential, one hue (purple), light -> dark for 4 .. 8 runs reaching stage 4
SEQ = ["#efedf5", "#cbc9e2", "#9e9ac8", "#756bb1", "#54278f"]
cmap = ListedColormap(SEQ); norm = BoundaryNorm(np.arange(3.5, 9.5, 1.0), cmap.N)

# 2.30 in tall: panel (a) 0.83 in, panel (b) 0.95 in (an earlier layout was 2.95 in, with a square panel (b))
W, H = 3.35, 2.30
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0.105, 1.49 / H, 0.74, 0.83 / H])
cax = fig.add_axes([0.875, 1.58 / H, 0.022, 0.65 / H])
bx = fig.add_axes([0.16, 0.20 / H, 0.49, 0.95 / H])

# (a) coverage grid, colour = runs reaching stage 4
S = sorted({float(d["s"]) for d in D})
held = sorted({int(d["ref"]) for d in D if d["set"] == "held-out geometry"})
refs = sorted({int(d["ref"]) for d in D} - set(held)) + held
xpos = {r: i + (0.45 + 0.35 * held.index(r) if r in held else 0.0) for i, r in enumerate(refs)}
cell = {}; n4 = collections.Counter(); n = collections.Counter()
for d in D:
    k = (int(d["ref"]), float(d["s"])); cell[k] = d["set"]; n[k] += 1; n4[k] += d["class"] == "four-stage"
assert set(n.values()) == {8} and min(n4.values()) >= 4
for (r, s), st in cell.items():
    x, y = xpos[r], S.index(s)
    ax.add_patch(Rectangle((x - 0.47, y - 0.45), 0.94, 0.90, facecolor=cmap(norm(n4[(r, s)])), edgecolor="none"))
for (r, s), st in cell.items():   # outlines on top, so neighbouring fills do not cover them
    if st != "training":
        x, y = xpos[r], S.index(s)
        ax.add_patch(Rectangle((x - 0.47, y - 0.45), 0.94, 0.90, facecolor="none", edgecolor=PT[st], lw=1.0, zorder=3))
ax.plot([xpos[21] + 0.30], [S.index(0.379) + 0.26], marker="o", ms=1.6, color="white", mec="black", mew=0.4, zorder=4)
ax.set_xlim(-0.6, max(xpos.values()) + 0.6); ax.set_ylim(-0.6, len(S) - 0.4)
ax.set_xticks([xpos[r] for r in refs]); ax.set_xticklabels([str(r) for r in refs], fontsize=5.2)
ax.set_yticks(range(0, len(S), 3)); ax.set_yticklabels([f"{S[i]:.2f}" for i in range(0, len(S), 3)], fontsize=5.2)
ax.tick_params(length=0, pad=1.2)
for sp in ax.spines.values():
    sp.set_visible(False)
ax.set_xlabel("Geometry (equilibrium index)", labelpad=1, fontsize=6.5)
ax.set_ylabel("Radial position $s$", labelpad=1, fontsize=6.5)
ax.set_title("(a) Runs reaching stage 4, of 8 per cell", fontsize=7, loc="left", pad=2)
cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, ticks=range(4, 9))
cb.ax.tick_params(labelsize=5.2, length=0, pad=1.2); cb.outline.set_visible(False)

# (b) stage-4 mean fluxes, hollow circles
F = [d for d in D if d["class"] == "four-stage"]
qi = np.array([float(d["Qi"]) for d in F]); qe = np.array([float(d["Qe"]) for d in F])
ion = np.array([float(d["tprim_i"]) == 3.0 for d in F]); st = np.array([d["set"] for d in F])
assert ((qi > qe) == ion).all()
lo, hi = min(qi.min(), qe.min()) / 1.5, max(qi.max(), qe.max()) * 1.5
bx.plot([lo, hi], [lo, hi], color="0.3", lw=0.5, zorder=1)
for z, (key, lab, c) in enumerate(SPLITS):
    k = st == key
    bx.scatter(qi[k], qe[k], s=5 if key == "training" else 7, marker="o", facecolors="none", edgecolors=c,
               lw=0.35 if key == "training" else 0.55, alpha=0.6 if key == "training" else 0.95,
               zorder={"training": 2, "held-out geometry": 3, "held-out radius": 4}[key])  # orange (32 runs) on top
    print(lab, "ion-dominated", int((k & ion).sum()), "electron-dominated", int((k & ~ion).sum()))
bx.set_xscale("log"); bx.set_yscale("log"); bx.set_xlim(lo, hi); bx.set_ylim(lo, hi)
bx.text(3.0, 0.08, "Ion-\ndominated", fontsize=6.2, color="0.15", ha="left", va="top")
bx.text(0.0021, 1.2, "Electron-\ndominated", fontsize=6.2, color="0.15", ha="left", va="bottom", linespacing=0.95)
bx.text(16.0, 30.0, r"$Q_\mathrm{e} = Q_\mathrm{i}$", fontsize=5.8, color="0.3", ha="right", va="bottom")
bx.set_xlabel(r"GX $Q_\mathrm{i}$, stage-4 mean", labelpad=1, fontsize=6.5)
bx.set_ylabel(r"GX $Q_\mathrm{e}$, stage-4 mean", labelpad=1, fontsize=6.5)
bx.set_title("(b) Mean heat fluxes, 1,186 runs", fontsize=7, loc="left", pad=2)
for a in (bx.xaxis, bx.yaxis):
    a.set_major_locator(matplotlib.ticker.LogLocator(base=10, numticks=12))
    a.set_minor_locator(matplotlib.ticker.LogLocator(base=10, subs=np.arange(2, 10), numticks=100))
    a.set_minor_formatter(matplotlib.ticker.NullFormatter())
bx.grid(True, which="major", color="0.85", lw=0.4); bx.grid(True, which="minor", color="0.93", lw=0.3); bx.set_axisbelow(True)
bx.spines[["top", "right"]].set_visible(False); bx.tick_params(pad=1.2, length=2.0, labelsize=5.4)

# split legend, for both panels: outline colour in (a), circle colour in (b); hollow circles as the points of (b)
fig.legend(handles=[Line2D([], [], ls="", marker="o", ms=4.5, mfc="none", mec=c, mew=0.9, label=l.replace(" ", "\n", 1)
                           if l != "Training" else l) for _, l, c in SPLITS],
           frameon=False, fontsize=6.2, loc="center left", bbox_to_anchor=(0.68, 0.68 / H), labelspacing=0.45,
           handletextpad=0.5, borderaxespad=0.0)
print({k: sum(v == k for v in cell.values()) for k in PT}, "cells; four-stage runs", int(sum(n4.values())))
fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
