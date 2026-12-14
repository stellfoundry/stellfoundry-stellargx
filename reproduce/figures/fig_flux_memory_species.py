"""Figure 8 (fig:flux-memory, paper/fig/flux-memory.pdf), single column: heat-flux correlation time relative to GX for
the 92 electron-dominated held-out runs, (a) ion flux, (b) electron flux; decoded GX snapshots and rollouts with the true
and with the predicted amplitude, against the 0.6-1.5 band of the fluctuation criterion.

usage: python -m reproduce.figures.fig_flux_memory_species [--data <csv>] [--out <pdf>]
  --data  default $STELLARGX_WORK/figdata/corrtime-species.csv (python -m reproduce.analysis.heldout_corrtime_species;
          its ion columns equal decoded_ar / true_ar / geometry_ar of heldout-fluctuations.csv)
  --out   default $STELLARGX_WORK/fig/flux-memory.pdf
The paper figure used the defaults.
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter
import numpy as np

from reproduce import paths
from reproduce.figures import plotstyle

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--data", default=str(paths.work("figdata", "corrtime-species.csv")), help="heldout_corrtime_species.py output")
ap.add_argument("--out", default=str(paths.work("fig", "flux-memory.pdf")), help="output figure")
args = ap.parse_args()
out = Path(args.out)
out.parent.mkdir(parents=True, exist_ok=True)
rows = [r for r in csv.DictReader(open(args.data)) if r["drive"] == "electron"]
assert len(rows) == 92
plt.rcParams.update({"font.size": 7, "font.family": "serif"})
plotstyle.apply()   # sans-serif (Linux Biolinum) for text and math
# each panel width:height = golden ratio; x title placed under the gap between the panels
GOLD = (1 + 5 ** 0.5) / 2
fig, axes = plt.subplots(1, 2, figsize=(3.35, 1.25), sharey=True, gridspec_kw=dict(wspace=0.12))
ARMS = [("decoded", "Decoded GX snapshots", "0.25", "-"),
        ("true", "Rollout, true amplitude", "#ab441a", "--"),
        ("geometry", "Rollout, predicted amplitude", "#1e6190", "-")]
for ax, s, title in zip(axes, "ie", ("(a) Ion heat flux", "(b) Electron heat flux")):
    ax.axvspan(0.6, 1.5, color="0.93", lw=0, zorder=0)   # the fluctuation criterion's band
    for key, label, color, style in ARMS:
        x = np.sort([float(r[f"{key}_{s}_ar"]) for r in rows])
        ax.step(x, np.arange(1, len(x) + 1) / len(x), where="post", label=label, color=color, ls=style, lw=1.0)
        print(s, key, "median %.2f" % np.median(x))
    ax.axvline(1, lw=0.6, ls=":", color="0.4")
    ax.set_xscale("log"); ax.set_xlim(0.28, 28)
    ax.xaxis.set_major_locator(FixedLocator([0.5, 1, 2, 4, 8, 16]))
    ax.xaxis.set_minor_locator(FixedLocator([]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_ylim(0, 1.02); ax.set_box_aspect(1 / GOLD)
    # grid lines at the x ticks (powers of two) and every 0.25 in fraction
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.grid(True, which="major", color="0.88", lw=0.35); ax.set_axisbelow(True)
    ax.set_title(title, fontsize=7, loc="left", pad=2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=5.8, length=2, pad=1.2)
axes[0].set_ylabel("Fraction of cases", fontsize=6.5, labelpad=1)
axes[0].set_xlabel("Correlation time / GX", fontsize=6.5, labelpad=1.5)
axes[0].xaxis.set_label_coords(1.06, -0.17)
h, l = axes[0].get_legend_handles_labels()
# legend no wider than the two panels, so the bounding box (and the column) is set by the panels and they sit centred
fig.legend(h, ["Decoded GX", "Rollout, true amplitude", "Rollout, predicted amplitude"], frameon=False, fontsize=5.3,
           ncol=3, loc="lower center", bbox_to_anchor=(1.06, 1.17), bbox_transform=axes[0].transAxes, handlelength=1.3,
           columnspacing=0.6, handletextpad=0.3, borderaxespad=0.0)
fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
