"""Figure 10 (fig:scaling, paper/fig/scaling-row.pdf), single column, three panels in one row: autoencoder training at
scale on Frontier.

usage: python -m reproduce.figures.fig_scaling_row [--scaling <csv>] [--io <csv>] [--steptime <csv>] [--out <pdf>]
  --scaling   default $STELLARGX_WORK/docs/hpc/aes-scaling.csv
  --io        default $STELLARGX_WORK/docs/hpc/aes-io-ab.csv
  --steptime  default $STELLARGX_WORK/figdata/steptime.csv
  --out       default $STELLARGX_WORK/fig/scaling-row.pdf
The paper figure used the defaults.

The three input tables are measurements entered by hand from the training jobs' logs; they are results and do not ship
with the repository:
  aes-io-ab.csv   one row per I/O benchmark arm (columns job, date, arm, loader, readers, fabric, nodes, ranks, latent,
                  steps, steps_s, windows_s, data_wait_s, fwd_bwd_s, data_share, broadcast, note). Jobs launched by reproduce/slurm/job-aes2-io-ab.sh (stellargx.gx_vit training, one random
                  snapshot per GPU per step), per-step phase medians printed by stellargx.gx_vit's GPTL timer callback
                  (AES_STEP_TIMES=1); the steps 20-120 rates were read from the TensorBoard event wall times and are
                  given in the note column ("steps 20-120: X steps/s") when steps_s counts from the first step.
  aes-scaling.csv one row per (series, node count): series, nodes, gpus, frames_in_store, steps_per_s, windows_per_s
                  (snapshots per second), windows_per_s_per_node, efficiency_vs_smallest, source (run name); panel (b)
                  draws the series "round2-aes2w d512 scaling points, Lightning per-step broadcast off ..." (80, 160, 320,
                  560 nodes; job-aes2-io-ab.sh with the 22 TB subset in the store and the per-step broadcast off).
  steptime.csv    per-step phase medians (s) of the same scaling jobs: series, nodes, obtain_batch, wait, forward,
                  backward, optimizer, sum, measured_step, job (GPTL timer callback, AES_STEP_TIMES=1); panel (c) draws the
                  series "broadcast off".

(a) File system against the in-memory store (DDStore): optimizer steps per second over steps 20-120, broadcast off at
    both node counts. 20 nodes / 160 GPUs, 3.3 TB subset (38,384 snapshots): the three arms of one allocation (row job
    6132746): Lustre with 2 and with 6 loader processes per GPU, DDStore with 2 threads. 560 nodes / 4,480 GPUs, 240 TB
    (2,799,636 snapshots): Lustre with 6 loader processes (row 6134542) and DDStore with 2 threads (row 6142030), both
    logging every 50 steps, separate allocations. Hatches as well as colour, so the two kinds read in grey print.
(b) Throughput against node count: d512, store with 2 loader threads, the 22 TB subset (258,600 snapshots) at every node
    count, per-step broadcast of the training framework off; dotted line: ideal scaling from 80 nodes.
(c) Seconds per step by phase (batch acquisition, wait, forward, backward, optimizer) at each node count, broadcast off.
"""
import argparse
import csv
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import LogLocator, NullFormatter

from reproduce import paths
from reproduce.figures import plotstyle

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--scaling", default=str(paths.work("docs", "hpc", "aes-scaling.csv")), help="weak-scaling table (panel b)")
ap.add_argument("--io", default=str(paths.work("docs", "hpc", "aes-io-ab.csv")), help="I/O benchmark table (panel a)")
ap.add_argument("--steptime", default=str(paths.work("figdata", "steptime.csv")), help="per-step phase table (panel c)")
ap.add_argument("--out", default=str(paths.work("fig", "scaling-row.pdf")), help="output figure")
args = ap.parse_args()
out = Path(args.out)
out.parent.mkdir(parents=True, exist_ok=True)
rows = list(csv.DictReader(open(args.scaling))); IO = list(csv.DictReader(open(args.io)))
plt.rcParams.update({"font.size": 7, "font.family": "serif", "hatch.linewidth": 0.7})
plotstyle.apply()   # sans-serif (Linux Biolinum) for text and math
W, H = 3.35, 1.42
fig = plt.figure(figsize=(W, H))
bx = fig.add_axes([0.075, 0.24, 0.255, 0.50])
ax = fig.add_axes([0.435, 0.24, 0.20, 0.50])

# ---- (a) file system against the store
C_FS, C_ST = "0.62", "#1D8A6F"
H_FS, H_ST = "////", "...."
HATCH = {C_FS: H_FS, C_ST: H_ST}
def rate(job, arm):
    """Steady-state optimizer steps/s over steps 20-120 (the first steps are noisy): the note's "steps 20-120: X steps/s"
    when the steps_s column counts from the first step, else steps_s."""
    r = next(r for r in IO if r["job"] == job and r["arm"] == arm)
    note = r.get("note", "")
    m = re.match(r"(?:steps 10-120; )?steps 20-120: ([0-9.]+) steps/s", note)  # value given in the note
    if m:
        return float(m[1])
    assert note.startswith("steps 20-120;"), (job, arm, note)  # the steps_s column itself is steps 20-120
    return float(r["steps_s"])
# Rows of aes-io-ab.csv (keyed by job and arm), broadcast off at both node counts. 20 nodes: the three arms of job
# 6132746 (one allocation). 560 nodes: Lustre with six readers, 6134542 (logging every 50 steps; per-step logging stalled
# rank 0 and every rank behind it), and DDStore, 6142030 (logging every 50 steps as well; 0.57 steps/s, the same as with
# per-step logging). The table's broadcast-on rows are not drawn.
bars = [(0.0, rate("6132746", "L2"), C_FS, "2", None),
        (1.0, rate("6132746", "L6"), C_FS, "6", None),
        (2.0, rate("6132746", "D2"), C_ST, "2", None),
        (3.5, rate("6134542", "L6"), C_FS, "6", None),
        (4.5, rate("6142030", "D2"), C_ST, "2", None)]
for x, v, c, lab, txt in bars:
    bx.bar(x, v, 0.8, color=c, edgecolor="white", lw=0.4, hatch=HATCH[c])
    bx.text(x, v + 0.02, txt or f"{v:.2f}", ha="center", va="bottom", fontsize=5.4, color="0.15", linespacing=0.9)
    print(f"(a) {lab!r}: {v:.3f}")
bx.set_xticks([b[0] for b in bars]); bx.set_xticklabels([b[3] for b in bars], fontsize=5.6)
bx.tick_params(axis="x", length=0, pad=1.5); bx.tick_params(axis="y", labelsize=5.6, length=2, pad=1.2)
bx.set_xlabel("Readers or threads per GPU", fontsize=6.2, labelpad=1)
bx.set_xlim(-0.6, 5.1); bx.set_ylim(0, 1.75); bx.set_yticks([0, 0.5, 1.0])
bx.set_ylabel("Steps per second", fontsize=6.2, labelpad=1.5)
for x0, t in ((1.0, "20 nodes\n3.3 TB"), (4.0, "560 nodes\n240 TB")):  # inside the top of the panel; decimal TB
    bx.text(x0, 1.0, t, transform=bx.get_xaxis_transform(), ha="center", va="top", fontsize=5.6, color="0.15",
            linespacing=0.95)
bx.axvline(2.75, color="0.8", lw=0.5)
bx.grid(True, axis="y", color="0.88", lw=0.4); bx.set_axisbelow(True)
bx.spines[["top", "right"]].set_visible(False)
bx.legend(handles=[Patch(facecolor=C_FS, edgecolor="white", hatch=H_FS, label="File system"),
                   Patch(facecolor=C_ST, edgecolor="white", hatch=H_ST, label="In-memory store")], frameon=False,
          fontsize=5.2, loc="lower left", bbox_to_anchor=(-0.05, 1.0), ncol=1, handlelength=1.4, handleheight=0.9,
          columnspacing=0.8, handletextpad=0.4, borderaxespad=0.0, labelspacing=0.15)

# ---- (b) throughput against node count, round 2 only
COL = "#d62728"
# the "80-node repeats" rows are not series points
r = [x for x in rows if x["series"].startswith("round2-aes2w d512 scaling points") and "broadcast off" in x["series"]
     and "repeats" not in x["series"]]
n = [int(x["nodes"]) for x in r]; w = [float(x["windows_per_s"]) for x in r]
assert n == [80, 160, 320, 560]
ax.plot([n[0], n[-1]], [w[0], w[0] * n[-1] / n[0]], color=COL, lw=0.7, ls=":")
ax.plot(n, w, marker="s", color=COL, lw=1.0, ms=3)
ax.annotate(r[-1]["efficiency_vs_smallest"], (n[-1], w[-1]), textcoords="offset points", xytext=(-4, -9), fontsize=5.6,
            color="0.15", ha="center")
print("(b) round 2", list(zip(n, w)))
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xticks(n); ax.set_xticklabels([str(k) for k in n]); ax.minorticks_off()
ax.set_yticks([500, 1000, 2000, 4000]); ax.set_yticklabels(["500", "1,000", "2,000", "4,000"])
ax.yaxis.set_minor_locator(LogLocator(subs=range(2, 10))); ax.yaxis.set_minor_formatter(NullFormatter())
ax.set_xlim(65, 690); ax.set_ylim(450, 5500)
ax.tick_params(labelsize=5.6, length=2, pad=1.2)
ax.set_xlabel("Nodes (8 GPUs each)", fontsize=6.2, labelpad=1); ax.set_ylabel("Snapshots per second", fontsize=6.2, labelpad=1)
ax.legend(handles=[Line2D([], [], color=COL, marker="s", ms=3, lw=1.0, label="Measured"),
                   Line2D([], [], color=COL, lw=0.7, ls=":", label="Ideal")], frameon=False, fontsize=5.8,
          loc="lower left", bbox_to_anchor=(-0.05, 1.0), ncol=1, handlelength=1.6, columnspacing=0.8,
          handletextpad=0.4, borderaxespad=0.0, labelspacing=0.15)
ax.grid(True, which="major", color="0.85", lw=0.4); ax.grid(True, which="minor", axis="y", color="0.93", lw=0.3)
ax.set_axisbelow(True); ax.spines[["top", "right"]].set_visible(False)
for a, t, dx in ((bx, "(a)", -0.30), (ax, "(b)", -0.55)):
    a.text(dx, 1.30, t, transform=a.transAxes, fontsize=7, va="bottom", ha="left")
# (c) to the right of (b), same height
cx = fig.add_axes([0.775, 0.24, 0.215, 0.50])
with open(args.steptime) as stream:
    phases = [row for row in csv.DictReader(stream) if row["series"] == "broadcast off"]
parts = [("obtain_batch", "Batch", "#4477aa"), ("wait", "Wait", "#a8cbe2"),
         ("forward", "Forward", "#228833"), ("backward", "Backward", "#e6b75c"),
         ("optimizer", "Optimizer", "#905391")]
for i, row in enumerate(phases):
    offset = 0
    for key, label, color in parts:
        value = float(row[key])
        cx.barh(i, value, left=offset, height=.7, color=color, label=label if i==0 else None)
        offset += value
cx.set_yticks(range(len(phases)), [row['nodes'] for row in phases]); cx.set_ylabel("Nodes", fontsize=6.2, labelpad=1)
cx.invert_yaxis()
cx.set_xlabel("Seconds per step", fontsize=6.2, labelpad=1)
cx.set_xticks([0, 0.5, 1.0, 1.5]); cx.set_xticklabels(["0", "0.5", "1", "1.5"])
cx.tick_params(labelsize=5.6, length=2, pad=1)
cx.spines[["top", "right"]].set_visible(False)
cx.legend(ncol=2, frameon=False, loc="lower left", bbox_to_anchor=(-0.30, 1.0),
          fontsize=5.0, columnspacing=.6, handlelength=.8, handletextpad=.3, labelspacing=0.1, borderaxespad=0.0)
cx.text(-.62, 1.30, "(c)", transform=cx.transAxes, fontsize=7, va="bottom")
fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
