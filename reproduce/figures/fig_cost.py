"""Figure 9 (fig:cost, paper/fig/cost.pdf), single column: total node-hours against the number of forecast cases.

usage: python -m reproduce.figures.fig_cost [--out <pdf>] [--recompute [--stage-cost <json>] [--stages <csv>]]
  --out         default $STELLARGX_WORK/fig/cost.pdf
  --recompute   also recompute the GX shares 0.309 and 0.097 (and the onset times t ~ 190 and t ~ 58 of the text) from the
                per-segment compute times and the stage boundaries, and print them next to the constants (the figure is
                always drawn from the constants below, which are the paper's values)
  --stage-cost  default $STELLARGX_WORK/docs/paper/gx-stage-cost.json (python -m reproduce.analysis.gx_stage_cost:
                per run, the compute hours seg_h of its twelve 50-unit segments)
  --stages      default $STELLARGX_GX_DATA/exp4-stages.csv (python -m reproduce.pipeline.analyze_stages)
The paper figure used the defaults (no data are read without --recompute).

Constants (Sec. 4.7):
  GX     12.7 node-hours per run: median wall time of a 600-unit GX run of the campaign (5% / 95%: 10.2 / 15.4 h), from
         the campaign job records, including restart reads; the segment compute times of gx-stage-cost.json, which
         exclude them, give a median of 12.5 (printed by --recompute).
  ROLL   0.120 node-hours for eight 500-unit continuations on one node: median wall time of 1,316 rollout units of the
         held-out evaluation (431 s, including model load, encoding and writes), from the job records.
  TRAIN  11,125 node-hours, the one-time autoencoder training cost: the three training runs of the released autoencoder
         (first run 5,304, ended by the sign flip at epoch 8; rerun from epoch 7 3,838; decoder retraining 1,983), with
         node-hours per run from reproduce.analysis.aes_hpc_table.
  CAMP   17,300 node-hours, the GX data campaign: sum of all GX run times, including segments lost to interruptions,
         from the campaign job records.
  0.309  median share of a GX run's compute time spent before the stage-4 onset of BOTH species, max(ss_start_i,
         ss_start_e), on the 1,186 four-stage runs (onset median t ~ 190): PRE = 0.309 x 12.7 = 3.92 node-hours.
  0.097  median share spent before the end of linear growth (t_lin_end) on the 680 ion-dominated (tprim_i = 3)
         four-stage runs (median t_lin_end ~ 58): PRE_LIN_ION = 0.097 x 12.7 = 1.23 node-hours.
  Share of a run spent before time t: cost is taken uniform in simulated time within each 50-unit segment,
  share(t) = sum_k seg_h[k] * clip(t - 50 k, 0, 50) / 50 / sum_k seg_h[k]  (gx_stage_cost.py; see stage_shares()).
Per case: stage-4 start 3.92 + 0.12 = 4.04 node-hours (3.1x cheaper than GX); linear-growth start on ion-dominated runs
1.23 + 0.12 = 1.35 node-hours (9.4x). Break-even (printed): 11,125 / (12.7 - 4.04) = 1,285 and 28,425 / 8.66 = 3,284
cases; 11,125 / (12.7 - 1.35) = 980.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

from reproduce import paths
from reproduce.figures import plotstyle


def stage_shares(stage_cost_json, stages_csv):
    """Recompute the GX cost shares of the text from per-segment compute times and stage boundaries.

    Returns a dict: share_s4 (median share before max(ss_start_i, ss_start_e), four-stage runs), t_s4 (median of that
    onset), n_s4; share_lin_ion (median share before t_lin_end, four-stage runs with tprim_i = 3), t_lin_ion, n_lin_ion;
    total_h (median compute hours per run, four-stage runs)."""
    st = {r["exp_dir"]: r for r in csv.DictReader(open(stages_csv))}
    edges = np.arange(0, 600, 50)

    def share(h, t):
        return float((h * np.clip(t - edges, 0, 50) / 50.0).sum() / h.sum())

    s4, t4, sl, tl, tot = [], [], [], [], []
    for o in json.load(open(stage_cost_json)):
        r = st.get(o["run"])
        if r is None or r["class"] != "four-stage":
            continue
        h = np.asarray(o["seg_h"], float)
        assert len(h) == 12, o["run"]
        tot.append(h.sum())
        t = max(float(r["ss_start_i"]), float(r["ss_start_e"]))
        s4.append(share(h, t)); t4.append(t)
        if float(r["tp_i"]) == 3.0:
            t = float(r["t_lin_end"])
            sl.append(share(h, t)); tl.append(t)
    return dict(share_s4=float(np.median(s4)), t_s4=float(np.median(t4)), n_s4=len(s4),
                share_lin_ion=float(np.median(sl)), t_lin_ion=float(np.median(tl)), n_lin_ion=len(sl),
                total_h=float(np.median(tot)))


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--out", default=str(paths.work("fig", "cost.pdf")), help="output figure")
ap.add_argument("--recompute", action="store_true", help="recompute 0.309 / 0.097 and the onset times; print the comparison")
ap.add_argument("--stage-cost", default=str(paths.work("docs", "paper", "gx-stage-cost.json")), help="gx_stage_cost.py output")
ap.add_argument("--stages", help="exp4-stages.csv (default $STELLARGX_GX_DATA/exp4-stages.csv)")
args = ap.parse_args()
out = Path(args.out)
out.parent.mkdir(parents=True, exist_ok=True)
GX, ROLL, TRAIN, CAMP = 12.7, 0.120, 11125.0, 17300.0
SHARE_S4, SHARE_LIN_ION = 0.309, 0.097
if args.recompute:
    R = stage_shares(args.stage_cost, args.stages or paths.stages_csv())
    print(f"share of a GX run before the stage-4 onset of both species: constant {SHARE_S4}, recomputed {R['share_s4']:.4f} "
          f"(n {R['n_s4']} four-stage runs; median onset t = {R['t_s4']:.2f}, text: t ~ 190)")
    print(f"share before t_lin_end, ion-dominated four-stage runs: constant {SHARE_LIN_ION}, recomputed "
          f"{R['share_lin_ion']:.4f} (n {R['n_lin_ion']}; median t_lin_end = {R['t_lin_ion']:.2f}, text: t ~ 58)")
    print(f"median segment compute time per run (four-stage): {R['total_h']:.3f} h (GX constant {GX}: campaign wall time)")
    print(f"node-hours per case with the recomputed shares: stage 4 {R['share_s4'] * GX + ROLL:.2f} (constant "
          f"{SHARE_S4 * GX + ROLL:.2f}), linear growth {R['share_lin_ion'] * GX + ROLL:.2f} (constant {SHARE_LIN_ION * GX + ROLL:.2f})")
PRE = SHARE_S4 * GX
PRE_LIN_ION = SHARE_LIN_ION * GX
per = PRE + ROLL
per_lin = PRE_LIN_ION + ROLL
C_LIN = "#2ca02c"
n = np.logspace(0, 4.3, 300)
plt.rcParams.update({"font.size": 6.5, "font.family": "serif"})
plotstyle.apply()   # sans-serif (Linux Biolinum) for text and math
# 1.104 in tall, as tall as the flux-memory figure in the column
fig, ax = plt.subplots(figsize=(3.35, 1.104))   # same height as the flux-memory figure in the column
ax.plot(n, GX * n, color="black", lw=1.1)
ax.plot(n, TRAIN + per * n, color="#1f77b4", lw=1.0, label="Start in stage 4")
ax.plot(n, TRAIN + CAMP + per * n, color="#1f77b4", lw=1.0, ls="--", label="Stage 4, with data campaign")
ax.plot(n, TRAIN + per_lin * n, color=C_LIN, lw=1.1, ls=":", label="Linear growth, ion-dominated")
for c0, off, ha, va in ((TRAIN, (5, -3), "left", "top"), (TRAIN + CAMP, (-4, 3), "right", "bottom")):
    x = c0 / (GX - per); y = GX * x
    ax.plot([x], [y], marker="o", ms=3.2, color="#D55E00", zorder=5)
    ax.annotate(f"{round(x, -2):,.0f}", (x, y), textcoords="offset points", xytext=off, ha=ha, va=va, fontsize=6, color="0.15")
    print(f"crossing at {x:.0f} predictions, {y:.0f} node-h")
x = TRAIN / (GX - per_lin); y = GX * x
ax.plot([x], [y], marker="o", ms=3.2, color="#D55E00", zorder=5)
ax.annotate(f"{round(x, -2):,.0f}", (x, y), textcoords="offset points", xytext=(-3, -4), ha="right", va="top", fontsize=6, color="0.15")
print(f"linear-growth start (ion-dominated): {per_lin:.2f} node-h per case ({GX / per_lin:.1f}x), crossing at {x:.0f}")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(1, 2e4); ax.set_ylim(10, 3e5); ax.set_yticks([1e1, 1e3, 1e5]); ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
ax.set_xlabel("Forecast cases", labelpad=1); ax.set_ylabel("Node-hours", labelpad=1)
ax.grid(True, which="major", color="0.85", lw=0.4); ax.set_axisbelow(True)
# light grid lines at 1-9 x each decade on both axes (no minor tick marks)
for _a in (ax.xaxis, ax.yaxis):
    _a.set_minor_locator(matplotlib.ticker.LogLocator(base=10, subs=np.arange(1, 10), numticks=100))
    _a.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.tick_params(which="minor", length=0)
ax.grid(True, which="minor", color="0.92", lw=0.3)
ax.spines[["top", "right"]].set_visible(False); ax.tick_params(pad=1.2, length=2.0, labelsize=5.8)
ax.legend(frameon=False, fontsize=5.4, loc="lower right", handlelength=1.8, borderaxespad=0.1, labelspacing=0.1,
          handletextpad=0.4, title="Surrogate", title_fontsize=5.4, alignment="left")
ax.text(12, GX * 12 * 1.9, "GX", fontsize=6, color="black", ha="right", va="bottom")
fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
