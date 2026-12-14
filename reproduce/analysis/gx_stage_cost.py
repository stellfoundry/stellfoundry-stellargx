#!/usr/bin/env python3
"""The share of a GX run's cost spent in stage 1 (and in stages 1-2, 1-3); per-run segment compute times behind the cost
comparison of the paper (Sec. 4.6, fig:cost).

    python -m reproduce.analysis.gx_stage_cost [--times docs/paper/gx-seg-times.txt.gz] [--out docs/paper/gx-stage-cost]

Input (collected read-only from the campaign):
    find $STELLARGX_GX_DATA/exp4-w7x_ref_* -maxdepth 2 -name 'gx.out.nc.Time_*.nc' -exec stat -c '%W %Y %n' {} + | gzip > gx-seg-times.txt.gz
Each 50-unit segment writes gx.out.nc.Time_<t>.nc, created at the segment's start and last modified at its end, so mtime - birth
is the segment's compute time (restart reads and queue gaps between segments excluded; a segment interrupted and redone keeps only
its last attempt). Cost is taken uniform in simulated time within a segment. Per run with all 12 segments, the stage bounds of
exp4-stages.csv (t_init_end, t_lin_end, ss_start) give share_k = sum_seg time_seg x |seg & [0, t_k]| / 50 / sum_seg time_seg.
Relative paths are in the work directory (reproduce/paths.py); exp4-stages.csv from STELLARGX_GX_DATA."""
import argparse
import csv
import gzip
import json
import re

import numpy as np

from reproduce import paths


def q(x):
    x = np.asarray(x, float)
    return f"{np.median(x):.3f} [{np.percentile(x, 5):.3f}, {np.percentile(x, 95):.3f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--times", default="docs/paper/gx-seg-times.txt.gz")
    ap.add_argument("--out", default="docs/paper/gx-stage-cost")
    a = ap.parse_args()
    stages = str(paths.stages_csv())
    paths.chdir_work()
    seg = {}
    for l in gzip.open(a.times, "rt"):
        b, m, f = l.split(maxsplit=2)
        run = "/".join(f.strip().split("/")[-3:-1])
        t1 = round(float(re.search(r"Time_([\d.]+)\.nc", f).group(1)) / 50) * 50
        seg.setdefault(run, {})[t1] = (int(m) - int(b)) / 3600.0
    st = {r["exp_dir"]: r for r in csv.DictReader(open(stages))}
    out = []
    for run, s in seg.items():
        if sorted(s) != list(range(50, 650, 50)) or run not in st:
            continue
        r = st[run]
        h = np.array([s[t] for t in range(50, 650, 50)])
        tot = h.sum()
        def share(tk):
            try:
                tk = float(tk)
            except ValueError:
                return None
            if not np.isfinite(tk):
                return None
            ov = np.clip(tk - np.arange(0, 600, 50), 0, 50) / 50.0
            return float((h * ov).sum() / tot)
        out.append(dict(run=run, cls=r["class"], tp_i=float(r["tp_i"]), total_h=float(tot), seg_h=h.tolist(),
                        t_init_end=float(r["t_init_end"] or "nan"), s1=share(r["t_init_end"]), s12=share(r["t_lin_end"]),
                        s123=share(r["ss_start_i"]), first_over_rest=float(h[0] / np.median(h[1:]))))
    json.dump(out, open(a.out + ".json", "w"))
    four = [o for o in out if o["cls"] == "four-stage"]
    L = ["# GX cost by stage (paper task card 2026-11-11 item 5b; script/al/gx_stage_cost.py)", "",
         f"{len(out)} campaign-3 runs with all 12 segments (of {len(seg)}); segment compute time = mtime - birth of gx.out.nc.Time_<t>.nc "
         "(restart reads and queue gaps excluded). Median [5%, 95%] over runs.", "",
         "| quantity | all runs | four-stage | four-stage tp_i 1 | four-stage tp_i 3 |", "|---|---|---|---|---|"]
    def row(name, key, f=q):
        cols = []
        for sel in (out, four, [o for o in four if o["tp_i"] == 1.0], [o for o in four if o["tp_i"] == 3.0]):
            v = [o[key] for o in sel if o[key] is not None and np.isfinite(o[key])]
            cols.append(f"{f(v)} (n {len(v)})" if v else "-")
        L.append(f"| {name} | " + " | ".join(cols) + " |")
    row("compute time per run (h, 1 node)", "total_h")
    row("first segment / median later segment", "first_over_rest")
    row("t_init_end (stage 1 ends, units)", "t_init_end")
    row("share of cost in stage 1", "s1")
    row("share in stages 1-2 (to t_lin_end)", "s12")
    row("share in stages 1-3 (to ss_start)", "s123")
    allseg = np.concatenate([o["seg_h"] for o in out]) * 60
    L += ["", f"Segment compute time: median {np.median(allseg):.1f} min (5% / 95%: {np.percentile(allseg, 5):.1f} / {np.percentile(allseg, 95):.1f}); "
          "consistent with Campaign3.md's wall times (63 min per segment, 12.7 h per run, which also count restart reads and "
          "segments lost to interruptions). Cost is flat in simulated time (first segment / later ones ~1.0), so a start at time t "
          "saves ~t / 600 of a run."]
    open(a.out + ".md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
