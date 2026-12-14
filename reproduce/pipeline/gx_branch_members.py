"""Member list of the 188 held-out runs (the GX restart-branch ensemble; input of fit_level_head.py).

usage: python -m reproduce.pipeline.gx_branch_members > $STELLARGX_WORK/config/eval/gx-branch-members.csv

One row per held-out run of the paper (<work>/config/eval/T-shear.txt and T-geo.txt less EXCLUDED.txt: 188 runs).
Reads only; writes to stdout.
  ss_start : max(ss_start_i, ss_start_e) of $STELLARGX_GX_DATA/exp4-stages.csv
  t_c      : first checkpoint of the campaign (every 50 units) at or after ss_start
  units    : 600 - t_c, the length of the branch
  regime   : ion-driven (tp_i = 3) or electron-driven (tp_i = 1)
  checkpoint : the campaign's restart file at t_c (to be copied, never moved)
"""
import csv, glob, math, os, re, sys

from reproduce.paths import gx_data, stages_csv, work

GX = str(gx_data())
HC = str(work("config", "eval"))

excl = {l.split()[0] for l in open(f"{HC}/EXCLUDED.txt") if l.strip() and not l.startswith("#")}
tags = [l.split()[:2] for s in ("T-shear", "T-geo") for l in open(f"{HC}/{s}.txt") if l.strip()]
tags = [(t, y) for t, y in tags if t not in excl]


def run_of(yaml):
    """The campaign run directory named in the tag's evaluation config (expdir_glob_patterns)."""
    m = re.findall(r"exp4-w7x_ref_\d+/exp-n125-[\w.\-]+", open(os.path.join(os.path.dirname(os.path.dirname(HC)), yaml)).read())
    assert len(set(m)) == 1, (yaml, m)
    return m[0]


rows = {r["exp_dir"]: r for r in csv.DictReader(open(stages_csv()))}

w = csv.writer(sys.stdout)
w.writerow(["tag", "regime", "exp4_dir", "ss_start", "t_c", "units", "checkpoint"])
for t, y in tags:
    d = run_of(y)
    r = rows[d]
    ss = max(float(r["ss_start_i"]), float(r["ss_start_e"]))
    tc = int(50 * math.ceil(ss / 50.0))
    ck = sorted(glob.glob(f"{GX}/{d}/gx.restart.nc.Time_{tc}.*.nc"))
    w.writerow([t, "ion" if float(r["tp_i"]) == 3.0 else "electron", d, f"{ss:.1f}", tc, 600 - tc,
                os.path.basename(ck[0]) if len(ck) == 1 else f"MISSING({len(ck)})"])
