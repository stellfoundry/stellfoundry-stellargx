"""Derived data of Figure 5 (fig:data): one row per GX run of the campaign with its split and stage-4 mean fluxes.

usage: python -m reproduce.figures.figdata [dataset] [--stages <csv>] [--out <csv>]
  --stages  default $STELLARGX_GX_DATA/exp4-stages.csv (python -m reproduce.pipeline.analyze_stages: stage boundaries,
            classes and stage-4 mean fluxes of the 1,360 runs)
  --out     default $STELLARGX_WORK/figdata/dataset.csv (read by fig_data_overview_col.py)

Columns: ref, s, zeta, fprim, tprim_i, set, class, Qi, Qe. set is the data split of Sec. 4.1: "held-out geometry" for
equilibria 27 and 172, "held-out radius" for the four held-out radial positions of equilibrium 21 (s = 0.126, 0.295,
0.463, 0.632; the held-out geometry-21 runs of config/eval/T-shear.txt), "training" otherwise (this includes the further
reference run H2, geometry 21 at s = 0.379, which fig_data_overview_col.py marks with a dot).

Only the "dataset" section of the original script is kept: its other sections (survival curves, start-stage pass
rates, lead-time errors) fed figures that are not in the paper.
"""
import argparse
import csv
from pathlib import Path

from reproduce import paths


def write(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)
    print("wrote", path, len(rows), "rows")


def dataset(stages, out):
    held_s = {"0.126", "0.295", "0.463", "0.632"}  # held-out radial positions of geometry 21 (config/eval/T-shear.txt)
    rows = []
    for r in csv.DictReader(open(stages)):
        st = "held-out geometry" if r["ref"] in ("27", "172") else \
             "held-out radius" if (r["ref"] == "21" and r["s"] in held_s) else "training"
        rows.append([r["ref"], r["s"], r["z"], r["fp"], r["tp_i"], st, r["class"], r["Qmean_i"], r["Qmean_e"]])
    write(out, ["ref", "s", "zeta", "fprim", "tprim_i", "set", "class", "Qi", "Qe"], rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", nargs="*", default=["dataset"], help="section(s) to write: dataset (the only one)")
    ap.add_argument("--stages", help="exp4-stages.csv (default $STELLARGX_GX_DATA/exp4-stages.csv)")
    ap.add_argument("--out", default=str(paths.work("figdata", "dataset.csv")), help="output csv")
    a = ap.parse_args()
    if set(a.what) - {"dataset"}:
        ap.error(f"unknown section(s) {sorted(set(a.what) - {'dataset'})}; only 'dataset' is kept")
    if "dataset" in a.what:
        dataset(a.stages or paths.stages_csv(), Path(a.out))
