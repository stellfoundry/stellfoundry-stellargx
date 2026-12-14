"""Parity data of Figure 7 (fig:rollout, right panels): GX stage-4 mean heat fluxes and the predicted / GX ratios of the
stochastic stage-4 stepper on the 188 held-out runs: arm d512-sst-oracle, the population rollouts with the true level
(the "true level" rollouts of tab:pop; seed 0, epoch 395, four stage-4 starts x two members x 1000 steps).

Reads the score files that stellargx.long_rollout's score mode wrote for that arm, one directory per run,
  long_rollout/prob-score/hc-d512-sst-oracle/<run>-ep395-aedec/score.json
and takes from each
  Qi_gx, Qe_gx        truth.Q_mean (stage-4 mean of the GX run, ion and electron)
  ratio_i, ratio_e    <roll key>.all.Q_bias_ion, Q_bias_el (time-mean flux of all windows and members / GX mean)
  ref                 the equilibrium index from the run name (heldout-h1 / -h3: 21)
  regime              "ion" when Qi_gx > Qe_gx, else "electron" (on the four-stage runs of the campaign this is the same as
                      tprim_i = 3, see fig_data_overview_col.py)
Rows are in the order of the sorted directory names.

usage: python -m reproduce.figures.parity_csv [--scores <dir>] [--out <csv>]
  --scores  default $STELLARGX_WORK/long_rollout/prob-score/hc-d512-sst-oracle
  --out     default $STELLARGX_WORK/figdata/parity-d512-sst-oracle.csv
"""
import argparse
import csv
import json
import os
import re

from reproduce import paths


def ref_of(run):
    if run.startswith("heldout-h"):
        return 21
    return int(re.match(r"ref(\d+)-", run).group(1))


def rows(scores):
    out = []
    for name in sorted(os.listdir(scores)):
        f = os.path.join(scores, name, "score.json")
        if not os.path.isfile(f):
            continue
        d = json.load(open(f))
        roll = [k for k in d if k != "truth"]
        assert len(roll) == 1, (f, roll)
        run = re.sub(r"-ep\d+-aedec$", "", name)
        qi, qe = d["truth"]["Q_mean"]
        al = d[roll[0]]["all"]
        out.append([run, ref_of(run), "ion" if qi > qe else "electron", qi, qe, al["Q_bias_ion"], al["Q_bias_el"]])
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", default=str(paths.work("long_rollout", "prob-score", "hc-d512-sst-oracle")))
    ap.add_argument("--out", default=str(paths.work("figdata", "parity-d512-sst-oracle.csv")))
    a = ap.parse_args()
    R = rows(a.scores)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["run", "ref", "regime", "Qi_gx", "Qe_gx", "ratio_i", "ratio_e"])
        w.writerows(R)
    print(a.out, len(R), "runs:", sum(r[2] == "ion" for r in R), "ion-dominated,", sum(r[2] == "electron" for r in R),
          "electron-dominated")
