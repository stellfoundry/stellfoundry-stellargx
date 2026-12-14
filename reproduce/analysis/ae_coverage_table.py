#!/usr/bin/env python
"""Table ae-coverage of the paper (Sec. 4.2): stage-4 heat-flux reconstruction of the AE trained on the subset (431 runs, data
preset config/data-C3-Ls1.yaml) against the AE trained on the full set (1,167 runs), on three groups of Campaign 3 runs.

Input: the errmap.csv of each AE (aes_error_map.py, then aes_error_map_table.py; one line per run). Runs: four-stage runs with
stage-4 frames (cls 'four-stage', s4_Qi_ratio present), the runs every table of errmap.md uses. Groups:
  Shared training runs    runs matching a run pattern (expdir_glob_patterns) of the subset preset: in both training sets
  Six added geometries    runs of the geometries (refs) that no subset pattern names, except 27 and 172: in the full set only
  Held-out equilibria     refs 27 and 172: in neither training set
Per group and AE: error = s4_bias = max over the two species of |ln(mean decoded Q / mean true Q)| over the stage-4 frames; median
error, and the number of large errors, s4_bias >= ln(1.2) (worse than 20%, the "worse than 20%" count of errmap.md). The count with
s4_bias > 0.2 is printed below the table for reference. Relative paths are in the work directory (reproduce/paths.py).

    python -m reproduce.analysis.ae_coverage_table [--subset gates/aes2-Ls1-d512-ep17/errmap/errmap.csv] \
        [--full gates/aes2-XL-d512-ep6/errmap/errmap.csv] [--preset config/data-C3-Ls1.yaml] [--md docs/paper/ae-coverage.md]
"""
import argparse
import fnmatch
import os
import re

import numpy as np
import pandas as pd
import yaml

from reproduce import paths

HELD = (27, 172)
LARGE = np.log(1.20)
GROUPS = ["Shared training runs", "Six added geometries", "Held-out equilibria"]


def four_stage(csv_path):
    df = pd.read_csv(csv_path)
    return df[df["s4_Qi_ratio"].notna() & (df["cls"] == "four-stage")]


def group_of(df, patterns):
    """Group label per row (None: a run in none of the three groups, e.g. the held-out shears of ref 21)."""
    sub_refs = {int(re.match(r"exp4-w7x_ref_(\d+)/", p).group(1)) for p in patterns}
    shared = df["run"].map(lambda r: any(fnmatch.fnmatchcase(r, p) for p in patterns))
    ref = df["ref"].astype(int)
    g = pd.Series([None] * len(df), index=df.index, dtype=object)
    g[shared] = GROUPS[0]
    g[~shared & ~ref.isin(sub_refs) & ~ref.isin(HELD)] = GROUPS[1]
    g[ref.isin(HELD)] = GROUPS[2]
    return g


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subset", default="gates/aes2-Ls1-d512-ep17/errmap/errmap.csv", help="errmap.csv of the subset AE")
    ap.add_argument("--full", default="gates/aes2-XL-d512-ep6/errmap/errmap.csv", help="errmap.csv of the full-data AE")
    ap.add_argument("--preset", default="config/data-C3-Ls1.yaml", help="data preset of the subset AE (its run patterns)")
    ap.add_argument("--md", help="also write the table here")
    a = ap.parse_args()
    paths.chdir_work()
    patterns = yaml.safe_load(open(a.preset))["data"]["expdir_glob_patterns"]
    res = {}
    for name, f in (("subset", a.subset), ("full", a.full)):
        df = four_stage(f)
        df = df.assign(group=group_of(df, patterns))
        for g in GROUPS:
            q = df.loc[df["group"] == g, "s4_bias"]
            qn = q.dropna()
            res[g, name] = dict(runs=len(q), median=q.median(), large=int((qn >= LARGE).sum()), over02=int((qn > 0.2).sum()))
    L = ["| Evaluation group | Runs | Median error subset | Median error full | Large errors subset | Large errors full |",
         "|---|---|---|---|---|---|"]
    for g in GROUPS:
        s, f = res[g, "subset"], res[g, "full"]
        runs = str(s["runs"]) if s["runs"] == f["runs"] else f"{s['runs']} / {f['runs']}"
        L.append(f"| {g} | {runs} | {s['median']:.3f} | {f['median']:.3f} | {s['large']} | {f['large']} |")
    L += ["", f"Large error: stage-4 flux bias >= ln(1.2) = {LARGE:.3f} (worse than 20%). With bias > 0.2 instead: "
          + ", ".join(f"{g} {res[g, 'subset']['over02']} / {res[g, 'full']['over02']}" for g in GROUPS) + " (subset / full)."]
    txt = "\n".join(L)
    print(txt)
    if a.md:
        os.makedirs(os.path.dirname(a.md) or ".", exist_ok=True)
        open(a.md, "w").write(txt + "\n")


if __name__ == "__main__":
    main()
