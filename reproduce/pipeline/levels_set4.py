"""Level files for rolls that start at the stage-4 onset: levels-set4-{geo,head}.npz from fit_level_head.py's heldout.csv.

usage: python -m reproduce.pipeline.levels_set4 [<fit dir>]     (default <work>/level-head/fit1)

fit_level_head.py writes --ls-center files only for the stage-2 and stage-3 starts (levels-set{2,3}-*.npz). The rolls from
ss_start (the population rolls of tab:pop / tab:app-level, "level from geometry, 18 inputs") use the level predicted at
ss_start, the columns <variant>:ss:{0,1} of heldout.csv:
  levels-set4-geo.npz    geometry only (variant "geo"); equal to levels-set3-geo.npz, since the geometry-only level does not
                         depend on the start time
  levels-set4-head.npz   geometry and the GX diagnostics up to ss_start (variant "head")
Same layout as fit_level_head.py's files (np.savez): l_bar_run (188, 2) float32 (ion, electron), run_path
($STELLARGX_GX_DATA/<exp4 run>; stellargx/long_rollout.py matches the last two path components), tag, source.
"""
import csv
import os
import sys

import numpy as np

from reproduce.paths import gx_data, work


def main():
    fit = sys.argv[1] if len(sys.argv) > 1 else str(work("level-head", "fit1"))
    ho = list(csv.DictReader(open(os.path.join(fit, "heldout.csv"))))
    for v in ("geo", "head"):
        out = os.path.join(fit, f"levels-set4-{v}.npz")
        np.savez(out, l_bar_run=np.array([[float(x[f"{v}:ss:0"]), float(x[f"{v}:ss:1"])] for x in ho], np.float32),
                 run_path=np.array([str(gx_data(x["exp"])) for x in ho]), tag=np.array([x["tag"] for x in ho]),
                 source=f"fit1 heldout.csv {v}:ss (level predicted at ss_start)")
        print(f"wrote {out}: {len(ho)} runs")


if __name__ == "__main__":
    main()
