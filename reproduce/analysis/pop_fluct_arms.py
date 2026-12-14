"""pop_fluct_arms.py: stellargx/eval/fluct_persistence.py (the fluctuation pass rates on target B, 188 held-out runs; paper Sec. 4.6,
HNODE row) for chosen arms. Rolls are read from <work>/long_rollout/hc/<arm dir>/ (reproduce/paths.py).
    python -m reproduce.analysis.pop_fluct_arms --arms "d512-sst oracle=d512-sst-oracle:ep395" "HNODE seed 0=hn-a0-oracle:ep154" \
        --md docs/eval/x.md
The --md path is relative to the work directory. The module is imported unchanged; only its ARMS table is replaced."""
import argparse
import os
import sys

from reproduce import paths

ap = argparse.ArgumentParser()
ap.add_argument("--arms", nargs="+", required=True, help="label=arm dir:checkpoint tag")
ap.add_argument("--md", required=True)
a = ap.parse_args()
paths.chdir_work()
from stellargx.eval import fluct_persistence as FP  # noqa: E402

assert os.path.abspath(FP.ROOT) == str(paths.work()), (FP.ROOT, paths.work())
FP.ARMS = {s.split("=", 1)[0]: tuple(s.split("=", 1)[1].split(":")) for s in a.arms}
sys.argv = [sys.argv[0], "--md", a.md]
FP.main()
