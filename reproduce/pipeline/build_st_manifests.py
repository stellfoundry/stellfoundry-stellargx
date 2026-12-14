#!/usr/bin/env python3
"""Build the data manifests of config/eval/st/*.yaml (make_s4l_units.py) once, serially, before the start-stage rolls (8 ranks
building the same manifest at once could race). Checks 1200 frames, t 0.25-599.75 per run. Runs in the work directory
($STELLARGX_WORK; config/config.yaml supplies the data defaults of stellargx/long_rollout.py), with the roll environment.

    python -m reproduce.pipeline.build_st_manifests [<preset> ...]     (default: every config/eval/st/*.yaml)
"""
import glob
import sys

from reproduce.paths import chdir_work
from stellargx.long_rollout import data_module, frame_splits

chdir_work()
bad = []
for p in sys.argv[1:] or sorted(glob.glob("config/eval/st/*.yaml")):
    dm, ds, dc = data_module(p, 0, 1)
    t, _ = frame_splits(dm, ds, 0, dc["block_len"])
    print(p, len(t), round(float(t[0]), 2), round(float(t[-1]), 2), flush=True)
    if len(t) < 1000:
        bad.append(p)
print("short:", bad)
