#!/usr/bin/env python3
"""Index of the d512 encodings of the 190 held-out runs (the probe list of reproduce/analysis/pflux_oracle.py).

    python -m reproduce.analysis.d512_ho_index      # -> logs/eval/d512-ho-index.txt: "<tag> <tp_i> <run_NN.npz>", electron-driven first

Held-out runs: config/eval/T-shear.txt + T-geo.txt (their run in config/eval/al/bounds.json). Encodings (stellargx/latent_probe.py):
latent_probe/ae2-d512-enc (the 80 ref-21 runs, the T-shear set among them) and latent_probe/ae2-d512-enc-ho (refs 27 and 172). A run
not encoded yet is listed in the missing count. Paths are relative to the work directory (reproduce/paths.py); the encodings are
listed by their path there.
"""
import glob
import json
import os

import numpy as np

from reproduce import paths

key = lambda p: "/".join(os.path.normpath(str(p)).split("/")[-2:])


def main():
    paths.chdir_work()
    B = json.load(open("config/eval/al/bounds.json"))
    tags = [l.split()[0] for s in ("T-shear", "T-geo") for l in open(f"config/eval/{s}.txt") if l.strip()]
    enc = {}
    for d in ("ae2-d512-enc", "ae2-d512-enc-ho"):
        for f in sorted(glob.glob(f"latent_probe/{d}/run_*.npz")):
            try:
                with np.load(f, allow_pickle=True) as z:
                    enc[key(z["path"])] = f
            except Exception as e:  # a file still being written
                print(f"skip {f}: {e}")
    rows, miss = [], []
    for t in tags:
        f = enc.get(key(B[t]["run"]))
        (rows if f else miss).append((t, B[t]["tp_i"], f))
    rows.sort(key=lambda r: (r[1] != 1.0, r[0]))  # electron-driven (tp_i 1) first
    out = "logs/eval/d512-ho-index.txt"
    with open(out, "w") as fh:
        fh.writelines(f"{t} {tp:g} {f}\n" for t, tp, f in rows)
    ne = sum(r[1] == 1.0 for r in rows)
    print(f"{out}: {len(rows)} of {len(tags)} held-out runs encoded ({ne} electron-driven); missing {len(miss)}"
          + (f", e.g. {miss[0][0]}" if miss else ""))


if __name__ == "__main__":
    main()
