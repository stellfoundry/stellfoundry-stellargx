#!/usr/bin/env python3
"""Medians over the 12 mirror-check runs of <dir>/trunc-<tag>.csv (reproduce/analysis/pca_trunc_mirror.py).
Heat-flux error = |Q_decoded / Q_truth - 1| over the 16 stage-4 frames, per species; both = mean of the two species per run.
    python -m reproduce.analysis.pca_trunc_summary [--dir docs/ae3-gates/pca]      # -> <dir>/trunc-summary.md (work directory)"""
import argparse
import csv, glob
import numpy as np

from reproduce import paths

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--dir", default="docs/ae3-gates/pca")
D = ap.parse_args().dir
paths.chdir_work()
rows = [r for f in sorted(glob.glob(f"{D}/trunc-*.csv")) if not f.endswith("summary.csv") for r in csv.DictReader(open(f))]
tags = sorted({r["tag"] for r in rows})
K = ["AE", "32", "128", "512"]
by = {(r["tag"], r["k"]): r for r in rows}
L = ["### PCA truncation of the d512 latent: reconstruction cost (12 mirror-check runs)", "",
     "AE = aes2-XLdec-d512 (-ae-scale exp-aes2-XLdec-d512-5880262), 16 stage-4 frames per run, -ae-scale `script/aes_mirror_check.py` 'id' "
     "path (`script/pca_trunc_mirror.py`). k = latent L = bn.compress(z) (512 wide) projected on the leading k PCA components of the "
     "training encoder outputs (`script/pca_spectrum.py`; k = 32 = the stepper's basis), then decoded. AE = no projection. "
     "Heat-flux error = |Q_dec / Q_truth - 1| of the 16-frame mean flux. Medians over the 12 runs (min-max in brackets).", "",
     f"Runs: {' '.join(tags)}.", "",
     "| latent | median relative L2 | median Q_i error | median Q_e error | median Q error (mean of species) | latent residual variance |",
     "|---|---|---|---|---|---|"]
for k in K:
    rs = [by[(t, k)] for t in tags]
    l2 = np.array([float(r["relL2"]) for r in rs]); ei = np.abs(np.array([float(r["Qi_ratio"]) for r in rs]) - 1)
    ee = np.abs(np.array([float(r["Qe_ratio"]) for r in rs]) - 1); lr = np.array([float(r["latent_resid_frac"]) for r in rs])
    m = lambda v, p=3: f"{np.median(v):.{p}f} [{v.min():.{p}f}, {v.max():.{p}f}]"
    L.append(f"| {'untruncated AE' if k == 'AE' else f'k = {k}'} | {m(l2, 4)} | {m(ei)} | {m(ee)} | {m((ei + ee) / 2)} | "
             f"{'-' if k == 'AE' else m(lr, 4)} |")
L += ["", "Per run, relL2 difference from the untruncated AE:", "", "| run | AE | k=32 | k=128 | k=512 |", "|---|---|---|---|---|"]
for t in tags:
    a = float(by[(t, "AE")]["relL2"])
    L.append(f"| {t} | {a:.4f} | " + " | ".join(f"{float(by[(t, k)]['relL2']) - a:+.4f}" for k in K[1:]) + " |")
open(f"{D}/trunc-summary.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))
