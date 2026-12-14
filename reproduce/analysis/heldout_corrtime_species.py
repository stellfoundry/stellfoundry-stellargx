"""Ion and electron heat-flux correlation times relative to GX, per held-out run (paper Sec. 4.5, fig:flux-memory).

Same cases, arms and estimator as heldout_fluctuations.py (columns decoded_ar, true_ar, geometry_ar, ion only):
fluct_persistence.acf_time on every other 0.5-unit frame of the 500 units after each of the four starts; rollout members
of a start combined by the geometric mean of the ratios, starts likewise; decoded GX snapshots from the stochastic
decoder (member 0). Here the same is done for Q[:, 0] (ion) and Q[:, 1] (electron). Reads the work directory
(reproduce/paths.py; inputs as heldout_fluctuations.py); writes only --output (refuses to overwrite without --force).
usage: python -m reproduce.analysis.heldout_corrtime_species --output "$STELLARGX_WORK/figdata/corrtime-species.csv" \
           [--check "$STELLARGX_WORK/figdata/heldout-fluctuations.csv"]
"""
import argparse
import csv
import glob
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from reproduce.paths import chdir_work, work

GEO = work("level-head", "root-geo", "long_rollout", "hc", "d512-sst-lh")
SPECIES = ("i", "e")


def gmean(x):
    return float(np.exp(np.nanmean(np.log(np.maximum(np.abs(np.asarray(x, float)), 1e-12)))))


def score_run(tag):
    from stellargx.eval import fluct_persistence as fp
    from stellargx.eval import geo_baselines as gb

    truth = Path("long_rollout") / f"st-{tag}-truth" / "truth.npz"
    roots = {"geometry": GEO, "true": Path("long_rollout/hc/d512-sst-oracle").resolve()}
    with np.load(truth) as z:
        t = np.asarray(z["t"], float); Q = np.asarray(z["Q"], float)
    decoder_file, = Path("stoch_decoder/hc-d512-ho").glob(f"oracle_{tag}-untouched_M*.npz")
    with np.load(decoder_file) as z:
        np.testing.assert_allclose(t, z["t"], rtol=0, atol=1e-6)
        dec = z["Q"][:, 0].astype(float)
    starts = []
    for i in range(4):
        with np.load(roots["true"] / f"{tag}-ep395-aedec" / f"w{i}_m0.npz") as m:
            starts.append(float(m["t_end"]))
    rec = {"tag": tag, "drive": "ion" if gb.ES.regime(tag)["tp_i"] == 3 else "electron"}
    per = {f"{a}_{s}": [] for a in ("decoded", "true", "geometry") for s in SPECIES}
    for i, te in enumerate(starts):
        b = min(te + fp.H, t[-1])
        fut = np.where((t > te + 1e-6) & (t <= b + 1e-6))[0][1::2]
        dt = float(np.median(np.diff(t[fut])))
        gx = [fp.acf_time(Q[fut, j], dt) for j in range(2)]
        for j, s in enumerate(SPECIES):
            per[f"decoded_{s}"].append(fp.acf_time(dec[fut, j], dt) / gx[j])
        for arm, root in roots.items():
            mem = {s: [] for s in SPECIES}
            files = sorted(glob.glob(str(root / f"{tag}-ep395-aedec" / f"w{i}_m*.npz")))
            assert len(files) == 2, (tag, arm, i)
            for f in files:
                with np.load(f) as z:
                    assert abs(float(z["t_end"]) - te) < 1e-3
                    tq = float(z["t_end"]) + np.asarray(z["phys_k"]) * float(z["dt"])
                    k = tq <= b + 1e-6
                    Qr, Sr = np.asarray(z["Q"], float)[k], np.asarray(z["S"], float)[k]
                ok = np.isfinite(Qr).all(1) & np.isfinite(Sr).all(1)
                for j, s in enumerate(SPECIES):
                    mem[s].append(fp.acf_time(Qr[ok, j], float(np.median(np.diff(tq)))) / gx[j])
            for s in SPECIES:
                per[f"{arm}_{s}"].append(gmean(mem[s]))
    for key, v in per.items():
        rec[f"{key}_ar"] = gmean(v)
    return rec


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--check", type=Path)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--force", action="store_true", help="overwrite an existing --output")
    args = ap.parse_args()
    out = args.output.resolve(); check = args.check.resolve() if args.check else None
    assert args.force or not out.exists(), f"{out} exists; not overwriting (use --force)"
    chdir_work()
    from stellargx.eval import pop_breaktime as pb
    tags = pb.tags()
    assert len(set(tags)) == len(tags) == 188
    with Pool(args.workers) as pool:
        res = pool.map(score_run, tags)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=res[0]); w.writeheader(); w.writerows(res)
    if check:
        old = {r["tag"]: r for r in csv.DictReader(check.open())}
        for arm in ("decoded", "true", "geometry"):
            d = max(abs(r[f"{arm}_i_ar"] / float(old[r["tag"]][f"{arm}_ar"]) - 1) for r in res)
            print(f"check ion {arm}: max relative difference {d:.2e}")
    for drive in ("ion", "electron"):
        rows = [r for r in res if r["drive"] == drive]
        print(drive, len(rows), {k: round(float(np.median([r[k] for r in rows])), 2) for k in res[0] if k.endswith("_ar")})
