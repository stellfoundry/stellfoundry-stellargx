"""Score matched seed-0 rollouts, GX histories and decoded GX snapshots (paper Sec. 4.4-4.5, tab:matched-fluct and the
correlation-time ratios).

    python -m reproduce.analysis.heldout_fluctuations --output "$STELLARGX_WORK/figdata/heldout-fluctuations.csv"

Run with the GX analysis environment from the repository root; the script works in the work directory (reproduce/paths.py):
188 held-out runs (config/eval/{T-shear,T-geo,EXCLUDED}.txt), GX truths long_rollout/st-<tag>-truth, rollouts with the true
level long_rollout/hc/d512-sst-oracle and with the geometry-estimated level level-head/root-geo/long_rollout/hc/d512-sst-lh,
decoded GX snapshots stoch_decoder/hc-d512-ho (reproduce/slurm/job-d512-ho-oracle.sh), stage bounds
config/eval/al/bounds.json, and the independent GX branch summary docs/eval/gx-branch-g2-2026-11-26.json. Standard output
summarizes the per-run CSV; bootstrap samples keep all starts and members of a run together.
"""
import argparse
import csv
import json
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from reproduce.paths import chdir_work, work

GEO = work("level-head", "root-geo", "long_rollout", "hc", "d512-sst-lh")


def score_run(tag):
    from stellargx.eval import fluct_persistence as fp
    from stellargx.eval import geo_baselines as gb
    from stellargx.eval import pop_breaktime as pb

    truth_dir = Path("long_rollout") / f"st-{tag}-truth"
    gx_file = truth_dir / "truth.npz"
    roots = {"geometry": GEO, "true": Path("long_rollout/hc/d512-sst-oracle")}
    folders = {arm: root / f"{tag}-ep395-aedec" for arm, root in roots.items()}
    starts = []
    for i in range(4):
        with np.load(folders["true"] / f"w{i}_m0.npz") as member:
            starts.append(float(member["t_end"]))
    row = dict(tag=tag, truth=str(truth_dir), t_end=starts)
    # fluct_persistence reads <work>/long_rollout/hc/<arm>/...: point its arms at the two rollout sets by paths relative to
    # long_rollout/hc (resolved, so that symlinked directories work too).
    fp.ARMS = {arm: (os.path.relpath(root.resolve(), Path("long_rollout/hc").resolve()), "ep395")
               for arm, root in roots.items()}
    stats = fp.run_rows(row)
    with gx_file.open("rb") as f, np.load(f) as z:
        times = z["t"]
        flux = z["Q"].astype(float)
    decoder_file, = Path("stoch_decoder/hc-d512-ho").glob(f"oracle_{tag}-untouched_M*.npz")
    with np.load(decoder_file) as z:
        np.testing.assert_allclose(times, z["t"], rtol=0, atol=1e-6)
        decoded = z["Q"][:, 0].astype(float)
    reference = pb.Truth(tag, pb.B)
    record = {"tag": tag, "drive": "ion" if gb.ES.regime(tag)["tp_i"] == 3 else "electron"}
    future = gb.future_mean(row)
    for arm, folder in folders.items():
        passed = []
        assert len(list(folder.glob("w*_m*.npz"))) == 8, folder
        for i in range(4):
            for j in range(2):
                f = folder / f"w{i}_m{j}.npz"
                blocks = pb.load_roll(f, pb.NB, pb.B)
                flags = [[c for c in reference.fails(s) if c in (0, 1, 2, 6)] for s in blocks]
                end, _, _ = pb.break_of(flags, pb.B)
                passed.append(end is None or end > 250)
        record[f"{arm}_survival"] = np.mean(passed)
        record[f"{arm}_meanerr"] = gb.err_of(gb.roll_mean(folder, row), future)[0]
    for w in fp.WS:
        record[f"past{w}_meanerr"] = gb.err_of(gb.persistence(row, w), future)[0]
    for name, values in stats.items():
        key = name.replace("persistence ", "past")
        for k in ("ar", "fluct", "strict"):
            record[f"{key}_{k}"] = float(values[k])
        for j in range(2):
            record[f"{key}_std{j}"] = values["sr"][j]
    ratios = []
    for start in starts:
        ix = np.flatnonzero((times > start + 1e-6) & (times <= min(start + fp.H, times[-1]) + 1e-6))[1::2]
        dt = np.median(np.diff(times[ix]))
        ratios.append(fp.acf_time(decoded[ix, 0], dt) / fp.acf_time(flux[ix, 0], dt))
    record["decoded_ar"] = np.exp(np.log(ratios).mean())
    assert np.isfinite(list(record.values())[2:]).all(), tag
    return record


def summarize(records):
    rng = np.random.default_rng(20261207)
    for drive in ("ion", "electron"):
        rows = [r for r in records if r["drive"] == drive]
        draws = rng.integers(len(rows), size=(4000, len(rows)))
        def values(key):
            return np.array([r[key] for r in rows])
        def show(label, x, stat):
            ci = np.percentile(stat(x[draws], axis=1), [5, 95])
            print(f"{label:36} {stat(x): .4f} [{ci[0]: .4f}, {ci[1]: .4f}]")
        print(drive, len(rows))
        for key in records[0]:
            if key in ("tag", "drive"):
                continue
            binary = key.endswith(("_survival", "_fluct", "_strict"))
            show(key, values(key), np.mean if binary else np.median)
        for arm in ("past25", "past50", "past100", "true"):
            for metric in ("fluct", "strict", "meanerr"):
                diff = values(f"geometry_{metric}") - values(f"{arm}_{metric}")
                show(f"geometry minus {arm} {metric}", diff, np.median if metric == "meanerr" else np.mean)
        show("geometry minus true survival", values("geometry_survival") - values("true_survival"), np.mean)
        show("geometry / decoded ACF", values("geometry_ar") / values("decoded_ar"), np.median)
        branch = json.loads(Path("docs/eval/gx-branch-g2-2026-11-26.json").read_text())
        by_tag = {r["tag"]: r for r in branch if r["regime"] == drive and r.get("horizon", 0) >= 250}
        eligible = [r for r in rows if r["tag"] in by_tag]
        assert len(eligible) == len(by_tag)
        # Pair cases by identity. GX uses a decorrelated restart; start times differ.
        gx = np.array([by_tag[r["tag"]]["brk_q"] > 250 for r in eligible])
        predicted = np.array([r["geometry_survival"] for r in eligible])
        draws = rng.integers(len(eligible), size=(4000, len(eligible)))
        show("geometry, GX-eligible cases", predicted, np.mean)
        show("independent GX", gx, np.mean)
        show("geometry minus GX, by case", predicted - gx, np.mean)
        print("independent GX eligible", len(eligible), "pass",
              sum(by_tag[r["tag"]]["brk_q"] > 250 for r in eligible))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    output = args.output.resolve()
    chdir_work()
    from stellargx.eval import pop_breaktime as pb

    tags = pb.tags()
    assert len(set(tags)) == len(tags) == 188
    with Pool(args.workers) as pool:
        results = pool.map(score_run, tags)
    assert sum(r["drive"] == "ion" for r in results) == 96
    with output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)
    summarize(results)
