"""Preregistered test: zero-lag correlation of zonal power and each species' heat flux in the tab:budget target windows,
StellarGX against extended GX history and a geometry-only regressor.

Reuses checkpoint_comparison.py / checkpoint_persistence.py (cases, budget-matched cutoffs, target grid, rollouts, 18
geometry inputs) and asserts that the target grid of every case matches checkpoint-persistence-cases.csv.
Reads only; writes figdata/zonal-flux-cases.csv and zonal-flux-summary.csv (refuses to overwrite without --force).
Run with the GX environment and single-threaded BLAS/OpenMP:
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m reproduce.analysis.checkpoint_zonal_flux [--force]
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from reproduce.analysis.checkpoint_comparison import (LEVEL, MEMBERS, OUTPUT, STAGE_COST, STATES, features, interpolate,
                                                      read_csv, save, truth_file)
from reproduce.paths import stages_csv, work

HIST = (25, 50, 100)


def corr(q, pz):
    """Zero-lag Pearson correlation of zonal power with Q_i and Q_e: (r_i, r_e)."""
    return np.array([np.corrcoef(pz, q[:, s])[0, 1] for s in range(2)])


def series(z_or_arrays):
    q, s = z_or_arrays
    return np.column_stack((q[:, :2], s[:, 0]))  # Q_i, Q_e, zonal power


def r_of(x):
    return corr(x[:, :2], x[:, 2])


def geometry_models(test):
    with np.load(STATES, allow_pickle=True) as z:
        train = {"/".join(Path(p).parts[-2:]) for p in z["run_path"]}
    assert len(train) == 1167 and train.isdisjoint(test)
    stages = {r["exp_dir"]: r for r in read_csv(stages_csv())}
    x, y, seen = [], [], set()
    for path in sorted(work("long_rollout").glob("st-ae2-*-truth/truth.npz")):
        with np.load(path, allow_pickle=True) as z:
            exp = "/".join(Path(str(z["path"])).parts[-2:])
            if exp not in train or exp in seen:
                continue
            row = stages[exp]
            if not all(row[k] for k in ("gamma", "ss_start_i", "ss_start_e")):
                continue
            onset = max(float(row["ss_start_i"]), float(row["ss_start_e"]))
            t = z["t"][::2]
            mask = (t > onset + 6) & (t <= onset + 250)
            if mask.sum() < 100:
                continue
            r = r_of(series((z["Q"][::2][mask], z["S"][::2][mask])))
        if not np.all(np.isfinite(r)):
            continue
        with np.load(LEVEL / "diag" / (exp.replace("/", "__") + ".npz")) as d:
            x.append(features(exp, d))
        y.append(r)
        seen.add(exp)
    print("geometry training cases", len(x), flush=True)
    return [HistGradientBoostingRegressor(max_iter=150, random_state=0).fit(x, v) for v in np.array(y).T]


def case(row, manifest, timings, walls, persist, geo_r):
    tag, exp = row["tag"], row["exp"]
    with np.load(truth_file(tag), allow_pickle=True) as z:
        assert "/".join(Path(str(z["path"])).parts[-2:]) == exp
        t = z["t"]
        values = series((z["Q"], z["S"]))
    onset, cutoff4, end = (float(manifest[k]) for k in ("checkpoint", "cutoff", "lead_end"))
    k4 = np.argmin(abs(t - onset))
    target = np.arange(k4 % 2, len(t), 2)
    target = target[(t[target] > cutoff4) & (t[target] - onset <= end + 1e-7)]
    roots = {s: LEVEL / "root-geo/long_rollout/hc-s4l/d512-ae3" / f"{tag}-ep59-aedecm8f-s{s}" for s in (2, 4)}
    for root in roots.values():
        with np.load(root / "w0_m0.npz") as z:
            leads = (z["phys_k"] + 1) * z["dt"] + z["t_end"]
            target = target[(t[target] >= leads[0]) & (t[target] <= leads[-1])]
    grid = t[target]
    truth = values[target]
    r_gx = r_of(truth)
    h = len(grid) // 2
    noise = np.mean(abs(r_of(truth[:h]) - r_of(truth[h:])))
    hours = np.r_[0, np.cumsum(timings[exp]["seg_h"])]
    boundaries = np.arange(0, 601, 50)
    out = []
    for stage, root in roots.items():
        p = persist[tag, stage]
        assert len(grid) == int(p["samples"]) and np.isclose(grid[0], float(p["target_first"])) \
            and np.isclose(grid[-1], float(p["target_last"])), (tag, stage)
        rs = []
        for i in range(MEMBERS):
            with np.load(root / f"w0_m{i}.npz") as z:
                start = float(z["t_end"])
                lead = (z["phys_k"] + 1) * z["dt"]
                rs.append(r_of(interpolate(lead, series((z["Q"], z["S"])), grid - start)))
        cost = np.interp(start, boundaries, hours)
        cutoff = np.interp(cost + int(walls[stage][tag]) / 3600, hours, boundaries)
        assert np.isclose(cutoff, float(p["cutoff"]))
        k = np.argmin(abs(t - start))
        idx = np.arange(k % 2, len(t), 2)
        past = values[idx[t[idx] <= cutoff]]
        preds = {"StellarGX": np.mean(rs, axis=0), "geometry": geo_r}
        for n in HIST:
            preds[f"extra{n}"] = r_of(past[-n:])
        for method, r in preds.items():
            err = abs(r - r_gx)
            out.append(dict(tag=tag, regime=row["regime"], stage=stage, method=method, samples=len(grid),
                            gx_r_i=r_gx[0], gx_r_e=r_gx[1], pred_r_i=r[0], pred_r_e=r[1],
                            err_i=err[0], err_e=err[1], err=err.mean(), noise_floor=noise))
    return out


def summary(rows):
    res = []
    for regime in ("ion", "electron"):
        for stage in (4, 2):
            group = [r for r in rows if (r["regime"], r["stage"]) == (regime, stage)]
            ref = [r for r in group if r["method"] == "StellarGX"]
            n = len(ref)
            assert n == (94 if regime == "ion" else 92)
            draws = np.random.default_rng(20261209).integers(n, size=(10000, n))
            floor = np.median([r["noise_floor"] for r in ref])
            for method in ("StellarGX", "extra50", "geometry", "extra25", "extra100"):
                comp = [r for r in group if r["method"] == method]
                assert [r["tag"] for r in comp] == [r["tag"] for r in ref]
                for metric in ("err", "err_i", "err_e"):
                    a = np.array([r[metric] for r in ref]); b = np.array([r[metric] for r in comp])
                    d = a - b
                    lo, hi = np.percentile(np.median(d[draws], axis=1), [5, 95])
                    res.append(dict(regime=regime, stage=stage, method=method, metric=metric, n=n,
                                    median=np.median(b), paired_delta_stellargx_minus_method=np.median(d),
                                    lo90=lo, hi90=hi, gx_noise_floor=floor,
                                    median_gx_r_i=np.median([r["gx_r_i"] for r in ref]),
                                    median_gx_r_e=np.median([r["gx_r_e"] for r in ref])))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="overwrite existing outputs")
    force = ap.parse_args().force
    for f in ("zonal-flux-cases.csv", "zonal-flux-summary.csv"):
        assert force or not (OUTPUT / f).exists(), f"{f} exists; not overwriting (use --force)"
    cases = read_csv(LEVEL / "fit1/heldout.csv")
    test = {r["exp"] for r in cases}
    models = geometry_models(test)
    manifest = {r["tag"]: r for r in read_csv(OUTPUT / "checkpoint-cases.csv") if r["method"] == "StellarGX"}
    persist = {(r["tag"], int(r["stage"])): r for r in read_csv(OUTPUT / "checkpoint-persistence-cases.csv")
               if r["method"] == "StellarGX"}
    timings = {r["run"]: r for r in json.loads(STAGE_COST.read_text())}
    walls = {s: dict(re.findall(rf"geo s{s} (\S+): 8 of 8 member files in (\d+) s",
                                (LEVEL / f"logs/batch{letter}.log").read_text())) for s, letter in [(2, "A"), (4, "C")]}
    rows = []
    for row in sorted(cases, key=lambda r: r["tag"]):
        if row["tag"] not in manifest:
            continue
        with np.load(LEVEL / "diag" / (row["exp"].replace("/", "__") + ".npz")) as d:
            x = [features(row["exp"], d)]
        geo_r = np.clip([m.predict(x)[0] for m in models], -1, 1)
        rows.extend(case(row, manifest[row["tag"]], timings, walls, persist, geo_r))
    save("zonal-flux-cases.csv", rows)
    res = summary(rows)
    save("zonal-flux-summary.csv", res)
    for r in res:
        if r["metric"] == "err":
            print(f"{r['regime']:8s} s{r['stage']} {r['method']:9s} median {r['median']:.3f}  "
                  f"SGX-minus {r['paired_delta_stellargx_minus_method']:+.3f} [{r['lo90']:+.3f}, {r['hi90']:+.3f}]  "
                  f"floor {r['gx_noise_floor']:.3f}  GX r_i/r_e {r['median_gx_r_i']:+.2f}/{r['median_gx_r_e']:+.2f}")


if __name__ == "__main__":
    main()
