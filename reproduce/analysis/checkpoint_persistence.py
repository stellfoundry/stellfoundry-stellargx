"""Compare linear-growth and stage-4 forecasts against the same future GX data (paper Sec. 4.8, tab:budget).

Run from the repository root with the GX environment and single-threaded BLAS/OpenMP, after checkpoint_comparison.py:

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m reproduce.analysis.checkpoint_persistence

Inputs and flux baselines are shared with checkpoint_comparison.py (whose figdata/checkpoint-cases.csv this script reads
and must reproduce); in addition level-head/logs/batchA.log (mid-growth rollout wall times), the mid-growth rollouts
(...-s2) and the training truths long_rollout/st-ae2-*-truth/truth.npz (geometry timescale regressor). No model fitting
uses evaluation trajectories. All timescale estimates use a nominal unit cadence. Writes
figdata/checkpoint-persistence-cases.csv and -summary.csv.
"""

import json
import re
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from reproduce.analysis.checkpoint_comparison import (
    LEVEL,
    MEMBERS,
    OUTPUT,
    STAGE_COST,
    STATES,
    features,
    fit_models,
    interpolate,
    predict_var,
    read_csv,
    save,
    truth_file,
)
from reproduce.paths import stages_csv, work

BANDS = ("zonal", "low", "mid", "high")
NAMES = ("mean_i", "mean_e", "std_i", "std_e", "tau_i", "tau_e", *BANDS)


def band_power(s):
    assert s.shape[1] == 42
    return np.column_stack((s[:, 0], s[:, 1:15].sum(1), s[:, 15:29].sum(1), s[:, 29:].sum(1)))


def timescales(series):
    centered = series - series.mean(0)
    ft = np.fft.rfft(centered, 2 * len(series), axis=0)
    ac = np.fft.irfft(ft * ft.conj(), axis=0)[: len(series)]
    assert np.all(ac[0] > 0)
    ac /= ac[0].copy()
    positive = np.logical_and.accumulate(ac[1:] > 0, axis=0)
    return 0.5 + (ac[1:] * positive).sum(0)


def stats(series):
    q = series[:, :2]
    return np.r_[q.mean(0), q.std(0), timescales(series)]


def ensemble(member_stats):
    s = np.array(member_stats)
    return np.r_[s[:, :2].mean(0), np.exp(np.log(s[:, 2:]).mean(0))]


def geometry_timescales(test):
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
            series = np.column_stack((z["Q"][::2][mask], band_power(z["S"][::2][mask])))
        with np.load(LEVEL / "diag" / (exp.replace("/", "__") + ".npz")) as d:
            x.append(features(exp, d))
        y.append(np.log(timescales(series)))
        seen.add(exp)
    print("Geometry timescale training cases", len(x), flush=True)
    return [
        HistGradientBoostingRegressor(max_iter=150, random_state=0).fit(x, v)
        for v in np.array(y).T
    ]


def case_scores(row, manifest, timings, walls, var, geometry, rng):
    tag, exp = row["tag"], row["exp"]
    with np.load(truth_file(tag), allow_pickle=True) as z:
        assert "/".join(Path(str(z["path"])).parts[-2:]) == exp
        t = z["t"]
        values = np.column_stack((z["Q"], band_power(z["S"])))
    onset, cutoff4, end = (float(manifest[k]) for k in ("checkpoint", "cutoff", "lead_end"))
    k4 = np.argmin(abs(t - onset))
    target = np.arange(k4 % 2, len(t), 2)
    target = target[(t[target] > cutoff4) & (t[target] - onset <= end + 1e-7)]
    assert len(target) == int(manifest["target_samples"])
    roots = {
        s: LEVEL / "root-geo/long_rollout/hc-s4l/d512-ae3" / f"{tag}-ep59-aedecm8f-s{s}"
        for s in (2, 4)
    }
    # Intersect both archived rollout supports so no method extrapolates.
    for root in roots.values():
        with np.load(root / "w0_m0.npz") as z:
            leads = (z["phys_k"] + 1) * z["dt"] + z["t_end"]
            target = target[(t[target] >= leads[0]) & (t[target] <= leads[-1])]
    grid = t[target]
    truth = stats(values[target])
    assert np.all(truth > 0) and len(target) >= 180
    hours = np.r_[0, np.cumsum(timings[exp]["seg_h"])]
    boundaries = np.arange(0, 601, 50)
    records = []
    for stage, root in roots.items():
        member_stats = []
        for i in range(MEMBERS):
            with np.load(root / f"w0_m{i}.npz") as z:
                start = float(z["t_end"])
                leads = (z["phys_k"] + 1) * z["dt"]
                assert int(z["blowup"]) == -1
                if i:
                    assert start == check and np.array_equal(leads, axis)
                check, axis = start, leads
                data = np.column_stack((z["Q"], band_power(z["S"])))
                member_stats.append(stats(interpolate(leads, data, grid - start)))
        assert abs(start - float(row["t:set2" if stage == 2 else "t:ss"])) < 0.26
        cost = np.interp(start, boundaries, hours)
        budget = int(walls[stage][tag]) / 3600
        cutoff = np.interp(cost + budget, hours, boundaries)
        assert cutoff < grid[0] and (stage == 2 or abs(cutoff - cutoff4) < 1e-6)
        k = np.argmin(abs(t - start))
        assert abs(t[k] - start) < 1e-5
        idx = np.arange(k % 2, len(t), 2)
        history = values[idx[t[idx] <= start + 1e-7]]
        past = values[idx[t[idx] <= cutoff]]
        preds = {"StellarGX": ensemble(member_stats), "geometry": geometry}
        for n in (25, 50, 100):
            preds[f"stop{n}"] = stats(history[-n:])
            preds[f"extra{n}"] = stats(past[-n:])
        # Generate the VAR directly at the target cadence. A half-frame offset
        # from the early checkpoint only changes the first nominal forecast lag.
        # Stage 4 uses the original comparison's innovations, including any
        # unused final sample, to reproduce its published control exactly.
        all_future = t[np.arange(k4 % 2, len(t), 2)]
        future = all_future[all_future > start + 1e-5]
        last = np.searchsorted(future, onset + end + 1e-7, side="right")
        indices = np.searchsorted(future[:last], grid)
        assert np.array_equal(future[:last][indices], grid)
        noise = rng[stage].multivariate_normal([0, 0], var[1], size=(last, MEMBERS))
        paths = predict_var(history[:, :2], var, noise, geometry[:2], geometry[2:4])
        preds["geoVAR"] = np.r_[ensemble([stats(p[indices]) for p in paths]), [np.nan] * 4]
        for method, pred in preds.items():
            ratio = pred / truth
            err = abs(np.log(ratio.clip(0.001)))
            rec = dict(
                tag=tag,
                regime=row["regime"],
                stage=stage,
                method=method,
                start=start,
                startup_h=cost,
                ensemble_h=budget,
                cutoff=cutoff,
                target_first=grid[0],
                target_last=grid[-1],
                samples=len(grid),
                omitted=int(manifest["target_samples"]) - len(grid),
                mean_error=err[:2].mean(),
                fluct_error=err[2:6].mean(),
                fluct_pass=int(np.all((ratio[2:5] >= 0.6) & (ratio[2:5] <= 1.5))),
                band_error=err[6:].mean(),
                pass_factor_125=int(np.all((ratio[2:5] >= 0.8) & (ratio[2:5] <= 1.25))),
                pass_factor_2=int(np.all((ratio[2:5] >= 0.5) & (ratio[2:5] <= 2))),
            )
            for key, ref, val in zip(NAMES, truth, pred):
                rec["gx_" + key] = ref
                rec["pred_" + key] = val
            records.append(rec)
    return records


def report(records):
    out = []
    for regime in ("ion", "electron"):
        for stage in (2, 4):
            group = [r for r in records if (r["stage"], r["regime"]) == (stage, regime)]
            ref = [r for r in group if r["method"] == "StellarGX"]
            n = len(ref)
            assert n == (94 if regime == "ion" else 92)
            draws = np.random.default_rng(20261209).integers(n, size=(10000, n))
            for method in sorted({r["method"] for r in group}):
                comp = [r for r in group if r["method"] == method]
                assert [r["tag"] for r in ref] == [r["tag"] for r in comp]
                for metric in (
                    "mean_error",
                    "fluct_error",
                    "fluct_pass",
                    "pass_factor_125",
                    "pass_factor_2",
                    "band_error",
                    *NAMES[2:],
                ):
                    if method == "geoVAR" and metric in ("band_error", *BANDS):
                        continue

                    def metric_values(rows):
                        if metric in NAMES:
                            return np.array(
                                [
                                    abs(np.log(r["pred_" + metric] / r["gx_" + metric]))
                                    for r in rows
                                ]
                            )
                        return np.array([r[metric] for r in rows])

                    a, b = metric_values(ref), metric_values(comp)
                    agg = (
                        np.mean
                        if metric in ("fluct_pass", "pass_factor_125", "pass_factor_2")
                        else np.median
                    )
                    diff = a - b
                    lo, hi = np.percentile(agg(diff[draws], axis=1), [5, 95])
                    out.append(
                        dict(
                            regime=regime,
                            stage=stage,
                            method=method,
                            metric=metric,
                            n=n,
                            estimate=agg(b),
                            paired_delta=agg(diff),
                            lo90=lo,
                            hi90=hi,
                            median_ratio=(
                                np.median([r["pred_" + metric] / r["gx_" + metric] for r in comp])
                                if metric in NAMES
                                else ""
                            ),
                        )
                    )
    save("checkpoint-persistence-summary.csv", out)


def main():
    cases = read_csv(LEVEL / "fit1/heldout.csv")
    test = {r["exp"] for r in cases}
    timescale_models = geometry_timescales(test)
    var, flux_models = fit_models(test)
    manifest = {
        r["tag"]: r
        for r in read_csv(OUTPUT / "checkpoint-cases.csv")
        if r["method"] == "StellarGX"
    }
    assert set(manifest) == {r["tag"] for r in cases} - {"heldout-h1", "heldout-h3"}
    timings = {
        r["run"]: r for r in json.loads(STAGE_COST.read_text())
    }
    walls = {
        s: dict(
            re.findall(
                rf"geo s{s} (\S+): 8 of 8 member files in (\d+) s",
                (LEVEL / f"logs/batch{letter}.log").read_text(),
            )
        )
        for s, letter in [(2, "A"), (4, "C")]
    }
    rng = {2: np.random.default_rng(314159), 4: np.random.default_rng(2718)}
    results = []
    for row in sorted(cases, key=lambda r: r["tag"]):
        if row["tag"] not in manifest:
            continue
        with np.load(LEVEL / "diag" / (row["exp"].replace("/", "__") + ".npz")) as d:
            x = [features(row["exp"], d)]
        geo = np.exp([m.predict(x)[0] for m in flux_models + timescale_models])
        results.extend(
            case_scores(
                row,
                manifest[row["tag"]],
                timings,
                walls,
                var[3.0 if row["regime"] == "ion" else 1.0],
                geo,
                rng,
            )
        )
    published = {(r["tag"], r["method"]): r for r in read_csv(OUTPUT / "checkpoint-cases.csv")}
    for r in results:
        if r["stage"] == 4 and r["method"] in ("StellarGX", "geoVAR", "extra50"):
            old = published[r["tag"], r["method"]]
            assert np.isclose(r["mean_error"], float(old["mean_error"]), atol=1.0e-8), (
                r["tag"],
                r["method"],
                r["mean_error"],
                old["mean_error"],
            )
            assert r["fluct_pass"] == int(old["fluct_pass"])
    save("checkpoint-persistence-cases.csv", results)
    report(results)


if __name__ == "__main__":
    main()
