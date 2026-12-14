"""Reproduce the retrospective matched-budget and two-equilibrium tests (stage-4 onset; paper Sec. 4.8, tab:budget).

Run from the repository root with the GX Python environment and single-threaded BLAS/OpenMP:

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m reproduce.analysis.checkpoint_comparison

Inputs (work directory, reproduce/paths.py): level-head/fit1/heldout.csv and levels-set4-geo.npz
(reproduce/pipeline/fit_level_head.py), level-head/diag/*.npz (reproduce/pipeline/extract_diag.py), exp4-stages.csv
(STELLARGX_GX_DATA), latent_step/ae2-d512-state/states.npz (training runs), docs/paper/gx-stage-cost.json (GX segment
hours, reproduce/analysis/gx_stage_cost.py), level-head/logs/batchC.log (rollout wall times: the StellarGX budget),
level-head/root-geo/long_rollout/hc-s4l/d512-ae3/<tag>-ep59-aedecm8f-s4 (rollouts with the geometry-estimated level) and
long_rollout/st-<tag>-truth/truth.npz (GX truths). Outputs are per-case CSVs in figdata/.
"""

import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from reproduce.paths import stages_csv, work

LEVEL = work("level-head")
OUTPUT = work("figdata")
STATES = work("latent_step", "ae2-d512-state", "states.npz")
STAGE_COST = work("docs", "paper", "gx-stage-cost.json")
ORDER = 4
MEMBERS = 8
rng = np.random.default_rng(2718)


def truth_file(tag):
    """GX truth series of a held-out run (long_rollout.py truth)."""
    return work("long_rollout", f"st-{tag}-truth", "truth.npz")


def read_csv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def save(name, rows):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def features(exp, d):
    """Same 18 inputs and order as reproduce/analysis/ablate_geo.py."""
    i = np.argmin(np.abs(d["theta"]))
    b = d["bmag"]
    jac = d["jacobian"]
    return [
        float(re.search(r"-s([\d.]+)-", exp)[1]),
        float(d["zeta_center"]),
        *d["tprim"],
        d["fprim"][0],
        float(d["q"]),
        float(d["shat"]),
        float(d["rmaj"]),
        float(d["gradpar"]),
        b[i],
        b.max() / b.min(),
        *[d[k][i] for k in ("gds2", "gds22", "gbdrift", "cvdrift")],
        *[np.average(d[k], weights=jac) for k in ("grho", "gds2", "gbdrift")],
    ]


def fit_models(test_cases):
    with np.load(STATES, allow_pickle=True) as archive:
        train = ["/".join(Path(p).parts[-2:]) for p in archive["run_path"]]
    assert len(set(train)) == 1167 and not set(train).intersection(test_cases)
    stages = {r["exp_dir"]: r for r in read_csv(stages_csv())}
    x, y = [], []
    samples = defaultdict(list)
    for exp in train:
        row = stages[exp]
        if not all(row[k] for k in ("gamma", "ss_start_i", "ss_start_e")):
            continue
        onset = max(float(row["ss_start_i"]), float(row["ss_start_e"]))
        with np.load(LEVEL / "diag" / (exp.replace("/", "__") + ".npz")) as d:
            series = d["Q"][d["t"] >= onset - 1e-6].astype(float)
            mean = series.mean(axis=0)
            if np.all(mean > 0):
                x.append(features(exp, d))
                y.append(np.log(np.r_[mean, series.std(axis=0)]))
            if row["class"] == "four-stage" and len(series) >= 2 * (ORDER + 8):
                series = series[::2]
                series = (series - series.mean(axis=0)) / series.std(axis=0)
                lags = [series[ORDER - j : len(series) - j] for j in range(1, ORDER + 1)]
                samples[float(row["tp_i"])].append(np.column_stack(lags + [series[ORDER:]]))
    # Duplicate weighting and the fixed random seed reproduce flux_baseline18.py.
    boosted = []
    for target in np.array(y).T:
        model = HistGradientBoostingRegressor(
            max_iter=500,
            learning_rate=0.05,
            max_leaf_nodes=24,
            min_samples_leaf=20,
            l2_regularization=1,
            random_state=0,
        )
        boosted.append(model.fit(np.repeat(x, 79, axis=0), np.repeat(target, 79)))
    models = {}
    for gradient, chunks in samples.items():
        data = np.concatenate(chunks)
        a, b = data[:, :-2], data[:, -2:]
        beta = np.linalg.lstsq(a, b, rcond=None)[0]
        companion = np.vstack([beta.T, np.eye(2 * ORDER)[:-2]])
        assert max(abs(np.linalg.eigvals(companion))) < 1
        models[gradient] = beta, np.cov((b - a @ beta).T)
        print("VAR training:", gradient, len(chunks), "runs")
    return models, boosted


def predict_var(history, model, noise, mu, sigma):
    beta, _ = model
    lags = (history[-ORDER:][::-1] - mu) / sigma
    state = np.tile(lags.reshape(1, -1), (MEMBERS, 1))
    sample = []
    for innovation in noise:
        new = state @ beta + innovation
        sample.append(mu + sigma * new)
        state = np.column_stack([new, state[:, :-2]])
    return np.transpose(sample, (1, 0, 2))


def diagnostics(q):
    mean, std = q.mean(axis=0), q.std(axis=0)
    x = q[:, 0] - mean[0]
    ft = np.fft.rfft(x, 2 * len(x))
    ac = np.fft.irfft(ft * ft.conj())[: len(x)]
    ac /= ac[0]
    zeros = np.flatnonzero(ac <= 0)
    tau = 0.5 + ac[1 : zeros[0] if zeros.size else len(ac)].sum()
    return np.r_[mean, std, tau]


def interpolate(t, q, grid):
    assert t[0] - 1e-6 <= grid[0] and grid[-1] <= t[-1] + 1e-6
    return np.column_stack([np.interp(grid, t, c) for c in q.T])


def evaluate():
    cases = read_csv(LEVEL / "fit1/heldout.csv")
    var, boosted = fit_models({r["exp"] for r in cases})
    with STAGE_COST.open() as stream:
        timings = {r["run"]: r for r in json.load(stream)}
    wall = dict(
        re.findall(
            r"geo s4 (\S+): 8 of 8 member files in (\d+) s", (LEVEL / "logs/batchC.log").read_text()
        )
    )
    assert len(wall) == 188
    with np.load(LEVEL / "fit1/levels-set4-geo.npz", allow_pickle=True) as levels:
        supplied = {"/".join(Path(str(p)).parts[-2:]) for p in levels["run_path"]}
    assert {r["exp"] for r in cases} <= supplied
    results = []
    for row in sorted(cases, key=lambda r: r["tag"]):
        tag, exp = row["tag"], row["exp"]
        if tag in {"heldout-h1", "heldout-h3"}:
            continue
        root = LEVEL / "root-geo/long_rollout/hc-s4l/d512-ae3" / (tag + "-ep59-aedecm8f-s4")
        with np.load(truth_file(tag), allow_pickle=True) as z:
            t, q = z["t"], z["Q"]
            assert "/".join(Path(str(z["path"])).parts[-2:]) == exp
        members = []
        for i in range(MEMBERS):
            with np.load(root / f"w0_m{i}.npz") as z:
                start = float(z["t_end"])
                offsets = (z["phys_k"] + 1) * float(z["dt"])
                if i:
                    assert start == checkpoint and np.array_equal(offsets, lead)
                checkpoint, lead = start, offsets
                assert int(z["blowup"]) == -1
                members.append(z["Q"])
        # Score unit-spaced samples on both sides of exactly the same budget cutoff.
        hours = np.r_[0.0, np.cumsum(timings[exp]["seg_h"])]
        boundaries = np.arange(0, 601, 50)
        startup = np.interp(checkpoint, boundaries, hours)
        budget = int(wall[tag]) / 3600
        cutoff = np.interp(startup + budget, hours, boundaries)
        # Use disjoint native GX observations; interpolation across a budget
        # boundary could give the history access to part of a later frame.
        k0 = int(np.argmin(abs(t - checkpoint)))
        assert abs(t[k0] - checkpoint) < 1e-5 and abs(float(row["t:ss"]) - checkpoint) < 1e-5
        indices = np.arange(k0 % 2, len(t), 2)
        times, values = t[indices], q[indices]
        after = (times > checkpoint + 1e-5) & (times <= checkpoint + min(250, lead[-1]))
        next_times = times[after]
        delay = int(np.count_nonzero(next_times <= cutoff))
        last = len(next_times)
        offsets = next_times[delay:] - checkpoint
        assert len(offsets) >= 8 and next_times[delay] > cutoff
        truth = diagnostics(values[after][delay:])
        hist = values[times <= checkpoint + 1e-5][-100:]
        past = values[times <= cutoff][-100:]
        forecasts = {}
        for n in (25, 50, 100):
            forecasts[f"stop{n}"] = diagnostics(hist[-n:])
            forecasts[f"extra{n}"] = diagnostics(past[-n:])
        gradient = 3.0 if row["regime"] == "ion" else 1.0
        with np.load(LEVEL / "diag" / (exp.replace("/", "__") + ".npz")) as d:
            x = [features(exp, d)]
        geo = np.exp([m.predict(x)[0] for m in boosted])
        noise = rng.multivariate_normal([0, 0], var[gradient][1], size=(last, MEMBERS))
        paths = predict_var(hist, var[gradient], noise, hist[-25:].mean(0), hist.std(0))[:, delay:]
        geo_paths = predict_var(hist, var[gradient], noise, geo[:2], geo[2:])[:, delay:]
        stellar = [interpolate(lead, qm, offsets) for qm in members]
        for name, trajectories in [("VAR", paths), ("geoVAR", geo_paths), ("StellarGX", stellar)]:
            stats = np.stack([diagnostics(qm) for qm in trajectories])
            forecasts[name] = np.r_[stats[:, :2].mean(0), np.exp(np.log(stats[:, 2:]).mean(0))]
        for name, pred in {**forecasts, "geometry": np.r_[geo[:2], [np.nan] * 3]}.items():
            ratio = pred / truth
            assert np.all(truth > 0) and np.all(np.isfinite(pred[:2]))
            result = dict(
                tag=tag,
                regime=row["regime"],
                method=name,
                checkpoint=checkpoint,
                cutoff=cutoff,
                lead_end=offsets[-1],
                target_samples=len(offsets),
                startup_h=startup,
                ensemble_h=budget,
                full_h=hours[-1],
                true_total=sum(truth[:2]),
                gx_i=truth[0],
                gx_e=truth[1],
                pred_i=pred[0],
                pred_e=pred[1],
                predicted_total=sum(pred[:2]),
                mean_error=np.abs(np.log(ratio[:2].clip(1e-3))).mean(),
                mean_pass=int(np.all(abs(ratio[:2] - 1) <= 0.1)),
            )
            for key, val in zip(["std_i_ratio", "std_e_ratio", "tau_i_ratio"], ratio[2:]):
                result[key] = val
            result["fluct_pass"] = (
                "" if name == "geometry" else int(np.all((ratio[2:] >= 0.6) & (ratio[2:] <= 1.5)))
            )
            results.append(result)
    assert len(results) == 186 * 10
    save("checkpoint-cases.csv", results)
    return results


def screening(rows):
    pairs = defaultdict(list)
    for row in rows:
        eq, condition = row["tag"].split("-", 1)
        if eq in ("ref27", "ref172"):
            pairs[row["method"], condition].append(row)
    results = []
    for (method, condition), pair in sorted(pairs.items()):
        if len(pair) != 2:
            continue
        opt, other = sorted(pair, key=lambda r: r["true_total"])
        assert opt["true_total"] < other["true_total"]
        # Count ties in predicted flux as an equal probability of either choice.
        good = float(opt["predicted_total"] < other["predicted_total"])
        if opt["predicted_total"] == other["predicted_total"]:
            good = 0.5
        extra = other["true_total"] / opt["true_total"] - 1

        def paid(r):
            if method == "geometry":
                return 0.0
            return r["startup_h"] + (r["ensemble_h"] if method.startswith("extra") else 0.0)

        screen = sum(paid(r) for r in pair)
        if method == "StellarGX":
            screen += sum(r["ensemble_h"] for r in pair)
        verified = (
            screen + good * (opt["full_h"] - paid(opt)) + (1 - good) * (other["full_h"] - paid(other))
        )
        results.append(
            dict(
                method=method,
                condition=condition,
                regime=opt["regime"],
                screen_verify_h=verified,
                full_both_h=opt["full_h"] + other["full_h"],
                preferred=opt["tag"],
                correct=good,
                regret=(1 - good) * extra,
                random_regret=0.5 * extra,
            )
        )
    assert len(results) == 78 * 10
    save("checkpoint-screening.csv", results)
    return results


def summarize(rows, pairs):
    bootstrap = np.random.default_rng(20261209)
    for group in ("ion", "electron"):
        subset = [r for r in rows if r["regime"] == group]
        stellar = [r for r in subset if r["method"] == "StellarGX"]
        print(
            group,
            "n",
            len(stellar),
            "median startup / budget / advance / target length",
            [np.median([r[k] for r in stellar]) for k in ("startup_h", "ensemble_h")],
            np.median([r["cutoff"] - r["checkpoint"] for r in stellar]),
            np.median([r["target_samples"] for r in stellar]),
        )
        draws = bootstrap.integers(len(stellar), size=(10000, len(stellar)))
        for method in sorted({r["method"] for r in subset}):
            v = [r for r in subset if r["method"] == method]
            assert [r["tag"] for r in v] == [r["tag"] for r in stellar]
            if method == "geometry":
                continue
            delta = np.array([s["fluct_pass"] - r["fluct_pass"] for s, r in zip(stellar, v)])
            print(
                method,
                round(np.median([r["mean_error"] for r in v]), 3),
                sum(r["fluct_pass"] for r in v),
                np.round(100 * np.percentile(delta[draws].mean(1), [5, 95]), 1),
            )
    for method in sorted({r["method"] for r in pairs}):
        v = [r for r in pairs if r["method"] == method]
        print(
            "rank",
            method,
            sum(r["correct"] for r in v),
            100 * np.mean([r["regret"] for r in v]),
            "verified fraction",
            sum(r["screen_verify_h"] for r in v) / sum(r["full_both_h"] for r in v),
        )


if __name__ == "__main__":
    cases = evaluate()
    summarize(cases, screening(cases))
