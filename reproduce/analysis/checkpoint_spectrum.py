"""Compare time-mean potential spectra using checkpoint_comparison.py's fixed case manifest (paper Sec. 4.8: rollouts
carried about twice the GX zonal power).

    python -m reproduce.analysis.checkpoint_spectrum

Run with the GX Python environment after checkpoint_comparison.py (reads figdata/checkpoint-cases.csv). Writes per-case
scores, per-mode summaries, and the spectral-bias plot to figdata/.
"""

from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from reproduce.analysis.checkpoint_comparison import LEVEL, MEMBERS, OUTPUT, interpolate, read_csv, save, truth_file


def evaluate(case):
    tag = case["tag"]
    start, cutoff, end = (float(case[k]) for k in ("checkpoint", "cutoff", "lead_end"))
    with np.load(truth_file(tag)) as data:
        t, spectra = data["t"], data["S"]
    k0 = np.argmin(abs(t - start))
    assert abs(t[k0] - start) < 1e-5
    t, spectra = t[k0 % 2 :: 2], spectra[k0 % 2 :: 2]
    target = (t > cutoff) & (t - start <= end + 1e-7)
    assert target.sum() == int(case["target_samples"])
    offsets = t[target] - start
    reference = spectra[target].mean(axis=0)
    predictions = {}
    for label, stop in (("stop", start), ("extra", cutoff)):
        history = spectra[t <= stop + 1e-7]
        for width in (25, 50, 100):
            predictions[f"{label}{width}"] = history[-width:].mean(axis=0)
    root = LEVEL / "root-geo/long_rollout/hc-s4l/d512-ae3" / f"{tag}-ep59-aedecm8f-s4"
    members = []
    for i in range(MEMBERS):
        with np.load(root / f"w0_m{i}.npz") as data:
            assert float(data["t_end"]) == start and int(data["blowup"]) == -1
            lead = (data["phys_k"] + 1) * float(data["dt"])
            members.append(interpolate(lead, data["S"], offsets).mean(axis=0))
    predictions["StellarGX"] = np.mean(members, axis=0)
    assert reference.shape == (42,) and np.all(reference > 0)
    rows, mode_errors = [], {}
    for method, predicted in predictions.items():
        assert np.all(np.isfinite(predicted)) and np.all(predicted > 0)
        error = np.log10(predicted / reference)
        power_bias = np.log10(predicted.sum() / reference.sum())
        shape = error - power_bias
        mode_errors[method] = error, shape
        scores = dict(
            tag=tag,
            regime=case["regime"],
            method=method,
            dex=np.abs(error).mean(),
            shape_dex=np.abs(shape).mean(),
            total_power_bias_dex=power_bias,
            zonal_bias_dex=error[0],
        )
        for label, band in (("low", slice(1, 15)), ("mid", slice(15, 29)), ("high", slice(29, 42))):
            scores[f"{label}_bias_dex"] = np.mean(error[band])
            scores[f"{label}_error_dex"] = np.mean(abs(error[band]))
        rows.append(scores)
    return rows, mode_errors


def report(cases):
    scores, modes = [], defaultdict(list)
    for case in cases:
        rows, errors = evaluate(case)
        scores.extend(rows)
        for method, values in errors.items():
            modes[case["regime"], method].append(values)
    save("checkpoint-spectrum-cases.csv", scores)
    profiles = []
    for (regime, method), values in modes.items():
        values = np.array(values)
        for k in range(42):
            bias, shape = values[:, :, k].T
            q1, med, q3 = np.percentile(bias, [25, 50, 75])
            profiles.append(
                dict(
                    regime=regime,
                    method=method,
                    ky_index=k,
                    q25_bias=q1,
                    median_bias=med,
                    q75_bias=q3,
                    median_abs_error=np.median(abs(bias)),
                    median_shape_bias=np.median(shape),
                )
            )
    save("checkpoint-spectrum-modes.csv", profiles)
    rng = np.random.default_rng(20261209)
    summary = []
    for regime, n in (("ion", 94), ("electron", 92)):
        ref = [r for r in scores if r["method"] == "StellarGX" and r["regime"] == regime]
        assert len(ref) == n
        draws = rng.integers(n, size=(10000, n))
        for method in ("stop25", "stop50", "stop100", "extra25", "extra50", "extra100", "StellarGX"):
            baseline = [r for r in scores if r["method"] == method and r["regime"] == regime]
            assert [r["tag"] for r in baseline] == [r["tag"] for r in ref]
            row = dict(regime=regime, method=method, runs=n)
            for metric in ("dex", "shape_dex"):
                err = np.array([r[metric] for r in baseline])
                delta = np.array([r[metric] for r in ref]) - err
                row[f"median_{metric}"] = np.median(err)
                row[f"paired_delta_{metric}"] = np.median(delta)
                row[f"lo90_{metric}"], row[f"hi90_{metric}"] = np.percentile(
                    np.median(delta[draws], axis=1), [5, 95]
                )
            row["below_03_dex"] = sum(r["dex"] < 0.3 for r in baseline)
            summary.append(row)
    save("checkpoint-spectrum-summary.csv", summary)
    return profiles


def plot(profiles):
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.65), sharey=True)
    for ax, regime in zip(axes, ("ion", "electron")):
        for method, label, color in (
            ("extra25", "Extended GX, 25 units", "#ac6328"),
            ("extra50", "Extended GX, 50 units", "#25846a"),
            ("StellarGX", "StellarGX", "#285c9c"),
        ):
            rows = [r for r in profiles if (r["method"], r["regime"]) == (method, regime)]
            k = [r["ky_index"] for r in rows]
            ax.plot(k, [r["median_bias"] for r in rows], label=label, color=color, lw=1.5)
            if method == "StellarGX":
                ax.fill_between(
                    k,
                    [r["q25_bias"] for r in rows],
                    [r["q75_bias"] for r in rows],
                    color=color,
                    alpha=0.14,
                    label="StellarGX interquartile range",
                )
        ax.axhline(0, color=".3", ls=":", lw=0.8)
        ax.set_title(f"{regime.capitalize()}-dominated")
        ax.set_xlabel(r"Binormal wavenumber index $k_y$")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel(r"$\log_{10}$(forecast / GX), median")
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False, fontsize=8
    )
    fig.tight_layout(rect=(0, 0.16, 1, 1))
    fig.savefig(OUTPUT / "checkpoint-spectrum.pdf", bbox_inches="tight")


if __name__ == "__main__":
    cases = [r for r in read_csv(OUTPUT / "checkpoint-cases.csv") if r["method"] == "StellarGX"]
    assert len({r["tag"] for r in cases}) == len(cases) == 186
    plot(report(cases))
