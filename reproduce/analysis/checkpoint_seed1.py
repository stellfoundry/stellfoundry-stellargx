"""tab:budget across training seeds and the start-state ablation (paper Sec. 4.8): the matched-budget comparison of
checkpoint_persistence.py repeated for another all-stage stepper seed, or for the seed-0 checkpoint rolled from another
run's latent state.

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m reproduce.analysis.checkpoint_seed1 [stage] [arm] [--force]

stage: 4 = stage-4 onset (default), 2 = mid-growth. arm: 1 (default) or 2 = training seed ae3-d512-s5L5n-s<N> ep59, rolled
into long_rollout/hc-t7s<N>/d512-ae3s<N> (reproduce/slurm/job-t7s1-roll.sh, same protocol as seed 0); "shuffle" or "mean" =
the seed-0 checkpoint rolled from a donor run's latent state (same regime; donors config/review/t7abl-donors.csv) or from
the training-mean latent state, long_rollout/hc-t7abl/{shuffle,mean} (reproduce/slurm/job-t7abl-roll.sh,
stellargx.long_rollout --init-c). Everything else is held fixed: the same 186 runs, budget-matched cutoffs and target
samples as seed 0 (checkpoint_persistence.py), so only the checkpoint differs. Seed 0 is recomputed from the
level-head/root-geo rollouts with the same code and must reproduce figdata/checkpoint-persistence-cases.csv.
Reads only; writes figdata/checkpoint-seed1{suffix}-cases.csv and -summary.csv (refuses to overwrite without --force).
"""
import argparse

import numpy as np

from reproduce.analysis.checkpoint_comparison import LEVEL, MEMBERS, OUTPUT, interpolate, read_csv, save, truth_file
from reproduce.analysis.checkpoint_persistence import NAMES, band_power, ensemble, stats
from reproduce.paths import work


def _args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", nargs="?", type=int, default=4, help="4 = stage-4 onset (default), 2 = mid-growth")
    ap.add_argument("arm", nargs="?", default="1", help="training seed 1 (default) or 2, or the ablation 'shuffle' / 'mean'")
    ap.add_argument("--force", action="store_true", help="overwrite existing outputs")
    return ap.parse_args()


A = _args() if __name__ == "__main__" else argparse.Namespace(stage=4, arm="1", force=False)
ARM = A.arm
ABLATION = not ARM.isdigit()
SEEDN = ARM if ABLATION else int(ARM)
SEED1 = work("long_rollout", f"hc-t7abl/{ARM}" if ABLATION else f"hc-t7s{SEEDN}/d512-ae3s{SEEDN}")
BLOWUPS = []
SEED0 = LEVEL / "root-geo/long_rollout/hc-s4l/d512-ae3"
LAB = f"StellarGX-seed{SEEDN}"  # label of the scored seed
DCOL = f"seed{SEEDN}_minus_method"


def scores(pred, truth):
    ratio = pred / truth
    err = abs(np.log(ratio.clip(0.001)))
    err = np.where(np.isfinite(err), err, np.inf)
    return dict(mean_error=err[:2].mean(), fluct_error=err[2:6].mean(),
                fluct_pass=int(np.all((ratio[2:5] >= 0.6) & (ratio[2:5] <= 1.5))),
                pass_factor_125=int(np.all((ratio[2:5] >= 0.8) & (ratio[2:5] <= 1.25))),
                pass_factor_2=int(np.all((ratio[2:5] >= 0.5) & (ratio[2:5] <= 2))))


def member_stats(root, grid, start_expected):
    out = []
    for i in range(MEMBERS):
        with np.load(root / f"w0_m{i}.npz") as z:
            start = float(z["t_end"])
            assert abs(start - start_expected) < 1e-6
            if int(z["blowup"]) != -1:  # only allowed for the ablation arms; the member is dropped and counted
                assert ABLATION, root
                BLOWUPS.append((root.name, i, int(z["blowup"])))
                continue
            lead = (z["phys_k"] + 1) * z["dt"]
            out.append(stats(interpolate(lead, np.column_stack((z["Q"], band_power(z["S"]))), grid - start)))
    if not out:  # every member blew up (ablation only): the case fails every check
        return np.full(len(NAMES), np.nan)
    return ensemble(out)


STAGE = A.stage  # 4 = stage-4 onset (tab:budget), 2 = mid-growth
SUF = (f"-abl{ARM}-s{STAGE}" if ABLATION else
       ("" if STAGE == 4 else f"-s{STAGE}") if SEEDN == 1 else f"-seed{SEEDN}-s{STAGE}")


def main():
    for f in (f"checkpoint-seed1{SUF}-cases.csv", f"checkpoint-seed1{SUF}-summary.csv"):
        assert A.force or not (OUTPUT / f).exists(), f"{f} exists; not overwriting (use --force)"
    persist = [r for r in read_csv(OUTPUT / "checkpoint-persistence-cases.csv") if r["stage"] == str(STAGE)]
    by = {(r["tag"], r["method"]): r for r in persist}
    tags = sorted({r["tag"] for r in persist})
    assert len(tags) == 186
    rows = []
    for tag in tags:
        ref = by[tag, "StellarGX"]
        with np.load(truth_file(tag), allow_pickle=True) as z:
            t, values = z["t"], np.column_stack((z["Q"], band_power(z["S"])))
        start = float(ref["start"])
        k = np.argmin(abs(t - start))
        idx = np.arange(k % 2, len(t), 2)
        grid_idx = idx[(t[idx] >= float(ref["target_first"]) - 1e-7) & (t[idx] <= float(ref["target_last"]) + 1e-7)]
        assert len(grid_idx) == int(ref["samples"])
        grid = t[grid_idx]
        truth = stats(values[grid_idx])
        for key, val in zip(NAMES, truth):
            assert np.isclose(val, float(ref["gx_" + key]), rtol=1e-9), (tag, key)
        s0 = scores(member_stats(SEED0 / f"{tag}-ep59-aedecm8f-s{STAGE}", grid, start), truth)
        assert np.isclose(s0["mean_error"], float(ref["mean_error"]), atol=1e-8) and s0["fluct_pass"] == int(ref["fluct_pass"]), tag
        s1 = scores(member_stats(SEED1 / f"{tag}-ep59-aedecm8f-s{STAGE}", grid, start), truth)
        for method, sc in (("StellarGX-seed0", s0), (LAB, s1)):
            rows.append(dict(tag=tag, regime=ref["regime"], method=method, **sc))
        for method in ("extra50", "geoVAR"):
            r = by[tag, method]
            rows.append(dict(tag=tag, regime=ref["regime"], method=method,
                             **{k: float(r[k]) if "error" in k else int(r[k]) for k in s0}))
    save(f"checkpoint-seed1{SUF}-cases.csv", rows)
    res = []
    for regime in ("ion", "electron"):
        g = {m: [r for r in rows if r["regime"] == regime and r["method"] == m]
             for m in ("StellarGX-seed0", LAB, "extra50", "geoVAR")}
        n = len(g[LAB])
        draws = np.random.default_rng(20261209).integers(n, size=(10000, n))
        for m, comp in g.items():
            for metric, agg in (("fluct_pass", np.mean), ("mean_error", np.median), ("fluct_error", np.median),
                                ("pass_factor_125", np.mean), ("pass_factor_2", np.mean)):
                a = np.array([r[metric] for r in g[LAB]]); b = np.array([r[metric] for r in comp])
                d = a - b
                lo, hi = np.percentile(agg(d[draws], axis=1), [5, 95])
                res.append(dict(regime=regime, method=m, metric=metric, n=n, value=agg(b),
                                count=int(b.sum()) if "pass" in metric else "",
                                **{DCOL: agg(d)}, lo90=lo, hi90=hi))
    save(f"checkpoint-seed1{SUF}-summary.csv", res)
    print("blown-up members:", len(BLOWUPS), BLOWUPS[:10])
    for r in res:
        if r["metric"] in ("fluct_pass", "mean_error", "fluct_error"):
            v = f"{r['count']:>3d}/{r['n']} ({100 * r['value']:.0f}%)" if r["metric"] == "fluct_pass" else f"{r['value']:.3f}"
            sc = 100 if r["metric"] == "fluct_pass" else 1
            print(f"{r['regime']:8s} {r['metric']:11s} {r['method']:16s} {v:16s} seed{SEEDN}-minus {sc * r[DCOL]:+.3f} "
                  f"[{sc * r['lo90']:+.3f}, {sc * r['hi90']:+.3f}]")


if __name__ == "__main__":
    main()
