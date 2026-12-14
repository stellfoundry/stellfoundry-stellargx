"""Decoders on the TRUE latents against GX, in blocks (paper Sec. 4.2: decoder heat-flux error and block pass rate on the seven
reference runs).

Reads the per-frame oracles of stellargx/stoch_decoder.py oracle --save-frames (oracle_<ref>-<name>_M*.npz / .json in <dir>), cuts
stage 4 of each reference in 20-unit blocks per member and tests each block with the break-time bands of
stellargx/eval/rollout_breaktime.py (Q_i / Q_e level, Q_i std, spectrum, zonal share, RMS, against the GX truth). Per reference:
stage-4 Q_i, Q_e and Q_i std over GX, and the share of blocks in every band; then the gate-3 json numbers (all frames). Paths are
relative to the work directory (reproduce/paths.py); BT_REFS / BREAKTIME_BOUNDS as in rollout_breaktime.py.
    python -m reproduce.analysis.oracle_block_test stoch_decoder/ae2-d512-oracle-stages untouched untouched-pc32 untouched-pc128
"""
import glob
import json
import sys

import numpy as np

from reproduce import paths
from stellargx.eval.rollout_breaktime import CHECKS, REFS, Truth, block_stats, rms_ion

B = 20.0


def one(D, r, name):
    f = glob.glob(f"{D}/oracle_{r}-{name}_M*.npz")
    assert len(f) == 1, (r, name, f)
    return f[0]


def main():
    D, names = sys.argv[1], sys.argv[2:]
    paths.chdir_work()
    bounds = json.load(open("config/stages/bounds.json"))
    for name in names:
        print("\n==", D, name)
        tot = ok = 0
        cf, rows, lq = np.zeros(len(CHECKS)), [], []
        for r, lab in REFS:
            T = Truth(r, B)
            z = np.load(one(D, r, name), allow_pickle=True)
            t = np.asarray(z["t"], np.float64)
            m = t >= float(bounds[r]["ss_start"])
            t = t[m]
            Q, Sp, zon = (np.asarray(z[k], np.float64)[m] for k in ("Q", "S", "zon"))
            rr = np.asarray(z["rms"])[m]
            edges = np.arange(t[0], t[-1] - B + 1e-6, B)
            edges = np.append(edges, edges[-1] + B)
            n = o = 0
            c = np.zeros(len(CHECKS))
            for k in range(Q.shape[1]):
                for s in block_stats((t, t), Q[:, k], Sp[:, k], rms_ion(rr[:, k]), zon[:, k, 0], edges):
                    f = T.fails(s)
                    n, o = n + 1, o + (not f)
                    for i in f:
                        c[i] += 1
            tot, ok, cf = tot + n, ok + o, cf + c
            qi, qe = Q[..., 0].mean() / T.Q[:, 0].mean(), Q[..., 1].mean() / T.Q[:, 1].mean()
            sd = [np.mean([Q[:, k, s].std() for k in range(Q.shape[1])]) / T.Q[:, s].std() for s in (0, 1)]
            lq.append((abs(np.log(qi)) + abs(np.log(qe))) / 2)
            rows.append(f"| {lab} | {qi:.2f} | {qe:.2f} | {sd[0]:.2f} | {sd[1]:.2f} | {100 * o / n:.0f}% | "
                        + ", ".join(f"{CHECKS[i]} {100 * c[i] / n:.0f}%" for i in range(len(CHECKS)) if c[i]) + " |")
        print("| ref | Q_i / GX | Q_e / GX | Q_i std / GX | Q_e std / GX | blocks in all bands | failing |\n|---|---|---|---|---|---|---|")
        print("\n".join(rows))
        print(f"all: {100 * ok / tot:.0f}% of {tot} blocks in every band; failing: "
              + ", ".join(f"{CHECKS[i]} {100 * cf[i] / tot:.0f}%" for i in range(len(CHECKS)) if cf[i])
              + f"; stage-4 mean |log Q| {np.mean(lq):.3f} (per reference {min(lq):.3f}-{max(lq):.3f})")
        print("gate-3 json (all frames):")
        for r, lab in REFS:
            j = json.load(open(one(D, r, name)[:-4] + ".json"))["all"]
            mem = np.mean(j["acf_Qi"]) / np.mean(j["acf_Qi_truth"])
            print(f"  {lab}: Q {100 * (j['Q_bias_ion'] - 1):+.0f}% / {100 * (j['Q_bias_el'] - 1):+.0f}%, std {j['Q_std_ratio_ion']:.2f} / "
                  f"{j['Q_std_ratio_el']:.2f}, acf {mem:.2f}, dex {j['spec_dex_mean']:.2f}, zonal {j['zonal_ratio_ion']:.2f}, "
                  f"rms {j['rms_ratio_ion']:.2f}, crps_ratio " + " / ".join(f"{x:.2f}" for x in np.atleast_1d(j["crps_ratio"])))


if __name__ == "__main__":
    main()
