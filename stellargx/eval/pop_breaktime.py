#!/usr/bin/env python3
"""Break times of the population rolls (paper session 2026-11-15, follow-up 3): stellargx/eval/rollout_breaktime.py's block test applied to
the 188 held-out runs (T-shear + T-geo minus EXCLUDED) instead of its seven reference runs.

    python -m stellargx.eval.pop_breaktime [--arms d512-sst-oracle ...] [--md docs/eval/pop-breaktime-d512-2026-11-15.md]

Per roll (long_rollout/hc/<arm>-<cent>/<tag>-<ck>-aedec/w<window>_m<member>.npz, 1000 steps of 0.5 units from a stage-4 start):
consecutive 20-unit blocks; each block passes a check when its value lies inside the reference's full stage-4 range over sliding
blocks, widened to at least the gate-4 band (Q_i / Q_e level, Q_i std, spectrum, zonal share, RMS, blow-up; rollout_breaktime.py
Truth / block_stats / break_of, unchanged). Broken = the first of two failing blocks in a row. References:
  truth   the GX truth of the run (long_rollout/st-<tag>-truth): time evolution and decoder together;
  oracle  d512's own AE decoder on the run's true latents (stoch_decoder/hc-d512-ho, reproduce/slurm/job-d512-ho-oracle.sh): the time evolution
          alone (the decoder's fixed bias, e.g. its zonal share, is not counted). d512 arms only.
Baseline: the same test on the GX truth's own stage-4 blocks against its bands (false-alarm rate).
Survivors at 100 / 250 / 500 units: share of rolls not broken by then, per drive (tp_i 1 electron-, 3 ion-driven); 90% bootstrap
over runs (a run's 8 rolls resampled together)."""
import argparse
import glob
import os
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.environ.get("STELLARGX_WORK", os.getcwd()))  # work directory (reproduce/paths.py)
os.environ.setdefault("BREAKTIME_BOUNDS", "config/eval/al/bounds.json")
import json  # noqa: E402

from stellargx.eval.rollout_breaktime import CHECKS, Truth, block_stats, break_of, load_roll  # noqa: E402

B, H = 20.0, 500.0
NB = int(H // B)
CK = {"d512-sst": "ep395", "d512-det": "ep395", "d512-ss": "ep155", "wdfxl-ssm": "ep255", "wdfxl-ss": "ep255",
      "d512-sst1": "ep395", "d512-sst2": "ep395", "d512-ae3": "ep59",
      "d512-det1": "ep395", "d512-det2": "ep395", "d512-lvl25": "ep395", "d512-lin1": "ep0", "d512-edrv": "ep395"}
TIMES = (100, 250, 500)


def tags():
    excl = {l.split()[0] for l in open("config/eval/EXCLUDED.txt") if l.strip() and not l.startswith("#")}
    return [l.split()[0] for s in ("T-shear", "T-geo") for l in open(f"config/eval/{s}.txt") if l.strip() and l.split()[0] not in excl]


_T = {}


def ref_of(tag, kind):
    k = (tag, kind)
    if k not in _T:
        if kind == "truth":
            _T[k] = Truth(tag, B)
        else:
            f = glob.glob(f"stoch_decoder/hc-d512-ho/oracle_{tag}-untouched_M*.npz")
            _T[k] = Truth(tag, B, f[0]) if len(f) == 1 else None
    return _T[k]


def one(job):
    """(arm, ref kind, tag) -> list of break times (inf = unbroken within H) and first failing checks of the run's rolls."""
    arm, kind, tag = job
    R = ref_of(tag, kind)
    if R is None:
        return job, None
    a = arm.rsplit("-", 1)[0]
    fs = sorted(glob.glob(f"long_rollout/hc/{arm}/{tag}-{CK[a]}-aedec/w*_m*.npz"))
    out = []
    for f in fs:
        b, first, _ = break_of([R.fails(s) for s in load_roll(f, NB, B)], B)
        out.append((np.inf if b is None else b, first))
    return job, out


def truth_base(tag):
    """The GX truth's own stage-4 blocks from successive starts: (break or inf, available length) per start."""
    T = ref_of(tag, "truth")
    out = []
    for a in np.arange(T.t[0], T.t[-1] - 2 * B, B):
        n = int((T.t[-1] - a) // B)
        st = block_stats((T.t, T.t), T.Q, T.S, T.rms, T.zon, a + B * np.arange(n + 1))
        b, _, _ = break_of([T.fails(s) for s in st], B)
        out.append((np.inf if b is None else b, n * B))
    return tag, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=[f"d512-{a}-{c}" for a in ("sst", "det", "ss") for c in ("oracle", "win25")]
                    + ["wdfxl-ssm-oracle", "wdfxl-ssm-win25"])
    ap.add_argument("--md", default="docs/eval/pop-breaktime-d512-2026-11-15.md")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--procs", type=int, default=16)
    a = ap.parse_args()
    os.chdir(ROOT)
    T = tags()
    tp = {t: json.load(open(os.environ["BREAKTIME_BOUNDS"]))[t]["tp_i"] for t in T}
    jobs = [(arm, k, t) for arm in a.arms for k in (("truth", "oracle") if arm.startswith("d512") else ("truth",)) for t in T]
    with Pool(a.procs) as p:
        res = dict(p.map(one, jobs, chunksize=4))
        base = dict(p.map(truth_base, T))
    rng = np.random.default_rng(0)
    groups = [("all", lambda t: True), ("electron-driven", lambda t: tp[t] == 1.0), ("ion-driven", lambda t: tp[t] == 3.0)]

    def surv_runs(runs, rows_of):
        """Share of rolls unbroken at each TIMES, pooled over runs; bootstrap over runs."""
        per = [np.array([b for b, _ in rows_of(t)]) for t in runs]
        per = [x for x in per if len(x)]
        if not per:
            return None
        def stat(ix):
            x = np.concatenate([per[i] for i in ix])
            return np.array([(x > s).mean() for s in TIMES] + [np.median(x)])
        s0 = stat(range(len(per)))
        bs = np.array([stat(rng.integers(0, len(per), len(per))) for _ in range(a.boot)])
        return s0, np.percentile(bs, 5, 0), np.percentile(bs, 95, 0), len(per), sum(len(x) for x in per)

    L = ["# Break times of the population rolls (188 held-out runs)\n",
         f"`stellargx/eval/pop_breaktime.py` (-hnode-common): the block test of rollout_breaktime.py ({B:.0f}-unit blocks; broken = "
         "first of 2 failing blocks in a row; bands = the reference's full stage-4 range over sliding blocks, at least the gate-4 band: "
         "Q_i / Q_e level, Q_i std, spectrum, zonal share, RMS, blow-up). 4 windows x 2 members per run. Unbroken share at 100 / 250 / "
         "500 units, 90% bootstrap over runs; median break time (> 500 = most rolls unbroken).\n",
         "Reference **truth** = the GX run (decoder bias counted); **oracle** = d512's own AE decoder on the run's true latents (the "
         "time evolution alone).\n"]
    for kind in ("truth", "oracle"):
        L.append(f"## Against the {'GX truth' if kind == 'truth' else 'd512 decoder on the true latents (oracle)'}\n")
        L.append("| arm | " + " | ".join(f"{g}: unbroken 100 / 250 / 500" for g, _ in groups) + " | median break (all) | first failing check |")
        L.append("|---|" + "---|" * (len(groups) + 2))
        for arm in a.arms:
            if kind == "oracle" and not arm.startswith("d512"):
                continue
            rows_of = lambda t, arm=arm: res.get((arm, kind, t)) or []
            cells, med = [], ""
            for g, f in groups:
                s = surv_runs([t for t in T if f(t)], rows_of)
                if s is None:
                    cells.append("-")
                    continue
                s0, lo, hi, nr, nroll = s
                cells.append(" / ".join(f"{100*s0[i]:.0f}% [{100*lo[i]:.0f}, {100*hi[i]:.0f}]" for i in range(3)) + f" ({nr} runs)")
                if g == "all":
                    med = "> 500" if np.isinf(s0[3]) else f"{s0[3]:.0f}"
            cnt = {}
            for t in T:
                for b, first in rows_of(t):
                    if np.isfinite(b):
                        cnt[CHECKS[first]] = cnt.get(CHECKS[first], 0) + 1
            L.append(f"| {arm} | " + " | ".join(cells) + f" | {med} | " + ", ".join(f"{k} {v}" for k, v in sorted(cnt.items(), key=lambda x: -x[1])) + " |")
        L.append("")
    tb = []
    for g, f in groups:
        v = []
        for s in TIMES:
            al = [b > s for t in T if f(t) for b, Lh in base[t] if Lh > s]
            v.append(f"{100*np.mean(al):.0f}% ({len(al)} starts)" if al else "- (no truth span that long)")
        tb.append(f"{g}: " + " / ".join(v))
    L.append("GX truth against its own bands (false-alarm baseline, starts every 20 units of stage 4, only spans the truth covers): "
             + "; ".join(tb) + ".\n")
    txt = "\n".join(L)
    print(txt)
    open(a.md, "w").write(txt + "\n")
    print(f"wrote {a.md}")


if __name__ == "__main__":
    main()
