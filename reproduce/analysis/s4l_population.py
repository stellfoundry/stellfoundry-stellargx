#!/usr/bin/env python3
"""The start-stage test of the paper (Sec. 4.7: S4L mean criterion + break time) on the held-out population. Scores the
all-stage rolls with the same functions as the seven references: s4level_gate.score (mean criterion: Q_i / Q_e over the truth's
[ss_start, end] within 10%, its last 200 units within 15%, spectrum < 0.3 dex, no blow-up, full cover) and s4l_breaktime.Truth /
roll_blocks / break_of (20-unit blocks from ss_start, strict survival at 100 / 250 stage-4 units, a roll out of band at ss_start
broken at 0, censored rolls counted only up to their end).

Rolls: <root>/long_rollout/hc-s4l/<arm>/<tag>-<ck>-<suf>-s<set>/w0_m{0..7}.npz (<root> = the work directory, or e.g.
level-head/root-geo for the geometry-level rolls); runs, sets and truth dirs from --units (default config/eval-launch/units-s4l/all.txt,
"<arm> <set> <tag> <preset> <start> <steps> <truth dir>", as reproduce/pipeline/make_s4l_units.py writes it; a relative truth dir is
taken in the work directory); bounds and the tp_i split (1 = electron-driven, 3 = ion-driven) from --bounds (default
config/eval/al/bounds.json). A roll counts when its dir has all 8 members. Relative paths are in the work directory
(reproduce/paths.py).
    python -m reproduce.analysis.s4l_population --out docs/ae3-gates/pop/s4l-pop      # -> .md, -runs.csv  (true levels)
    python -m reproduce.analysis.s4l_population --root level-head/root-geo --units config/eval-launch/units-s4l/geo.txt \
        --out level-head/score-geo                                                     # geometry-estimated levels
"""
import argparse, csv, glob, json, os
import numpy as np

from reproduce import paths
from reproduce.analysis.s4level_gate import score
from reproduce.analysis.s4l_breaktime import Truth, roll_blocks, break_of

ARMS = {"d512-ae3": ("ep59", "all-stage s5L5n ep59"), "d512-sst": ("ep395", "stage-4 stepper (par, xtq3-s0 ep395)")}
GROUPS = [("all", None), ("ion-driven", 3.0), ("electron-driven", 1.0)]
rng = np.random.default_rng(0)


def boot(vals, f, n=2000):
    """f over runs and its 90% bootstrap interval over runs; vals = list of per-run items."""
    if not vals:
        return np.nan, np.nan, np.nan
    if np.isscalar(vals[0]):
        v = np.array(vals, float)
    else:
        v = np.empty(len(vals), dtype=object); v[:] = vals
    bs = [f(v[rng.integers(0, len(v), len(v))]) for _ in range(n)]
    return f(v), np.nanpercentile(bs, 5), np.nanpercentile(bs, 95)


def surv_runs(runs, h):
    """Pooled strict survival at h over the rolls of the given runs (each run = list of (held, censored))."""
    al = [(not c and hd > h) or (c and hd >= h) for r in runs for hd, c in r if not c or hd >= h]
    return float(np.mean(al)) if al else np.nan


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".", help="directory holding long_rollout/hc-s4l (relative: in the work directory)")
    ap.add_argument("--units", default="config/eval-launch/units-s4l/all.txt"); ap.add_argument("--bounds", default="config/eval/al/bounds.json")
    ap.add_argument("--suf", default="aedecm8f"); ap.add_argument("--block", type=float, default=20.0)
    ap.add_argument("--marks", default="100,250"); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    paths.chdir_work()
    marks = [float(x) for x in a.marks.split(",")]
    B = json.load(open(a.bounds))
    units = [l.split() for l in open(a.units) if l.strip() and not l.startswith("#")]
    truths, rows, missing = {}, [], 0
    for arm, st, tag, _, start, steps, tdir in units:
        ck = ARMS[arm][0]
        d = f"{a.root}/long_rollout/hc-s4l/{arm}/{tag}-{ck}-{a.suf}-s{st}"
        fs = sorted(glob.glob(f"{d}/w*_m*.npz"))
        if len(fs) < 8:
            missing += 1; continue
        b = B[tag]; tz = os.path.join(str(paths.work()), tdir, "truth.npz")
        tr = np.load(tz, allow_pickle=True)
        res = score(d, tr, b)
        if tag not in truths:
            truths[tag] = Truth(tag, a.block, bounds=b, truth=tz)
        T = truths[tag]; held = []
        for f in fs:
            fails, t0, a0, dt, tend = roll_blocks(f, T, a.block)
            br, _, _ = break_of(fails)
            tb = None if br is None else a0 + br * a.block
            held.append(((tb if tb is not None else tend) - a0, tb is None))
        no3 = b["ss_start"] - b["t_lin_end"] < 2
        rows.append(dict(arm=arm, set=int(st), run=tag, tp_i=b["tp_i"], no_stage3=no3, start=res["start"], err=res["err"],
                         win_i=res["win_i"], win_e=res["win_e"], late_i=res["late_i"], late_e=res["late_e"], spec=res["spec"],
                         blow=res["blow"], cover=res["cover"], passed=res["pass"], held=held))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out + "-runs.csv", "w", newline="") as fh:
        keys = [k for k in rows[0] if k != "held"] + [f"unbroken_{m:.0f}" for m in marks] if rows else []
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader()
        for r in rows:
            w.writerow({**{k: r[k] for k in keys if k in r}, **{f"unbroken_{m:.0f}": surv_runs([r["held"]], m) for m in marks}})

    def sel(arm, st, g, drop3):
        return [r for r in rows if r["arm"] == arm and r["set"] == st and (g is None or r["tp_i"] == g) and not (drop3 and st == 3 and r["no_stage3"])]

    fmt = lambda x, p=0: f"{100 * x[0]:.{p}f}% [{100 * x[1]:.{p}f}, {100 * x[2]:.{p}f}]"
    fe = lambda x: f"{x[0]:.3f} [{x[1]:.3f}, {x[2]:.3f}]"
    L = ["### Start-stage test (Table 4 definitions) on the held-out population", "",
         f"Rolls by -hnode-common (`long_rollout/hc-s4l`, 8 members, true level, AE decoder), scored by -ae3 `script/s4l_population.py`. "
         "Mean criterion = S4L (Q_i, Q_e over the truth's stage-4 window within 10%, last 200 units within 15%, spectrum < 0.3 dex, no blow-up). "
         "Unbroken = strict block survival from ss_start (20-unit blocks, GX bands), rolls pooled per run set. Error = mean |log Q| over "
         "Q_i, Q_e over the stage-4 window. 90% bootstrap over runs (2000). Stage 3 excludes the 10 runs without a stage 3 "
         "(their set-3 start = ss_start).", "", f"Rolls missing or incomplete: {missing} of {len(units)}.", "",
         "| stepper | start stage | group | runs | meet mean criterion | unbroken " + " / ".join(f"{m:.0f}" for m in marks) + " | median error | mean error |",
         "|---|---|---|---|---|---|---|---|"]
    for arm in ARMS:
        for st in (2, 3, 4):
            for gl, g in GROUPS:
                rs = sel(arm, st, g, True)
                if not rs:
                    continue
                L.append(f"| {arm} | {st} | {gl} | {len(rs)} | {fmt(boot([r['passed'] for r in rs], np.mean))} | "
                         + " / ".join(fmt(boot([r['held'] for r in rs], lambda v, m=m: surv_runs(list(v), m))) for m in marks)
                         + f" | {fe(boot([r['err'] for r in rs], np.median))} | {fe(boot([r['err'] for r in rs], np.mean))} |")
    L += ["", "Paired differences over common runs (A minus B; error: negative = A better; pass and unbroken shares in points).", "",
          "| A vs B | group | runs | mean error diff | median error diff | A better on | pass share diff | unbroken 250 diff |", "|---|---|---|---|---|---|---|---|"]
    pairs = [(("d512-ae3", 2), ("d512-ae3", 4)), (("d512-ae3", 3), ("d512-ae3", 4)), (("d512-sst", 3), ("d512-ae3", 3))]
    for (aa, sa), (ab, sb) in pairs:
        for gl, g in GROUPS:
            A = {r["run"]: r for r in sel(aa, sa, g, True)}; Bm = {r["run"]: r for r in sel(ab, sb, g, sa == 3 or sb == 3)}
            com = sorted(set(A) & set(Bm))
            if not com:
                continue
            d = [A[k]["err"] - Bm[k]["err"] for k in com]
            dp = [float(A[k]["passed"]) - float(Bm[k]["passed"]) for k in com]
            du = [surv_runs([A[k]["held"]], 250) - surv_runs([Bm[k]["held"]], 250) for k in com]
            du = [x for x in du if np.isfinite(x)]
            L.append(f"| {aa} s{sa} vs {ab} s{sb} | {gl} | {len(com)} | {fe(boot(d, np.mean))} | {fe(boot(d, np.median))} | "
                     f"{np.mean(np.array(d) < 0):.0%} | {fmt(boot(dp, np.mean))} | {fmt(boot(du, np.mean)) if du else '-'} |")
    # the 10 runs without a stage 3, both ways
    r3 = [r for r in rows if r["arm"] == "d512-ae3" and r["set"] == 3]
    if r3:
        L += ["", f"Stage 3 with the {sum(r['no_stage3'] for r in r3)} runs without a stage 3 kept: {len(r3)} runs, meet mean criterion "
              f"{fmt(boot([r['passed'] for r in r3], np.mean))}, median error {fe(boot([r['err'] for r in r3], np.median))}."]
    open(a.out + ".md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
