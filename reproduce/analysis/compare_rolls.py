"""Level head read-out: start-stage rolls of the all-stage stepper with a predicted level against the true-level rolls of the
start-stage evaluation (paper Sec. 4.7; repeats the 0.089 / 62% / 9% of the geometry-level linear-growth starts).

usage: python -m reproduce.analysis.compare_rolls "$STELLARGX_WORK/level-head/compare-final.md"
Reads level-head/score-<variant>-runs.csv (reproduce/analysis/s4l_population.py on level-head/root-<variant>),
docs/ae3-gates/pop/s4l-pop-runs.csv (s4l_population.py on the true-level rolls), and level-head/fit1/heldout.csv (level errors),
all in the work directory (reproduce/paths.py). Runs common to all compared variants only; 90% bootstrap over runs.
"""
import csv, os, sys
import numpy as np

from reproduce.paths import work

LH = str(work("level-head"))
TRUE = str(work("docs", "ae3-gates", "pop", "s4l-pop-runs.csv"))
rng = np.random.default_rng(0)


def load(path):
    out = {}
    if not os.path.exists(path):
        return out
    for r in csv.DictReader(open(path)):
        if r["arm"] == "d512-ae3":
            out[(int(r["set"]), r["run"])] = dict(err=float(r["err"]), ok=r["passed"] == "True", tp=float(r["tp_i"]), no3=r["no_stage3"] == "True",
                                                  u100=float(r["unbroken_100"]), u250=float(r["unbroken_250"]), wi=float(r["win_i"]), we=float(r["win_e"]),
                                                  blow=float(r["blow"]))
    return out


def boot(v, f=np.mean, n=2000):
    v = np.asarray(v, float)
    if not len(v):
        return "n/a"
    bs = [f(v[rng.integers(0, len(v), len(v))]) for _ in range(n)]
    return f(v), np.percentile(bs, 5), np.percentile(bs, 95)


V = {"true level": load(TRUE), "head": load(f"{LH}/score-head-runs.csv"), "geometry (18 inputs)": load(f"{LH}/score-geo-runs.csv")}
H = {r["tag"]: r for r in csv.DictReader(open(f"{LH}/fit1/heldout.csv"))}
lev_err = lambda tag, v, k: (abs(float(H[tag][f"{v}:{k}:0"]) - float(H[tag]["true0"])) + abs(float(H[tag][f"{v}:{k}:1"]) - float(H[tag]["true1"]))) / 2
pc = lambda x: f"{100 * x[0]:.0f}% [{100 * x[1]:.0f}, {100 * x[2]:.0f}]"
fe = lambda x: f"{x[0]:.3f} [{x[1]:.3f}, {x[2]:.3f}]"
L = ["# Level head: rolls of the all-stage stepper with a predicted level, 188 held-out runs", "",
     "Scored as the start-stage evaluation (`reproduce/analysis/s4l_population.py`): mean criterion = Q_i and Q_e over the truth's stage-4 window within 10%, "
     "last 200 units within 15%, spectrum < 0.3 dex, no blow-up; error = mean |log Q| over Q_i, Q_e. Runs common to the three level sources. "
     "Set 3 leaves out the 10 runs without a stage 3. 90% bootstrap over runs.", ""]
for st, k in ((2, "set2"), (3, "set3"), (4, "ss")):
    for gl, g in (("all", None), ("ion-driven", 3.0), ("electron-driven", 1.0)):
        com = sorted(t for (s, t) in V["true level"] if s == st and all((st, t) in V[v] for v in V) and (g is None or V["true level"][(st, t)]["tp"] == g)
                     and not (st == 3 and V["true level"][(st, t)]["no3"]))
        if not com:
            continue
        L += [f"## Start in stage {st}, {gl}: {len(com)} runs", "", "| level | level error, median | meet mean criterion | flux error, median | flux error, mean | unbroken at 250 | blow-ups |", "|---|---|---|---|---|---|---|"]
        for v in V:
            R = [V[v][(st, t)] for t in com]
            le = "0" if v == "true level" else f"{np.median([lev_err(t, 'head' if v == 'head' else 'geo', k) for t in com]):.3f}"
            L.append(f"| {v} | {le} | {pc(boot([r['ok'] for r in R]))} | {fe(boot([r['err'] for r in R], np.median))} | {fe(boot([r['err'] for r in R]))} | "
                     f"{pc(boot([r['u250'] for r in R]))} | {sum(r['blow'] > 0 for r in R)} |")
        for a, b in (("head", "true level"), ("geometry (18 inputs)", "true level"), ("head", "geometry (18 inputs)")):
            d = [V[a][(st, t)]["err"] - V[b][(st, t)]["err"] for t in com]; p = [float(V[a][(st, t)]["ok"]) - float(V[b][(st, t)]["ok"]) for t in com]
            L.append(f"\n{a} minus {b}: flux error {fe(boot(d))} (mean), pass share {100 * np.mean(p):+.0f} points [{100 * boot(p)[1]:+.0f}, {100 * boot(p)[2]:+.0f}].")
        L.append("")
n = {v: sum(1 for (s, t) in V[v]) for v in V}
L.append(f"Rolls scored: {n}.")
open(sys.argv[1], "w").write("\n".join(L) + "\n")
print("\n".join(L))
