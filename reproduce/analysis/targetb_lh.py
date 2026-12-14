"""Level head read-out: the error measure of the paper's tab:pop (target B) for stage-4 population rolls (rows "level from
geometry", 0.056 / 64%, and "true level", 0.047 / 71%; also the 25-unit level row).

usage: python -m reproduce.analysis.targetb_lh "$STELLARGX_WORK/level-head/targetb-final.md"

Target B as stellargx/eval/geo_baselines.py (functions future_mean, roll_mean, err_of): per window, the GX mean flux over
(t_end, min(t_end + 500, end of truth)] against the rollout's mean over the same span (members averaged), the windows
averaged; error = mean |log(pred / truth)| over Q_i and Q_e with the ratio floored at 1e-3; '<10%' = both fluxes within 10%.
Window starts are read from the member files (t_end). Rows: the population rolls in long_rollout/hc/ (true level, level from a
25-unit window, level from the earlier 12-input geometry predictor) and the rolls of level-head/root-{geo,head}
(reproduce/slurm/roll_unit_pop.sh). Units: config/eval-launch/units-d512geo/*.txt (arm d512-sst: tag, preset, truth). Reads only.
units, roll_and_truth, err_of and ARMS are also used by reproduce/figures/figdata_level.py.
"""
import glob, os, re, sys

import numpy as np
import yaml

from reproduce.paths import work

LH = str(work("level-head"))
WORK = str(work())
rng = np.random.default_rng(0)
ARMS = [("true level (existing rolls)", f"{WORK}/long_rollout/hc/d512-sst-oracle"),
        ("level, 25 units (existing rolls)", f"{WORK}/long_rollout/hc/d512-sst-win25"),
        ("level from geometry, 12 inputs (existing rolls; the paper's row)", f"{WORK}/long_rollout/hc/d512-sst-geo"),
        ("level from geometry, 18 inputs", f"{LH}/root-geo/long_rollout/hc/d512-sst-lh"),
        ("level head at the start of stage 4", f"{LH}/root-head/long_rollout/hc/d512-sst-lh")]


def units():
    seen = {}
    for f in sorted(glob.glob(f"{WORK}/config/eval-launch/units-d512geo/*.txt")):
        for ln in open(f):
            p = ln.split()
            if len(p) == 5 and p[0] == "d512-sst":
                seen[p[2]] = (p[3], p[4])
    out = []
    for tag, (preset, truth) in sorted(seen.items()):
        pat = yaml.safe_load(open(f"{WORK}/{preset}"))["data"]["expdir_glob_patterns"][0]
        out.append(dict(tag=tag, truth=truth, ref=int(re.search(r"ref_(\d+)", pat).group(1)), tp_i=float(re.search(r"-tp([0-9.]+)-", pat).group(1))))
    return out


def roll_and_truth(odir, truth):
    w = np.load(os.path.join(truth, "truth.npz"))
    tt, Q = np.asarray(w["t"], np.float64), np.asarray(w["Q"], np.float64)
    pr, tr, i = [], [], 0
    while True:
        fs = sorted(glob.glob(f"{odir}/w{i}_m*.npz"))
        if not fs:
            break
        mm = []
        for f in fs:
            z = np.load(f)
            a = float(z["t_end"]); b = min(a + 500.0, float(tt[-1]))
            t = a + np.asarray(z["phys_k"]) * float(z["dt"])
            mm.append(np.nanmean(np.asarray(z["Q"])[t <= b + 1e-6], 0))
        pr.append(np.nanmean(mm, 0)); tr.append(Q[(tt > a + 1e-6) & (tt <= b + 1e-6)].mean(0)); i += 1
    return np.mean(pr, 0), np.mean(tr, 0), i


def err_of(pred, Qm):
    lb = np.log(np.maximum(pred / Qm, 1e-3))
    return 0.5 * np.abs(lb).sum(-1), np.all(np.abs(np.expm1(lb)) <= 0.10, -1)


def ci(x, n=2000):
    x = np.asarray(x, float)
    bs = [np.median(x[rng.integers(0, len(x), len(x))]) for _ in range(n)]
    return f"{np.median(x):.3f} [{np.percentile(bs, 5):.3f}, {np.percentile(bs, 95):.3f}]"


def main(out):
    U = units()
    G = [("all", lambda r: True), ("T-shear", lambda r: r["ref"] == 21), ("geom 27", lambda r: r["ref"] == 27), ("geom 172", lambda r: r["ref"] == 172),
         ("ion-driven", lambda r: r["tp_i"] == 3.0), ("electron-driven", lambda r: r["tp_i"] == 1.0)]
    L = ["# Level head: stage-4 population rolls of the paper's stepper (d512-sst), target B of tab:pop", "",
         "Median error of the mean flux [90% bootstrap over runs], share of runs with both fluxes within 10%. 4 windows x 2 members x 1000 steps, seed 0.", "",
         "| level | runs | " + " | ".join(g for g, _ in G) + " |", "|---|---|" + "---|" * len(G)]
    E = {}
    for name, root in ARMS:
        rows = []
        for u in U:
            d = glob.glob(f"{root}/{u['tag']}-ep395-aedec")
            if not d or len(glob.glob(f"{d[0]}/w*_m*.npz")) != 8:
                continue
            p, q, nw = roll_and_truth(d[0], u["truth"])
            e, ok = err_of(p, q)
            rows.append(dict(u, err=float(e), ok=bool(ok)))
        E[name] = {r["tag"]: r for r in rows}
        if not rows:
            L.append(f"| {name} | 0 |" + " |" * len(G)); continue
        cells = []
        for g, f in G:
            s = [r for r in rows if f(r)]
            cells.append(f"{ci([r['err'] for r in s])}, {100 * np.mean([r['ok'] for r in s]):.0f}% (n {len(s)})" if s else "n/a")
        L.append(f"| {name} | {len(rows)} | " + " | ".join(cells) + " |")
    L.append("")
    names = [n for n, _ in ARMS]
    for a, b in ((names[3], names[0]), (names[4], names[0]), (names[4], names[3]), (names[3], names[2]), (names[4], names[1])):
        com = sorted(set(E[a]) & set(E[b]))
        if not com:
            continue
        d = np.array([E[a][t]["err"] - E[b][t]["err"] for t in com]); p = np.array([float(E[a][t]["ok"]) - float(E[b][t]["ok"]) for t in com])
        bs = [np.median(d[rng.integers(0, len(d), len(d))]) for _ in range(2000)]
        L.append(f"{a} minus {b} ({len(com)} runs): median error difference {np.median(d):+.3f} [{np.percentile(bs, 5):+.3f}, {np.percentile(bs, 95):+.3f}], pass share {100 * p.mean():+.0f} points.")
        L.append("")
    open(out, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1])
