"""Level head, fairness check of the paper's "Geometry regressor" row of tab:pop: the same direct regression of the stage-4 mean
fluxes on geometry, with the 18 inputs and the model of the level predictor, on the measure of tab:pop (target B).
Training target: log of the mean of GX's HeatFlux_st over t >= ss_start (level-head/diag/, 1,056 runs). Held-out truth:
targetb_lh.py's. The row "18 inputs, HGB rows x79 min_samples_leaf 20 (the level model)" is the tab:pop geometry regressor.

    python -m reproduce.analysis.flux_baseline18 > "$STELLARGX_WORK/level-head/flux_baseline18.txt"

Inputs (work directory, reproduce/paths.py): those of ablate_geo.py; the 188 held-out units config/eval-launch/units-d512geo/*.txt with
their presets (config/eval/s4/*.yaml) and truths; rollouts long_rollout/hc/d512-sst-oracle (true level) and
level-head/root-{geo,head}/long_rollout/hc/d512-sst-lh (level from geometry / level head). Reads only, apart from the per-run
errors level-head/flux_baseline18-runs.csv."""
import glob, os, re, yaml
import numpy as np
from reproduce.analysis.ablate_geo import N, geo, load
from reproduce.paths import work
from sklearn.ensemble import HistGradientBoostingRegressor as HGB, GradientBoostingRegressor as GBM
D = load(); stages, rp, four, Xa = D["stages"], D["rp"], D["four"], D["Xa"]
DIAG = str(work("level-head", "diag")); LH = str(work("level-head"))
def qmean(exp):
    d = np.load(os.path.join(DIAG, exp.replace("/", "__") + ".npz"), allow_pickle=True); r = stages[exp]
    ss = max(float(r["ss_start_i"]), float(r["ss_start_e"])); return np.asarray(d["Q"], np.float64)[np.asarray(d["t"]) >= ss - 1e-6].mean(0)
tr = [e for e, f in zip(rp, four) if f]; Xt = Xa[four]; Qt = np.array([qmean(e) for e in tr]); ok = np.all(Qt > 0, 1)
print("training runs", len(tr), "with both mean fluxes positive", ok.sum())
seen = {}
for f in sorted(glob.glob(str(work("config", "eval-launch", "units-d512geo", "*.txt")))):
    for ln in open(f):
        p = ln.split()
        if len(p) == 5 and p[0] == "d512-sst": seen[p[2]] = (p[3], p[4])
Xq, Qf, tp, chk = [], [], [], []
for tag, (preset, truth) in sorted(seen.items()):
    exp = yaml.safe_load(open(work(preset)))["data"]["expdir_glob_patterns"][0]
    w = np.load(os.path.join(truth, "truth.npz")); tt, Q = np.asarray(w["t"], np.float64), np.asarray(w["Q"], np.float64); sp = []
    for i in range(4):
        a = float(np.load(sorted(glob.glob(str(work("long_rollout", "hc", "d512-sst-oracle", f"{tag}-ep395-aedec", f"w{i}_m*.npz"))))[0])["t_end"]); b = min(a + 500.0, float(tt[-1]))
        sp.append(Q[(tt > a + 1e-6) & (tt <= b + 1e-6)].mean(0))
    Xq.append(geo(exp)); Qf.append(np.mean(sp, 0)); tp.append(float(re.search(r"-tp([0-9.]+)-", exp).group(1))); chk.append(qmean(exp) / Q.mean(0))
Xq, Qf, tp, chk = np.array(Xq), np.array(Qf), np.array(tp), np.array(chk)
print("held-out runs", len(Qf), "| diag stage-4 mean over truth.npz mean, median ion / electron:", np.median(chk, 0).round(3), "range", chk.min().round(2), chk.max().round(2))
def err_of(pred, Qm):
    lb = np.log(np.maximum(pred / Qm, 1e-3)); return 0.5 * np.abs(lb).sum(-1), np.all(np.abs(np.expm1(lb)) <= 0.10, -1)
ix = lambda names: [N.index(n) for n in names]
twelve = ix(["s", "zeta_center", "tprim0", "fprim0", "q", "rmaj", "bmag0", "gds2_0", "gbdrift_0", "mirror", "gradpar", "grho_avg"])
def rep(name, mk, cols, k=1):
    X, Yy = np.repeat(Xt[ok][:, cols], k, 0), np.repeat(np.log(Qt[ok]), k, 0)
    P = np.exp(np.stack([mk().fit(X, Yy[:, s]).predict(Xq[:, cols]) for s in (0, 1)], 1)); e, p = err_of(P, Qf)
    print(f"{name:66s} all {np.median(e):.3f}, {100 * p.mean():.0f}% | ion-driven {np.median(e[tp == 3.0]):.3f} | electron-driven {np.median(e[tp == 1.0]):.3f}", flush=True)
gbm = lambda: GBM(n_estimators=400, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=0)
hgb = lambda msl: (lambda: HGB(max_iter=500, learning_rate=0.05, max_leaf_nodes=24, min_samples_leaf=msl, l2_regularization=1.0, random_state=0))
rep("12 analogous inputs, GBM 400 x depth 3 (the paper row's model)", gbm, twelve)
rep("18 inputs, GBM 400 x depth 3", gbm, list(range(18)))
rep("18 inputs, HGB rows x79 min_samples_leaf 20 (the level model)", hgb(20), list(range(18)), 79)
rep("18 inputs, HGB one row per run, min_samples_leaf 2", hgb(2), list(range(18)))
rep("12 analogous inputs, HGB one row per run, min_samples_leaf 2", hgb(2), twelve)

# ---- paired against the rollouts on the same runs and measure (per-run errors written to flux_baseline18-runs.csv)
tags = sorted(seen); rng = np.random.default_rng(0)
def roll_err(root):
    out = []
    for tag, qf in zip(tags, Qf):
        w = np.load(os.path.join(seen[tag][1], "truth.npz")); te = float(np.asarray(w["t"])[-1]); pr = []
        for i in range(4):
            mm = []
            for f in sorted(glob.glob(f"{root}/{tag}-ep395-aedec/w{i}_m*.npz")):
                z = np.load(f); a = float(z["t_end"]); t = a + np.asarray(z["phys_k"]) * float(z["dt"]); mm.append(np.nanmean(np.asarray(z["Q"])[t <= min(a + 500.0, te) + 1e-6], 0))
            pr.append(np.nanmean(mm, 0))
        out.append(np.mean(pr, 0))
    return err_of(np.array(out), Qf)
X, Yy = np.repeat(Xt[ok], 79, 0), np.repeat(np.log(Qt[ok]), 79, 0)
P = np.exp(np.stack([hgb(20)().fit(X, Yy[:, s]).predict(Xq) for s in (0, 1)], 1))
E = {"regressor18": err_of(P, Qf), "rollout, true level": roll_err(str(work("long_rollout", "hc", "d512-sst-oracle"))),
     "rollout, geometry level": roll_err(f"{LH}/root-geo/long_rollout/hc/d512-sst-lh"), "rollout, head level": roll_err(f"{LH}/root-head/long_rollout/hc/d512-sst-lh")}
for k, (e, p) in E.items():
    print(f"{k:26s} all {np.median(e):.3f}, {100 * p.mean():.0f}% | ion {np.median(e[tp == 3.0]):.3f}, {100 * p[tp == 3.0].mean():.0f}% | electron {np.median(e[tp == 1.0]):.3f}, {100 * p[tp == 1.0].mean():.0f}%")
def paired(a, b, m, lab):
    d = E[a][0][m] - E[b][0][m]; bs = [np.median(d[rng.integers(0, len(d), len(d))]) for _ in range(4000)]; bm = [np.mean(d[rng.integers(0, len(d), len(d))]) for _ in range(4000)]
    print(f"  {a} minus {b}, {lab} (n {m.sum()}): median {np.median(d):+.3f} [{np.percentile(bs, 5):+.3f}, {np.percentile(bs, 95):+.3f}], mean {d.mean():+.3f} [{np.percentile(bm, 5):+.3f}, {np.percentile(bm, 95):+.3f}], pass {100 * (E[a][1][m].mean() - E[b][1][m].mean()):+.0f} points")
for a in ("rollout, geometry level", "rollout, head level", "rollout, true level"):
    for lab, m in (("all", tp > 0), ("ion-driven", tp == 3.0), ("electron-driven", tp == 1.0)):
        paired(a, "regressor18", m, lab)
with open(os.path.join(LH, "flux_baseline18-runs.csv"), "w") as f:
    f.write("tag,tp_i," + ",".join(E) + "\n")
    for i, t in enumerate(tags): f.write(f"{t},{tp[i]}," + ",".join(f"{E[k][0][i]:.5f}" for k in E) + "\n")
