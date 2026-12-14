"""Why is the geometry-only level error of the level head (0.037) so far below the earlier 12-input study's (0.25)? Feature and
model ablation. Also the shared definition of the 18 geometry inputs (geo) and of the training / held-out tables (load), imported
by flux_baseline18.py and reproduce/figures/figdata_level.py.

    python -m reproduce.analysis.ablate_geo

Inputs (work directory, reproduce/paths.py): exp4-stages.csv (STELLARGX_GX_DATA), latent_step/ae2-d512-state/states.npz,
level-head/diag/*.npz (reproduce/pipeline/extract_diag.py), level-head/fit1/heldout.csv (reproduce/pipeline/fit_level_head.py).
Prints only."""
import csv, os, re
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, GradientBoostingRegressor
from reproduce.paths import stages_csv, work
DIAG = str(work("level-head", "diag"))
key2 = lambda p: os.sep.join(os.path.normpath(str(p)).split(os.sep)[-2:])
N = ["s", "zeta_center", "tprim0", "tprim1", "fprim0", "q", "shat", "rmaj", "gradpar", "bmag0", "mirror", "gds2_0", "gds22_0", "gbdrift_0", "cvdrift_0", "grho_avg", "gds2_avg", "gbdrift_avg"]
def geo(exp):
    d = np.load(os.path.join(DIAG, exp.replace("/", "__") + ".npz"), allow_pickle=True)
    th, jac = np.asarray(d["theta"]), np.asarray(d["jacobian"]); i0 = int(np.argmin(np.abs(th))); favg = lambda v: float((np.asarray(v) * jac).sum() / jac.sum())
    tp, fp, bm = np.asarray(d["tprim"]), np.asarray(d["fprim"]), np.asarray(d["bmag"])
    return np.array([float(re.search(r"-s([0-9.]+)-", exp).group(1)), float(d["zeta_center"]), tp[0], tp[1], fp[0], float(d["q"]), float(d["shat"]), float(d["rmaj"]), float(d["gradpar"]), bm[i0], bm.max() / bm.min(),
                     float(d["gds2"][i0]), float(d["gds22"][i0]), float(d["gbdrift"][i0]), float(d["cvdrift"][i0]), favg(d["grho"]), favg(d["gds2"]), favg(d["gbdrift"])])
def load():
    """Training table (the 1,167 runs of the d512 state: 18 inputs Xa, state geometry Xs, level Y, stage-time mask four, geometry
    ref, run keys rp) and held-out table (heldout.csv rows H, inputs Xh, true levels Yh, T-geo mask T); stages = exp4-stages.csv
    rows by exp_dir."""
    stages = {r["exp_dir"]: r for r in csv.DictReader(open(stages_csv()))}
    z = np.load(work("latent_step", "ae2-d512-state", "states.npz"), allow_pickle=True)
    lbr, rp, ri, geo12 = np.asarray(z["l_bar_run"], np.float64), [key2(p) for p in z["run_path"]], np.asarray(z["run_index"]), np.asarray(z["geo"], np.float64)
    Xa, Xs, Y, four, ref = [], [], [], [], []
    for i, e in enumerate(rp):
        Xa.append(geo(e)); Xs.append(geo12[int(ri[i])]); Y.append(lbr[int(ri[i])]); r = stages[e]; ref.append(int(r["ref"]))
        try: float(r["gamma"]); float(r["ss_start_i"]); four.append(r["class"] == "four-stage" or True)
        except ValueError: four.append(False)
    Xa, Xs, Y, four, ref = np.array(Xa), np.array(Xs), np.array(Y), np.array(four), np.array(ref)
    H = list(csv.DictReader(open(work("level-head", "fit1", "heldout.csv"))))
    Xh = np.array([geo(h["exp"]) for h in H]); Yh = np.array([[float(h["true0"]), float(h["true1"])] for h in H])
    T = np.array([h["set"] == "T-geo" for h in H])
    return dict(stages=stages, lbr=lbr, rp=rp, ri=ri, geo12=geo12, Xa=Xa, Xs=Xs, Y=Y, four=four, ref=ref, H=H, Xh=Xh, Yh=Yh, T=T)
def models(kind):
    if kind == "hgb": return lambda: HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05, max_leaf_nodes=24, min_samples_leaf=20, l2_regularization=1.0, random_state=0)
    return lambda: GradientBoostingRegressor(n_estimators=400, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=0)
def main():
    D = load(); Xa, Xs, Y, four, Xh, Yh, T = (D[k] for k in ("Xa", "Xs", "Y", "four", "Xh", "Yh", "T"))
    print("training runs", len(Y), "with stage times", four.sum(), "| level range ion", Y[:, 0].min(), Y[:, 0].max(), "| runs with ion level < -7:", (Y[:, 0] < -7).sum(), "of which with stage times", ((Y[:, 0] < -7) & four).sum())
    print("tprim0 values", np.unique(Xa[:, 2]), "tprim1", np.unique(Xa[:, 3]), "| state geo col 2 (tprim_ion, z-scored) values", np.unique(np.round(Xs[:, 2], 3)))
    def run(name, cols, mask, kind):
        mk = models(kind); P = np.stack([mk().fit(Xa[mask][:, cols], Y[mask, s]).predict(Xh[:, cols]) for s in (0, 1)], 1); e = np.abs(P - Yh).mean(1)
        print(f"{name:55s} {kind}: all {np.median(e):.3f} / {e.mean():.3f}   T-geo {np.median(e[T]):.3f} / {e[T].mean():.3f}   T-shear {np.median(e[~T]):.3f} / {e[~T].mean():.3f}", flush=True)
    ix = lambda names: [N.index(n) for n in names]
    twelve = ["s", "zeta_center", "tprim0", "fprim0", "q", "rmaj", "bmag0", "gds2_0", "gbdrift_0", "mirror", "gradpar", "grho_avg"]
    allm = np.ones(len(Y), bool)
    for kind in ("hgb", "gbm"):
        run("all 18, runs with stage times (as fit1)", list(range(18)), four, kind)
        run("all 18, all 1167 runs", list(range(18)), allm, kind)
        run("12 analogous to the state's vector, stage-time runs", ix(twelve), four, kind)
        run("12 analogous, all 1167 runs", ix(twelve), allm, kind)
        run("12 analogous + shat, all runs", ix(twelve + ["shat"]), allm, kind)
        run("12 analogous + tprim1, all runs", ix(twelve + ["tprim1"]), allm, kind)
        run("12 analogous + gds22_0 + cvdrift_0, all runs", ix(twelve + ["gds22_0", "cvdrift_0"]), allm, kind)
if __name__ == "__main__":
    main()
