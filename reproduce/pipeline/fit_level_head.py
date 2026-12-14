"""Level head, step 1b: predict the stage-4 level of a run from its geometry and the GX diagnostics up to a time t0 (what a
user has after running GX to t0), and score it on the 188 held-out runs (paper Sec. 3, level from geometry: 18 flux-tube inputs).

usage: python -m reproduce.pipeline.fit_level_head [<diag dir> [<out dir>]]
       (defaults <work>/level-head/diag and <work>/level-head/fit1)

Inputs (all read-only): diag/*.npz of extract_diag.py; $STELLARGX_GX_DATA/exp4-stages.csv (stage times, final gamma);
<work>/latent_step/ae2-d512-state/states.npz (l_bar_run of the 1,167 training runs = the level the stepper is centred on);
<work>/config/eval/gx-branch-members.csv (the 188 held-out runs, gx_branch_members.py); <work>/config/eval-launch/units-s4l/all.txt
(start times of the stage-2 and stage-3 starts and each run's truth dir, make_s4l_units.py; the true held-out level is
train_log_scale of stellargx/long_rollout.py: mean over the truth's train frames of log sqrt(mean_(m,l) rms^2));
<work>/config/eval/T-shear.txt.
Outputs: <out>/report.md, <out>/heldout.csv, <out>/levels-set{2,3}-{head,headres,geo}.npz (l_bar_run, run_path: --ls-center files);
levels_set4.py writes levels-set4-{geo,head}.npz from heldout.csv.
"""
import csv, os, re, sys
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

from reproduce.paths import gx_data, stages_csv, work

GX = str(gx_data())
DIAG = sys.argv[1] if len(sys.argv) > 1 else str(work("level-head", "diag"))
OUT = sys.argv[2] if len(sys.argv) > 2 else str(work("level-head", "fit1"))
os.makedirs(OUT, exist_ok=True)
TINY = 1e-300
rng = np.random.default_rng(0)

# ------------------------------------------------------------------ run tables
stages = {r["exp_dir"]: r for r in csv.DictReader(open(stages_csv()))}
key2 = lambda p: os.sep.join(os.path.normpath(str(p)).split(os.sep)[-2:])
z = np.load(work("latent_step", "ae2-d512-state", "states.npz"), allow_pickle=True)
lbr_all, rp, ri = np.asarray(z["l_bar_run"], np.float64), [key2(p) for p in z["run_path"]], np.asarray(z["run_index"])
train_level = {rp[i]: lbr_all[int(ri[i])] for i in range(len(rp))}
members = list(csv.DictReader(open(work("config", "eval", "gx-branch-members.csv"))))
units = {}
for l in open(work("config", "eval-launch", "units-s4l", "all.txt")):
    a = l.split()
    if a and a[0] == "d512-ae3":
        units[(a[2], int(a[1]))] = (float(a[4]), a[6])
T_shear = {l.split()[0] for l in open(work("config", "eval", "T-shear.txt")) if l.strip()}


def true_level(truth_dir):
    t = np.load(os.path.join(truth_dir, "truth.npz"), allow_pickle=True)
    rms_sp = np.sqrt((np.asarray(t["rms"], np.float64) ** 2).mean(axis=(2, 3)))
    tr = np.asarray(t["split"]).astype(str) == "train"
    return np.log(np.maximum(rms_sp[tr], 1e-8)).astype(np.float32).mean(0).astype(np.float64)


# ------------------------------------------------------------------ features
GEO_NAMES = ["s", "zeta_center", "tprim0", "tprim1", "fprim0", "q", "shat", "rmaj", "gradpar", "bmag0", "mirror", "gds2_0",
             "gds22_0", "gbdrift_0", "cvdrift_0", "grho_avg", "gds2_avg", "gbdrift_avg"]
HIST_NAMES = (["t0", "a0", "a1", "a0-a1"] + [f"g{w}_{s}" for w in (5, 10, 25) for s in (0, 1)] + ["gmax0", "gmax1", "amax0", "amax1",
              "phi-a0", "zonal_frac", "apar-phi", "kyc0", "kyc1", "kyw0", "kyw1", "kyQ0", "kyQ1", "hi_m0", "hi_m1", "l0_0", "l0_1",
              "q-2a0", "q-2a1", "qsign0", "qsign1", "qi-qe", "kyc_phi"])


class Run:
    def __init__(self, exp_dir):
        d = np.load(os.path.join(DIAG, exp_dir.replace("/", "__") + ".npz"), allow_pickle=True)
        self.t = np.asarray(d["t"], np.float64)
        self.d = {k: np.asarray(d[k], np.float64) for k in ("Wg", "Wg4", "Wg_m", "Wg_l", "Wg_ky", "Phi2", "Phi2_zonal", "Apar2", "Phi2_ky", "Q", "Q_ky")}
        self.a = 0.5 * np.log(np.maximum(self.d["Wg4"], TINY))  # (T, 2): proxy of the per-species log RMS of the stored G
        ky, th, jac = np.asarray(d["ky"]), np.asarray(d["theta"]), np.asarray(d["jacobian"])
        i0 = int(np.argmin(np.abs(th))); favg = lambda v: float((np.asarray(v) * jac).sum() / jac.sum())
        s = float(re.search(r"-s([0-9.]+)-", exp_dir).group(1))
        tp, fp, bm = np.asarray(d["tprim"]), np.asarray(d["fprim"]), np.asarray(d["bmag"])
        self.geo = np.array([s, float(d["zeta_center"]), tp[0], tp[1], fp[0], float(d["q"]), float(d["shat"]), float(d["rmaj"]),
                             float(d["gradpar"]), bm[i0], bm.max() / bm.min(), float(d["gds2"][i0]), float(d["gds22"][i0]),
                             float(d["gbdrift"][i0]), float(d["cvdrift"][i0]), favg(d["grho"]), favg(d["gds2"]), favg(d["gbdrift"])])
        self.ky = ky

    def slope(self, i, w):
        j = int(np.searchsorted(self.t, self.t[i] - w))
        j = min(j, i - 1) if i > 0 else 0
        dt = max(self.t[i] - self.t[j], 0.5)
        return (self.a[i] - self.a[j]) / dt

    def hist(self, t0):
        i = int(np.searchsorted(self.t, t0 + 1e-6)) - 1
        i = max(i, 1)
        d, a, ky = self.d, self.a, self.ky
        g = [self.slope(i, w) for w in (5, 10, 25)]
        js = np.arange(max(20, 1), i + 1, 4)  # 10-unit slopes along the history (every 2 units) -> the peak growth so far
        gmax = np.max([self.slope(j, 10) for j in js], axis=0) if len(js) else g[1]
        amax = a[: i + 1].max(0)
        pos = ky > 0
        def cen(w):
            w = np.abs(w[..., pos]); n = np.maximum(w.sum(-1), TINY); c = (w * ky[pos]).sum(-1) / n
            return c, np.sqrt(np.maximum((w * ky[pos] ** 2).sum(-1) / n - c ** 2, 0))
        kc, kw = cen(d["Wg_ky"][i]); kq, _ = cen(d["Q_ky"][i]); kp, _ = cen(d["Phi2_ky"][i])
        wm = d["Wg_m"][i]; wl = d["Wg_l"][i]; wt = np.maximum(d["Wg"][i], TINY)
        Q = d["Q"][i]; lq = np.log(np.maximum(np.abs(Q), TINY))
        phi = 0.5 * np.log(max(d["Phi2"][i], TINY))
        return np.array([self.t[i], a[i, 0], a[i, 1], a[i, 0] - a[i, 1], *np.ravel(g), *gmax, *amax, phi - a[i, 0],
                         d["Phi2_zonal"][i] / max(d["Phi2"][i], TINY), 0.5 * np.log(max(d["Apar2"][i], TINY)) - phi,
                         *kc, *kw, *kq, *(wm[:, 4:].sum(1) / wt), *(wl[:, 0] / wt), *(lq - 2 * a[i]), *np.sign(Q),
                         lq[0] - lq[1], kp])


def stage_times(r):
    ss = max(float(r["ss_start_i"]), float(r["ss_start_e"]))
    ti, tl = float(r["t_init_end"]), float(r["t_lin_end"])
    return dict(init=ti, set2=(ti + tl) / 2, lin=tl, set3=(tl + ss) / 2, ss=ss, ss25=ss + 25)


# ------------------------------------------------------------------ training table
rows = []  # (run id, ref, kind, geo, hist, gamma, level)
miss = 0
for n, (exp, lv) in enumerate(sorted(train_level.items())):
    if exp not in stages or not os.path.exists(os.path.join(DIAG, exp.replace("/", "__") + ".npz")):
        miss += 1; continue
    r = stages[exp]
    try:
        st = stage_times(r); gam = float(r["gamma"])
    except ValueError:
        miss += 1; continue
    R = Run(exp)
    tend = min(R.t[-1], st["ss"] + 80)
    times = [("grid", t) for t in np.arange(4, tend, 4.0)] + [(k, v) for k, v in st.items() if 1 <= v <= R.t[-1]]
    for kind, t0 in times:
        rows.append((n, int(r["ref"]), kind, R.geo, R.hist(t0), np.log(max(gam, 1e-6)), lv))
print(f"training runs {len({x[0] for x in rows})} (skipped {miss}), samples {len(rows)}", flush=True)
rid = np.array([x[0] for x in rows]); ref = np.array([x[1] for x in rows]); kind = np.array([x[2] for x in rows])
Xg = np.array([x[3] for x in rows]); Xh = np.array([x[4] for x in rows]); lg = np.array([x[5] for x in rows])[:, None]
Y = np.array([x[6] for x in rows])
Xh = np.where(np.isfinite(Xh), Xh, np.nan)

VAR = {"geo": lambda g, h, l: g, "geo+gamma": lambda g, h, l: np.hstack([g, l]), "head": lambda g, h, l: np.hstack([g, h]),
       "head-resid": lambda g, h, l: np.hstack([g, h])}
ia = [HIST_NAMES.index("a0"), HIST_NAMES.index("a1")]


def fit(X, y):
    return [HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05, max_leaf_nodes=24, min_samples_leaf=20, l2_regularization=1.0,
                                          random_state=0).fit(X, y[:, s]) for s in (0, 1)]


def predict(models, X):
    return np.stack([m.predict(X) for m in models], 1)


def run_variant(name, Xg_tr, Xh_tr, lg_tr, y_tr, Xg_te, Xh_te, lg_te):
    f = VAR[name]
    off_tr = Xh_tr[:, ia] if name == "head-resid" else 0.0
    off_te = Xh_te[:, ia] if name == "head-resid" else 0.0
    return predict(fit(f(Xg_tr, Xh_tr, lg_tr), y_tr - off_tr), f(Xg_te, Xh_te, lg_te)) + off_te


# leave-geometry-out on the training runs
cv = {v: np.full_like(Y, np.nan) for v in VAR}
for tr, te in GroupKFold(n_splits=len(np.unique(ref))).split(Xg, Y, ref):
    for v in VAR:
        cv[v][te] = run_variant(v, Xg[tr], Xh[tr], lg[tr], Y[tr], Xg[te], Xh[te], lg[te])
    print("fold done", len(te), flush=True)
KINDS = ["init", "set2", "lin", "set3", "ss", "ss25"]
err = lambda p, y: np.abs(p - y).mean(1)
L = ["# Level head: level error (ln units, mean over ion and electron of |predicted - true|)", "",
     f"Training runs {len(np.unique(rid))}, {len(np.unique(ref))} geometries, {len(Y)} samples (every 4 units to ss_start + 80, plus the six named times).",
     "Times: init = t_init_end, set2 = middle of linear growth, lin = t_lin_end, set3 = middle of stage 3, ss = ss_start, ss25 = ss_start + 25.", "",
     "## Leave one geometry out, training runs (median / mean over runs)", "", "| variant | " + " | ".join(KINDS) + " |", "|---|" + "---|" * len(KINDS)]
for v in VAR:
    L.append(f"| {v} | " + " | ".join(f"{np.median(err(cv[v][kind == k], Y[kind == k])):.3f} / {err(cv[v][kind == k], Y[kind == k]).mean():.3f}" for k in KINDS) + " |")

# ------------------------------------------------------------------ held-out runs
models = {v: None for v in VAR}
fin = {}
for v in VAR:
    off = Xh[:, ia] if v == "head-resid" else 0.0
    fin[v] = fit(VAR[v](Xg, Xh, lg), Y - off)
ho = []
for m in members:
    exp, tag = m["exp4_dir"], m["tag"]
    R = Run(exp); r = stages[exp]; st = stage_times(r)
    st["set2"], st["set3"] = units[(tag, 2)][0], units[(tag, 3)][0]  # the start times of the rolls
    lv = true_level(units[(tag, 2)][1])
    rec = dict(tag=tag, exp=exp, regime=m["regime"], set="T-shear" if tag in T_shear else "T-geo", true0=lv[0], true1=lv[1])
    for k in KINDS:
        h = R.hist(st[k])[None]; h = np.where(np.isfinite(h), h, np.nan); g = R.geo[None]; l = np.array([[np.log(max(float(r["gamma"]), 1e-6))]])
        for v in VAR:
            p = predict(fin[v], VAR[v](g, h, l))[0] + (h[0, ia] if v == "head-resid" else 0.0)
            rec[f"{v}:{k}:0"], rec[f"{v}:{k}:1"] = p
        rec[f"t:{k}"] = st[k]
    ho.append(rec)
with open(os.path.join(OUT, "heldout.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(ho[0])); w.writeheader(); w.writerows(ho)
E = lambda sel, v, k: np.array([(abs(x[f"{v}:{k}:0"] - x["true0"]) + abs(x[f"{v}:{k}:1"] - x["true1"])) / 2 for x in ho if sel(x)])
for title, sel in (("all 188", lambda x: True), ("T-geo", lambda x: x["set"] == "T-geo"), ("T-shear", lambda x: x["set"] == "T-shear"),
                   ("ion-driven", lambda x: x["regime"].startswith("ion")), ("electron-driven", lambda x: x["regime"].startswith("ele"))):
    n = sum(1 for x in ho if sel(x))
    L += ["", f"## Held-out runs, {title} (n = {n}): median / mean / share within 0.05", "", "| variant | " + " | ".join(KINDS) + " |", "|---|" + "---|" * len(KINDS)]
    for v in VAR:
        L.append(f"| {v} | " + " | ".join(f"{np.median(E(sel, v, k)):.3f} / {E(sel, v, k).mean():.3f} / {100 * (E(sel, v, k) < 0.05).mean():.0f}%" for k in KINDS) + " |")
L += ["", "Signed error (predicted - true), median over the 188, ion / electron:", ""]
for v in VAR:
    L.append(f"- {v}: " + "; ".join(f"{k} {np.median([x[f'{v}:{k}:0'] - x['true0'] for x in ho]):+.3f} / {np.median([x[f'{v}:{k}:1'] - x['true1'] for x in ho]):+.3f}" for k in KINDS))
open(os.path.join(OUT, "report.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
# --ls-center files for the rolls (stellargx/long_rollout.py: l_bar_run rows matched on the last two path components of run_path)
for k, s in (("set2", 2), ("set3", 3)):
    for v, nm in (("head", "head"), ("head-resid", "headres"), ("geo", "geo")):
        np.savez(os.path.join(OUT, f"levels-set{s}-{nm}.npz"), l_bar_run=np.array([[x[f"{v}:{k}:0"], x[f"{v}:{k}:1"]] for x in ho], np.float32),
                 run_path=np.array([f"{GX}/{x['exp']}" for x in ho]), tag=np.array([x["tag"] for x in ho]), source=f"fit_level_head.py {v} at {k}")
