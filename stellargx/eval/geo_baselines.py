#!/usr/bin/env python3
"""Geometry-only predictors and the no-model baselines for the 188-run population evaluation (paper Sec. 4.3,
tab:pop).

    python -m stellargx.eval.geo_baselines [--md docs/eval/geo-baselines-2026-11-02.md]

Training set: the 1,167 runs of the XL states (l_bar_run and geo are identical in the wdfxl, swxl and dfxl states, checked
2026-11-02), 15 geometries. Inputs per run: the 12-number geometry vector the stepper sees (geo, z-scored with aes-C3.yaml).
  1. Centre predictor: geo -> l_bar_run (mean log amplitude of stage 4, ion / electron), gradient boosting.
     Writes config/eval/centre/geo-gbm.npz in --ls-center format (run_path, run_index, l_bar_run) for the 188 runs: the
     'geo' centring of reproduce/slurm/job-eval-roll.sh (prediction from parameters, no GX history of the run).
  2. Flux regressor: geo -> log of the stage-4 time-mean Q_i, Q_e (truth frames t >= ss_start of bounds-c3-all.json, the
     segment the scorer's truth.Q_mean averages), gradient boosting. Scored like a rollout: error = mean |log(pred / Q_mean)|
     over the two species against score.json truth.Q_mean.
  3. Persistence (no model, uses the run's history like the win25 rollouts): the truth's mean Q over the W units ending at each
     rollout start (the windows of the scored rolls), averaged over the windows.
Leave-one-geometry-out CV on the training geometries is reported for 1-2 (the 188 runs are new shears of ref 21 and the unseen
geometries 27 and 172). Held-out geometry vectors and oracle centres are read from the wdfxl-ssm-oracle roll logs (long_rollout.py
prints both), the windows and truth.Q_mean from its score.json files.
"""
import argparse
import glob
import json
import math
import os
import re
import sys

import numpy as np
import yaml
from sklearn.ensemble import GradientBoostingRegressor

ROOT = os.path.abspath(os.environ.get("STELLARGX_WORK", os.getcwd()))  # work directory (reproduce/paths.py)
from stellargx.eval import eval_suite as ES  # noqa: E402

# Working directory with the latent states, stage tables, and GX truth files (layout to be documented in docs/).
A2 = ROOT  # the -ae2 tree of the experiments; one work directory in the release
STATE = f"{A2}/latent_step/ae2-wdfxl-state/states.npz"
REF_ARM = "wdfxl-ssm-oracle"  # roll logs and score files that carry the held-out geometry, oracle centre, windows, truth.Q_mean
CK = "ep255"
GBM = dict(n_estimators=400, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=0)
key = lambda p: "/".join(os.path.normpath(str(p)).split("/")[-2:])


def gbm_fit_predict(X, Y, Xq):
    return np.stack([GradientBoostingRegressor(**GBM).fit(X, Y[:, j]).predict(Xq) for j in range(Y.shape[1])], 1)


def logo(X, Y, groups):
    P = np.full_like(Y, np.nan)
    for g in np.unique(groups):
        m = groups == g
        P[m] = gbm_fit_predict(X[~m], Y[~m], X[m])
    return P


def training_set():
    z = np.load(STATE, allow_pickle=True)
    rp, ri = np.asarray(z["run_path"]), np.asarray(z["run_index"])
    X, LB = np.asarray(z["geo"], np.float64)[ri], np.asarray(z["l_bar_run"], np.float64)[ri]
    B = {v["run"]: v for v in json.load(open(f"{A2}/config/stages/bounds-c3-all.json")).values()}
    qm = {}
    for f in glob.glob(f"{A2}/long_rollout/*-truth/truth.npz"):  # the longest truth of each run, mean over t >= ss_start
        w = np.load(f, allow_pickle=True)
        k = key(w["path"])
        s = B.get(k, {}).get("ss_start")
        if s is None or not np.isfinite(s):
            continue
        m = w["t"] >= s - 1e-6
        if m.sum() and m.sum() > qm.get(k, (0, None))[0]:
            qm[k] = (int(m.sum()), w["Q"][m].mean(0))
    Q = np.array([qm[key(p)][1] if key(p) in qm else [np.nan, np.nan] for p in rp])
    ref = np.array([int(re.search(r"ref_(\d+)", p).group(1)) for p in rp])
    return dict(run_path=rp, X=X, LB=LB, Q=Q, ref=ref)


def eval_set():
    tags = []
    excl = {l.split()[0] for l in open(f"{ROOT}/config/eval/EXCLUDED.txt") if l.strip() and not l.startswith("#")}
    for s in ("T-shear", "T-geo"):
        for l in open(f"{ROOT}/config/eval/{s}.txt"):
            t, preset, truth = l.split()
            if t not in excl:
                tags.append((s, t, preset, truth))
    rows = []
    for s, t, preset, truth in tags:
        d = yaml.safe_load(open(os.path.join(ROOT, preset)))["data"]
        rp = os.path.join(d["data_root"], d["expdir_glob_patterns"][0])
        log = open(f"{ROOT}/long_rollout/hc/{REF_ARM}/{t}-{CK}-aedec.log").read()
        g = re.search(r"  geo: .*?z-scored with .*?: (\[[^\]]+\])", log)
        c = re.search(r"  ls-center: l_bar of this run (\[[^\]]+\])", log)
        sc = json.load(open(f"{ROOT}/long_rollout/prob-score/hc-{REF_ARM}/{t}-{CK}-aedec/score.json"))
        r = next(v for k, v in sc.items() if k != "truth" and isinstance(v, dict) and "all" in v)
        rows.append(dict(set=s, tag=t, run_path=rp, truth=truth, X=np.array(json.loads(g.group(1))), LB=np.array(json.loads(c.group(1))),
                         Qm=np.array(sc["truth"]["Q_mean"]), t_end=[w["t_end"] for w in r["windows"]], **ES.regime(t)))
    return rows


def persistence(row, W):
    w = np.load(os.path.join(row["truth"], "truth.npz"))
    p = [w["Q"][(w["t"] > te - W) & (w["t"] <= te + 1e-6)].mean(0) for te in row["t_end"]]
    return np.mean(p, 0)


def spans(row, w):
    return [(te, min(te + 500.0, float(w["t"][-1]))) for te in row["t_end"]]


def future_mean(row):
    """Target B: the window-averaged truth mean over each window's span (t_end, min(t_end + 500, end of truth)]."""
    w = np.load(os.path.join(row["truth"], "truth.npz"))
    return np.mean([w["Q"][(w["t"] > a + 1e-6) & (w["t"] <= b + 1e-6)].mean(0) for a, b in spans(row, w)], 0)


def roll_mean(odir, row):
    """The rollout's window-averaged mean Q over the same spans (members averaged; Q is kept at steps phys_k)."""
    w = np.load(os.path.join(row["truth"], "truth.npz"))
    out = []
    for i, (a, b) in enumerate(spans(row, w)):
        mm = []
        for f in sorted(glob.glob(f"{odir}/w{i}_m*.npz")):
            z = np.load(f)
            if abs(float(z["t_end"]) - a) > 1e-3:
                raise SystemExit(f"{f}: t_end {float(z['t_end'])} is not the score's window start {a}")
            t = float(z["t_end"]) + np.asarray(z["phys_k"]) * float(z["dt"])
            mm.append(np.nanmean(np.asarray(z["Q"])[t <= b + 1e-6], 0))
        out.append(np.nanmean(mm, 0))
    return np.mean(out, 0)


def err_of(pred, Qm):
    lb = np.log(np.maximum(pred / Qm, ES.SIGN_FLOOR))
    return 0.5 * np.abs(lb).sum(-1), np.all(np.abs(np.expm1(lb)) <= 0.10, -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", default="docs/eval/geo-baselines-2026-11-02.md")
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    T = training_set()
    ok = np.all(np.isfinite(T["Q"]), 1) & np.all(T["Q"] > 0, 1)
    print(f"training runs {len(T['X'])}, with a stage-4 truth and positive mean Q: {ok.sum()}; geometries {len(np.unique(T['ref']))}")
    E = eval_set()
    Xe = np.stack([r["X"] for r in E])
    L = ["# Geometry-only predictors and no-model baselines on the 188 held-out runs\n",
         f"`stellargx/eval/geo_baselines.py` (-hnode-common). Training: {ok.sum()} XL training runs, 15 geometries; gradient boosting "
         f"{GBM}. Inputs: the 12-number geometry vector the stepper sees. Eval: {len(E)} runs (T-shear: new shears of geometry 21; "
         "T-geo: geometries 27 and 172, unseen by every model). Errors in log units; flux error = mean |log Q| over the two species "
         "against the target named per table; 'pass' = both species' time-mean bias within 10% (the bias part of the mean gate only).\n"]

    # 1. centre predictor
    lo = logo(T["X"], T["LB"], T["ref"])
    cv = np.abs(lo - T["LB"])
    LBp = gbm_fit_predict(T["X"], T["LB"], Xe)
    LBo = np.stack([r["LB"] for r in E])
    ce = np.abs(LBp - LBo)
    os.makedirs(f"{ROOT}/config/eval/centre", exist_ok=True)
    cf = f"{ROOT}/config/eval/centre/geo-gbm.npz"
    if os.path.exists(cf):  # the rolls read it: never rewrite it in place; check the refit reproduces it
        z = np.load(cf)
        print(f"{cf} kept; max |refit - file| = {np.abs(LBp.astype(np.float32) - z['l_bar_run']).max():.2e}")
    else:
      np.savez(cf, run_path=np.array([r["run_path"] for r in E]), run_index=np.arange(len(E)),
             l_bar_run=LBp.astype(np.float32), tag=np.array([r["tag"] for r in E]), l_bar_oracle=LBo.astype(np.float32),
             note=np.array("geo -> l_bar_run gradient boosting on the 1167 XL training runs (geo_baselines.py, 2026-11-02)"))
    L.append("## 1. Centre (mean log amplitude) from geometry\n")
    L.append("| set | n | median abs error, ion / electron | p90 | implied flux factor exp(2 x median) |")
    L.append("|---|---|---|---|---|")
    L.append(f"| LOGO CV, 15 training geometries | {len(cv)} | {np.median(cv[:,0]):.3f} / {np.median(cv[:,1]):.3f} | "
             f"{np.percentile(cv[:,0],90):.2f} / {np.percentile(cv[:,1],90):.2f} | {math.exp(2*np.median(cv)):.2f} |")
    for s in ("T-shear", "T-geo"):
        m = np.array([r["set"] == s for r in E])
        L.append(f"| {s} | {m.sum()} | {np.median(ce[m,0]):.3f} / {np.median(ce[m,1]):.3f} | {np.percentile(ce[m,0],90):.2f} / "
                 f"{np.percentile(ce[m,1],90):.2f} | {math.exp(2*np.median(ce[m])):.2f} |")
    L.append("\nCentre file: `config/eval/centre/geo-gbm.npz` (the `geo` centring of `reproduce/slurm/job-eval-roll.sh`).\n")

    # 2-3. flux regressor and persistence against the rollouts, under two targets:
    #   A. the scorer's: truth.Q_mean over the whole stage 4 (what the gates use; it includes the frames before each start);
    #   B. matched span: per window, the truth mean over (t_end, min(t_end + 500, end of truth)], the rollout's own mean over the
    #      same span (both members), and the baselines against that same target (a forecast of the future only, no leakage).
    lq = np.log(T["Q"][ok])
    lo_q = logo(T["X"][ok], lq, T["ref"][ok])
    cvq, cvp = err_of(np.exp(lo_q), T["Q"][ok])
    Qp = np.exp(gbm_fit_predict(T["X"][ok], lq, Xe))
    Qm = np.stack([r["Qm"] for r in E])
    Qf = np.stack([future_mean(r) for r in E])
    pers = {W: np.stack([persistence(r, W) for r in E]) for W in (25, 50)}
    base = {"A": {"geo -> Q regressor (GBM)": err_of(Qp, Qm)}, "B": {"geo -> Q regressor (GBM)": err_of(Qp, Qf)}}
    for W in (25, 50):
        base["A"][f"persistence, last {W} units before each start"] = err_of(pers[W], Qm)
        base["B"][f"persistence, last {W} units before each start"] = err_of(pers[W], Qf)
    arms = {"A": {}, "B": {}}
    CKS = {"wdfxl-ssm": "ep255", "xl3-ssm": "ep255", "swxl-ssm": "ep252", "dfxl-ssm": "ep249",
           "d512-sst": "ep395", "d512-det": "ep395", "d512-ss": "ep155",  # d512: -ae2's release (arms.txt), 2026-11-15
           "d512-sst1": "ep395", "d512-sst2": "ep395", "d512-ae3": "ep59", "d512-det1": "ep395", "d512-det2": "ep395", "d512-lvl25": "ep395"}  # seeds s1 / s2 and -ae3's s5L5n (2026-11-16)
    for a in CKS:
        ck = CKS[a]
        for c in ("oracle", "win25", "geo"):
            sd = [f"{ROOT}/long_rollout/prob-score/hc-{a}-{c}/{r['tag']}-{ck}-aedec" for r in E]
            if not all(os.path.exists(f"{d}/score.json") for d in sd):
                continue
            D = [ES.read_score(d) for d in sd]
            name = f"{a} SS-m rollout, {c} centring"
            arms["A"][name] = (np.array([d["err"] for d in D]),
                               np.array([abs(math.expm1(d["lb_i"])) <= .1 and abs(math.expm1(d["lb_e"])) <= .1 for d in D]))
            arms["B"][name] = err_of(np.stack([roll_mean(f"{ROOT}/long_rollout/hc/{a}-{c}/{r['tag']}-{ck}-aedec", r) for r in E]), Qf)
    L.append("## 2-3. Time-mean flux: geometry regressor and persistence against the SS-m rollouts\n")
    L.append(f"LOGO CV of the regressor on the training geometries: median error {np.median(cvq):.3f}, bias pass {cvp.mean():.0%} "
             f"({ok.sum()} runs).\n")
    groups = [("all", lambda r: True), ("T-shear", lambda r: r["set"] == "T-shear"), ("geom 27", lambda r: r["ref"] == 27),
              ("geom 172", lambda r: r["ref"] == 172), ("ion-driven", lambda r: r["tp_i"] == 3.0), ("electron-driven", lambda r: r["tp_i"] == 1.0)]
    G = dict(groups)
    csvrows = []
    for tgt, title in (("A", "Target A: the scorer's truth.Q_mean (whole stage 4, as the gates)"),
                       ("B", "Target B: matched span, the truth over each rollout's own future span (no leakage)")):
        meth = dict(base[tgt], **arms[tgt])
        L.append(f"### {title}\n")
        L.append("Median error [90% bootstrap CI over runs] and the share passing the 10% bias rule:\n")
        L.append("| method | " + " | ".join(f"{g} (n {sum(f(r) for r in E)})" for g, f in groups) + " |")
        L.append("|---|" + "---|" * len(groups))
        for name, (e, p) in meth.items():
            cells = []
            for g, f in groups:
                m = np.array([f(r) for r in E])
                _, lo_, hi_ = ES.boot_ci(e[m], np.median, args.boot, rng)
                cells.append(f"{np.median(e[m]):.3f} [{lo_:.3f}, {hi_:.3f}], {p[m].mean():.0%}")
            L.append(f"| {name} | " + " | ".join(cells) + " |")
            csvrows += [dict(target=tgt, method=name, tag=r["tag"], set=r["set"], ref=r["ref"], tp_i=r["tp_i"], err=float(e[i]),
                             bias_pass=bool(p[i])) for i, r in enumerate(E)]
        L.append("\nPaired (same runs): median of the per-run error difference, 90% bootstrap CI; negative = the rollout is better.\n")
        L.append("| rollout | against | all | ion-driven | electron-driven |")
        L.append("|---|---|---|---|---|")
        for an, (ea, _) in arms[tgt].items():
            for bn, (eb, _) in base[tgt].items():
                cells = []
                for g in ("all", "ion-driven", "electron-driven"):
                    m = np.array([G[g](r) for r in E])
                    _, lo_, hi_ = ES.boot_ci(ea[m] - eb[m], np.median, args.boot, rng)
                    cells.append(f"{np.median(ea[m] - eb[m]):+.3f} [{lo_:+.3f}, {hi_:+.3f}]")
                L.append(f"| {an} | {bn} | " + " | ".join(cells) + " |")
        L.append("")
    open(os.path.join(ROOT, args.md), "w").write("\n".join(L) + "\n")
    import csv
    with open(os.path.join(ROOT, args.md.replace(".md", ".csv")), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csvrows[0]))
        w.writeheader()
        w.writerows(csvrows)
    print("\n".join(L))


if __name__ == "__main__":
    main()
