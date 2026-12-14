#!/usr/bin/env python3
"""One scorer for the stage-4 gates (PHASE0-PLAN W1; PASC27-StellFoundry-GX/REVIEW-BRIEF.md section A.3), read from the
score.json files that `stellargx/long_rollout.py score` writes. Items 1-4 of the evaluation upgrade (user, 2026-11-01):

  1. the truth's own noise floor per run: the standard error of a time mean from the truth's 50-unit block means,
     floor = (block_Q_mean_spread / Q_mean) * sqrt(block / T_roll + block / T_truth)   (log units, per species),
     and the error in floor units, z = |log bias| / floor (z <= 2: consistent with the truth's own variability);
  2. paired comparison of two arms on the same runs and the same start windows, with a bootstrap over runs;
  3. any population of runs (one score dir per run), grouped by set, geometry and regime;
  4. continuous metrics first (|log Q| errors, their median / mean with bootstrap CIs); the strict and mean gate decisions
     are reported next to them, with the rules of g4tab.py / mean_gate.py (tools/ in the paper directory).

Usage:
    python -m stellargx.eval.eval_suite --arm wdfxl-ssm='<glob of score dirs>' --arm wdfxl-ss='<glob>' [--pair wdfxl-ssm:wdfxl-ss]
        [--md out.md] [--csv out.csv] [--boot 2000] [--seed 0]
A score dir is <...>/prob-score/<arm>/<ref>-<tag>-<suffix>/score.json. The run key is the dir name up to the first
'-ep' (e.g. 'heldout-h1', 'c3xs-b', or a run tag such as 'ref27-s0042z00fp05tp30'); --refmap maps R7 keys to run names.
"""
import argparse
import csv
import glob
import json
import math
import os
import re

import numpy as np

R7 = {"one": "exp-n125-s0.042-z0.0-fp0.5-0.5-tp3.0-3.0", "c3xs-b": "exp-n125-s0.8-z0.0-fp1.0-1.0-tp3.0-3.0",
      "c3xs-c": "exp-n125-s0.8-z0.0-fp0.5-0.5-tp3.0-3.0", "c3xs-d": "exp-n125-s0.042-z0.63-fp0.5-0.5-tp3.0-3.0",
      "heldout-h1": "exp-n125-s0.463-z0.0-fp0.5-0.5-tp3.0-3.0", "heldout-h2": "exp-n125-s0.379-z0.0-fp0.5-0.5-tp3.0-3.0",
      "heldout-h3": "exp-n125-s0.126-z0.63-fp0.5-0.5-tp3.0-3.0"}
R7_NAME = {"one": "ONE", "c3xs-b": "B", "c3xs-c": "C", "c3xs-d": "D", "heldout-h1": "H1", "heldout-h2": "H2", "heldout-h3": "H3"}
BLOCK = 50.0  # long_rollout.py score --block default (the truth's block means)
SIGN_FLOOR = 1e-3  # a non-positive mean-flux ratio is floored here (wrong sign = error 6.9, a failure)


def run_key(sdir):
    base = os.path.basename(os.path.normpath(sdir))
    m = re.match(r"(.+?)-(ep\d+|final|last|best)", base)
    return m.group(1) if m else base.split("-ep")[0]


def regime(key):
    """Run attributes from a run key or R7 key: geometry ref, shear, zeta, fp, tp_i (3.0 ion-driven, 1.0 electron-driven)."""
    name = R7.get(key, key)
    out = {"ref": 21 if key in R7 else None, "tp_i": None, "fp": None, "s": None, "z": None}
    m = re.search(r"ref_?(\d+)", name) or re.search(r"^ref(\d+)", key)
    if m:
        out["ref"] = int(m.group(1))
    m = re.search(r"s([\d.]+)-z([\d.]+)-fp([\d.]+)-[\d.]+-tp([\d.]+)-", name)
    if m:
        out.update(s=float(m.group(1)), z=float(m.group(2)), fp=float(m.group(3)), tp_i=float(m.group(4)))
    else:  # compact tags: ref27-s0042z00fp05tp30 (tp digits: 10 -> 1.0, 30 -> 3.0)
        m = re.search(r"s(\d+)z(\d+)fp(\d+)tp(\d+)", key)
        if m:
            out.update(tp_i=float(m.group(4)[0] + "." + m.group(4)[1:] if len(m.group(4)) > 1 else m.group(4)))
    out["regime"] = {3.0: "ion-driven (tp_i 3)", 1.0: "electron-driven (tp_i 1)"}.get(out["tp_i"], "unknown")
    return out


def read_score(sdir, dt=0.5):
    j = json.load(open(os.path.join(sdir, "score.json")))
    tr = j["truth"]
    rk = [k for k in j if k != "truth" and isinstance(j[k], dict) and "all" in j[k]]
    if not rk:
        return None
    r = j[rk[0]]
    A, L = r["all"], r["late"]
    qm = np.asarray(tr["Q_mean"], float)
    spread = np.asarray(tr["block_Q_mean_spread"], float)
    T_truth = float(tr["t"][1] - tr["t"][0])
    steps = int(r.get("steps") or 1000)
    nwin = max(1, len(r.get("windows", [])))
    T_roll = steps * dt * nwin  # windows from different starts; members of one window are not counted as independent
    cv = np.where(qm > 0, spread / np.abs(qm), np.nan)
    floor = cv * math.sqrt(BLOCK / T_roll + BLOCK / T_truth)
    floor_late = cv * math.sqrt(BLOCK / (200.0 * nwin) + BLOCK / T_truth)
    # A wrong-sign mean flux (bias <= 0) has no log. It is NOT dropped (that silently removed every electron-driven run of xl3,
    # 2026-11-02): the bias is floored at SIGN_FLOOR, so its error is |log 1e-3| = 6.9, it fails every gate, and sign_bad flags it.
    bias = lambda x: math.log(max(float(x), SIGN_FLOOR))
    lb = np.array([bias(A["Q_bias_ion"]), bias(A["Q_bias_el"])])
    ll = np.array([bias(L["Q_bias_ion"]), bias(L["Q_bias_el"])])
    sign_bad = bool(A["Q_bias_ion"] <= 0 or A["Q_bias_el"] <= 0)
    acf_r = (r["acf_Qi"] / tr["acf_Qi"]) if (r.get("acf_Qi") and tr.get("acf_Qi")) else float("nan")
    win = []  # per-window log biases (for the paired bootstrap), wrong signs floored as above
    for w in r.get("windows", []):
        try:
            win.append(np.array([bias(w["all"]["Q_bias_ion"]), bias(w["all"]["Q_bias_el"])]))
        except (KeyError, ValueError, TypeError):
            win.append(np.array([np.nan, np.nan]))
    d = dict(lb_i=lb[0], lb_e=lb[1], ll_i=ll[0], ll_e=ll[1], floor_i=floor[0], floor_e=floor[1],
             floor_late_i=floor_late[0], floor_late_e=floor_late[1],
             std_i=A["Q_std_ratio_ion"], std_e=A["Q_std_ratio_el"], acf=acf_r, spec=A["spec_dex_mean"],
             zonal=A.get("zonal_ratio_ion", float("nan")), crps_i=r.get("crps_ratio_ion", float("nan")),
             crps_e=r.get("crps_ratio_el", float("nan")), blow=int(r.get("blowups", 0) or 0), nwin=nwin, steps=steps,
             members=r.get("n_members"), sign_bad=sign_bad, win=np.array(win) if win else np.zeros((0, 2)))
    d["err"] = 0.5 * (abs(d["lb_i"]) + abs(d["lb_e"]))          # headline: mean |log Q| over the two species
    d["z_i"], d["z_e"] = abs(d["lb_i"]) / d["floor_i"], abs(d["lb_e"]) / d["floor_e"]
    d["mean_pass"] = bool(abs(math.expm1(d["lb_i"])) <= 0.10 and abs(math.expm1(d["lb_e"])) <= 0.10
                          and abs(math.expm1(d["ll_i"])) <= 0.15 and abs(math.expm1(d["ll_e"])) <= 0.15
                          and d["spec"] < 0.3 and d["blow"] == 0)
    d["strict_pass"] = bool(abs(math.expm1(d["lb_i"])) <= 0.10 and abs(math.expm1(d["lb_e"])) <= 0.10
                            and 0.6 <= d["std_i"] <= 1.5 and 0.6 <= d["std_e"] <= 1.5
                            and 0.6 <= d["acf"] <= 1.5 and d["spec"] < 0.3)
    d["floor_ok"] = bool(d["z_i"] <= 2 and d["z_e"] <= 2 and d["blow"] == 0)  # within 2 floor units on both species
    return d


def boot_ci(x, stat, n, rng):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan")
    s = stat(x)
    if len(x) == 1:
        return s, float("nan"), float("nan")
    bs = [stat(x[rng.integers(0, len(x), len(x))]) for _ in range(n)]
    return s, float(np.percentile(bs, 5)), float(np.percentile(bs, 95))


def fmt_ci(t, pct=False, nd=3):
    s, lo, hi = t
    if pct:
        return f"{100*s:.0f}% [{100*lo:.0f}, {100*hi:.0f}]" if np.isfinite(lo) else f"{100*s:.0f}%"
    return f"{s:.{nd}f} [{lo:.{nd}f}, {hi:.{nd}f}]" if np.isfinite(lo) else f"{s:.{nd}f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", action="append", required=True, help="label=glob of score dirs (quote it; several globs separated by |)")
    ap.add_argument("--pair", action="append", default=[], help="A:B, paired difference of A minus B on common runs")
    ap.add_argument("--group", default="none", choices=["none", "regime", "ref"], help="extra grouping of the arm summary")
    ap.add_argument("--dt", type=float, default=0.5, help="time per roll step (units)")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--md")
    ap.add_argument("--csv")
    ap.add_argument("--per-run", action="store_true", help="also print the per-run table")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    arms = {}
    for spec in a.arm:
        lab, g = spec.split("=", 1)
        runs = {}
        for sd in sorted({d for pat in g.split("|") for d in glob.glob(pat)}):  # several patterns separated by |
            if not os.path.isfile(os.path.join(sd, "score.json")):
                continue
            d = read_score(sd, a.dt)
            if d is None:
                continue
            k = run_key(sd)
            d.update(regime(k), key=k, sdir=sd)
            runs[k] = d
        arms[lab] = runs

    L = []
    L.append("Truth noise floor per run: floor = (spread of the truth's 50-unit block means / mean) x sqrt(50 / T_roll + 50 / T_truth), "
             "log units; z = |log bias| / floor. Headline error = mean of |log Q_i| and |log Q_e| (time mean over all windows and "
             "members). Gates: mean = Q within 10%, late 200 units within 15%, spectrum < 0.3 dex, no blow-ups; strict = Q within 10%, "
             "std 0.6-1.5 both species, ACF-time ratio of Q_i 0.6-1.5, spectrum < 0.3 dex. 90% bootstrap intervals over runs.\n")
    L.append("| arm | runs | median error | mean error | median floor | median z (i / e) | within 2 floors | mean gate | strict gate | wrong flux sign |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    rows_csv = []

    def summary(lab, rs):
        err = [d["err"] for d in rs]
        fl = [0.5 * (d["floor_i"] + d["floor_e"]) for d in rs]
        zi = np.nanmedian([d["z_i"] for d in rs]); ze = np.nanmedian([d["z_e"] for d in rs])
        L.append(f"| {lab} | {len(rs)} | {fmt_ci(boot_ci(err, np.median, a.boot, rng))} | {fmt_ci(boot_ci(err, np.mean, a.boot, rng))} "
                 f"| {np.nanmedian(fl):.3f} | {zi:.1f} / {ze:.1f} "
                 f"| {fmt_ci(boot_ci([d['floor_ok'] for d in rs], np.mean, a.boot, rng), pct=True)} "
                 f"| {fmt_ci(boot_ci([d['mean_pass'] for d in rs], np.mean, a.boot, rng), pct=True)} "
                 f"| {fmt_ci(boot_ci([d['strict_pass'] for d in rs], np.mean, a.boot, rng), pct=True)} "
                 f"| {sum(d['sign_bad'] for d in rs)} / {len(rs)} |")

    for lab, runs in arms.items():
        rs = list(runs.values())
        if not rs:
            L.append(f"| {lab} | 0 | - | - | - | - | - | - | - | - |")
            continue
        summary(lab, rs)
        if a.group != "none":
            keyf = (lambda d: d["regime"]) if a.group == "regime" else (lambda d: f"ref {d['ref']}")
            for gk in sorted({keyf(d) for d in rs}, key=str):
                summary(f"  {lab}: {gk}", [d for d in rs if keyf(d) == gk])
        for d in rs:
            rows_csv.append(dict(arm=lab, run=d["key"], ref=d["ref"], regime=d["regime"], err=d["err"], lb_i=d["lb_i"],
                                 lb_e=d["lb_e"], ll_i=d["ll_i"], ll_e=d["ll_e"], floor_i=d["floor_i"], floor_e=d["floor_e"],
                                 z_i=d["z_i"], z_e=d["z_e"], std_i=d["std_i"], std_e=d["std_e"], acf=d["acf"], spec=d["spec"],
                                 zonal=d["zonal"], crps_i=d["crps_i"], crps_e=d["crps_e"], blow=d["blow"],
                                 mean_pass=d["mean_pass"], strict_pass=d["strict_pass"], floor_ok=d["floor_ok"], sign_bad=d["sign_bad"], sdir=d["sdir"]))

    if a.pair:
        L.append("\nPaired differences on common runs (A minus B of the headline error; negative = A better). Run level: bootstrap "
                 "over runs. Window level: the same start windows paired, bootstrap over (run, window).\n")
        L.append("| A vs B | common runs | run-level median diff | run-level mean diff | A better on | window-level mean diff (pairs) |")
        L.append("|---|---|---|---|---|---|")
        for p in a.pair:
            A_, B_ = p.split(":")
            ra, rb = arms.get(A_, {}), arms.get(B_, {})
            ks = sorted(set(ra) & set(rb))
            if not ks:
                L.append(f"| {A_} vs {B_} | 0 | - | - | - | - |")
                continue
            diff = [ra[k]["err"] - rb[k]["err"] for k in ks]
            wd = []
            for k in ks:
                wa, wb = ra[k]["win"], rb[k]["win"]
                n = min(len(wa), len(wb))
                for i in range(n):
                    if np.all(np.isfinite(wa[i])) and np.all(np.isfinite(wb[i])):
                        wd.append(np.mean(np.abs(wa[i])) - np.mean(np.abs(wb[i])))
            better = np.mean(np.array(diff) < 0)
            L.append(f"| {A_} vs {B_} | {len(ks)} | {fmt_ci(boot_ci(diff, np.median, a.boot, rng))} "
                     f"| {fmt_ci(boot_ci(diff, np.mean, a.boot, rng))} | {100*better:.0f}% of runs "
                     f"| {fmt_ci(boot_ci(wd, np.mean, a.boot, rng))} ({len(wd)}) |")

    if a.per_run:
        L.append("\nPer run: error | log bias i / e | late i / e | floor i / e | z i / e | std i / e | ACF | spec | gates (mean / strict / floor)\n")
        L.append("| arm | run | error | bias i / e | late i / e | floor i / e | z i / e | std i / e | ACF | spec | mean / strict / 2 floors |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for lab, runs in arms.items():
            for k, d in runs.items():
                nm = R7_NAME.get(k, k)
                L.append(f"| {lab} | {nm} | {d['err']:.3f} | {d['lb_i']:+.3f} / {d['lb_e']:+.3f} | {d['ll_i']:+.3f} / {d['ll_e']:+.3f} "
                         f"| {d['floor_i']:.3f} / {d['floor_e']:.3f} | {d['z_i']:.1f} / {d['z_e']:.1f} | {d['std_i']:.2f} / {d['std_e']:.2f} "
                         f"| {d['acf']:.2f} | {d['spec']:.2f} | {'Y' if d['mean_pass'] else '-'} / {'Y' if d['strict_pass'] else '-'} / "
                         f"{'Y' if d['floor_ok'] else '-'} |")
    out = "\n".join(L)
    print(out)
    if a.md:
        os.makedirs(os.path.dirname(os.path.abspath(a.md)), exist_ok=True)
        open(a.md, "w").write(out + "\n")
    if a.csv and rows_csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows_csv[0]))
            w.writeheader()
            w.writerows(rows_csv)


if __name__ == "__main__":
    main()
