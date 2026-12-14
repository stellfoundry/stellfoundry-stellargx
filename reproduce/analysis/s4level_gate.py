#!/usr/bin/env python3
"""Stage-4-level gate (S4L) of the all-stage steppers: a stepper trained on stages 1-4, started in each stage and rolled on; the
property scored is the stage-4 mean.

A second rule set next to the mean gate (stage-4 starts) and gate 5 (growth / half-saturation / level after the model's own
saturation). One 8-member roll per reference from each stage, every roll scored on the same clock as GX: the truth's stage-4 window
[ss_start, end of the truth] of config/stages/bounds.json.

  start set   stage   start time                                   (rolls of 1200 steps with the AE decoder; set a is gate 5's)
  a           1       t = 0.75 (the GX initial condition)
  2           2       (t_init_end + t_lin_end) / 2 (gate 5's set b, int(t_init_end), can fall on the last stage-1 frame)
  3           3       (t_lin_end + ss_start) / 2
  4           4       ss_start

Bands per (reference, start), all must hold: ensemble time-mean Q_i and Q_e over the truth's stage-4 window within 10% of the truth's
mean over that window; the same over the last 200 units of the truth within 15%; time-mean spectrum < 0.3 dex (long_rollout.spec_dex);
no member blows up. A reference passes a start stage when its start passes; the arm passes the S4L gate when every (reference, stage)
passes. Reported only: std ratio over the window, the roll's growth and timing (gate 5's tables). Paths are relative to the work
directory (reproduce/paths.py).

    python -m reproduce.analysis.s4level_gate --arm ae3-wdfxl-s5m --tag ep99La [--suf aedecm8f] [--md out.md] [--csv out.csv]
"""
import argparse, csv, glob, json, os
import numpy as np

from reproduce import paths
from stellargx.long_rollout import spec_dex

REFS = [("one", "ONE"), ("c3xs-b", "B"), ("c3xs-c", "C"), ("c3xs-d", "D"), ("heldout-h1", "H1"), ("heldout-h2", "H2"), ("heldout-h3", "H3")]
SETS = [("a", 1), ("2", 2), ("3", 3), ("4", 4)]
BAND, LATE_BAND, SPEC_BAND, LATE = 0.10, 0.15, 0.3, 200.0


def score(rdir, truth, b):
    """Ensemble statistics of one start's members over the truth's stage-4 window and its last LATE units."""
    tt, Qt, St = truth["t"], truth["Q"], truth["S"]
    t_end = float(tt[-1]); w0 = float(b["ss_start"])
    win, late = (tt >= w0), (tt >= t_end - LATE)
    files = sorted(glob.glob(f"{rdir}/w*_m*.npz"))
    if not files:
        return None
    Qs, Ss, blow, t0 = [], [], 0, None
    for f in files:
        r = np.load(f, allow_pickle=True)
        t0 = float(r["t_end"]); dt = float(r["dt"])
        tm = t0 + (r["phys_k"] + 1) * dt
        blow += int(r["blowup"]) >= 0
        # the model's Q / S on the truth's frame times (nearest earlier model frame), NaN after a blow-up or past the roll's end
        k = np.searchsorted(tm, tt, side="right") - 1
        ok = (k >= 0) & (tt <= tm[-1] + dt)
        Q = np.full(Qt.shape, np.nan); S = np.full(St.shape, np.nan)
        Q[ok] = r["Q"][k[ok]]; S[ok] = r["S"][k[ok]]
        Qs.append(Q); Ss.append(S)
    Q, S = np.stack(Qs), np.stack(Ss)  # members x frames x ...
    cover = float(np.isfinite(Q[:, win, 0]).mean())
    out = dict(start=t0, members=len(files), blow=blow, cover=cover)
    for name, m in (("win", win), ("late", late)):
        mq, tq = np.nanmean(Q[:, m], (0, 1)), Qt[m].mean(0)
        out[f"{name}_i"], out[f"{name}_e"] = float(mq[0] / tq[0] - 1), float(mq[1] / tq[1] - 1)
    out["std_i"] = float(np.nanmean(np.nanstd(Q[:, win, 0], 1)) / Qt[win, 0].std())
    out["std_e"] = float(np.nanmean(np.nanstd(Q[:, win, 1], 1)) / Qt[win, 1].std())
    out["spec"] = spec_dex(np.nanmean(S[:, win], (0, 1)), St[win].mean(0))
    out["err"] = float((abs(np.log1p(out["win_i"])) + abs(np.log1p(out["win_e"]))) / 2)  # headline: mean |log Q| over species
    out["pass"] = bool(abs(out["win_i"]) <= BAND and abs(out["win_e"]) <= BAND and abs(out["late_i"]) <= LATE_BAND
                       and abs(out["late_e"]) <= LATE_BAND and out["spec"] < SPEC_BAND and blow == 0 and cover > 0.99)
    out.update(window=[w0, t_end])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", required=True); ap.add_argument("--tag", required=True); ap.add_argument("--suf", default="aedecm8f")
    ap.add_argument("--bounds", default="config/stages/bounds.json"); ap.add_argument("--md"); ap.add_argument("--csv")
    ap.add_argument("--title")
    a = ap.parse_args()
    paths.chdir_work()
    bounds = json.load(open(a.bounds))
    rows = []
    for r, lab in REFS:
        truth = np.load(f"long_rollout/st-{r}-truth/truth.npz", allow_pickle=True)
        for s, stage in SETS:
            d = f"long_rollout/st-{r}-{a.arm}-{a.tag}-{a.suf}-s{s}"
            res = score(d, truth, bounds[r]) if os.path.isdir(d) else None
            rows.append(dict(arm=a.arm, tag=a.tag, ref=lab, run=r, stage=stage, **(res or {})))
    pc = lambda v: f"{100 * v:+.0f}%"
    L = [f"### {a.title or f'Stage-4-level gate (S4L), {a.arm} {a.tag}'}",
         "S4L rule: ensemble time-mean Q over the truth's stage-4 window within 10%, its last 200 units within 15%, spectrum < 0.3 dex, "
         "no blow-ups, from a start in each stage (* = outside). Reported only: std ratio. Error = mean |log Q| over Q_i, Q_e.", "",
         "| ref | start stage | start t | window | Q_i / Q_e window | Q_i / Q_e late | spec dex | blow | error | pass | std_i / std_e |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for x in rows:
        if "err" not in x:
            L.append(f"| {x['ref']} | {x['stage']} | - | - | (no roll) | | | | | | |"); continue
        st = lambda k, bd: pc(x[k]) + ("*" if abs(x[k]) > bd else "")
        L.append(f"| {x['ref']} | {x['stage']} | {x['start']:.2f} | {x['window'][0]:.0f}-{x['window'][1]:.0f} | {st('win_i', BAND)} / {st('win_e', BAND)} | "
                 f"{st('late_i', LATE_BAND)} / {st('late_e', LATE_BAND)} | {x['spec']:.2f} | {x['blow']} | {x['err']:.3f} | "
                 f"{'yes' if x['pass'] else 'no'} | {x['std_i']:.2f} / {x['std_e']:.2f} |")
    L += ["", "| start stage | references passed | mean error | worst Q_i / Q_e |", "|---|---|---|---|"]
    done = [x for x in rows if "err" in x]
    for s, stage in SETS:
        xs = [x for x in done if x["stage"] == stage]
        if not xs:
            L.append(f"| {stage} | (no rolls) | | |"); continue
        wi = max(xs, key=lambda x: abs(x["win_i"]))["win_i"]; we = max(xs, key=lambda x: abs(x["win_e"]))["win_e"]
        L.append(f"| {stage} | {sum(x['pass'] for x in xs)} / {len(xs)} | {np.mean([x['err'] for x in xs]):.3f} | {pc(wi)} / {pc(we)} |")
    n_all = len(REFS) * len(SETS)
    L += ["", f"**S4L: {sum(x['pass'] for x in done)} / {n_all}** (reference, start stage) pairs pass"
          + ("" if len(done) == n_all else f" ({n_all - len(done)} without rolls)") + "."]
    txt = "\n".join(L)
    print(txt)
    if a.md:
        open(a.md, "w").write(txt + "\n")
    if a.csv:
        keys = ["arm", "tag", "ref", "run", "stage", "start", "members", "blow", "cover", "win_i", "win_e", "late_i", "late_e",
                "std_i", "std_e", "spec", "err", "pass"]
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore"); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
