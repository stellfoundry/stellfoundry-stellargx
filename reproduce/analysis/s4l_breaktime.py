#!/usr/bin/env python3
"""Break time of the all-stage rolls under the mean gate: how many rollout steps stay in band before the roll breaks, from a start
in each stage.

The break-time test of stellargx/eval/rollout_breaktime.py restricted to the mean gate's checks and run on the all-stage (S4L) rolls
(rule set B): one 8-member roll set per reference from a start in each stage (long_rollout/st-<ref>-<arm>-<tag>-<suf>-s{a,2,3,4},
1200 steps of 0.5 units, AE decoder), against the GX truth. Each roll is cut into --block-unit blocks on GX's clock from the truth's
ss_start (config/stages/bounds.json) to the roll's end; a block passes when
  Q_i level, Q_e level  the block mean lies inside the truth's full range of stage-4 block means (sliding, stride 1 unit), widened to
                        at least +-10% of their median (the mean gate's band)
  spectrum              mean over k_y of |block mean log10 S - truth stage-4 mean log10 S| <= the truth's own largest block value,
                        at least 0.3 dex
  blow-up               the roll stopped: every later block fails
Before ss_start nothing is checked (the transient has no mean to hold; rule set B reports the path only). A roll breaks at the start
of the first stage-4 block that fails when the next one fails too (as rollout_breaktime.py). A roll whose first two stage-4 blocks
fail "never enters"; its entry (the first two passing blocks in a row) and the break after it (the first two failing blocks in a row after the
entry) are reported too, as is the share of its stage-4 blocks in band. Outputs <out>.md (per model and start stage: rolls in band at
ss_start and their steps from the start to the break, survivors, entry delay, units held after entry, share of blocks in band, first
failing check), <out>-survival.png (strict survival and the share of rolls in band block by block, against time since ss_start, per
start stage), <out>.csv (every roll). Paths are relative to the work directory (reproduce/paths.py).
    python -m reproduce.analysis.s4l_breaktime --arms ae3-wdfxl-s5m:ep99La ae3-wdfxl-s5L5G:ep59La --out docs/ae3-gates/breaktime/s4l
"""
import argparse, csv, glob, json, os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from reproduce import paths  # noqa: E402

REFS = [("one", "ONE"), ("c3xs-b", "B"), ("c3xs-c", "C"), ("c3xs-d", "D"), ("heldout-h1", "H1"), ("heldout-h2", "H2"), ("heldout-h3", "H3")]
SETS = [("a", 1), ("2", 2), ("3", 3), ("4", 4)]
CHECKS = ["Q_i level", "Q_e level", "spectrum", "blow-up"]
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#6250d6"]
MK = ["o", "s", "D", "^", "v", "P"]
INK, INK2, MUTED, SURF, GRID = "#0b0b0b", "#52514e", "#898781", "#fcfcfb", "#e4e3df"


class Truth:
    """The truth's stage-4 statistics and bands of one reference."""

    def __init__(self, ref, block, oracle=None, bounds=None, truth=None):
        # bounds / truth (s4l_population.py): the run's bounds dict and truth.npz path in place of config/stages/bounds.json and
        # long_rollout/st-<ref>-truth (the truth may be a stage-4 truth: only t >= ss_start is used)
        b = bounds if bounds is not None else json.load(open("config/stages/bounds.json"))[ref]
        if oracle:  # --oracle: the release's AE decoder on the true latents (oracle_<ref>-untouched_M1_rho0.npz), member 0
            z = np.load(os.path.join(oracle, f"oracle_{ref}-untouched_M1_rho0.npz"), allow_pickle=True)
            t, Q, S = np.asarray(z["t"], np.float64), np.asarray(z["Q"], np.float64)[:, 0], np.asarray(z["S"], np.float64)[:, 0]
        else:
            z = np.load(truth or f"long_rollout/st-{ref}-truth/truth.npz", allow_pickle=True)
            t, Q, S = (np.asarray(z[k], np.float64) for k in ("t", "Q", "S"))
        self.ss = float(b["ss_start"])
        m = t >= self.ss
        self.t, self.Q, S = t[m], Q[m], S[m]
        self.kmask = S.mean(0) > 0
        self.lS = np.log10(S[:, self.kmask]).mean(0)
        st = [self.stats(self.t, self.Q, S, a, a + block) for a in np.arange(self.t[0], self.t[-1] - block, 1.0)]
        v = {k: np.array([x[k] for x in st if x]) for k in ("qi", "qe", "dex")}

        def band(a):
            med = np.median(a)
            return min(a.min(), 0.9 * med), max(a.max(), 1.1 * med)
        self.bands = dict(qi=band(v["qi"]), qe=band(v["qe"]), dex=max(v["dex"].max(), 0.3))

    def stats(self, t, Q, S, a, b):
        i = (t >= a) & (t < b) & np.isfinite(Q[:, 0])
        if i.sum() < 3:
            return None
        lS = np.log10(np.clip(S[i][:, self.kmask], 1e-30, None)).mean(0)
        return dict(qi=Q[i, 0].mean(), qe=Q[i, 1].mean(), dex=float(np.abs(lS - self.lS).mean()))

    def fails(self, s):
        if s is None:
            return [3]
        f = [n for n, k in enumerate(("qi", "qe")) if not (self.bands[k][0] <= s[k] <= self.bands[k][1])]
        return f + ([2] if s["dex"] > self.bands["dex"] else [])


def roll_blocks(f, T, block):
    """Per-block failed checks of one roll from the truth's ss_start to the roll's end; also the start time and the roll's end."""
    r = np.load(f, allow_pickle=True)
    t0, dt = float(r["t_end"]), float(r["dt"])
    tm = t0 + (np.asarray(r["phys_k"]) + 1) * dt
    Q, S = np.asarray(r["Q"], np.float64).copy(), np.asarray(r["S"], np.float64)
    end = t0 + int(r["steps"]) * dt
    if int(r["blowup"]) >= 0:
        Q[tm >= t0 + (int(r["blowup"]) + 1) * dt] = np.nan
    a0 = max(T.ss, t0)
    edges = a0 + block * np.arange(int((end - a0) // block) + 1)
    return [T.fails(T.stats(tm, Q, S, a, b)) for a, b in zip(edges[:-1], edges[1:])], t0, a0, dt, edges[-1]


def break_of(fails):
    """(index of the break block or None, first failing check, index of the entry block or None)."""
    first = lambda i: fails[i] and (i + 1 == len(fails) or fails[i + 1])
    br = next((i for i in range(len(fails)) if first(i)), None)
    if br != 0:
        return br, (fails[br][0] if br is not None else None), 0
    ent = next((i for i in range(len(fails) - 1) if not fails[i] and not fails[i + 1]), None)
    return 0, fails[0][0], ent


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arms", nargs="+", required=True, help="<arm>:<tag>[=label], e.g. ae3-wdfxl-s5m:ep99La=wdfxl s5m")
    ap.add_argument("--suf", default="aedecm8f"); ap.add_argument("--block", type=float, default=20.0)
    ap.add_argument("--marks", default="100,250,400", help="stage-4 units at which survivors are counted")
    ap.add_argument("--out", required=True)
    ap.add_argument("--oracle", help="bands from the AE-decoder oracle on the true latents in this directory (oracle_<ref>-untouched_M1_rho0.npz) instead of GX")
    a = ap.parse_args()
    paths.chdir_work()
    B, marks = a.block, [float(x) for x in a.marks.split(",")]
    truths = {r: Truth(r, B, a.oracle) for r, _ in REFS}
    arms = []
    for s in a.arms:
        k, lab = (s.split("=", 1) + [None])[:2]
        arm, tag = k.split(":")
        arms.append((arm, tag, lab or f"{arm.replace('ae3-', '')} {tag}"))
    rows, status = [], {}
    for arm, tag, lab in arms:
        for r, rl in REFS:
            T = truths[r]
            for sn, stage in SETS:
                for f in sorted(glob.glob(f"long_rollout/st-{r}-{arm}-{tag}-{a.suf}-s{sn}/w*_m*.npz")):
                    fails, t0, a0, dt, tend = roll_blocks(f, T, B)
                    br, chk, ent = break_of(fails)
                    tb = None if br is None else a0 + br * B
                    te = None if ent is None else a0 + ent * B
                    br2 = None
                    if br == 0 and ent is not None:  # the break after a late entry
                        b2, _, _ = break_of([[]] + fails[ent:])
                        br2 = None if b2 is None else a0 + (ent + b2 - 1) * B
                    status.setdefault((lab, stage), []).append([not x for x in fails])
                    rows.append(dict(arm=lab, ref=rl, stage=stage, member=os.path.basename(f)[:-4], start=round(t0, 2), ss=T.ss,
                                     t_break=tb, steps_good=round(((tb if tb is not None else tend) - t0) / dt),
                                     held=(tb if tb is not None else tend) - a0, censored=tb is None, end=tend,
                                     first=None if chk is None else CHECKS[chk], entry=te, t_break_after_entry=br2,
                                     blocks_pass=float(np.mean([not x for x in fails])) if fails else np.nan))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out + ".csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    def surv(rs, h):
        """Fraction of the rolls not broken within h stage-4 units, among those that reach h (a roll ending earlier is censored)."""
        alive = [(not x["censored"] and x["held"] > h) or (x["censored"] and x["held"] >= h) for x in rs if not x["censored"] or x["held"] >= h]
        return float(np.mean(alive)) if alive else np.nan

    L = [f"### Break time of the all-stage rolls under the mean gate ({B:.0f}-unit blocks, AE decoder, against " + ("the decoded-latent oracle " + a.oracle if a.oracle else "GX") + ")", "",
         f"Checks per block on GX's clock from the truth's ss_start: Q_i and Q_e block means inside the truth's stage-4 range of {B:.0f}-unit "
         "block means (at least +-10% of its median), spectrum within the truth's own block range (at least 0.3 dex), no blow-up. Nothing "
         "is checked before ss_start. 8 rolls (members) x 7 references per start stage = 56 rolls; 1 step = 0.5 units.", "",
         "- **in at ss_start:** rolls whose first two stage-4 blocks pass. **Steps to break:** for those, steps from the roll's start to "
         "the break (the first of 2 failing blocks in a row; the transient before ss_start is unjudged); '>' = the median roll has no break "
         "before its end. **Survive:** strict, fraction of all 56 not broken within 100 / 250 / 400 stage-4 units (a roll out of band at "
         "ss_start counts as broken at 0).",
         "- **Entered later:** rolls out of band at ss_start that come in later (2 passing blocks in a row); median delay after ss_start. "
         "**Held after entry:** median stage-4 units from the entry to the next break, all rolls that ever enter ('>' censored).",
         "- **Blocks in band:** share of all stage-4 blocks of the 56 rolls inside every band (per reference in the last column).", "",
         "| model | start stage | in at ss_start | median steps to break | survive " + " / ".join(f"{m:.0f}" for m in marks)
         + " | entered later (median delay) | held after entry | blocks in band | first failing check | blocks in band per reference |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for _, _, lab in arms:
        for _, stage in SETS:
            rs = [x for x in rows if x["arm"] == lab and x["stage"] == stage]
            if not rs:
                continue
            ins = [x for x in rs if x["held"] > 0 or x["censored"]]
            sg = np.array([x["steps_good"] for x in ins])
            cen = len(ins) and sum(x["censored"] for x in ins) > len(ins) / 2
            late = [x for x in rs if x["held"] == 0 and not x["censored"] and x["entry"] is not None]
            # held after entry: from ss_start for rolls in at ss_start, from the entry for late ones
            ha = [(x["held"], x["censored"]) for x in ins] + [((x["t_break_after_entry"] if x["t_break_after_entry"] is not None else x["end"]) - x["entry"],
                                                               x["t_break_after_entry"] is None) for x in late]
            hm = np.median([h for h, _ in ha]) if ha else np.nan
            hc = ha and sum(c for _, c in ha) > len(ha) / 2
            fc = {}
            for x in rs:
                if x["first"]:
                    fc[x["first"]] = fc.get(x["first"], 0) + 1
            per = ", ".join(f"{rl} {np.mean([x['blocks_pass'] for x in rs if x['ref'] == rl]):.2f}" for _, rl in REFS)
            L.append(f"| {lab} | {stage} | {len(ins)} / {len(rs)} | " + (f"{'>' if cen else ''}{np.median(sg):.0f} ({sg.min()}-{sg.max()})" if len(ins) else "-")
                     + " | " + " / ".join(f"{surv(rs, m):.2f}" for m in marks)
                     + f" | {len(late)}" + (f" ({np.median([x['entry'] - x['ss'] for x in late]):.0f} units)" if late else "")
                     + f" | {'>' if hc else ''}{hm:.0f} | {np.mean([x['blocks_pass'] for x in rs]):.2f} | "
                     + ", ".join(f"{k} {v}" for k, v in sorted(fc.items(), key=lambda kv: -kv[1])) + f" | {per} |")
    L += ["", "Truth bands (stage-4 block means): " + "; ".join(
        f"{rl}: Q_i {truths[r].bands['qi'][0]:.1f}-{truths[r].bands['qi'][1]:.1f}, Q_e {truths[r].bands['qe'][0]:.2f}-{truths[r].bands['qe'][1]:.2f}, "
        f"dex {truths[r].bands['dex']:.2f}" for r, rl in REFS) + "."]
    txt = "\n".join(L)
    open(a.out + ".md", "w").write(txt + "\n")
    print(txt)

    # survival figure: one panel per start stage, one line per model, all 7 references pooled
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                         "axes.facecolor": SURF, "figure.facecolor": SURF, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8})
    hgrid = np.arange(0, 421, 2.0)
    fig, axs = plt.subplots(2, 4, figsize=(15, 7.4), sharey=True, sharex=True)
    for j, (_, stage) in enumerate(SETS):
        for k, (_, _, lab) in enumerate(arms):
            rs = [x for x in rows if x["arm"] == lab and x["stage"] == stage]
            if not rs:
                continue
            c, m = SERIES[k % 6], MK[k % 6]
            y = [surv(rs, h) for h in hgrid]
            axs[0, j].plot(hgrid, y, color=c, lw=2); axs[0, j].plot(hgrid[::50], y[::50], m, color=c, ms=6, mec=SURF, mew=1.2, ls="")
            st = status[(lab, stage)]; nb = int(420 // B)
            share = [np.mean([s_[i] for s_ in st if len(s_) > i]) for i in range(nb)]
            tb = B * (np.arange(nb) + 0.5)
            axs[1, j].plot(tb, share, color=c, lw=2); axs[1, j].plot(tb[::5], share[::5], m, color=c, ms=6, mec=SURF, mew=1.2, ls="")
        axs[0, j].set_title(f"start in stage {stage}", loc="left", fontsize=10.5, color=INK)
    axs[0, 0].set_ylim(-0.02, 1.02); axs[0, 0].set_xlim(0, 420)
    axs[0, 0].set_ylabel("strict: fraction not yet broken\n(out of band at ss_start = broken)")
    axs[1, 0].set_ylabel(f"fraction of rolls in band\nin this {B:.0f}-unit block")
    fig.supxlabel("time since the truth's stage-4 start, GX clock (units; 1 unit = 2 steps)", y=0.055, fontsize=10, color=INK2)
    h = [plt.Line2D([], [], color=SERIES[k % 6], marker=MK[k % 6], lw=2, label=lab) for k, (_, _, lab) in enumerate(arms)]
    fig.legend(handles=h, loc="lower center", ncol=len(arms), frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.005))
    fig.suptitle(f"How long the rolls hold the stage-4 mean (Q_i, Q_e, spectrum; {B:.0f}-unit blocks vs GX; 56 rolls per panel)",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0.05, 1, 1)); fig.savefig(a.out + "-survival.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
