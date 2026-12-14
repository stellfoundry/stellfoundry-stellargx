"""Break time and survival curves of long rollouts: for each rolled window, the first time at which the rollout fails a
block check against GX (how long a stochastic stepper stays within the GX statistics).

Every gate-4 roll (long_rollout/<ref>-<model>/w<window>_m<member>.npz: 1000 steps of 0.5 units from a stage-4 start, flux and
spectrum every other step, RMS and zonal share every step) is cut into consecutive blocks of --block units and each block is checked
against a reference (--ref oracle, default: the roll's own decoder on the true latents of the run, the gate-3 oracle, so the
decoder's fixed bias, e.g. the AE decoder's zonal share 0.2-0.45, is not counted; --ref truth: the GX truth), stage 4 only
(config/stages/bounds.json ss_start). Each check passes when the block's value lies inside the reference's full range over its
whole stage 4 (sliding blocks of the same length), widened to at least the gate-4 band:
  Q_i, Q_e level   block mean (at least +-10%)
  Q_i std          block std of Q_i (at least 0.6-1.5 x median)
  spectrum         mean |log10 S - reference stage-4 mean| over k_y (at least 0.3 dex)
  zonal            ion zonal share / reference mean (at least 0.6-1.6)
  RMS              ion field RMS block mean (at least 0.8-1.25 x median)
  blow-up          the roll stopped (non-finite or RMS > 100 x the start's): every later block fails
A roll breaks at the start of the first block that fails a check when the next block fails too (one failed block alone may be a
slow excursion). The same test on the truth (its own stage-4 blocks against its bands)
is the false-alarm baseline. Outputs: <out>-survival.png (fraction of rolls not yet broken against rollout time, per reference and
pooled), <out>-timeline.png (every roll, block by block: healthy / out of band / blown up, and which check broke it first),
<out>.md (median break time, survivors at 100 / 250 / 500 units, first-failing check counts).
    python -m stellargx.eval.rollout_breaktime --models ae2-dfxs4-ss-ep59-aedec ae2-dfxl-ss-stat-xa6-ep395-aedec --out long_rollout/prob-score/plots/ae2/breaktime/ss
"""
# Environment overrides: BREAKTIME_BOUNDS (stage-bounds JSON, default config/stages/bounds.json) and BT_REFS
# ("tag=label,tag=label", another reference set; used for the electron-dominated references).

import argparse
import glob
import json
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

REFS = [("one", "ONE"), ("c3xs-b", "B"), ("c3xs-c", "C"), ("c3xs-d", "D"), ("heldout-h1", "H1"), ("heldout-h2", "H2"), ("heldout-h3", "H3")]
if os.environ.get("BT_REFS"):
    REFS = [tuple(x.split("=", 1)) for x in os.environ["BT_REFS"].split(",")]
CHECKS = ["Q_i level", "Q_e level", "Q_i std", "spectrum", "zonal", "RMS", "blow-up"]
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]  # dataviz reference order
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3dd"


def rms_ion(r):
    return np.sqrt((np.asarray(r, np.float64)[..., 0, :, :] ** 2).mean(axis=(-2, -1)))


def block_stats(t, Q, S, rms, zon, edges):
    """Per block [edges[i], edges[i + 1]): means of log Q_i, log Q_e, std of Q_i, mean log10 S (k_y), mean ion RMS and zonal share.
    t / S / Q may be sampled differently from rms / zon: (tq, Q, S) and (tr, rms, zon) tuples."""
    (tq, Q, S), (tr, rr, zz) = (t[0], Q, S), (t[1], rms, zon)
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        iq = (tq >= a) & (tq < b)
        ir = (tr >= a) & (tr < b)
        if iq.sum() < 3 or ir.sum() < 3:
            out.append(None)
            continue
        out.append(dict(qi=Q[iq, 0].mean(), qe=Q[iq, 1].mean(), sd=Q[iq, 0].std(), lS=np.log10(np.clip(S[iq], 1e-30, None)).mean(0),
                        rms=rr[ir].mean(), zon=zz[ir].mean()))
    return out


class Truth:
    """The reference of one roll set on one reference run: the GX truth (src "truth": long_rollout/st-<ref>-truth/truth.npz) or the
    roll's own decoder on the true latents (src = a gate-3 oracle npz, every member a series), stage 4 only. Bands per check: the
    full range of the reference's sliding blocks (stride 1 unit; a value it never produced in its whole stage 4 fails), at least
    as wide as the gate-4 band."""

    def __init__(self, ref, block, src="truth"):
        b = json.load(open(os.environ.get("BREAKTIME_BOUNDS", "config/stages/bounds.json")))[ref]
        if src == "truth":
            z = np.load(f"long_rollout/st-{ref}-truth/truth.npz", allow_pickle=True)
            t = np.asarray(z["t"], np.float64)
            ser = [(np.asarray(z["Q"], np.float64), np.asarray(z["S"], np.float64), rms_ion(z["rms"]), np.asarray(z["zonal"], np.float64)[:, 0])]
        else:
            z = np.load(src, allow_pickle=True)
            t = np.asarray(z["t"], np.float64)
            ser = [(np.asarray(z["Q"], np.float64)[:, k], np.asarray(z["S"], np.float64)[:, k], rms_ion(z["rms"][:, k]),
                    np.asarray(z["zon"], np.float64)[:, k, 0]) for k in range(z["Q"].shape[1])]
        m = t >= float(b["ss_start"])
        self.t = t[m]
        self.ser = [tuple(a[m] for a in s_) for s_ in ser]
        self.Q, self.S, self.rms, self.zon = self.ser[0]
        self.lS = np.mean([np.log10(np.clip(s_[1], 1e-30, None)).mean(0) for s_ in self.ser], 0)
        self.zmean = np.mean([s_[3].mean() for s_ in self.ser])
        starts = np.arange(self.t[0], self.t[-1] - block, 1.0)
        bs = [x for Q, S, rr, zz in self.ser for x in (block_stats((self.t, self.t), Q, S, rr, zz, [a, a + block])[0] for a in starts) if x]
        v = {k: np.array([x[k] for x in bs]) for k in ("qi", "qe", "sd", "rms")}
        v["zr"] = np.array([x["zon"] for x in bs]) / self.zmean
        v["dex"] = np.array([np.abs(x["lS"] - self.lS).mean() for x in bs])

        def band(a, lo, hi):
            med = np.median(a)
            return min(a.min(), lo * med), max(a.max(), hi * med)
        self.bands = dict(qi=band(v["qi"], 0.9, 1.1), qe=band(v["qe"], 0.9, 1.1), sd=band(v["sd"], 0.6, 1.5), rms=band(v["rms"], 0.8, 1.25),
                          zr=(min(v["zr"].min(), 0.6), max(v["zr"].max(), 1.6)), dex=max(v["dex"].max(), 0.3))
        self.length = self.t[-1] - self.t[0]

    def fails(self, s):
        """List of failed checks (indices into CHECKS) of one block's stats."""
        if s is None:
            return [6]
        f = []
        for k, i in (("qi", 0), ("qe", 1), ("sd", 2), ("rms", 5)):
            lo, hi = self.bands[k]
            if not (lo <= s[k] <= hi):
                f.append(i)
        if np.abs(s["lS"] - self.lS).mean() > self.bands["dex"]:
            f.append(3)
        lo, hi = self.bands["zr"]
        if not (lo <= s["zon"] / self.zmean <= hi):
            f.append(4)
        return sorted(f)


def oracle_of(ref, model):
    """Gate-3 oracle of the decoder that decoded roll set <model> (ae2-<R>-...-aedec: the AE's own decoder; -dp2r09: the release's pair2)."""
    R = model.split("-")[1]
    d = f"stoch_decoder/ae2-{R}-oracle-stages"
    if model.endswith("-aedec"):
        return f"{d}/oracle_{ref}-untouched_M1_rho0.npz"
    if model.endswith("-dp2r09"):
        return f"{d}/oracle_{ref}-ae2{R}-pair2_M4_rho0.9.npz"
    if model.endswith("-dp2xr09"):  # the continued pair2 (ae2-<R>-pair2x, DECP_DIR with SUF0=dp2xr09 in reproduce/slurm/hn-gate4.sh)
        return f"{d}/oracle_{ref}-ae2{R}-pair2x_M4_rho0.9.npz"
    raise SystemExit(f"--ref oracle: no decoder suffix (-aedec / -dp2r09) in {model}")


def break_of(fails, block):
    """fails: per block list of failed checks -> (break time or None, first failing check at the break, per-block status 0/1/2)."""
    st = np.array([2 if 6 in f else (1 if f else 0) for f in fails])
    for i in range(len(fails)):
        if fails[i] and (i + 1 == len(fails) or fails[i + 1]):
            return i * block, fails[i][0], st
    return None, None, st


def load_roll(f, nblock, block):
    w = np.load(f, allow_pickle=True)
    dt, steps, blow = float(w["dt"]), int(w["steps"]), int(w["blowup"])
    tq = (np.asarray(w["phys_k"], np.float64) + 1) * dt
    tr = (np.arange(len(w["rms"])) + 1) * dt
    Q, S = np.asarray(w["Q"], np.float64), np.asarray(w["S"], np.float64)
    rr, zz = rms_ion(w["rms"]), np.asarray(w["zonal"], np.float64)[:, 0]
    ok = np.isfinite(Q).all(1) & np.isfinite(S).all(1)
    edges = block * np.arange(nblock + 1)
    stats = block_stats((tq[ok], tr), Q[ok], S[ok], rr, zz, edges)
    if blow >= 0:  # every block from the blow-up on fails
        for i in range(nblock):
            if edges[i + 1] > blow * dt:
                stats[i] = None
    return stats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", required=True, help="long_rollout/<ref>-<model> roll dirs")
    ap.add_argument("--labels", nargs="+", default=None)
    ap.add_argument("--block", type=float, default=20.0, help="block length in time units")
    ap.add_argument("--horizon", type=float, default=500.0)
    ap.add_argument("--out", required=True, help="output prefix")
    ap.add_argument("--ref", choices=("oracle", "truth"), default="oracle", help="reference of the bands: the roll's own decoder on the "
                    "true latents (gate-3 oracle; isolates the time evolution) or the GX truth (time evolution and decoder together)")
    args = ap.parse_args()
    labels = args.labels or args.models
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    B, nb = args.block, int(args.horizon // args.block)
    truths = {r: Truth(r, B) for r, _ in REFS}  # the GX truth: the false-alarm baseline
    res = {}  # model -> ref -> list of (break, first, status)
    for m in args.models:
        res[m] = {}
        for r, _ in REFS:
            ref_ = Truth(r, B, oracle_of(r, m)) if args.ref == "oracle" else truths[r]
            fs = sorted(glob.glob(f"long_rollout/{r}-{m}/w*_m*.npz"))
            res[m][r] = [break_of([ref_.fails(s) for s in load_roll(f, nb, B)], B) for f in fs]
    # truth baseline: its own stage-4 blocks from several starts (as many blocks as fit)
    base = {}
    for r, _ in REFS:
        T = truths[r]
        out = []
        for a in np.arange(T.t[0], T.t[-1] - 2 * B, B):
            n = int((T.t[-1] - a) // B)
            edges = a + B * np.arange(n + 1)
            st = block_stats((T.t, T.t), T.Q, T.S, T.rms, T.zon, edges)
            out.append((break_of([T.fails(s) for s in st], B), n * B))
        base[r] = out
    tgrid = np.arange(0, args.horizon + 1e-9, 1.0)

    def surv(rows, horizon_of=None):
        br = np.array([np.inf if b is None else b for b, _, _ in rows])
        return np.array([(br > t).mean() for t in tgrid]) if len(br) else np.full(len(tgrid), np.nan)

    def surv_truth(rows):
        out = []
        for t in tgrid:
            alive = [(b is None or b > t) for (b, _, _), L in rows if L > t]
            out.append(np.mean(alive) if alive else np.nan)
        return np.array(out)

    # ---- survival figure
    fig, axs = plt.subplots(2, 4, figsize=(15, 7), sharex=True, sharey=True)
    panels = REFS + [("all", "all seven")]
    for ax, (r, name) in zip(axs.flat, panels):
        if r == "all":
            tr = np.nanmean([surv_truth(base[q]) for q, _ in REFS], 0)
        else:
            tr = surv_truth(base[r])
        ax.plot(tgrid, tr, color=INK, lw=1.5, ls="--", label="GX truth (false-alarm baseline)")
        for i, (m, lab) in enumerate(zip(args.models, labels)):
            rows = sum((res[m][q] for q, _ in REFS), []) if r == "all" else res[m][r]
            ax.plot(tgrid, surv(rows), color=SERIES[i], lw=2, label=lab)
        ax.set_title(name, fontsize=11, color=INK, loc="left")
        ax.grid(color=GRID, lw=0.6); ax.set_ylim(-0.03, 1.03); ax.set_xlim(0, args.horizon)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=MUTED, labelsize=9)
    for ax in axs[1]:
        ax.set_xlabel("rollout time (units; 1 step = 0.5)", color=MUTED)
    for ax in axs[:, 0]:
        ax.set_ylabel("fraction of rolls not yet broken", color=MUTED)
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=min(4, len(l)), frameon=False, fontsize=9)
    against = "its own decoder on the true latents" if args.ref == "oracle" else "the GX truth"
    fig.suptitle(f"Gate-4 rolls against {against}: fraction still in every band ({B:.0f}-unit blocks; broken = 2 failing blocks in a row; 8 rolls per reference)",
                 fontsize=12, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    fig.savefig(args.out + "-survival.png", dpi=130); plt.close(fig)

    # ---- timeline figure: one column per model, rows = rolls grouped by reference
    fig, axs = plt.subplots(1, len(args.models), figsize=(3.2 * len(args.models) + 1.5, 9), sharey=True, squeeze=False)
    cmap = ListedColormap(["#f1f0ea", "#8a8981", "#d03b3b"])
    for ax, m, lab in zip(axs[0], args.models, labels):
        img, ticks, names, marks = [], [], [], []
        for r, name in REFS:
            ticks.append(len(img) + len(res[m][r]) / 2 - 0.5); names.append(name)
            for b, first, st in res[m][r]:
                if b is not None:
                    marks.append((b / B, len(img), first))
                img.append(st)
        ax.imshow(np.array(img), aspect="auto", cmap=cmap, vmin=0, vmax=2, interpolation="nearest",
                  extent=(-0.5, nb - 0.5, len(img) - 0.5, -0.5))
        for x, y, first in marks:
            ax.plot(x - 0.5, y, marker="|", ms=9, mew=2.2, color=SERIES[first])
        for k in range(1, len(REFS)):
            ax.axhline(k * len(res[m][REFS[0][0]]) - 0.5, color="#ffffff", lw=2)
        ax.set_xticks(np.arange(0, nb + 1, 5) - 0.5, [f"{int(x * B)}" for x in np.arange(0, nb + 1, 5)], fontsize=8)
        ax.set_yticks(ticks, names); ax.set_title(lab, fontsize=9, color=INK, loc="left", wrap=True)
        ax.set_xlabel("rollout time (units)", color=MUTED, fontsize=9)
        ax.tick_params(colors=MUTED, length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    hd = [Patch(color="#f1f0ea", label="block in every band"), Patch(color="#8a8981", label="block out of a band"),
          Patch(color="#d03b3b", label="blown up")] + [Line2D([], [], color=SERIES[i], marker="|", ls="", ms=10, mew=2.2,
                                                             label=f"break: {c} first") for i, c in enumerate(CHECKS[:6])]
    fig.legend(handles=hd, loc="lower center", ncol=5, frameon=False, fontsize=8.5)
    fig.suptitle(f"Every gate-4 roll block by block ({B:.0f}-unit blocks); tick = break (first of 2 failing blocks), coloured by the check that failed first",
                 fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.07, 1, 0.96))
    fig.savefig(args.out + "-timeline.png", dpi=130); plt.close(fig)

    # ---- table
    L = [f"# Break time of the gate-4 rolls against {'the decoder on the true latents (gate-3 oracle)' if args.ref == 'oracle' else 'the GX truth'} "
         f"({B:.0f}-unit blocks; broken = 2 failing blocks in a row; bands: the reference's full stage-4 range, at least the gate-4 band)\n",
         "Median break time over the 8 rolls (4 windows x 2 members) per reference (> H: none broke within the horizon); "
         "survivors at 100 / 250 / 500 units over all 56 rolls; the check that failed first at the break.\n",
         "| model | " + " | ".join(n for _, n in REFS) + " | survive 100 / 250 / 500 | first failing check |",
         "|---|" + "---|" * (len(REFS) + 2)]
    def med(rows):
        br = np.array([np.inf if b is None else b for b, _, _ in rows])
        v = np.median(br)
        return f"> {args.horizon:.0f}" if np.isinf(v) else f"{v:.0f}"
    for m, lab in zip(args.models, labels):
        allr = sum((res[m][q] for q, _ in REFS), [])
        s = surv(allr)
        cnt = {}
        for b, first, _ in allr:
            if b is not None:
                cnt[CHECKS[first]] = cnt.get(CHECKS[first], 0) + 1
        L.append(f"| {lab} | " + " | ".join(med(res[m][r]) for r, _ in REFS) +
                 f" | {s[100]:.2f} / {s[250]:.2f} / {s[500]:.2f} | " + ", ".join(f"{k} {v}" for k, v in sorted(cnt.items(), key=lambda x: -x[1])) + " |")
    tb = [surv_truth(base[q]) for q, _ in REFS]
    L.append(f"| GX truth (baseline) | " + " | ".join(("-" for _ in REFS)) +
             f" | {np.nanmean([x[100] for x in tb]):.2f} / {np.nanmean([x[250] for x in tb]):.2f} / - | |")
    L.append("\nTruth bands (stage 4, sliding blocks): " + "; ".join(
        f"{n}: Q_i {truths[r].bands['qi'][0]:.2f}-{truths[r].bands['qi'][1]:.2f}, std {truths[r].bands['sd'][0]:.2f}-{truths[r].bands['sd'][1]:.2f}, "
        f"stage-4 length {truths[r].length:.0f}" for r, n in REFS))
    open(args.out + ".md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
