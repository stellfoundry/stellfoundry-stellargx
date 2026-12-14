#!/usr/bin/env python3
"""Particle flux Gamma (per species; ambipolar, so Gamma_i = Gamma_e in GX and in the field solve) of (a) the d512 decoder on the
true latents (stoch_decoder/hc-pflux, reproduce/analysis/pflux_oracle.py) and (b) the d512-sst seed-0 stochastic stepper at the true
level (long_rollout/hc-pflux/d512-sst-oracle, python -m stellargx.long_rollout --pflux), stage 4, against GX's own ParticleFlux_st;
paper Sec. 4.2. Paths are relative to the work directory (reproduce/paths.py).

    python -m reproduce.analysis.pflux_readout [--md docs/eval/review-pflux-2026-11-27.md] [--arm d512-sst]
    (--arm d512-sst1 / d512-sst2: the seed-1/-2 rerolls, long_rollout/hc-pflux/<arm>-oracle vs long_rollout/hc/<arm>-oracle)

GX reference per run: gx.out ParticleFlux_st / HeatFlux_st at the stage-4 frames of the decoder file (t >= ss_start, the 0.5 grid of
the truths). Decoder: the same frames. Stepper: each roll's physics frames after --burn units (25, as long_rollout score), pooled over
the 8 rolls for the mean; std = mean over rolls of the per-roll std. Per run: ratio = model mean / GX mean (sign included); sign right =
ratio > 0; |log ratio| where the sign is right; within 10% = |ratio - 1| <= 0.1; fluctuation ratio = std model / std GX. Q beside it
(same rules). Also the reroll check: the rerolled Q equals the original d512-sst rolls' Q (same seeds)."""
import argparse
import glob
import json
import os

import numpy as np

from reproduce import paths

DEC = "stoch_decoder/hc-pflux"
ROLL = "long_rollout/hc-pflux/d512-sst-oracle"
OLD = "long_rollout/hc/d512-sst-oracle"


def gx_at(z, t):
    tg = np.round(np.asarray(z["t_gx"]), 3)
    idx = {x: i for i, x in enumerate(tg)}
    ii = [idx.get(round(float(x), 3)) for x in t]
    ok = np.array([i is not None for i in ii])
    ii = np.array([i for i in ii if i is not None])
    return ok, np.asarray(z["Q_gx"])[ii], np.asarray(z["P_gx"])[ii]


def row(tag, tp, Qm, Pm, Qs, Ps, Qg, Pg):
    r = dict(tag=tag, tp_i=tp)
    for n, m, s, g in (("P", Pm, Ps, Pg), ("Q", Qm, Qs, Qg)):
        for sp, lab in ((0, "i"), (1, "e")):
            gm, gs = float(g[:, sp].mean()), float(g[:, sp].std())
            ratio = m[sp] / gm
            r.update({f"{n}{lab}_gx": gm, f"{n}{lab}_gx_std": gs, f"{n}{lab}_ratio": float(ratio), f"{n}{lab}_sign": bool(ratio > 0),
                      f"{n}{lab}_logerr": float(abs(np.log(ratio))) if ratio > 0 else np.nan,
                      f"{n}{lab}_in10": bool(abs(ratio - 1) <= 0.1), f"{n}{lab}_fluct": float(s[sp] / gs) if gs > 0 else np.nan})
    return r


def summarize(R, sel, n, lab):
    X = [r for r in R if sel(r)]
    if not X:
        return None
    k = f"{n}{lab}"
    rat = np.array([r[f"{k}_ratio"] for r in X])
    le = np.array([r[f"{k}_logerr"] for r in X])
    fl = np.array([r[f"{k}_fluct"] for r in X])
    return dict(n=len(X), ratio_med=float(np.median(rat)), sign=float(np.mean(rat > 0)),
                logerr_med=float(np.nanmedian(le)) if np.isfinite(le).any() else np.nan, in10=float(np.mean(np.abs(rat - 1) <= 0.1)),
                fluct_med=float(np.nanmedian(fl)), gx_neg=float(np.mean([r[f"{k}_gx"] < 0 for r in X])),
                gx_snr_med=float(np.median([abs(r[f"{k}_gx"]) / max(r[f"{k}_gx_std"], 1e-30) for r in X])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", default="docs/eval/review-pflux-2026-11-27.md")
    ap.add_argument("--burn", type=float, default=25.0)
    ap.add_argument("--arm", default="d512-sst")
    a = ap.parse_args()
    paths.chdir_work()
    roll, old = f"long_rollout/hc-pflux/{a.arm}-oracle", f"long_rollout/hc/{a.arm}-oracle"
    for f in (a.md, a.md[:-3] + ".json"):
        if os.path.exists(f):
            raise SystemExit(f"{f} exists: not overwritten")
    b = json.load(open("config/eval/al/bounds.json"))
    refs = {"one", "c3xs-b", "c3xs-c", "c3xs-d"}
    A, B, chk = [], [], []
    for f in sorted(glob.glob(f"{DEC}/pflux_*.npz")):
        z = np.load(f, allow_pickle=True)
        tag = str(z["tag"])
        tp = 3.0 if tag in refs else float(b[tag]["tp_i"])
        ok, Qg, Pg = gx_at(z, z["t"])
        Qd, Pd = np.asarray(z["Q_dec"])[ok], np.asarray(z["P_dec"])[ok]
        r = row(tag, tp, Qd.mean(0), Pd.mean(0), Qd.std(0), Pd.std(0), Qg, Pg)
        r["ref"] = tag in refs
        r["frames"] = int(ok.sum())
        r["ambipolar_gx"] = float(np.abs(Pg[:, 0] - Pg[:, 1]).max() / max(np.abs(Pg).max(), 1e-30))
        r["ambipolar_dec"] = float(np.abs(Pd[:, 0] - Pd[:, 1]).max() / max(np.abs(Pd).max(), 1e-30))
        A.append(r)
        D = f"{roll}/{tag}-ep395-aedec"
        W = sorted(glob.glob(f"{D}/w*_m*.npz"))
        if tag in refs or len(W) != 8:
            continue
        Ps, Qs, Pm, Qm = [], [], [], []
        for w in W:
            y = np.load(w, allow_pickle=True)
            k = ((np.asarray(y["phys_k"]) + 1) * float(y["dt"])) > a.burn
            Pm.append(np.asarray(y["P"])[k]); Qm.append(np.asarray(y["Q"])[k])
            Ps.append(np.asarray(y["P"])[k].std(0)); Qs.append(np.asarray(y["Q"])[k].std(0))
            o = f"{old}/{tag}-ep395-aedec/{os.path.basename(w)}"
            if os.path.exists(o):
                q0 = np.load(o)["Q"]
                chk.append(float(np.abs(np.asarray(y["Q"]) - q0).max() / np.abs(q0).max()) if q0.shape == y["Q"].shape else np.inf)
        Pm, Qm = np.concatenate(Pm), np.concatenate(Qm)
        rb = row(tag, tp, Qm.mean(0), Pm.mean(0), np.mean(Qs, 0), np.mean(Ps, 0), Qg, Pg)
        rb["rolls"] = len(W)
        B.append(rb)
    groups = [("all held-out", lambda r: not r.get("ref")), ("ion-driven", lambda r: not r.get("ref") and r["tp_i"] == 3.0),
              ("electron-driven", lambda r: not r.get("ref") and r["tp_i"] == 1.0), ("references ONE/B/C/D/H1/H2/H3",
              lambda r: r.get("ref") or r["tag"] in ("heldout-h1", "heldout-h2", "heldout-h3"))]
    L = ["# Particle flux on decoded true latents and stepper rollouts (card 2026-11-27b item 1), 2026-11-27\n",
         "`script/eval-launch/pflux_readout.py` (-hnode-common). " + " ".join(__doc__.split("\n\n")[2].split()) + "\n"]
    if chk:
        L.append(f"Reroll check: {len(chk)} rolls compared with the original {a.arm} rolls, max relative Q difference "
                 f"{max(chk):.2e} (median {np.median(chk):.2e}).\n")
    L.append(f"Ambipolarity: max |Gamma_i - Gamma_e| / max |Gamma| over all frames: GX {max(r['ambipolar_gx'] for r in A):.1e}, "
             f"decoder {max(r['ambipolar_dec'] for r in A):.1e}: one number per run; the species columns are the same flux.\n")
    for src, R in (("(a) decoder on the true latents", A), (f"(b) {a.arm} stepper, true level", B)):
        L += [f"## {src}\n", "| set | flux | runs | median ratio model / GX | sign right | median abs log ratio (sign right) | within 10% | "
              "median fluct. ratio | GX mean < 0 | median GX abs mean / std |", "|---|---|---|---|---|---|---|---|---|---|"]
        for g, sel in groups:
            for n, lab, name in (("P", "i", "Gamma"), ("Q", "i", "Q_i"), ("Q", "e", "Q_e")):
                s = summarize(R, sel, n, lab)
                if s:
                    L.append(f"| {g} | {name} | {s['n']} | {s['ratio_med']:.3f} | {s['sign']:.0%} | {s['logerr_med']:.3f} | {s['in10']:.0%} | "
                             f"{s['fluct_med']:.2f} | {s['gx_neg']:.0%} | {s['gx_snr_med']:.1f} |")
        L.append("")
    open(a.md, "w").write("\n".join(L) + "\n")
    json.dump(dict(decoder=A, stepper=B, reroll_check=chk), open(a.md[:-3] + ".json", "w"), indent=0, default=float)
    print("\n".join(L))


if __name__ == "__main__":
    main()
