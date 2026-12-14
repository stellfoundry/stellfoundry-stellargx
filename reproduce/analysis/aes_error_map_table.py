#!/usr/bin/env python
"""Aggregate aes_error_map.py rows (gates/<LTAG>/errmap/rows-*.jsonl) into errmap.csv (one line per run) and errmap.md:
training set against the held-out groups, medians by geometry / shear / drive / fp / zeta0, and the worst runs. Stage-4 columns unless
marked s2. bias = max over species of |ln(mean decoded Q / mean true Q)|; qerr = mean over species of the per-frame |ln(Q_dec / Q_true)|.
--dir is relative to the work directory (reproduce/paths.py); ae_coverage_table.py groups errmap.csv into Table ae-coverage.

  python -m reproduce.analysis.aes_error_map_table --dir gates/aes2-XLdec-d512/errmap --label aes-r2-XL-d512
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

from reproduce import paths


def load(d):
    rows = {}
    for f in sorted(glob.glob(os.path.join(d, "rows-*.jsonl"))):
        for line in open(f):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            flat = {k: v for k, v in r.items() if not isinstance(v, dict)}
            for g in ("s4", "s2"):
                for k, v in (r.get(g) or {}).items():
                    flat[f"{g}_{k}"] = v
            rows[r["key"]] = flat
    df = pd.DataFrame(list(rows.values()))
    for g in ("s4", "s2"):
        if f"{g}_Qi_ratio" not in df:
            continue
        with np.errstate(divide="ignore", invalid="ignore"):
            li = np.abs(np.log(df[f"{g}_Qi_ratio"].where(df[f"{g}_Qi_ratio"] > 0)))
            le = np.abs(np.log(df[f"{g}_Qe_ratio"].where(df[f"{g}_Qe_ratio"] > 0)))
        df[f"{g}_bias"] = np.fmax(li, le)
        df[f"{g}_signflip"] = (df[f"{g}_Qi_ratio"] <= 0) | (df[f"{g}_Qe_ratio"] <= 0)
        df[f"{g}_qerr"] = df[[f"{g}_qerr_i", f"{g}_qerr_e"]].mean(axis=1)
    df["set"] = df["heldout"].replace("", "train")
    return df


COLS = [("s4_bias", "flux bias"), ("s4_qerr", "per-frame flux err"), ("s4_spec_dex", "spectrum dex"), ("s4_zonal_ratio", "zonal share dec/true"),
        ("s4_rms_ratio", "RMS dec/true"), ("s4_relL2", "relL2"), ("s2_qerr", "s2 per-frame flux err"), ("s2_spec_dex", "s2 spectrum dex")]


def table(df, by, title):
    cols = [(c, n) for c, n in COLS if c in df]
    out = [f"### {title}", "", "| " + " | ".join([by, "runs"] + [f"{n} (median / p90)" for _, n in cols]) + " |", "|" + "---|" * (2 + len(cols))]
    for key, g in df.groupby(by):
        cells = [f"{g[c].median():.3f} / {g[c].quantile(0.9):.3f}" for c, _ in cols]
        out.append("| " + " | ".join([str(key), str(len(g))] + cells) + " |")
    return out + [""]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--top", type=int, default=25)
    a = ap.parse_args()
    paths.chdir_work()
    df = load(a.dir)
    df.sort_values("key").to_csv(os.path.join(a.dir, "errmap.csv"), index=False)
    nerr = int(df["error"].notna().sum()) if "error" in df else 0
    ok = df[df["s4_Qi_ratio"].notna()] if "s4_Qi_ratio" in df else df.iloc[:0]
    L = [f"# AE error map of {a.label}: decode(encode(x)) against x on Campaign 3", "",
         f"{len(df)} runs scored ({nerr} with a read / score error, {len(df) - len(ok) - nerr} without stage-4 frames); stage 4: up to 8 frames from "
         "ss_start to the end; s2: up to 4 frames of the linear stage. flux bias = max over species of |ln(mean decoded Q / mean true Q)| "
         "(0.05 = 5%); per-frame flux err = mean |ln(Q_dec / Q_true)| per frame and species; spectrum dex = mean over ky of |log10 S_dec / S_true|. "
         f"Sign flips of the mean stage-4 flux: {int(ok['s4_signflip'].sum())} runs. Rows: errmap.csv.", ""]
    allrows = ok
    nst = int((allrows["cls"] != "four-stage").sum())
    ok = allrows[allrows["cls"] == "four-stage"].copy()
    ok["Q_true"] = ok["s4_Qi_true"] + ok["s4_Qe_true"]
    ok["flux level"] = pd.cut(np.log10(ok["Q_true"].clip(lower=1e-30)), [-31, -2, -1, 0, 1, 4], labels=["Q < 0.01", "0.01-0.1", "0.1-1", "1-10", "> 10"])
    ok["drive"] = "tp_i " + ok["tp_i"].astype(str) + ", fp " + ok["fp"].astype(str)
    L += [f"**Every table below is on the {len(ok)} four-stage (turbulent) runs.** The {nst} other runs with stage-4 frames are of class 'stable': their "
          "fluxes are ~1e-10 to 1e-7, the per-frame scale sits at the normalizer floor and the ratios mean nothing (table at the end).", ""]
    L += table(ok, "set", "Training set against the held-out groups (shear = ref-21 held-out shears, geom = refs 27 / 172, H2)")
    L += table(ok, "drive", "By drive corner (tp_i 1 = electron-driven, 3 = ion-driven; fp = density gradient)")
    L += table(ok, "flux level", "By true flux level (Q_i + Q_e, stage-4 mean)")
    for by, title in (("z", "By zeta0"), ("s", "By shear s"), ("steady", "By steady flag")):
        if by in ok:
            L += table(ok, by, title)
    by_ref = ok.groupby("ref").agg(runs=("key", "size"), bias=("s4_bias", "median"), qerr=("s4_qerr", "median"), dex=("s4_spec_dex", "median"),
                                   zonal=("s4_zonal_ratio", "median"), held=("heldout", "first"))
    L += [f"### Geometries ranked by median flux bias (worst {a.top} of {len(by_ref)})", "",
          "| ref | runs | flux bias | per-frame flux err | spectrum dex | zonal share dec/true | held-out |", "|---|---|---|---|---|---|---|"]
    for ref, r in by_ref.sort_values("bias", ascending=False).head(a.top).iterrows():
        L.append(f"| {ref} | {int(r.runs)} | {r.bias:.3f} | {r.qerr:.3f} | {r.dex:.3f} | {r.zonal:.2f} | {r.held or ''} |")
    L += ["", f"Spread over geometries: flux bias median {by_ref.bias.median():.3f}, max {by_ref.bias.max():.3f}; per-frame flux err median "
          f"{by_ref.qerr.median():.3f}, max {by_ref.qerr.max():.3f}.", ""]
    for col, name in (("s4_bias", "flux bias"), ("s4_qerr", "per-frame flux error"), ("s4_spec_dex", "spectrum dex")):
        L += [f"### Worst {a.top} runs by {name}", "", "| run | set | Q_i dec/true | Q_e dec/true | true Q_i / Q_e | per-frame flux err | spectrum dex | zonal share dec/true | steady |",
              "|---|---|---|---|---|---|---|---|---|"]
        for _, r in ok.sort_values(col, ascending=False, na_position="first" if col == "s4_bias" else "last").head(a.top).iterrows():
            L.append(f"| {r.run} | {r.set} | {r.s4_Qi_ratio:.2f} | {r.s4_Qe_ratio:.2f} | {r.s4_Qi_true:.3g} / {r.s4_Qe_true:.3g} | {r.s4_qerr:.3f} | "
                     f"{r.s4_spec_dex:.3f} | {r.s4_zonal_ratio:.2f} | {r.steady} |")
        L.append("")
    q = ok["s4_bias"].dropna()
    L += ["### Distribution of the stage-4 flux bias", "",
          f"runs within 5%: {(q < np.log(1.05)).mean():.1%}; within 10%: {(q < np.log(1.10)).mean():.1%}; within 20%: {(q < np.log(1.20)).mean():.1%}; "
          f"worse than 20%: {int((q >= np.log(1.20)).sum())} runs; median {q.median():.3f}, p90 {q.quantile(0.9):.3f}, max {q.max():.3f}.", ""]
    L += table(allrows, "cls", "All runs with stage-4 frames, by stage class (the 'stable' rows are the near-zero-flux runs)")
    open(os.path.join(a.dir, "errmap.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L[:60]))


if __name__ == "__main__":
    main()
