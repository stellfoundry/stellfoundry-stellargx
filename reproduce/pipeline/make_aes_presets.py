"""Write the data presets of the autoencoder data-size rungs (exp4 campaign), the stage bounds of all 1360 runs, and the rungs'
frame counts under the stage-aware sampling rule (so T_max and the budget tables are derived, not estimated).

  python -m reproduce.pipeline.make_aes_presets   # <work>/config/data-C3-<rung>.yaml, <work>/config/stages/bounds-c3-all.json

Reads $STELLARGX_GX_DATA/exp4-stages.csv and <work>/config/ref21/RUNS-heldout.txt. The paper's autoencoder used the rungs XS2
(first autoencoder), XS2s1 (warm start), XLs1 (stages 2-4 of the training) and Ls1 (the 431-run subset autoencoder); XL is
the data module of the geometry statistics config/geo_norm/aes-C3.yaml (geo_norm.py). Those presets and bounds-c3-all.json ship
in reproduce/configs/ (data_root as ${STELLARGX_GX_DATA}). The header comments written into the presets are kept verbatim so
that the generator reproduces the shipped files.

Each preset is config/data-AE16ALL.yaml (aes-XS: t 0-600, frame stride 4, 60-unit blocks, per-frame normalization) with the
rung's run directories. Held out of every rung: every ref-21 run at the consumers' held-out shears 0.126 / 0.295 / 0.463 / 0.632
(32 runs: the 30 of config/ref21/RUNS-heldout.txt plus the two non-steady ones at those shears), H2
(ref 21 s0.379 z0.0 fp0.5 tp3.0) and geometries 27 and 172. The loader has no exclude option, so a shear that holds an excluded
run is listed run by run instead of globbed. The manifest file name carries a hash of the pattern list: the loader reuses an
existing manifest without checking it, so a changed preset must never find an old one.

Stage-aware sampling: every unit before a run's boundary, every 4 units after; boundary = ss_start (stage-4
start, the later of the two species'), else t_lin_end (the 92 unsaturated runs), else 0 (the 19 stable runs without bounds).
"""
import csv
import hashlib
import json
import math
import os
import statistics

from reproduce.paths import gx_data, stages_csv, work

DATA_ROOT = str(gx_data())
STAGES_CSV = str(stages_csv())
HELDOUT = str(work("config", "ref21", "RUNS-heldout.txt"))
H2 = "exp-n125-s0.379-z0.0-fp0.5-0.5-tp3.0-3.0"
T_END = 600.0  # t_range of every preset
ALL_SHEARS = ["0.042", "0.126", "0.211", "0.295", "0.379", "0.463", "0.547", "0.632", "0.716", "0.8"]
HELDOUT_SHEARS = {"0.126", "0.295", "0.463", "0.632"}  # ref 21 only: no run at these shears in any rung
RUNGS = {  # rung: (refs, shears); ref 21 is restricted to the shears outside HELDOUT_SHEARS and filtered by the held-out list
    "XS1": ([21], ["0.042", "0.8"]),
    "XS2": ([21], ["0.042", "0.8"]),   # XS2 candidates (XS1 failed its gate on the 4-unit stage-4 sampling):
    "XS2b": ([21], ["0.042", "0.8"]),  # XS2 = uniform stride 4 (stage 4 every unit, as aes-XS), XS2b = stage 4 every 2 units
    "XS2s1": ([21], ["0.042", "0.8"]),  # the XS2 set at frame stride 1 (every saved frame, 0.25 units)
    "XS2f": ([21], ["0.042", "0.8"]),  # the geo_norm twin of XS2: identical but geo_norm fluxfix2.yaml (aes-XS's 16-run statistics; not shipped)
    "S": ([21, 17, 15], ["0.042", "0.379", "0.547", "0.8"]),
    "L": ([21, 17, 15, 18, 3, 42, 43, 45, 9], ["0.042", "0.211", "0.379", "0.547", "0.716", "0.8"]),
    "XL": ([21, 3, 9, 15, 17, 18, 20, 23, 29, 40, 42, 43, 45, 46, 48], ALL_SHEARS),
    "XLs1": ([21, 3, 9, 15, 17, 18, 20, 23, 29, 40, 42, 43, 45, 46, 48], ALL_SHEARS),  # the XL set at frame stride 1 (the paper's autoencoder)
    "Ls1": ([21, 17, 15, 18, 3, 42, 43, 45, 9], ["0.042", "0.211", "0.379", "0.547", "0.716", "0.8"]),  # the L set at stride 1 (data-size comparison, 431 runs)
}
NOTE = {  # written into the preset headers (kept verbatim)
    "XS1": "the aes-XS set (ref 21, shears 0.042 and 0.8, 16 runs) rebuilt in this worktree",
    "S": "refs 21, 17, 15 at shears 0.042 / 0.379 / 0.547 / 0.8; H2 out (95 runs)",
    "L": "refs 21, 17, 15, 18, 3, 42, 43, 45, 9 at shears 0.042 / 0.211 / 0.379 / 0.547 / 0.716 / 0.8; H2 out (431 runs)",
    "XL": "all refs but 27 and 172 at all ten shears; ref 21 at its six training shears, H2 out (1167 runs)",
    "XS2": "the aes-XS set with UNIFORM stride 4 (stage 4 every unit, as aes-XS): the aes-XS2 candidate after gate XS1 failed",
    "XS2b": "the aes-XS set with stage 4 every 2 units (stride 8 after the boundary): the aes-XS2b candidate",
    "XS2s1": "the XS2 set at frame stride 1 (every saved frame, 0.25 units; round 2, AES2-PLAN)",
    "XLs1": "the XL set at frame stride 1 (every saved frame, 0.25 units; round 2, AES2-PLAN, 512 / 1,024 latents)",
    "Ls1": "the L set (431 runs) at frame stride 1: the small-data arm of the data-size comparison against XLs1 (paper card 2026-11-16, item 13)",
    "XS2f": "XS2 with geo_norm fluxfix2.yaml (the 16-run statistics aes-XS used): the geo_norm twin that attributes the held-out drift of gate XS2",
}
BUDGET = {"XS1": 3e6, "XS2": 2.88e6, "XS2b": 3e6, "XS2f": 2.88e6, "XS2s1": 2.4e6, "S": 3e6, "L": 5e6, "XL": 8e6, "XLs1": 67e6, "Ls1": 17.9e6}  # frame-samples (XS2 = aes-XS's 300 x 9,600)
# saved frames after the boundary (0.25 units each); None = uniform frame_stride 4. S / L / XL uniform since the XS2 gate (XS2b,
# stage 4 every 2 units, lost electron memory on every in-sample reference; XS1, every 4 units, was worse); 16 / 8 kept for the record.
STRIDE_POST = {"XS1": 16, "XS2": None, "XS2b": 8, "XS2f": None, "XS2s1": None, "S": None, "L": None, "XL": None, "XLs1": None, "Ls1": None}
GEO_NORM = {r: "config/geo_norm/aes-C3.yaml" for r in RUNGS}; GEO_NORM["XS2f"] = "config/geo_norm/fluxfix2.yaml"
FRAME_STRIDE = {r: 4 for r in RUNGS}; FRAME_STRIDE["XS2s1"] = FRAME_STRIDE["XLs1"] = FRAME_STRIDE["Ls1"] = 1  # saved frames (0.25 units) between kept frames, uniform part
HEADER = """# AES rung {rung} (AES-PLAN section 2, written by script/make_aes_presets.py): {note}.
# Loader keys as config/data-AE16ALL.yaml (aes-XS: every stage, t 0-600, 60-unit blocks, per-frame normalization) plus the stage-aware sampling keys.
# Never trained: every ref-21 run at shears 0.126 / 0.295 / 0.463 / 0.632 (32 runs, incl. the 30 of config/ref21/RUNS-heldout.txt),
# H2 ({h2}), refs 27 and 172.
# {n} run directories; pre-stage-4 loss weighting from config/stages/bounds-c3-all.json (model.stage_bounds).
# Stage-aware frame count (boundary rule of the docstring): {frames:,} frames ({per_run:.0f} per run; stage-4 start median
# {ss_med:.0f}, mean {ss_mean:.0f}; stage 4 = {s4:.0f}% of the frames), ~{tb:.1f} TB in DDStore at 80 MB/frame (anon RSS per node ~ 40 GB + 0.08 GB x frames / nodes);
# {budget:.0f}M frame-samples = {epochs} epochs (T_max of the model preset).
"""
STAGE_KEYS = """  # stage-aware sampling (src/gx_vit.py stage_stride_bounds, 2026-10-21): every frame_stride-th saved frame (4 x 0.25 = every unit)
  # before the run's boundary from the bounds file (stage-4 start, else linear-stage end, else 0), every stage_stride_post-th
  # ({post} = every {units:g} units) after. The loader's logged total must equal the count in this header (+-1 per run from frame rounding).
  stage_stride_bounds: config/stages/bounds-c3-all.json
  stage_stride_post: {post}
"""
UNIFORM_KEYS = """  # uniform sampling: every frame_stride-th saved frame (4 x 0.25 = every unit) in every stage, as aes-XS (no stage keys)
"""
UNIFORM_KEYS_S = """  # uniform sampling: every frame_stride-th saved frame ({stride} x 0.25 = every {units:g} units) in every stage (no stage keys)
"""
TAIL = """  restart_glob: gx.gdist.nc.Time_*.nc
  geom_glob: gx.out.nc.Time_*.nc
  t_range:
  - 0.0
  - 600.0
  stages_csv: null
  max_drift: null
  norm_min_scale: 1.0e-08
  norm_ref_quantile: 0.5
  norm_ref_weight: 0.1
  norm_global: true
  norm_per_species: true
  frame_stride: {stride}
  split_by: block
  block_len: 60.0
  Nm: 4
  batch_size: 1
  num_workers: 0
  Tin: 1
  rollout_steps: 3
  target_gap: 0
  use_ddstore: true
  ddstore_method: 1
"""


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def boundary(v):
    """Sampling boundary of a run: dense (every unit) before it, every 4 units after."""
    if v["ss_start"] is not None:
        return v["ss_start"]
    if v["t_lin_end"] is not None:
        return v["t_lin_end"]
    return 0.0


rows = list(csv.DictReader(open(STAGES_CSV)))

# stage bounds of all 1360 runs, the format and convention of an earlier 87-run bounds file (ss_start = the later of the two
# species' stage-4 starts, both saturated; null for the 111 runs without one, which the loss then weights 1 throughout); on
# those 87 runs the values are identical.
bounds = {}
for r in rows:
    ref, run = int(r["ref"]), r["exp_dir"].split("/")[-1]
    ssi, sse = fnum(r["ss_start_i"]), fnum(r["ss_start_e"])
    starts = [x for x in (ssi, sse) if not math.isnan(x)]
    tag = f"ref{ref}-" + run.replace("exp-n125-", "").replace("-", "").replace(".", "")
    bounds[tag] = {
        "run": r["exp_dir"], "ref": ref, "s": fnum(r["s"]), "z": fnum(r["z"]), "fp": fnum(r["fp"]), "tp_i": fnum(r["tp_i"]),
        "t_init_end": fnum(r["t_init_end"]), "t_lin_end": fnum(r["t_lin_end"]), "gamma": fnum(r["gamma"]),
        "ss_start_i": None if math.isnan(ssi) else ssi, "ss_start_e": None if math.isnan(sse) else sse,
        "ss_start": max(starts) if len(starts) == 2 else None, "cls": r["class"], "steady": r["steady"] == "True",
    }
    for k in ("t_init_end", "t_lin_end", "gamma"):
        if math.isnan(bounds[tag][k]):
            bounds[tag][k] = None
out = str(work("config", "stages", "bounds-c3-all.json"))
os.makedirs(os.path.dirname(out), exist_ok=True)
json.dump(bounds, open(out, "w"), indent=1)
n_none = sum(1 for v in bounds.values() if v["ss_start"] is None)
print(f"{out}: {len(bounds)} runs, {n_none} without a stage-4 start")
by_run = {v["run"]: v for v in bounds.values()}

runs_of = {}  # (ref, shear) -> [run dir names]
for r in rows:
    runs_of.setdefault((int(r["ref"]), r["s"]), []).append(r["exp_dir"].split("/")[-1])
heldout = {ln.strip() for ln in open(HELDOUT) if ln.strip()} | {H2}

for rung, (refs, shears) in RUNGS.items():
    pats, sel = [], []
    for ref in refs:
        for s in shears:
            if ref == 21 and s in HELDOUT_SHEARS:
                continue
            runs = sorted(runs_of[(ref, s)])
            keep = [x for x in runs if not (ref == 21 and x in heldout)]
            if not keep:
                continue
            sel.extend(f"exp4-w7x_ref_{ref}/{x}" for x in keep)
            if len(keep) == len(runs):
                pats.append(f"exp4-w7x_ref_{ref}/exp-n125-s{s}-*")
            else:
                pats.extend(f"exp4-w7x_ref_{ref}/{x}" for x in keep)
    assert not any("ref_21/exp-n125-s" + s in p for p in pats for s in HELDOUT_SHEARS), rung
    assert not any(p.endswith(H2) for p in pats), rung
    # frame counts under the stage-aware rule
    post = STRIDE_POST[rung]
    coarse = (post / 4) if post else 1.0  # units between kept frames after the boundary (1 = uniform)
    per = [(boundary(by_run[x]), by_run[x]["ss_start"]) for x in sel]
    dens = 4 / FRAME_STRIDE[rung]  # kept frames per unit in the uniform part (1 at stride 4)
    frames = sum(dens * bd + (T_END - bd) / coarse * (dens if not post else 1) for bd, _ in per)
    s4 = sum((T_END - ss) / coarse * (dens if not post else 1) for _, ss in per if ss is not None)
    ssl = [ss for _, ss in per if ss is not None]
    epochs = int(round(BUDGET[rung] / frames))
    out = str(work("config", f"data-C3-{rung}.yaml"))
    # the manifest hash covers the stride too when it is not 4, so a stride-1 rung never shares a manifest file with its stride-4 twin
    h = hashlib.sha1(("|".join(pats) + ("" if FRAME_STRIDE[rung] == 4 else f"|stride{FRAME_STRIDE[rung]}")).encode()).hexdigest()[:8]
    with open(out, "w") as f:
        f.write(HEADER.format(rung=rung, note=NOTE[rung], h2=H2, n=len(sel), frames=round(frames), per_run=frames / len(sel),
                              ss_med=statistics.median(ssl), ss_mean=statistics.mean(ssl), s4=100 * s4 / frames,
                              tb=frames * 80e-3 / 1e3, budget=BUDGET[rung] / 1e6, epochs=epochs))
        # one geometry z-scoring file for the whole series: without it the loader would z-score each rung on its own runs; the
        # segment manifest is cached in the work directory (default: <data_root>/.gx_manifest_cache, another directory)
        f.write(f"data:\n  dataset_type: raw_segmented\n  data_root: {DATA_ROOT}\n  manifest_path: data_manifests/C3-{rung}-{h}.json\n"
                f"  geo_norm: {GEO_NORM[rung]}\n  expdir_glob_patterns:\n")
        f.writelines(f"  - {p}\n" for p in pats)
        f.write(STAGE_KEYS.format(post=post, units=post / 4) if post else (UNIFORM_KEYS if FRAME_STRIDE[rung] == 4 else UNIFORM_KEYS_S.format(stride=FRAME_STRIDE[rung], units=FRAME_STRIDE[rung] / 4)))
        f.write(TAIL.format(stride=FRAME_STRIDE[rung]))
    print(f"{out}: {len(sel)} runs, {len(pats)} patterns; {frames:,.0f} frames ({frames / len(sel):.0f}/run), stage 4 "
          f"{100 * s4 / frames:.0f}%, {frames * 80e-3 / 1e3:.1f} TB; {BUDGET[rung] / 1e6:.0f}M frame-samples = {epochs} epochs")
