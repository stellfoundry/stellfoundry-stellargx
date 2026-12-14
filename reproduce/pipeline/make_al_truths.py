"""Full-run presets, stage bounds and the run list of the held-out population for rolls from the early stages (all-stage truths).

The held-out runs of the population evaluation (config/eval/T-geo.txt, T-shear.txt) have stage-4 truths only; rolls from the
end of initialization or from stages 2 / 3 need the all-stage truth (t 0-600). In the work directory ($STELLARGX_WORK) this
writes, for every run of the two lists (EXCLUDED.txt's short-stage-4 runs included: an early start does not read past the run end):
    config/truths/data-st-<tag>.yaml   one-run all-stage preset
    config/eval/al/bounds.json         per run: the exp4-stages.csv row (t_init_end, gamma, ss_start, Q means, class, drive)
    config/eval/al/heldout.txt         <tag> <preset> <truth dir>  (truth long_rollout/st-<tag>-truth)
    config/eval/al/need-truth.txt      tags whose truth.npz does not exist yet (reproduce/slurm/job-al-truth.sh builds them)
exp4-stages.csv is read from $STELLARGX_GX_DATA, read-only. The paper's presets, bounds.json and heldout.txt ship in
reproduce/configs/ (data_root as ${STELLARGX_GX_DATA}; header comments verbatim).
    python -m reproduce.pipeline.make_al_truths
"""

import csv
import json
import os

import yaml

from reproduce.paths import chdir_work, gx_data, stages_csv

GEO_NORM = "config/geo_norm/aes-C3.yaml"
BODY = """# One-run all-stage preset (script/eval-launch/make_al_truths.py) of {run}: the AL gate's held-out truth; t 0-600, stride 2.
# Do not edit; regenerate.

data:
  dataset_type: raw_segmented
  data_root: {root}
  geo_norm: {geo}
  expdir_glob_patterns:
    - "{run}"
  restart_glob: "gx.gdist.nc.Time_*.nc"
  t_range: [0.0, 600.0]
  norm_min_scale: 1.0e-8   # the AE's per-frame scale floor is 1e-3, above the field RMS in the first ~30 units of the linear phase
  frame_stride: 2
  split_by: block
  block_len: 60.0
"""


def main():
    GXAI = str(gx_data())
    rows = {r["exp_dir"]: r for r in csv.DictReader(open(stages_csv()))}
    chdir_work()
    fl = lambda x: float(x) if x not in ("", "nan") else None  # noqa: E731
    tags = []
    for f in ("config/eval/T-geo.txt", "config/eval/T-shear.txt"):
        tags += [ln.split()[:2] for ln in open(f) if ln.strip() and not ln.startswith("#")]
    os.makedirs("config/eval/al", exist_ok=True)
    os.makedirs("config/truths", exist_ok=True)
    bounds, lst, need = {}, [], []
    for tag, s4 in tags:
        pats = yaml.safe_load(open(s4))["data"]["expdir_glob_patterns"]
        assert len(pats) == 1, (s4, pats)
        run = pats[0]
        r = rows[run]
        si, se = fl(r["ss_start_i"]), fl(r["ss_start_e"])
        bounds[tag] = dict(run=run, ref=int(r["ref"]), s=fl(r["s"]), z=fl(r["z"]), fp=fl(r["fp"]), tp_i=fl(r["tp_i"]), tp_e=fl(r["tp_e"]),
                           t_end=fl(r["t_end"]), t_init_end=fl(r["t_init_end"]), t_lin_end=fl(r["t_lin_end"]), gamma=fl(r["gamma"]),
                           ss_start_i=si, ss_start_e=se, ss_start=(max(si, se) if si is not None and se is not None else None),
                           Qmean_i=fl(r["Qmean_i"]), Qmean_e=fl(r["Qmean_e"]), Qstd_i=fl(r["Qstd_i"]), Qstd_e=fl(r["Qstd_e"]),
                           cls=r["class"], steady=r["steady"] == "True")
        pre = f"config/truths/data-st-{tag}.yaml"
        with open(pre, "w") as fo:
            fo.write(BODY.format(run=run, root=GXAI, geo=GEO_NORM))
        tr = f"long_rollout/st-{tag}-truth"
        lst.append(f"{tag} {pre} {tr}")
        if not os.path.exists(f"{tr}/truth.npz"):
            need.append(tag)
    json.dump(bounds, open("config/eval/al/bounds.json", "w"), indent=1)
    open("config/eval/al/heldout.txt", "w").write("\n".join(lst) + "\n")
    open("config/eval/al/need-truth.txt", "w").write("".join(t + "\n" for t in need))
    cls = {}
    for b in bounds.values():
        cls[b["cls"]] = cls.get(b["cls"], 0) + 1
    print(f"{len(bounds)} held-out runs ({cls}); {len(need)} truths to build -> config/eval/al/")


if __name__ == "__main__":
    main()
