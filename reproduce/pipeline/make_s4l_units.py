#!/usr/bin/env python3
"""Start-stage rolls on the 188 held-out runs (T-shear + T-geo minus EXCLUDED; paper Sec. 4.7, true levels from the stage-2 / 3 starts).

    python -m reproduce.pipeline.make_s4l_units

In the work directory ($STELLARGX_WORK), writes per run a full-run preset config/eval/st/<tag>.yaml: the stage-4 preset
config/eval/s4/<tag>.yaml (make_eval_sets.py) with stages_csv replaced by t_range [0, 600] and norm_min_scale 1e-8 (as the
all-stage stepper's full-run presets), its own manifest data_manifests/hc-st-<tag>.json. Then the units file
config/eval-launch/units-s4l/all.txt, one roll (1 node, 8 members) per line:  <arm> <set> <tag> <preset> <start time> <steps> <truth dir>.
Start times as the all-stage stepper's start-stage rolls (config/eval/al/bounds.json, make_al_truths.py): set 2
(t_init_end + t_lin_end) / 2, set 3 (t_lin_end + ss_start) / 2, set 4 ss_start, each rounded to 0.01 (the roll takes the nearest
frame). Steps = enough 0.5-unit steps to reach the truth's end plus 2, at most 1200 (trimmed from 1200, the scored window is
unchanged). Arms (config/eval-launch/arms.txt): d512-ae3 (the all-stage stepper s5L5n ep59, sets 2 3 4) and the contrast d512-sst
(stage-4 stepper seed 0 ep395, set 3). The paper's presets and units file ship in reproduce/configs/ (header comments verbatim)."""
import json
import math
import os

import yaml

from reproduce.paths import chdir_work

PLAN = [("d512-ae3", (2, 3, 4)), ("d512-sst", (3,))]


def main():
    chdir_work()
    b = json.load(open("config/eval/al/bounds.json"))
    excl = {l.split()[0] for l in open("config/eval/EXCLUDED.txt") if l.strip() and not l.startswith("#")}
    runs = [l.split() for s in ("T-shear", "T-geo") for l in open(f"config/eval/{s}.txt") if l.strip() and l.split()[0] not in excl]
    os.makedirs("config/eval/st", exist_ok=True)
    os.makedirs("config/eval-launch/units-s4l", exist_ok=True)
    lines, nost3 = [], []
    for tag, p4, truth in runs:
        d = yaml.safe_load(open(p4))["data"]
        d.pop("stages_csv")
        d.update(t_range=[0.0, 600.0], norm_min_scale=1.0e-8, manifest_path=f"data_manifests/hc-st-{tag}.json")
        with open(f"config/eval/st/{tag}.yaml", "w") as f:
            f.write(f"# Full-run preset (card 2026-11-23 P1; script/eval-launch/make_s4l_units.py) from {p4}: stages_csv -> t_range 0-600,\n"
                    "# norm_min_scale 1e-8 (as -ae3 config/releases/d512/st-*.yaml). Do not edit; regenerate.\n")
            yaml.safe_dump({"data": d}, f, sort_keys=False)
        r = b[tag]
        st = {2: round((r["t_init_end"] + r["t_lin_end"]) / 2, 2), 3: round((r["t_lin_end"] + r["ss_start"]) / 2, 2),
              4: round(r["ss_start"], 2)}
        if r["ss_start"] - r["t_lin_end"] < 2:
            nost3.append(tag)
        for arm, sets in PLAN:
            for n in sets:
                steps = min(1200, math.ceil((float(r["t_end"]) - st[n]) / 0.5) + 2)
                lines.append(f"{arm} {n} {tag} config/eval/st/{tag}.yaml {st[n]} {steps} {truth}")
    open("config/eval-launch/units-s4l/all.txt", "w").write("\n".join(lines) + "\n")
    print(f"{len(runs)} runs, {len(lines)} rolls; no stage 3 (ss_start - t_lin_end < 2): {len(nost3)} {nost3}")
    tot = sum(int(l.split()[5]) for l in lines)
    print(f"total steps {tot} (= {tot / 1200:.0f} 1200-step rolls)")


if __name__ == "__main__":
    main()
