#!/usr/bin/env python3
"""Evaluation sets for the population rolls: one stage-4 preset per held-out run and the set lists (paper Sec. 3, tab:protocol).

    python -m reproduce.pipeline.make_eval_sets

Reads, in the work directory ($STELLARGX_WORK): the GX truths long_rollout/*-truth/truth.npz (stellargx/long_rollout.py truth;
each records its run path and template preset), the template presets config/ref21|ref27|ref172/data-<tag>.yaml and
config/heldout/data-H{1,3}.yaml, and config/ref21/RUNS-heldout.txt. Writes:
  config/eval/s4/<tag>.yaml   the template preset of the run with data.geo_norm = config/geo_norm/aes-C3.yaml (every d512 model)
                              and data.manifest_path = data_manifests/hc-<tag>.json (the run's own manifest)
  config/eval/T-shear.txt     the 30 held-out ref-21 shear runs (config/ref21/RUNS-heldout.txt)
  config/eval/T-geo.txt       the 160 runs of geometries 27 and 172
Each list line: <tag> <preset> <truth dir>; the truth dirs are <work>/long_rollout/<tag>-truth (read only).
The paper's versions of all these files ship in reproduce/configs/ (truth dirs as ${STELLARGX_WORK}/long_rollout/...); the
header comment written into each preset is kept verbatim so that the generator reproduces them.
"""
import glob
import os

import numpy as np
import yaml

from reproduce.paths import work

ROOT = str(work())
A2 = str(work())
GEO = "config/geo_norm/aes-C3.yaml"
KEEP = ("dataset_type", "data_root", "expdir_glob_patterns", "restart_glob", "stages_csv", "frame_stride", "split_by", "block_len")


def truth_index():
    idx = {}
    for f in glob.glob(f"{A2}/long_rollout/*-truth/truth.npz"):
        w = np.load(f, allow_pickle=True)
        p = os.path.normpath(str(w["path"]))
        idx.setdefault("/".join(p.split("/")[-2:]), []).append((os.path.basename(os.path.dirname(f)), str(w["preset"])))
    return idx


def write_preset(tag, template, run_key):
    d = yaml.safe_load(open(os.path.join(A2, template)))["data"]
    pats = d["expdir_glob_patterns"]
    if [os.path.normpath(p) for p in pats] != [run_key]:
        raise SystemExit(f"{template}: patterns {pats} are not {run_key}")
    out = {k: d[k] for k in KEEP if k in d}
    out["geo_norm"] = GEO
    out["manifest_path"] = f"data_manifests/hc-{tag}.json"
    path = f"config/eval/s4/{tag}.yaml"
    with open(os.path.join(ROOT, path), "w") as f:
        f.write(f"# -hnode-common eval preset (script/eval-launch/make_eval_sets.py): {template} of -hnode-ae2 with geo_norm {GEO}.\n"
                f"# Run {run_key}, stage 4 (the harness preset convention). Do not edit; regenerate.\n")
        yaml.safe_dump({"data": out}, f, sort_keys=False)
    return path


def main():
    os.makedirs(os.path.join(ROOT, "config/eval/s4"), exist_ok=True)
    idx = truth_index()
    held = [l.strip() for l in open(f"{A2}/config/ref21/RUNS-heldout.txt") if l.strip() and not l.startswith("#")]
    sets = {"T-shear": [f"exp4-w7x_ref_21/{os.path.basename(h.rstrip('/'))}" for h in held],
            "T-geo": sorted(k for k in idx if k.startswith(("exp4-w7x_ref_27/", "exp4-w7x_ref_172/")))}
    for name, keys in sets.items():
        lines = []
        for k in keys:
            hits = [h for h in idx.get(k, []) if not h[0].startswith(("st-", "one-", "c3xs-"))]
            if len(hits) != 1:
                raise SystemExit(f"{name}: {k} has truths {idx.get(k)}")
            truth, template = hits[0]
            tag = truth[: -len("-truth")]
            if tag.startswith("heldout-"):  # H1 / H3 keep their reference names; template config/heldout/data-H1.yaml etc.
                template = f"config/heldout/data-{tag.split('-')[1].upper()}.yaml"
            lines.append(f"{tag} {write_preset(tag, template, k)} {A2}/long_rollout/{truth}")
        open(os.path.join(ROOT, f"config/eval/{name}.txt"), "w").write("\n".join(lines) + "\n")
        print(f"{name}: {len(lines)} runs -> config/eval/{name}.txt")


if __name__ == "__main__":
    main()
