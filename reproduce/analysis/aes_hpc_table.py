#!/usr/bin/env python
"""HPC facts of AE training runs from their train.log and sacct (paper Sec. 3.6 / 4.8: frames, memory, preload time,
node-hours). Per run directory (<logs>/exp-<name>-<jobid>, one chain link each): nodes, ranks (= GPUs), frames in the store, TB in
memory (0.080 GB per frame: one (2, 4, 4, 96, 83, 42, 2) float32 frame is 85.6 MB), DDStore preload time (rank 0's progress bar),
start-up (srun to data ready), node anon memory after the preload (median over the ranks' node_mem_line) against the model
40 + 0.08 x frames / nodes GB, steps per epoch, training time per epoch and it/s (median over the epochs' first 100% line of rank 0,
validation excluded), windows / s (= it/s x ranks, one window per rank and step), and the job's elapsed time and node-hours (sacct,
Slurm; those columns stay empty without sacct or when it does not know the job). Rows with --csv; a 'group' column (text before '=')
sums node-hours. --logs (default logs/gx-vit) and --csv are relative to the work directory (reproduce/paths.py).
    python -m reproduce.analysis.aes_hpc_table "r2-XL-d512=exp-aes2-XL-d512-5859688" \
        "r1-XL=exp-aeswdf-XL-5750865,exp-aeswdf-XL-5750866" --csv out.csv
"""
import argparse
import csv
import re
import subprocess
import sys
from datetime import datetime

import numpy as np

from reproduce import paths

GB_PER_FRAME = 0.080


def ts(line):
    try:
        return datetime.strptime(line[:19], "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return None


def mmss(s):
    p = [int(x) for x in s.split(":")]
    return p[0] * 60 + p[1] if len(p) == 2 else p[0] * 3600 + p[1] * 60 + p[2]


def read(run, logs="logs/gx-vit"):
    r = dict(run=run, jobid=run.rsplit("-", 1)[-1])
    t_srun = t_ready = None
    anon, ep, pre = [], {}, 0
    with open(f"{logs}/{run}/train.log", errors="replace", newline="\n") as f:  # keep the progress bars' \r inside a line
        for line in f:
            if " srun -N " in line and t_srun is None:
                m = re.search(r"srun -N (\d+) -n (\d+)", line)
                r["nodes"], r["ranks"] = int(m.group(1)), int(m.group(2))
                t_srun = ts(line)
                m = re.search(r"model-([\w-]+)\.yaml.*data-([\w-]+)\.yaml", line)
                if m:
                    r["model"], r["data"] = m.groups()
                continue
            if "after preload, node mem" in line:
                anon.append(float(re.search(r"anon ([\d.]+) GB", line).group(1)))
            if not re.match(r"^[\d-]+ [\d:]+ +0: ", line):
                continue
            if "global_frames=" in line:
                r["frames"] = int(re.search(r"global_frames=(\d+)", line).group(1))
                r["frames_rank0"] = int(re.search(r"local_frames=(\d+)", line).group(1))
                t_ready = ts(line)
            if "DDStore preload" in line:
                for m in re.finditer(r"DDStore preload:[^\[]*\[([\d:]+)<", line):
                    pre = max(pre, mmss(m.group(1)))
            if "it/s" in line or "s/it" in line:
                for m in re.finditer(r"Epoch (\d+): 100%\|[^|]*\| (\d+)/(\d+) \[([\d:]+)<", line):
                    e, a, b, el = int(m.group(1)), int(m.group(2)), int(m.group(3)), mmss(m.group(4))
                    if a == b and e not in ep:
                        ep[e] = (b, el)
    if t_srun and t_ready:
        r["startup_min"] = round((t_ready - t_srun).total_seconds() / 60, 1)
    if pre:
        r["preload_min"] = round(pre / 60, 1)
    if anon:
        r["anon_gb"], r["anon_n"] = round(float(np.median(anon)), 1), len(anon)
    if "frames" in r:
        r["tb"] = round(r["frames"] * GB_PER_FRAME / 1000, 2)
        r["model_gb"] = round(40 + GB_PER_FRAME * r["frames"] / r["nodes"], 1)
    if ep:
        full = [v for v in ep.values() if v[0] == max(x[0] for x in ep.values())]
        steps, el = full[0][0], float(np.median([v[1] for v in full]))
        r.update(epochs=len(ep), steps_per_epoch=steps, epoch_min=round(el / 60, 1), it_s=round(steps / el, 3),
                 windows_s=round(steps / el * r["ranks"], 1))
    return r


def sacct(jobids):
    try:
        out = subprocess.run(["sacct", "-X", "-n", "-P", "-j", ",".join(jobids), "-o", "JobID,ElapsedRaw,NNodes,State"],
                             capture_output=True, text=True).stdout
    except FileNotFoundError:  # no Slurm here: elapsed_h, node_h and state stay empty
        out = ""
    res = {}
    for line in out.splitlines():
        p = line.split("|")
        if len(p) >= 4 and p[0].isdigit():
            res[p[0]] = (int(p[1]), int(p[2]), p[3].split()[0])
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("groups", nargs="+", help="group=run[,run...]")
    ap.add_argument("--csv", default=None)
    ap.add_argument("--logs", default="logs/gx-vit", help="directory of the training run directories")
    a = ap.parse_args()
    paths.chdir_work()
    rows = []
    for g in a.groups:
        name, runs = g.split("=")
        for run in runs.split(","):
            r = read(run, a.logs)
            r["group"] = name
            rows.append(r)
    acct = sacct([r["jobid"] for r in rows])
    for r in rows:
        if r["jobid"] in acct:
            el, n, st = acct[r["jobid"]]
            r.update(elapsed_h=round(el / 3600, 2), node_h=round(el / 3600 * n), state=st)
    cols = ["group", "run", "model", "data", "nodes", "ranks", "frames", "tb", "preload_min", "startup_min", "anon_gb", "model_gb",
            "anon_n", "epochs", "steps_per_epoch", "epoch_min", "it_s", "windows_s", "elapsed_h", "node_h", "state"]
    w = csv.DictWriter(open(a.csv, "w", newline="") if a.csv else sys.stdout, fieldnames=cols, extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)


if __name__ == "__main__":
    main()
