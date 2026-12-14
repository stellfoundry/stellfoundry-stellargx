#!/usr/bin/env python3
"""GX against GX on the exp4 build: set up one restart-branch run directory under hc-gx/branch/ (in the work directory).

    python -m reproduce.pipeline.make_branch --tag <held-out tag> --dir hc-gx/branch/<sub>/<name> [--t0 <checkpoint time>] \
        [--eps-rel 1e-2 --seed 1] [--snapshot 0.5] --reason "<why>" --run-id <id> --arm <arm> [--commit <sha>]
    e.g. the restart pilot (paper Sec. 4.2): --tag heldout-h1 --dir hc-gx/branch/restart-pilot/rp-trunc --t0 150 (rp-dec, rp-dec0
    the same; rp-step0 --t0 250), eps 0; then restart_pilot_write.py writes G into the copied checkpoints.

The campaign ($STELLARGX_GX_DATA/exp4-w7x_ref_*) stays read-only: gx.in, eik.nc and the one checkpoint are COPIED into the new
directory, wout.nc is a symlink to the campaign's base wout.nc (as the campaign). gx.in = the campaign's file with
  [Initialization] gaussian_init = false, random_seed = <seed>, init_amp = eps_rel x A  (only read when restart_with_perturb = true),
                   A = rms |G(m=0, l=0)| of the ions over the ky != 0 modes of the start checkpoint (the noise is relative per run;
                   GX draws re, im uniform in [-init_amp/2, init_amp/2], so the noise rms is eps_rel x A / sqrt(6) per mode)
  [Restart]        restart_with_perturb = false (the branch driver sets it true for the first segment only),
                   snapshot_interval = <snapshot>
The start checkpoint: --t0 if given (nearest checkpoint within 0.02), else the first one at or after ss_start (config/eval/al/bounds.json,
= max of the ion and electron ss_start of gx-ai exp4-stages.csv). BRANCH_START holds its file name; BRANCH_PERTURB exists when eps > 0.
Writes REASON.md and appends a row to config/gx/runs.csv (created with its header if missing). Refuses a directory that already
exists (never overwrites)."""
import argparse
import csv
import glob
import json
import os
import re
import shutil
import sys

from reproduce.paths import chdir_work, gx_data

RUNS_HEADER = ["run_id", "round", "arm", "ref", "s", "zeta0", "tp_i", "tp_e", "fp", "tmax", "rule", "score", "rank", "reason", "commit",
               "job_ids", "status", "run_dir"]


def tval(f):
    return float(re.search(r"Time_([0-9.]+)\.nc$", f).group(1))


def ion_amp(ck):
    import netCDF4
    import numpy as np
    with netCDF4.Dataset(ck) as d:
        g = np.asarray(d["G"][0, 0, 0], np.float64)  # ions, m = 0, l = 0: (Nz, Nkx, Nky, ri)
    return float(np.sqrt((g[:, :, 1:, 0] ** 2 + g[:, :, 1:, 1] ** 2).mean()))


def set_key(txt, sec, key, val):
    """Set key = val in TOML section sec (replace an existing line, else add under the section header)."""
    pat = re.compile(rf"^(\s*){key}\s*=.*$", re.M)
    if pat.search(txt):
        return pat.sub(lambda m: f"{m.group(1)}{key} = {val}", txt, count=1)
    hdr = re.compile(rf"^\[{sec}\]\s*$", re.M)
    m = hdr.search(txt)
    if not m:
        return txt + f"\n[{sec}]\n {key} = {val}\n"
    return txt[:m.end()] + f"\n {key} = {val}" + txt[m.end():]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--t0", type=float)
    ap.add_argument("--eps-rel", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--snapshot", type=float, default=0.5)
    ap.add_argument("--reason", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--round", default="gx-branch")
    ap.add_argument("--commit", default="")
    ap.add_argument("--jobs", default="")
    a = ap.parse_args()
    GXAI = str(gx_data())
    chdir_work()
    W = os.path.normpath(a.dir)
    if not W.startswith("hc-gx/branch/"):
        sys.exit(f"{W}: branch runs live under hc-gx/branch/ only")
    if os.path.exists(W):
        sys.exit(f"{W} exists: not touched (resume it with the driver, or choose a new name)")
    if not os.path.exists("config/gx/runs.csv"):
        os.makedirs("config/gx", exist_ok=True)
        open("config/gx/runs.csv", "w").write(",".join(RUNS_HEADER) + "\n")
    rows = list(csv.DictReader(open("config/gx/runs.csv")))
    if any(r["run_id"] == a.run_id or r["run_dir"] == W for r in rows):
        sys.exit(f"run_id {a.run_id} or dir {W} already in config/gx/runs.csv")
    b = json.load(open("config/eval/al/bounds.json"))[a.tag]
    src = f"{GXAI}/{b['run']}"
    cks = sorted(glob.glob(f"{src}/gx.restart.nc.Time_*.nc"), key=tval)
    if a.t0 is not None:
        c = [f for f in cks if abs(tval(f) - a.t0) <= 0.02]
    else:
        c = [f for f in cks if tval(f) >= b["ss_start"] - 0.02]
    if not c:
        sys.exit(f"{a.tag}: no checkpoint for t0={a.t0} / ss_start={b['ss_start']}")
    ck = c[0]
    ref = re.search(r"w7x_ref_(\d+)/", b["run"]).group(1)
    base = f"{GXAI}/base-w7x_ref_{ref}/wout.nc"
    if not os.path.exists(base):
        sys.exit(f"{base} missing")
    A = ion_amp(ck)
    a.eps = a.eps_rel * A
    txt = open(f"{src}/gx.in").read()
    if "restart_with_perturb" in txt:
        sys.exit(f"{src}/gx.in already sets restart_with_perturb: check by hand")
    txt = set_key(txt, "Initialization", "gaussian_init", "false")
    txt = set_key(txt, "Initialization", "random_seed", str(a.seed))
    txt = set_key(txt, "Initialization", "init_amp", f"{a.eps:.6g}" if a.eps > 0 else "0.0")
    txt = set_key(txt, "Restart", "restart_with_perturb", "false")
    txt = set_key(txt, "Restart", "snapshot_interval", f"{a.snapshot:g}" if "." in f"{a.snapshot:g}" else f"{a.snapshot:g}.0")
    os.makedirs(W)
    open(f"{W}/gx.in", "w").write(txt)
    for f in ("eik.nc", "gx.eik.nc"):
        if os.path.exists(f"{src}/{f}"):
            shutil.copy2(f"{src}/{f}", f"{W}/{f}")
    os.symlink(base, f"{W}/wout.nc")
    shutil.copy2(ck, f"{W}/{os.path.basename(ck)}")
    open(f"{W}/BRANCH_START", "w").write(os.path.basename(ck) + "\n")
    if a.eps > 0:
        open(f"{W}/BRANCH_PERTURB", "w").write(f"eps_rel {a.eps_rel:g} A {A:.6e} init_amp {a.eps:.6g} seed {a.seed}\n")
    t0 = tval(ck)
    open(f"{W}/REASON.md", "w").write(
        f"# {W}\n\nRestart branch of the exp4 campaign (GX against GX on the exp4 build), run {a.run_id}, arm {a.arm}.\n\n"
        f"**Why this run:** {a.reason}\n\n"
        f"**Why these parameters:** a restart branch of campaign run `{b['run']}` (held-out tag {a.tag}, "
        f"{'ion' if b['tp_i'] == 3.0 else 'electron'}-driven): start = the campaign's own checkpoint `{os.path.basename(ck)}` "
        f"(t = {t0:.6f}; ss_start = {b['ss_start']:.2f}), copied here; the campaign directory is read-only. gx.in = the campaign's "
        f"file, resolution, physics and geometry unchanged, except:\n"
        f"- `gaussian_init = false`, `random_seed = {a.seed}`, `init_amp = {a.eps:.6g}` = eps_rel {a.eps_rel:g} x A, A = {A:.6e} the rms "
        f"|G(m=0, l=0)| of the ions over ky != 0 in the start checkpoint (one eps_rel for all members, so the kick is the same relative "
        f"size in ion- and electron-driven runs): with `restart_with_perturb = true` GX adds "
        f"uniform noise of width init_amp to the density moment of every (kx, ky != 0) mode (gx-ai src/moments.cu, srand(random_seed)) "
        f"on top of the restart values"
        + (f"; set only for the first segment by the branch driver (BRANCH_PERTURB), later segments restart "
           f"unperturbed.\n" if a.eps > 0 else
           "; NOT used here (eps = 0, no BRANCH_PERTURB): an unperturbed restart.\n")
        + f"- `snapshot_interval = {a.snapshot:g}` (campaign 0.25): the G-based truth path samples every 0.5 units.\n"
        f"Segments, t_max and restart_interval are set by the driver per job.\n")
    with open("config/gx/runs.csv", "a", newline="") as f:
        csv.writer(f).writerow([a.run_id, a.round, a.arm, ref, b["s"], b["z"], b["tp_i"], b["tp_e"], b["fp"], "", "restart-branch",
                                "", "", a.reason, a.commit, a.jobs, "set up", W])
    print(f"{W}: from {os.path.basename(ck)} eps {a.eps:g} seed {a.seed}")


if __name__ == "__main__":
    main()
