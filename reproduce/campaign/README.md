# GX campaign (examples)

The scripts in this directory generated and ran the 1,360 GX simulations that StellarGX is trained and evaluated on. They
are shipped as **examples** of how the campaign was made on Frontier (OLCF), not as supported tools. The equilibria, GX
inputs and outputs are not part of the repository.

| File | Role |
|---|---|
| `gen-exp4.sh` | prints the 17 `generate_vmec_eik_files.py` commands, one per W7-X equilibrium |
| `generate_vmec_eik_files.py` | writes the 80 run directories of one equilibrium: DESC flux-tube geometry (`eik.nc`) and `gx.in` |
| `job-gx-frontier.sh` | runs GX in one run directory in 50-unit segments to t = 600, resuming from the last valid checkpoint |
| `job-frontier.sh` | the campaign's allocation (184 nodes, 12 h): many `job-gx-frontier.sh` tasks, one node per run. **Not runnable as shipped**: its task runner (`parallelcmd.py`, external) is not in the release |
| `my_slurm_hook.py` | the task runner's hook: a worker starts no new task when less than 1.5 h of the allocation is left |

## Sweep

17 W7-X equilibria x 10 radial positions x 2 field-line labels x 2 density gradients x 2 temperature gradients = 1,360
runs (80 per equilibrium). The swept values are the lists at the top of `generate_vmec_eik_files.py`:

| Parameter | gx.in key | Values |
|---|---|---|
| equilibrium (VMEC reference) | `vmec_file` (`wout.nc`) | refs 3, 9, 15, 17, 18, 20, 21, 23, 27, 29, 40, 42, 43, 45, 46, 48, 172 |
| normalized toroidal flux s | `desired_normalized_toroidal_flux` | 0.042, 0.126, 0.211, 0.295, 0.379, 0.463, 0.547, 0.632, 0.716, 0.800 |
| toroidal angle of the flux-tube centre zeta0 | `zeta_center` | 0.00, 0.63 (theta0 = 0) |
| density gradient fprim, [ion, electron] | `fprim` | [0.5, 0.5], [1.0, 1.0] |
| temperature gradient tprim, [ion, electron] | `tprim` | [1.0, 3.0], [3.0, 3.0] |

Run directories are named `exp4-w7x_ref_<ref>/exp-n125-s<s>-z<zeta0>-fp<fp_i>-<fp_e>-tp<tp_i>-<tp_e>/`, e.g.
`exp4-w7x_ref_21/exp-n125-s0.042-z0.0-fp0.5-0.5-tp1.0-3.0`. `STELLARGX_GX_DATA` points at the directory holding the
`exp4-w7x_ref_*` directories.

Everything else comes from the per-equilibrium `gx.in` template (`base-w7x_ref_<ref>/gx.in`): two kinetic species (H and
electrons, physical mass ratio), beta = 5e-4, electromagnetic (`fapar = fbpar = 1`), nonlinear, 96 points along the field
line, `nx = ny = 125` (83 x 42 Fourier modes after dealiasing), 16 Hermite and 4 Laguerre moments, `dt = 0.01` (rk3, CFL
0.8), hypercollisions, density-shaped Gaussian initial noise of amplitude 1e-3. The command-line options set:

| Option (as used) | Effect on `gx.in` |
|---|---|
| `--newbdry` | `boundary = 'fix aspect'`, `geo_option = 'pyvmec'`, `geo_file = 'gx.eik.nc'` |
| `--restart_interval 50` | `[Restart] restart_interval = 50`, `save_for_restart = true` (one full checkpoint per 50-unit segment) |
| `--snapshot_interval 0.25 --snapshot_nm 4` | `[Restart] snapshot_interval = 0.25`, `snapshot_nm = 4`: the distribution function G for Hermite m = 0-3 (all Laguerre moments, both species) appended to `gx.gdist.nc` every 0.25 time units |
| `--expname exp4` | output directory prefix |

## Geometry and external tools

`generate_vmec_eik_files.py` needs, per equilibrium, a directory `base-w7x_ref_<ref>/` (give its path to the script; for
`gen-exp4.sh`, set `VMEC_BASE_DIR` to the directory that holds them) with:

- `wout.nc`: the VMEC equilibrium (W7-X configurations; not distributed here),
- `gx.in`: the GX input template described above.

For each run it loads the equilibrium with DESC (`desc.vmec.VMECIO.load`), computes the minor radius `a`, and traces a flux
tube at (s, theta0, zeta0) with `gx_geometry.create_eik_from_desc_given_length` (97 points along the line, `sigma_Bxy =
-1`, length 2 pi x 6 m x 2 in units of `a`), writing `eik.nc`. It then writes `gx.in` (the template with the swept keys and
the options above) and a `wout.nc` link. With `geo_option = 'pyvmec'`, GX itself computes its geometry file `gx.eik.nc`
from `wout.nc` at the requested s and zeta0; the DESC `eik.nc` stays in the run directory and is the geometry file read by
`stellargx.compute_moments_and_field`.

Python requirements: DESC (`desc-opt`, 0.17 was used), [gx_geometry](https://github.com/landreman/gx_geometry), numpy,
tqdm. DESC and gx_geometry are imported after argument parsing, so `--help` works without them.

GX: [GX](https://bitbucket.org/gyrokinetics/gx), built for AMD GPUs, with support for the `[Restart] snapshot_interval` /
`snapshot_nm` output (the campaign used a GX build extended with this snapshot output). `job-gx-frontier.sh` reads the
executable from `GX_EXE`.

## Running

```bash
export STELLARGX_REPO=/path/to/repo STELLARGX_GX_DATA=/path/to/campaign VMEC_BASE_DIR=/path/to/equilibria
cd "$STELLARGX_GX_DATA"
bash "$STELLARGX_REPO/reproduce/campaign/gen-exp4.sh" | bash              # 1,360 run directories (CPU)
GX_EXE=/path/to/gx sbatch "$STELLARGX_REPO/reproduce/campaign/job-gx-frontier.sh" exp4-w7x_ref_21/exp-n125-s0.042-z0.0-fp0.5-0.5-tp1.0-3.0
```

`job-gx-frontier.sh <run dir>` (defaults `--segment 50 --tmax 600`, `NP=8` GPUs, one Frontier node per run):

- runs GX up to the next multiple of 50 time units, renames the segment's `gx.out.nc`, `gx.big.nc`, `gx.gdist.nc` to
  `.Time_<t>.nc`, and restarts from `gx.restart.nc.Time_<t>.nc`, until t = 600 or until less than `TIMELEFT` seconds
  (default 3600) of the allocation remain;
- before running, moves files an interruption may have left incomplete (invalid or half-written restart files, outputs
  newer than the last valid checkpoint, an unfinished segment's outputs) to `saved/reset-<date>/`; nothing is deleted;
- stops with status 3 when `HeatFlux_st` has NaN/Inf (`--reset --force <t>` rolls back to a checkpoint, `--no-nancheck`
  skips the check); `--help` lists all options;
- holds a lock file `<run dir>.lock`, so two jobs never run the same directory;
- uses the node-local NVMe (`/mnt/bb/$USER`, `#SBATCH -C nvme`) when present; requires `ts` (moreutils) and, for the
  checks, netCDF4 (or h5py) and `ncdump`.

The campaign ran these tasks inside large allocations (`job-frontier.sh`: 184 nodes, 12 h; up to 480 nodes per job),
one node per run, from a task list of 1,360 lines `./job-gx-frontier.sh exp4-w7x_ref_<ref>/<run dir>`.

### External task runner

`job-frontier.sh` calls `parallelcmd.py`, a SQLite-backed parallel command executor that is not part of this repository
(and not distributed with it). What the job needs from such a runner:

- a task database (here a SQLite file named by `PARDB`, default `pardb`) filled once with the 1,360 commands above, which
  records each task's start time, host, run time and exit status, so that a task is handed to one worker only and failed or
  unfinished tasks can be reset and handed out again by a later job;
- `exec -j <workers>`: run tasks concurrently, nodes x 8 / `NP` workers (one worker per node for `NP=8`), each task started
  as `NP=<n> <command>` (`--prefix`) in the job's allocation (`job-gx-frontier.sh` then `srun`s GX on one node);
- `--wait 300`: a worker with no task left polls for 300 s before it exits;
- `--hook my_slurm_hook.py`: `on_before_task(taskid, cmd)` is called before each task; returning `False` stops the worker.
  The hook here stops starting tasks when less than 1.5 h of the allocation remains (a 50-unit segment takes about an hour).

Any runner with these properties works (for example a shell loop over a task list with a lock per run directory, which
`job-gx-frontier.sh` already takes): an interrupted task resumes from its last checkpoint when it is started again.

## Outcome and checks

All 1,360 runs reached t = 600: 12 segments of 50 units, 2,400 G snapshots per run (85.7 MB each in float32). 426 runs
were interrupted at least once and resumed automatically; two half-written checkpoints were rolled back with
`--reset --force`. A run took a median 12.7 node-hours (5% / 95%: 10.2 / 15.4), about 63 min per 50-unit segment.

Post-processing in this repository:

- `python -m reproduce.pipeline.check_segments exp4-w7x_ref_* --csv exp4-segments.csv`: per-run integrity (all segments,
  snapshot spacing, no NaN or time gaps, no leftover partial files);
- `python -m reproduce.pipeline.gdist_derived <run dir>`: recomputes fluxes, Phi2 and spectra from the snapshots and checks
  them against `gx.out` (agreement ~1e-5);
- `python -m reproduce.pipeline.analyze_stages --glob 'exp4-w7x_ref_*/exp-*' --prefix exp4`: stage boundaries and run classes,
  `exp4-stages.csv` (read through `reproduce.paths.stages_csv()`).
