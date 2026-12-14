# SLURM launchers (examples)

These are the Frontier (OLCF) job scripts that produced the paper's training runs, rollouts and decoder checks. They are
shipped as **examples**, not as supported tools: they record which command, protocol and resources produced each result.
Node counts, wall times, GPU binding and partition names are left as they were run. To use them on another system, adapt
the `#SBATCH` lines and the `srun` options.

## Environment

| Variable | Meaning |
|---|---|
| `STELLARGX_REPO` | repository root (put on `PYTHONPATH`, so that `python -m stellargx...` and `python -m reproduce...` resolve) |
| `STELLARGX_WORK` | work directory (see `reproduce/paths.py`); every launcher changes to it, and all inputs and outputs below are relative to it |
| `STELLARGX_ENV` | a script that loads the modules and activates the Python environment, sourced by every launcher |
| `STELLARGX_GX_DATA` | GX campaign directory, read through the data presets (`exp4-<ref>/<run>/`) |
| `AE_RUN` | autoencoder run directory; default `logs/gx-vit/exp-aes2-XLdec-d512-5880262`, the paper's d512 autoencoder (the directory is named after its training job) |
| `JOBID` | `roll_unit*.sh`, `feeder*.sh`: the existing allocation the units run in |
| `GX_EXE` | `job-gx-restart-pilot.sh`, `gx-branch-segments.sh`: the GX executable |
| `IDS` | `stepper-*/`: the file of submitted job keys and ids (default `logs/ids/stepper-stage4.ids` / `stepper-allstage.ids`); `DRY=1` prints the `sbatch` commands instead of submitting |
| `HNODE_SRC` | HNODE checkout (external), needed only to train or roll an HNODE model |

`#SBATCH -A <ACCOUNT>` is a placeholder for the project account. Submit from `$STELLARGX_WORK`, so that the relative
`#SBATCH -o` log paths land there (create `logs/eval`, `logs/pop`, `logs/gx` first).

The paper's `STELLARGX_ENV` on Frontier was equivalent to:

```bash
module load PrgEnv-gnu cpe/24.11 rocm/6.3.1 cray-hdf5-parallel cray-netcdf-hdf5parallel gsl libfabric
module unload darshan-runtime
module load python/3.10-miniforge3
eval "$(conda shell.bash hook)"
conda activate /path/to/env          # PyTorch for ROCm 6.3, Lightning, mpi4py, pyddstore, netCDF4, ...
export PATH="$CONDA_PREFIX/bin:$PATH" # keep the env's python ahead of the module's
```

All d512 rollouts run `python -m stellargx.long_rollout` (roll / truth / score). Arm definitions (model, autoencoder,
state, checkpoint tag) are read from `config/eval-launch/arms.txt`; its roll-script column is historical and ignored.
Unit lists (`UNITS=`, `config/review/*.txt`, `config/eval-launch/units-*`) come from `reproduce/configs` via `init_work.py`
or from the `reproduce.pipeline` generators named in each script.

## Launchers

Resources: N = nodes, t = wall-time limit; one Frontier node has 8 GPUs (GCDs) and 56 usable cores.

| Launcher | What it runs | Paper result | Inputs (in `STELLARGX_WORK`) | Outputs (in `STELLARGX_WORK`) | Resources |
|---|---|---|---|---|---|
| `job-frontier.sh` | autoencoder training, `stellargx.gx_vit fit` (`MODEL`, `DATA`, `EPOCHS`, `DDSTORE`, `WORKERS`, extra Lightning flags) | d512 autoencoder (Sec. 3, tab:conditioning); arms of Sec. 4.8 | `config/config.yaml`, `config/model-*.yaml`, `config/data-*.yaml`; GX snapshots | `logs/gx-vit/exp<TAG>-<job>/` (checkpoints, `config.yaml`, `train.log`) | 8 ranks per node, any N; d512 autoencoder: N 560 (4,480 GPUs) |
| `job-aes2-io-ab.sh` | I/O A/B arms (Lustre loaders vs DDStore), scaling points, collective-timer repeats; each arm is a `job-frontier.sh` run | Sec. 4.8, fig:scaling (1.10x on 20 nodes, 1.31x on 560 nodes, weak scaling 80-560 nodes, gather/reduce times) | as `job-frontier.sh` (`DATA=C3-XS2s1`, `C3-L`, `C3-XLs1`) | `logs/gx-vit/exp-aes2io-<arm>-<job>/`; step-phase medians and rates in the job log | N 20, t 1:00 by default; N 80-560 for the scaling points |
| `job-aes-errmap.sh` | autoencoder error map, `reproduce.analysis.aes_error_map`, one shard per GPU | tab:ae-coverage (table: `reproduce.analysis.aes_error_map_table`) | `AE` run dir, `config/stages/bounds-c3-all.json` | `gates/<LTAG>/errmap/rows-*.jsonl` | N 1-8 (64 shards on 8 nodes, ~75 min), t 2:00 |
| `release.sh` | sourced: exports `R`, `AE_RUN`, `GEO_NORM`, `RDIR` from `config/releases/<R>.env` | (environment for the latent-model launchers) | `config/releases/d512.env` | none | none |
| `stepper-stage4/hn-dec.sh` | flux-term decoder (stoch3) and generative decoder (pair2) chains of a release (`job-hn-dec.sh` links: `stellargx.stoch_decoder fit`) | decoders used by the decoded-flux loss and the decoder checks (Sec. 3, Sec. 4.2) | `$RDIR/st-train-dec.yaml`, `AE_RUN` | `stoch_decoder/ae2-<R>-stoch3/`, `stoch_decoder/ae2-<R>-pair2/` | links of N 4 (d512: 16), t 2:00 |
| `stepper-stage4/hn-fit.sh` | stage-4 latent-model training chains (`job-hn-fit.sh` links: `stellargx.latent_step fit`): HNODE `a0`, StochStep `ss`, `ss-stat` (+ earlier all-stage arms `s5a/s5/s5d`) | HNODE baseline and the stage-4 stepper, three seeds (Sec. 3, Sec. 4.1-4.6, tab:pop) | `latent_step/ae2-<R>-state/states.npz`, `stoch_decoder/ae2-<R>-stoch3/decoder-final.pt` | `latent_step/ae2-<R>-<arm>/` (`last.pt`, `ep<N>.pt`, `ARGS.txt`, `README.md`) | links of N 1 (1 GPU), t 2:00 (`TLIM`) |
| `stepper-stage4/hn-gate4.sh` | seven-reference stage-4 gate of one checkpoint: rolls and scores submitted as `job-long-rollout.sh` jobs | Sec. 4.1 selection (0.046 / 0.044), Sec. 4.6 strict passes, decoded-flux ablation and block test through 500 units (tables: `stellargx.eval.eval_suite`, `stellargx.eval.rollout_breaktime`) | `latent_step/<arm>/<ckpt>`, `$RDIR/s4-<ref>.yaml`, `long_rollout/<ref>-truth/` | `long_rollout/<ref>-<arm>-<tag>-<suffix>/`, `long_rollout/prob-score/<arm>/<ref>-<tag>-<suffix>/` | 14 jobs of N 1 per decoder, t 0:20 (roll) / 0:15 (score) |
| `stepper-allstage/hn-fit.sh` | all-stage latent-model training chains (`job-hn-fit.sh` links, 8 GPUs, term-parallel): mean-only arms and the all-stage stepper `s5L*` | the all-stage stepper ae3-d512-s5L5n, three seeds (Sec. 4.7, fig:cost, tab:budget) | `latent_step/ae2-<R>-state/states.npz`, `latent_step/ae3-<R>-ss-par/last.pt` | `latent_step/ae3-<R>-<arm>/` | links of N 1 (8 GPUs), t 2:00 (`TLIM`) |
| `stepper-*/hn-common.sh`, `sb.sh`, `job-hn-fit.sh`, `job-hn-dec.sh`, `hn-finalize.sh` | helpers: release paths and epoch budgets, job chains (`chain`, `chain_more`, `lastid`, `readme`), idempotent `sbatch` recording `<key> <jobid>` in `$IDS`, one training link, EMA decoder finalization | (used by the rows above) | `config/releases/<R>.env`, `config/releases/<R>/` | `$IDS` (default `logs/ids/stepper-{stage4,allstage}.ids`) | link jobs as above |
| `job-long-rollout.sh` | one rollout, truth or score job, `stellargx.long_rollout` | used by `stepper-stage4/hn-gate4.sh` | `PRESET`, `MODEL`, `AE`, truths | `OUT` | N 1 (up to 8 GPUs), t 1:00 |
| `stepper-stage4/job-oracle-stages.sh` | untouched and generative decoders on the true latents of one reference run, `stellargx.stoch_decoder oracle` | Sec. 4.2 decoder checks (0.97-1.03; 0.021 / 0.026; 0.035 and 74%; table `reproduce.analysis.oracle_block_test`) | `AE_RUN`, probe encoding, decoder, `long_rollout/st-<ref>-truth/`, `gyroswin/<ref>/physops.npz` | `stoch_decoder/ae2-d512-oracle-stages/oracle_<ref>-*.npz` | N 1 (1 GPU), t 1:00 |
| `job-al-truth.sh` | all-stage GX truth series of the held-out runs, `stellargx.long_rollout truth` | GX truths used by every held-out evaluation (Sec. 4.2-4.7, tab:budget) | `config/eval/al/need-truth.txt`, `config/truths/data-st-<tag>.yaml`; GX runs | `long_rollout/st-<tag>-truth/truth.npz` | N 4 (one CPU shard per node), t 1:55 |
| `job-d512-ho-oracle.sh` | d512 decoder on the true latents of the held-out runs, `stellargx.stoch_decoder oracle --save-frames` | Sec. 4.2 decoder check on held-out runs; input of tab:matched-fluct (`reproduce.analysis.heldout_fluctuations`) | `logs/eval/d512-ho-index.txt` (`reproduce.analysis.d512_ho_index`), encodings, truths | `stoch_decoder/hc-d512-ho/oracle_<tag>-untouched_M1_*` | N 1 (8 GPU streams), t 1:00 |
| `job-eval-roll.sh` | packed population rolls + scores of one arm and centring (`oracle`, `win<W>`, `geo`) | tab:pop / tab:app-level rows "true level" and "level, 25 units" (d512-sst); reference rolls for the HNODE comparison; 0.120 node-hours per eight 500-unit continuations (fig:cost) | `UNITS` (`config/eval-launch/units-*`), `config/eval-launch/arms.txt`, presets, truths | `long_rollout/hc/<arm>-<cent>/<tag>-<ck>-aedec/w*_m*.npz`, `long_rollout/prob-score/hc-<arm>-<cent>/...` | N 1 (8 GPUs), t 1:55 per chunk |
| `job-pop-roll.sh` | population rolls + scores of one latent model (oracle centring) | tab:pop row "HNODE", Sec. 4.6 (0.088 vs 0.047; `stellargx.eval.targetb_arms`, `reproduce.analysis.pop_targetb_paired`) | `UNITS` (`config/eval/pop/units-188.txt`), `latent_step/ae2-d512-hn-a0/last.pt`, `latent_step/ae2-d512-state/states.npz` | `long_rollout/pop/<ARM>-oracle/`, `long_rollout/prob-score/pop-<ARM>-oracle/` | N 1 (4 x MEMBERS GPUs), t 1:55 |
| `job-pflux-oracle.sh` | particle flux of the d512 decoder on the true latents, `reproduce.analysis.pflux_oracle` | Sec. 4.2 particle flux on 190 held-out runs (summary `reproduce.analysis.pflux_readout`) | `config/review/pflux-runs.txt`, encodings, presets | `stoch_decoder/hc-pflux/pflux_<tag>.npz` | N 2 (16 GPU streams), t 1:30 |
| `job-pflux-roll.sh` | d512-sst oracle population rolls redone with the particle flux recorded (`--pflux`); `ARM=d512-sst1/2` for the other seeds | Sec. 4.2 particle flux of the rollouts ("all three steppers") | `config/review/pflux-roll-units.txt`, `config/eval-launch/arms.txt`, truths | `long_rollout/hc-pflux/<arm>-oracle/<tag>-ep395-aedec/w*_m*.npz` (keys `P`, `P0`) | N 4 (one 8-GPU lane per node), t 2:00 |
| `job-gx-restart-pilot.sh` | restart GX from decoded states on heldout-h1: states (`reproduce.pipeline.restart_pilot_states`), checkpoints (`reproduce.pipeline.restart_pilot_write`), GX branches | Sec. 4.2 restart from the decoded state (readout `reproduce.analysis.restart_pilot_readout`) | `config/review/data-h1-restart.yaml`, heldout-h1 truth and checkpoints, branch dirs (`reproduce.pipeline.make_branch`) | `hc-gx/restart-pilot-states.npz`, `hc-gx/branch/restart-pilot/rp-*/` (GX output) | N 4, `-p extended`, t 3:00 |
| `gx-branch-segments.sh` | GX in one branch directory in 25-unit segments (a copy of `reproduce/campaign/job-gx-frontier.sh` that runs only under `hc-gx/branch/` and never starts from t = 0; `restart_with_perturb` only in the first segment) | GX step of the restart pilot (Sec. 4.2) | `hc-gx/branch/<name>/` (`BRANCH_START`, `gx.in`, checkpoint), `GX_EXE` | GX output in the branch directory | 1 node per run, inside `job-gx-restart-pilot.sh` |
| `job-s4l-roll.sh` | start-stage rolls with true levels (8 members, one start) | Sec. 4.7 (all-stage vs stage-4 stepper from saturation starts: 66% vs 29%; `reproduce.analysis.s4l_population`) | `UNITS` (`config/eval-launch/units-s4l`, `reproduce.pipeline.make_s4l_units`), arms, truths | `long_rollout/hc-s4l/<arm>/<tag>-<ck>-aedecm8f-s<set>/w0_m*.npz` | N 1 (8 GPUs), t 1:10 |
| `roll_unit.sh` | one start-stage roll of the all-stage stepper with predicted (geometry) levels, as a step of an existing allocation | fig:cost and tab:budget seed 0 (StellarGX column), Sec. 4.7 geometry-level starts (0.089); its "N s" log lines are the rollout wall times of the cost analysis | `level-head/fit1/levels-set{4,2}-geo.npz`, presets, truths | `level-head/root-<variant>/long_rollout/hc-s4l/d512-ae3/<tag>-ep59-aedecm8f-s<set>/` | 1 node (8 GPUs) of the allocation per unit |
| `roll_unit_pop.sh` | one stage-4 population roll of the d512-sst stepper with a supplied level file | tab:pop / tab:app-level row "level from geometry" (`reproduce.analysis.targetb_lh`) | level npz, presets, truths | `level-head/root-<variant>/long_rollout/hc/d512-sst-lh/<tag>-ep395-aedec/` | 1 node of the allocation per unit |
| `feeder.sh`, `feeder2.sh` | start `roll_unit.sh` (or `UNIT=`) units while the allocation `JOBID` has more than `MARGIN` free nodes | drivers of the two rows above | unit list (one argument line per unit) | logs of the units | inside an existing allocation (184 nodes in the paper) |
| `job-t7s1-roll.sh` | `roll_unit.sh` protocol with the second / third all-stage seed (`MODEL`, `OUTROOT`) | tab:budget seeds 1 and 2 (`reproduce.analysis.checkpoint_seed1`) | `config/review/t7-seed1-units.txt`, `latent_step/ae3-d512-s5L5n-s{1,2}:ep59.pt` | `long_rollout/hc-t7s1/d512-ae3s1/`, `long_rollout/hc-t7s2/d512-ae3s2/` | N 8 (one 8-GPU lane per node), t 1:30 |
| `job-t7abl-roll.sh` | initial-state ablation: `ARM=init` (`--save-init`), then `shuffle` (`--init-c file:<donor>`) and `mean` (`--init-c mean`) | tab:budget discussion, "another run's state" / "training-mean state" | `config/review/t7abl-units-s4.txt`, `config/review/t7abl-donors.csv` | `long_rollout/hc-t7abl/{init,shuffle,mean}/` | N 8, t 1:30 |

## Two training-launcher generations

The paper's latent models were trained by two generations of the same launcher set, kept apart because their defaults
differ (output prefix, ids file, link length rule, GPU use):

- `stepper-stage4/` (prefix `ae2`): decoders, HNODE baseline and the stage-4 stepper; one GPU per link by default
  (`NGPU=8 FIT_EXTRA="--batch 4"` opts into DDP); `TLIM=<min>` gives links of TLIM minutes with `--max-minutes TLIM - 6`.
- `stepper-allstage/` (prefix `ae3`, reading the stage-4 generation's state and decoders): mean-only and all-stage arms;
  `NGPU=8` runs term-parallel at global batch sizes; `TLIM=<min>` gives `--max-minutes TLIM - 10`; `SEED`, `ARM_SUF`.

Both read `config/releases/<R>.env` and `config/releases/<R>/` (`RUNS-train.txt`, `st-train-dec.yaml`, `s4-<ref>.yaml`,
`st-<ref>.yaml`, shipped in `reproduce/configs/releases/`), submit through `sb.sh` into `$IDS`, and run from the login node:
`bash reproduce/slurm/stepper-stage4/hn-fit.sh <R> <arm>`. Changes against the original scripts: paths come from
`STELLARGX_WORK` / `STELLARGX_REPO`; the release presets are read from the shipped configuration instead of being generated
when missing; the decoder link calls `python -m stellargx.stoch_decoder fit` directly (the original went through a
general decoder launcher with the same command).

## Scripts still not in the release

| Launcher | Missing script | Role |
|---|---|---|
| `job-d512-ho-oracle.sh` | `decoder_texture.py`, `d512_ho_blocktest.py` | decoder-texture diagnostic and a block-test summary of the held-out oracles; no paper number depends on them. Calls kept, commented out |
| `stepper-stage4/hn-common.sh` | `make_release_presets.py` | generated `config/releases/<R>/` when missing; the d512 presets ship instead |
| `reproduce/campaign/job-frontier.sh` | `parallelcmd.py` (external task runner) | see `reproduce/campaign/README.md` |

## Reproducing the paper's checkpoints

Each arm's `ARGS.txt` records the `latent_step fit` arguments (all runs: `python -m stellargx.latent_step fit --out <arm>
--data latent_step/ae2-d512-state --phys-ae $AE_RUN <args>`, release d512, BUDGET 2.6, so EA0 = 156). The settings below
reproduce the arguments of the paper's checkpoints exactly (checked with `DRY=1` against the original `ARGS.txt`; the
description after the arguments is worded differently). `TLIM` only sets the link length and `--max-minutes`.

| Checkpoint (paper use) | Command (from `STELLARGX_WORK`'s login shell) |
|---|---|
| `ae2-d512-hn-a0` (HNODE baseline; tab:pop, Sec. 4.6; ep154 / `last.pt`) | `TLIM=120 bash reproduce/slurm/stepper-stage4/hn-fit.sh d512 a0` (needs `HNODE_SRC`) |
| `ae2-d512-ss` (stage-4 stepper base, 156 epochs) | `TLIM=117 bash reproduce/slurm/stepper-stage4/hn-fit.sh d512 ss` |
| `ae2-d512-ss-stat-xtq3-s<k>`, k = 0, 1, 2 (stage-4 stepper, three seeds; `last.pt` = epoch 395) | `SS_FROM=ss ARM_SUF=-xtq3-s<k> FIT_EXTRA="--phys-xi-traj --stat-q 3 --seed <k>" bash reproduce/slurm/stepper-stage4/hn-fit.sh d512 ss-stat` |
| `ae3-d512-s5L5n` (all-stage stepper, seed 0; `ep59.pt`) | `ln -s ae2-d512-ss-stat-xtq3-s0 latent_step/ae3-d512-ss-par`, then `NGPU=8 TLIM=80 S5_FROM=ss-par:last.pt bash reproduce/slurm/stepper-allstage/hn-fit.sh d512 s5L5n` |
| `ae3-d512-s5L5n-s1`, `-s2` (seeds 1, 2; tab:budget) | `NGPU=8 TLIM=35 S5_FROM=ss-par:last.pt SEED=<k> ARM_SUF=-s<k> bash reproduce/slurm/stepper-allstage/hn-fit.sh d512 s5L5n` |

The decoders they need (`stoch_decoder/ae2-d512-stoch3/decoder-final.pt` for `--phys-dec`, and the generative decoder of the
gate rolls) come from `stepper-stage4/hn-dec.sh d512`; the state `latent_step/ae2-d512-state` from the encoding and PCA steps
of the main pipeline. Every link resumes from `last.pt`; a chain that ended short is extended with `MORE_LINKS=<n>`.

The d512 autoencoder (`logs/gx-vit/exp-aes2-XLdec-d512-5880262`) was the last of a chain of `job-frontier.sh` runs on
560 nodes with `DATA=C3-XLs1 DDSTORE=true WORKERS=2 --model.bottleneck_dim=512`: encoder and decoder with `MODEL=aes2w`,
then the decoder retrained with `MODEL=aes2dec` for 8 epochs, initialized from the previous run
(`--model.init_encoder_decoder_from=<run>/checkpoints/last.ckpt`). Each run directory's `config.yaml` holds its full
configuration.
