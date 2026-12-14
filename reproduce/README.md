# Reproducing the paper's results

This directory holds the analysis, figure and pipeline scripts behind the numbers, tables and figures of the PASC '27
paper, plus the configuration of the experiments and the Frontier launchers used to run them.
[NUMBERS.md](NUMBERS.md) maps each result in the paper to the commands that produce it.

No data ship with the repository: no GX output, trained weights, rollouts or result tables. The scripts regenerate the
results from GX simulation output, through the same chain the paper used.

## Layout

| Directory | Contents |
|---|---|
| `pipeline/` | Producers of analysis inputs: stage boundaries, per-run diagnostics, level fits, presets, geometry normalization, evaluation sets, linear baselines, restart-pilot inputs |
| `analysis/` | Scripts that compute the published numbers (decoder tests, mean-flux and fluctuation tables, start-stage and matched-budget comparisons, autoencoder error maps, run tables) |
| `figures/` | Figure scripts and their data extractors; `figures.paper_figures` draws all eight paper figures |
| `configs/` | Experiment configuration: data presets, run lists and splits, stage bounds, evaluation sets, unit lists, arm definitions |
| `slurm/` | Frontier SLURM launchers, as examples (see [slurm/README.md](slurm/README.md)) |
| `campaign/` | GX campaign generation and runs, as examples (see [campaign/README.md](campaign/README.md)) |
| `paths.py` | The two locations every script uses |
| `init_work.py` | Sets up a work directory from `configs/` |

## Setup

```bash
pip install -e ".[eval,dist]"
export STELLARGX_GX_DATA=/path/to/gx-campaign   # exp4-<reference>/<run>/ GX run directories
export STELLARGX_WORK=/path/to/work             # all outputs; scripts run with this as working directory
python -m reproduce.init_work                   # copies configs/ to $STELLARGX_WORK/config with the paths filled in
```

`STELLARGX_GX_DATA` holds the GX run directories (`gx.in`, `eik.nc`, `gx.out.nc.Time_*.nc`,
`gx.gdist.nc.Time_*.nc`) and `exp4-stages.csv` from `pipeline.analyze_stages`. `STELLARGX_WORK` receives every
output, in the layout the experiments used:

```
config/         experiment configuration          logs/gx-vit/    autoencoder training runs
latent_probe/   encoded latent series             latent_step/    PCA states and stepper checkpoints
long_rollout/   GX truths and rollouts            stoch_decoder/  decoder outputs
logs/eval/      score tables                      docs/           result tables written by analysis scripts
level-head/     per-run diagnostics, level fits and the level-head rollouts
figdata/        figure inputs                     fig/            figures
```

## Running

All scripts run from the repository root as modules, for example

```bash
python -m reproduce.pipeline.analyze_stages
python -m reproduce.analysis.checkpoint_comparison
python -m reproduce.figures.paper_figures
python -m stellargx.long_rollout roll --model lat:latent_step/<stepper> --ae logs/gx-vit/<autoencoder> ...
```

Each script's docstring gives its inputs, outputs and the command used for the paper. Rollouts use
`stellargx.long_rollout`; its options `--ls-center`, `--ls-window`, `--save-init`, `--init-c` and `--pflux` cover the
level estimates, the start-state ablation and the particle-flux readout. The training, rollout, decoder and error-map
steps need GPU nodes; the analysis and figure scripts run on a CPU.

## Verification

Before release, each script in this directory was run from the release tree against the outputs of the original
experiments, and its outputs were compared with the stored originals:

- All eight paper figures are pixel-identical to the published PDFs.
- The analysis scripts behind the mean-flux, fluctuation, start-stage and matched-budget tables reproduce their stored
  outputs byte for byte, including the bootstrap intervals.
- Pipeline producers reproduce their stored outputs exactly; those that read all 1,360 runs were checked on subsets.
- Steps that need a GPU or GX (rollouts, decoder passes, error maps, the restart pilot's GX step) were not rerun; the
  rollout code path is the release `stellargx.long_rollout`.

A few output files contain text that differs from the stored originals only in provenance lines (script names and
paths); no number differs.
