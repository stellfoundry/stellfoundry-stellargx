# StellarGX

StellarGX is a generative surrogate of kinetic-electron gyrokinetic turbulence for stellarators. It learns from
[GX](https://bitbucket.org/gyrokinetics/gx) simulations, encodes each GX snapshot of the ion and electron distribution
functions with a vision-transformer autoencoder, reduces the latent vector with PCA, and advances the reduced state with
a stochastic stepper. Ensembles of rollouts give heat-flux trajectories whose means, fluctuation amplitudes, and
correlation times are compared with GX.

This repository contains the source code for training and evaluating StellarGX, as described in the PASC '27 paper
*StellarGX: Surrogate Modeling of Kinetic-Electron Gyrokinetic Turbulence for Stellarators*.

StellarGX is part of the [StellFoundry](https://stellfoundry.pppl.gov) project, a DOE SciDAC collaboration.

> **Status: pre-release.** The code is being prepared for its open-source release.

## What is and is not included

Included:

- ViT autoencoder for GX distribution functions (`stellargx/gx_vit.py`), training data module, and the distributed
  in-memory data loader (`stellargx/distdataset.py`)
- deterministic and generative decoders (`stellargx/stoch_decoder.py`, `stellargx/flow_decoder.py`)
- PCA latent state and stochastic stepper (`stellargx/latent_state.py`, `stellargx/latent_models.py`,
  `stellargx/latent_step.py`), including the short-window scores and long-rollout statistics losses
  (`stellargx/stat_losses.py`)
- rollouts and heat-flux diagnostics (`stellargx/long_rollout.py`, `stellargx/gx_layout.py`,
  `stellargx/compute_moments_and_field.py`, `stellargx/physics_scores.py`)
- evaluation: mean heat flux, fluctuation amplitude and correlation time, block test, and the persistence and
  geometry baselines (`stellargx/eval/`)
- the analysis, figure and pipeline scripts behind the paper's numbers, the experiment configuration, and the Frontier
  launchers and GX campaign scripts as examples (`reproduce/`; see [reproduce/README.md](reproduce/README.md) and
  [reproduce/NUMBERS.md](reproduce/NUMBERS.md))

Not included:

- trained model weights, simulation data, result tables, or other binary files
- GX, DESC and VMEC (the campaign scripts in `reproduce/campaign/` call them)
- HNODE (see below)

## External dependencies

**HNODE is external and is not part of this repository.** The HNODE propagator and the HNODE baseline compared in
the paper use the hybrid neural ODE code of its authors, which is distributed separately under its own terms. This
repository does not contain, vendor, or license HNODE. To enable the HNODE components, obtain HNODE from its authors
and point `HNODE_SRC` at the checkout:

```bash
export HNODE_SRC=/path/to/hnode
```

Without `HNODE_SRC`, every other part of StellarGX works; building an HNODE component raises `ImportError`.

Other dependencies:

| Package | Use | Required |
|---|---|---|
| PyTorch, Lightning | models and training | yes |
| NumPy, PyYAML, xarray, netCDF4, natsort, tqdm, pandas | data handling | yes |
| scikit-learn | geometry baseline (gradient-boosted regressor) | for evaluation |
| matplotlib | diagnostic plots | for rollouts |
| mpi4py, [DDStore](https://github.com/ORNL/DDStore) (`pyddstore`) | distributed in-memory data loading | for multi-node training |
| GPTL (`gptl4py`) | optional timers | no |

## Installation

```bash
git clone git@github.com:stellfoundry/stellfoundry-stellargx.git
cd stellfoundry-stellargx
pip install -e .            # core
pip install -e ".[eval,dist,test]"   # evaluation, distributed loading, tests
```

## Quick check

The tests use small synthetic tensors with the GX snapshot layout and run on a CPU in seconds:

```bash
pytest -q tests
```

## Usage

The pipeline runs as modules, from a work directory that holds `config/` (set one up with
`python -m reproduce.init_work`, see [reproduce/README.md](reproduce/README.md)). The main steps, in order:

```bash
python -m stellargx.gx_vit fit -c config/config.yaml --model config/<model>.yaml --data config/<data>.yaml   # autoencoder (multi-node: reproduce/slurm/job-frontier.sh)
srun -n 8 python -m stellargx.latent_probe encode --ckpt-dir logs/gx-vit/<run> --out latent_probe/<name>   # encode every frame
python -m stellargx.prep_one_latent --probe latent_probe/<name> ... --out latent_step/<state> --all-runs    # PCA latent state
python -m stellargx.latent_step fit --out latent_step/<stepper> ...                                         # stochastic stepper
python -m stellargx.long_rollout truth --preset config/<preset>.yaml --out long_rollout/<run>-truth         # GX reference statistics
srun -n 8 python -m stellargx.long_rollout roll --model lat:latent_step/<stepper> --ae logs/gx-vit/<run> \
    --preset config/<preset>.yaml --out long_rollout/<name>                                                 # ensemble rollouts
python -m stellargx.long_rollout score ...                                                                  # scores against GX
```

Each module's docstring lists its options. The settings used for the paper are in `reproduce/slurm/README.md`.

## Data

StellarGX reads GX output directly. Each run directory is expected to contain the distribution-function files
`gx.gdist.nc.Time_*.nc` (variable `G` with dimensions time, species, Hermite order, Laguerre order, field-line
coordinate, k_x, k_y, real/imaginary) and the diagnostics files `gx.out.nc.Time_*.nc` (heat flux per species in
`Diagnostics/HeatFlux_st`, time in `Grids/time`). A per-run table of stage boundaries (end of the initial transient,
end of linear growth, and the onset of the quasi-steady stage for each species) and per-run geometry and plasma
features select training windows and condition the models; `reproduce/pipeline/analyze_stages.py` writes the stage table
(`exp4-stages.csv`) and the data presets in `reproduce/configs/` select the runs.

## Repository layout

```
stellargx/          package: autoencoder, data loading, decoders, latent state, stepper, rollouts, diagnostics
stellargx/eval/     evaluation and baselines
reproduce/          paper reproduction: pipeline, analysis and figure scripts, configs, Frontier launchers
tests/              CPU smoke tests
```

## Citation

If you use this code, please cite the PASC '27 paper (citation details will be added on publication).

## License

MIT License; see [LICENSE](LICENSE). Copyright (c) 2026, the StellFoundry project contributors; the
contributing institutions and funding are listed in [NOTICE](NOTICE). HNODE is not covered by this license (see
"External dependencies").

## Acknowledgments

This work is supported by the U.S. Department of Energy under DE-AC02-09CH11466 (High-fidelity Digital Models for
Fusion Pilot Plant Design, StellFoundry), a project of the Scientific Discovery through Advanced Computing (SciDAC)
program. This research used resources of the Oak Ridge Leadership Computing Facility at the Oak Ridge National
Laboratory, which is supported by the Office of Science of the U.S. Department of Energy under Contract
No. DE-AC05-00OR22725.
