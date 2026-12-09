# StellarGX

StellarGX is a generative surrogate of kinetic-electron gyrokinetic turbulence for stellarators. It learns from
[GX](https://bitbucket.org/gyrokinetics/gx) simulations, encodes each GX snapshot of the ion and electron distribution
functions with a vision-transformer autoencoder, reduces the latent vector with PCA, and advances the reduced state with
a stochastic stepper. Ensembles of rollouts give heat-flux trajectories whose means, fluctuation amplitudes, and
correlation times are compared with GX.

This repository contains the source code for training and evaluating StellarGX, as described in the PASC '27 paper
*StellarGX: Surrogate Modeling of Kinetic-Electron Gyrokinetic Turbulence for Stellarators*.

> **Status: pre-release.** The code is being prepared for an open-source release and is not public yet. The license
> will be added after institutional release approval. Interfaces will change while the code is cleaned up.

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

Not included:

- trained model weights, simulation data, or other binary files
- GX itself, and the scripts that generate GX inputs (equilibria, flux-tube geometry, run campaigns)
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

## Data

StellarGX reads GX output directly. Each run directory is expected to contain the distribution-function files
`gx.gdist.nc.Time_*.nc` (variable `G` with dimensions time, species, Hermite order, Laguerre order, field-line
coordinate, k_x, k_y, real/imaginary) and the diagnostics files `gx.out.nc.Time_*.nc` (heat flux per species in
`Diagnostics/HeatFlux_st`, time in `Grids/time`). A per-run table of stage boundaries (end of the initial transient,
end of linear growth, and the onset of the quasi-steady stage for each species) and per-run geometry and plasma
features select training windows and condition the models. A full description of the expected formats will be added
under `docs/`.

## Repository layout

```
stellargx/          package: autoencoder, data loading, decoders, latent state, stepper, rollouts, diagnostics
stellargx/eval/     evaluation and baselines
tests/              CPU smoke tests
```

## Citation

If you use this code, please cite the PASC '27 paper (citation details will be added on publication).
