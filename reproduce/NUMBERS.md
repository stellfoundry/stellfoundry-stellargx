# Where each result in the paper comes from

Commands run from the repository root with `STELLARGX_WORK` and `STELLARGX_GX_DATA` set (see [README.md](README.md)).
`analysis.x` means `python -m reproduce.analysis.x`, likewise `figures.`, `pipeline.`; `stellargx.x` means
`python -m stellargx.x`. Launchers in `slurm/` are Frontier examples. "GPU" marks steps that need a GPU node.

## Data and campaign (Sec. 4.1, Table `tab:gx-campaign`, `fig:stages`, `fig:data`)

| Result | Produced by | Inputs |
|---|---|---|
| 1,360 runs, 17 equilibria, sweep and GX settings | `campaign/gen-exp4.sh`, `campaign/generate_vmec_eik_files.py`, `campaign/job-gx-frontier.sh` (GX, DESC, VMEC) | equilibria (`wout.nc`), `gx.in` templates |
| 2,400 snapshots per run, segment counts | `pipeline.check_segments` | GX output |
| Stage boundaries, run classes, stage-4 means, the 1,186 four-stage runs | `pipeline.analyze_stages` -> `exp4-stages.csv` | GX `gx.out.nc` |
| `fig:stages` (stages of one run) | `figures.gx_trace`, then `figures.fig_stages` | GX output, `exp4-stages.csv` |
| `fig:data` (data overview) | `figures.figdata` (dataset section), then `figures.fig_data_overview_col` | `exp4-stages.csv` |

## Method (Sec. 3, Tables `tab:conditioning`, `tab:gx`, `tab:protocol`)

| Result | Produced by | Inputs |
|---|---|---|
| Data presets, stage bounds, held-out rule, the 431-run subset | `pipeline.make_aes_presets` | `exp4-stages.csv` |
| Geometry normalization (12 features) | `pipeline.geo_norm` | data presets |
| Autoencoder training (70.2M parameters) | `stellargx.gx_vit` (`slurm/job-frontier.sh`; recipe in `slurm/README.md`) | presets, GX output |
| Latent encoding, PCA (99.3% variance), states | `stellargx.latent_probe`, `stellargx.prep_one_latent`; `analysis.pca_spectrum` | autoencoder |
| Stage-4 and all-stage steppers, HNODE | `stellargx.latent_step`, `stellargx.latent_hnode` (`slurm/stepper-stage4/`, `slurm/stepper-allstage/`) | states |
| Seven-reference selection errors (0.046 / 0.044 / 0.029) | `stellargx.long_rollout` rollouts, `stellargx.eval.eval_suite` | steppers, truths |
| Evaluation sets, truth presets, manifests | `pipeline.make_eval_sets`, `pipeline.make_al_truths`, `pipeline.build_st_manifests`, `pipeline.make_s4l_units` | `exp4-stages.csv`, configs |

## Decoders (Sec. 4.2, Table `tab:ae-coverage`, `fig:state`)

| Result | Produced by | Inputs |
|---|---|---|
| Decoded heat-flux errors and block-test shares | `analysis.oracle_block_test` | decoder oracle outputs (`slurm/job-d512-ho-oracle.sh`, GPU) |
| Energy shares by moment (`fig:state`) | `analysis.roll_moment_check` (GPU), `figures.fig_state_shares` | rollouts with snapshots |
| PCA truncation errors | `analysis.pca_trunc_mirror`, `analysis.pca_trunc_summary` | autoencoder, presets |
| Particle-flux sign | `analysis.pflux_oracle` (GPU), `stellargx.long_rollout --pflux`, `analysis.pflux_readout` | decoder, rollouts |
| Restart from a decoded state | `pipeline.restart_pilot_states` (GPU), `pipeline.make_branch`, `pipeline.restart_pilot_write`, `slurm/job-gx-restart-pilot.sh` (GX), `analysis.restart_pilot_readout` | decoded states, GX checkpoints |
| Table `tab:ae-coverage` | `analysis.aes_error_map` (GPU), `analysis.aes_error_map_table`, `analysis.ae_coverage_table` | autoencoders, GX output |
| Field maps (earlier version of `fig:state`) | `figures.fig_rollout_data` (GPU), `figures.gx_density_frame`, `figures.fig_state` | autoencoder, GX output |

## Mean heat flux (Sec. 4.3, Tables `tab:pop`, `tab:app-level`, `fig:rollout`)

| Result | Produced by | Inputs |
|---|---|---|
| Rollouts of the 188 held-out runs | `stellargx.long_rollout` (`slurm/job-eval-roll.sh`, `slurm/roll_unit_pop.sh`; GPU) | stepper, autoencoder, eval presets |
| Persistence, geometry regression and level rows | `stellargx.eval.geo_baselines`, `stellargx.eval.targetb_arms`, `analysis.targetb_lh` | rollouts, truths |
| Level from geometry and from a short history | `pipeline.extract_diag`, `pipeline.fit_level_head`, `pipeline.levels_set4`; rollouts with `--ls-center` / `--ls-window 25` | GX output, states |
| HNODE row | `analysis.pop_targetb_paired` | HNODE rollouts (`slurm/stepper-stage4/job-pop-roll.sh`) |
| Appendix level table | `figures.figdata_level` | level-head rollouts |
| `fig:rollout` (rollout example and parity) | `figures.parity_csv`, `figures.gx_trace`, `figures.fig_rollout2` | rollouts, scores |

## Fluctuations (Sec. 4.4-4.5, Table `tab:matched-fluct`, `fig:flux-memory`)

| Result | Produced by | Inputs |
|---|---|---|
| Fluctuation pass rates, paired bootstrap intervals | `analysis.heldout_fluctuations` (uses `stellargx.eval.fluct_persistence`) | rollouts, truths |
| Correlation times by species (`fig:flux-memory` data) | `analysis.heldout_corrtime_species`, then `figures.fig_flux_memory_species` | rollouts, truths |
| HNODE fluctuation rates | `analysis.pop_fluct_arms` | HNODE rollouts |
| Noise floor of the GX statistics | `analysis.truth_noise_floor` | truths |

## Stepper comparisons and rollout duration (Sec. 4.6)

| Result | Produced by | Inputs |
|---|---|---|
| Frozen-latent and AR baselines | `pipeline.latent_lin` (uses `pipeline.latent_var`) | states |
| Block-test survival through 500 units | `stellargx.eval.rollout_breaktime`, `stellargx.eval.pop_breaktime` | rollouts, stage bounds |

## Starting stage, cost and matched budget (Sec. 4.7, `fig:cost`, Table `tab:budget`)

| Result | Produced by | Inputs |
|---|---|---|
| Accuracy by starting stage (true and geometry level) | `analysis.s4l_population` (with `analysis.s4level_gate`, `analysis.s4l_breaktime`), `analysis.compare_rolls` | start-stage rollouts (`slurm/job-s4l-roll.sh`, `slurm/roll_unit*.sh`; GPU) |
| GX cost by stage (0.309, t ~ 190, t ~ 58) | `figures.fig_cost --recompute`, `analysis.gx_stage_cost` | `exp4-stages.csv`, segment times |
| `fig:cost` | `figures.fig_cost` | constants checked by `--recompute` |
| Table `tab:budget`: StellarGX, GX history, VAR, gradient boosting; bootstrap intervals | `analysis.checkpoint_comparison`, then `analysis.checkpoint_persistence` | rollouts, rollout wall times, `level-head/diag`, truths |
| Fine-tuning seeds and start-state ablation | `analysis.checkpoint_seed1` (rollouts: `slurm/job-t7s1-roll.sh`, `slurm/job-t7abl-roll.sh` with `--save-init` / `--init-c`) | as above |
| Spectral and zonal checks | `analysis.checkpoint_spectrum`, `analysis.checkpoint_zonal_flux` | as above |
| Reference definitions of the 18 inputs and boosting settings | `analysis.ablate_geo`, `analysis.flux_baseline18` | `level-head/diag`, states |

## Scalable training (Sec. 4.8, `fig:scaling`)

| Result | Produced by | Inputs |
|---|---|---|
| Training runs, I/O arms, scaling points, collective timers | `stellargx.gx_vit` with `AES_STEP_TIMES`, `AES_COMM_TIMES`, `AES_NO_SIGTERM_BCAST`, `AES_STEP_SPLIT`, `AES_REUSE_AFTER` (`slurm/job-aes2-io-ab.sh`) | presets, GX output |
| Run table (snapshots, preload, node-hours) | `analysis.aes_hpc_table` | training logs, `sacct` |
| `fig:scaling` | `figures.fig_scaling_row` | step-time, I/O and scaling tables transcribed from the training logs |
| All eight paper figures with the paper's settings | `figures.paper_figures` | figure inputs above |
