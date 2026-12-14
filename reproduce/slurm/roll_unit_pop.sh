#!/bin/bash
# Example (Frontier, SLURM; site-specific, not a supported tool). See reproduce/slurm/README.md.
# Level head, step 2b: ONE stage-4 population roll of the paper's stepper with a supplied level file.
#   roll_unit_pop.sh <variant> <levels npz> <tag> <preset> <truth dir>
# The roll command of job-eval-roll.sh, arm d512-sst (stage-4 stochastic stepper ae2-d512-ss-stat-xtq3-s0, last.pt = epoch 395),
# centring "geo" (tab:pop row "level from geometry": 4 windows x 2 members x 1000 steps, seed 0, the AE's own decoder, --ls-center
# without --ls-truth so a run missing from the level file fails), with --ls-center = <levels npz> in place of geo-gbm.npz.
# --snap-every 100000: no decoded snapshots are stored (storage only). Target B is computed from the member files
# (python -m reproduce.analysis.targetb_lh).
# Runs as a step of an existing allocation ($JOBID), in the work directory (relative presets); outputs under level-head/root-<variant>/.
# Env: STELLARGX_REPO, STELLARGX_WORK, STELLARGX_ENV (required); JOBID (required); DEADLINE (HH:MM); MODEL, AE_RUN (defaults: the
# paper's checkpoints, relative to the work directory).
: "${STELLARGX_REPO:?set to the repository root}"
JOBID=${JOBID:?set JOBID to the allocation the units run in}; DEADLINE=${DEADLINE:-23:59}
VAR=$1; LEV=$2; TAG=$3; PRESET=$4; TRUTH=$5
MODEL=${MODEL:-lat:latent_step/ae2-d512-ss-stat-xtq3-s0:last.pt}
AE=${AE_RUN:-logs/gx-vit/exp-aes2-XLdec-d512-5880262}
OUT=level-head/root-$VAR/long_rollout/hc/d512-sst-lh/$TAG-ep395-aedec
cd "${STELLARGX_WORK:?set to the work directory}" || exit 1
if [ "$(ls $OUT/w*_m*.npz 2>/dev/null | wc -l)" -eq 8 ]; then echo "skip $VAR pop $TAG (done)"; exit 0; fi
if [[ "$(date +%H:%M)" > "$DEADLINE" ]]; then echo "deadline $DEADLINE passed; $VAR pop $TAG not started"; exit 0; fi
source "${STELLARGX_ENV:?set to a script that loads modules and activates python}" > /dev/null 2>&1
export MIOPEN_USER_DB_PATH=/tmp/miopen_db MIOPEN_CUSTOM_CACHE_DIR=/tmp/miopen_cache PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
export PYTHONPATH=$STELLARGX_REPO:$PYTHONPATH
rm -rf $OUT; mkdir -p $OUT
t0=$SECONDS
srun --jobid=$JOBID --exact -N1 -n8 -c7 --gpus-per-task=1 --gpu-bind=closest \
  bash -c "mkdir -p /tmp/miopen_db /tmp/miopen_cache; python -u -m stellargx.long_rollout roll --preset $PRESET --model $MODEL --out $OUT \
    --steps 1000 --snap-every 100000 --workers 5 --ae $AE --dec frozen --members 2 --seed 0 --xi-rho 0 --ls-center $LEV" < /dev/null > $OUT.log 2>&1
n=$(ls $OUT/w*_m*.npz 2>/dev/null | wc -l)
echo "$(date +%T) $VAR pop $TAG: $n of 8 member files in $((SECONDS - t0)) s"
