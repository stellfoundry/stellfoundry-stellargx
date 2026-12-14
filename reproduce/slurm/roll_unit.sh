#!/bin/bash
# Example (Frontier, SLURM; site-specific, not a supported tool). See reproduce/slurm/README.md.
# Level head, step 2: ONE start-stage roll of the all-stage stepper with a supplied level file.
#   roll_unit.sh <variant> <levels npz> <set> <tag> <preset> <start time> <steps> <truth dir>
# The command of job-s4l-roll.sh (arm d512-ae3: all-stage stepper ae3-d512-s5L5n, epoch 59; 8 members on 8 GPUs, seed 0, the
# AE's own decoder), with --ls-center = <levels npz> (predicted level) in place of the d512 state.
# Runs as a step of an existing allocation ($JOBID) on a free node; fed by feeder.sh / feeder2.sh.
# --snap-every 100000: no decoded snapshots are stored (3.2 GB per roll otherwise; the scoring does not read them; storage only).
# Runs in the work directory (presets and manifests are relative paths); outputs and logs go under level-head/root-<variant>/.
# Env: STELLARGX_REPO, STELLARGX_WORK, STELLARGX_ENV (required); JOBID (required); DEADLINE (HH:MM, no unit starts after it;
# the paper's allocation used 23:25); MODEL, AE_RUN (defaults: the paper's checkpoints, relative to the work directory).
: "${STELLARGX_REPO:?set to the repository root}"
JOBID=${JOBID:?set JOBID to the allocation the units run in}; DEADLINE=${DEADLINE:-23:59}
VAR=$1; LEV=$2; SET=$3; TAG=$4; PRESET=$5; ST=$6; STEPS=$7; TRUTH=$8
MODEL=${MODEL:-lat:latent_step/ae3-d512-s5L5n:ep59.pt}
AE=${AE_RUN:-logs/gx-vit/exp-aes2-XLdec-d512-5880262}
OUT=level-head/root-$VAR/long_rollout/hc-s4l/d512-ae3/$TAG-ep59-aedecm8f-s$SET
cd "${STELLARGX_WORK:?set to the work directory}" || exit 1
if [ "$(ls $OUT/w0_m*.npz 2>/dev/null | wc -l)" -eq 8 ]; then echo "skip $VAR s$SET $TAG (done)"; exit 0; fi
if [[ "$(date +%H:%M)" > "$DEADLINE" ]]; then echo "deadline $DEADLINE passed; $VAR s$SET $TAG not started"; exit 0; fi
source "${STELLARGX_ENV:?set to a script that loads modules and activates python}" > /dev/null 2>&1
export MIOPEN_USER_DB_PATH=/tmp/miopen_db MIOPEN_CUSTOM_CACHE_DIR=/tmp/miopen_cache PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
export PYTHONPATH=$STELLARGX_REPO:$PYTHONPATH
rm -rf $OUT; mkdir -p $OUT
t0=$SECONDS
srun --jobid=$JOBID --exact -N1 -n8 -c7 --gpus-per-task=1 --gpu-bind=closest \
  bash -c "mkdir -p /tmp/miopen_db /tmp/miopen_cache; python -u -m stellargx.long_rollout roll --preset $PRESET --model $MODEL --out $OUT \
    --steps $STEPS --snap-every 100000 --workers 5 --ae $AE --dec frozen --members 8 --seed 0 --xi-rho 0 --start-times $ST --min-start-frame 1 \
    --ls-center $LEV --ls-truth $TRUTH/truth.npz --blowup-ref $TRUTH/truth.npz" < /dev/null > $OUT.log 2>&1
n=$(ls $OUT/w0_m*.npz 2>/dev/null | wc -l)
# this line ("... 8 of 8 member files in N s") is the rollout wall time read by the cost analysis (fig:cost, tab:budget)
echo "$(date +%T) $VAR s$SET $TAG: $n of 8 member files in $((SECONDS - t0)) s"
