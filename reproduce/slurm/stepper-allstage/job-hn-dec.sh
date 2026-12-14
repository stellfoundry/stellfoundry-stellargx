#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH -J ae2-dec
#SBATCH -o job-%j.out
#SBATCH -e job-%j.out
#SBATCH -N 4
#SBATCH -t 2:00:00
# Example (Frontier, SLURM; site-specific, not a supported tool). See reproduce/slurm/README.md.
# One decoder-training link (as ../stepper-stage4/hn-dec.sh; not used by the paper's all-stage stepper) (python -m stellargx.stoch_decoder fit) of release $R, with one optional first step:
# FINALIZE="<dir> <epochs>" makes <dir>/decoder-final.pt (hn-finalize.sh) before the fit, and fails if that chain ended short
# (3b reads 3a's final decoder as --init-decoder).
# All nodes x 8 ranks, one frame per rank per step, --max-minutes 110, resumes from OUT/last.ckpt.
# (The original passed through a general decoder launcher, job-stoch-decoder.sh STAGE=fit; its fit command is inlined here.)
# Env from hn-dec.sh (--export=ALL): R, OUT, EXTRA, FINALIZE; STELLARGX_REPO, STELLARGX_WORK, STELLARGX_ENV.
: "${STELLARGX_REPO:?set to the repository root}"
cd "${STELLARGX_WORK:?set to the work directory}" || exit 1
source "${STELLARGX_ENV:?set to a script that loads modules and activates python}"
source "$STELLARGX_REPO/reproduce/slurm/release.sh" $R || exit 1
export PYTHONPATH=$STELLARGX_REPO:$PYTHONPATH
# (sbatch runs a spooled copy of this script, so the helper is found through STELLARGX_REPO, not $0)
if [ -n "$FINALIZE" ]; then bash "$STELLARGX_REPO/reproduce/slurm/stepper-allstage/hn-finalize.sh" $FINALIZE || exit 1; fi
export MIOPEN_FIND_MODE=3 MIOPEN_USER_DB_PATH=/tmp/miopen_db MIOPEN_CUSTOM_CACHE_DIR=/tmp/miopen_cache
export MASTER_ADDR=$(hostname) MASTER_PORT=$((50000 + SLURM_JOB_ID % 15000))  # per job: a stale listener on a fixed port once killed a run
mkdir -p $OUT
srun -N $SLURM_NNODES -n $((SLURM_NNODES * 8)) -c 7 --ntasks-per-node=8 --gres=gpu:8 -l \
  bash -c "mkdir -p /tmp/miopen_db /tmp/miopen_cache; python -u -m stellargx.stoch_decoder fit --ae $AE_RUN --out $OUT --max-minutes 110 $EXTRA"
