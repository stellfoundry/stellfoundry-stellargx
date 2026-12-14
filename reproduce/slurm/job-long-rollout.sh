#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH -J GX-LONG
#SBATCH -o job-%j.out
#SBATCH -e job-%j.out
#SBATCH -N 1
#SBATCH -t 1:00:00

# Example (Frontier, SLURM; site-specific, not a supported tool). See reproduce/slurm/README.md. Submit from STELLARGX_WORK.
# Long free rollouts scored by the run's own statistics (python -m stellargx.long_rollout).
#   STAGE=truth OUT=long_rollout/one-truth sbatch job-long-rollout.sh            # CPU only
#   MODEL=gx:logs/gx-vit/<EXPID> OUT=long_rollout/<name> [STEPS=1000] sbatch job-long-rollout.sh
#   MODEL=lat:latent_step/<arm>[:<ckpt.pt>] AE=logs/gx-vit/<AE run> [DEC=frozen|stoch_decoder/<arm>/decoder.pt]
#       [MEMBERS=2] [SEED=0] [XI_RHO=0] OUT=long_rollout/<name> sbatch job-long-rollout.sh
#       (latent-step model on the frozen AE's latent; MEMBERS stochastic members per start
#        window, one per rank -> files w<window>_m<member>.npz; EXTRA="--store-latent --check-latent <npz>" etc.)
#   STAGE=score OUT=long_rollout/one-score DIRS="long_rollout/a long_rollout/b" sbatch job-long-rollout.sh
# roll: one (start window, member) per GPU rank; NWIN ranks (default 4 windows x MEMBERS, at most 8 per node),
# field solves in a CPU pool of 56/NWIN - 2 workers per rank. 4 starts x 2 members x 1000 steps take ~6-8 min.
# Used by hn-gate4.sh for the seven-reference gate rolls and their scores (Sec. 4.1 selection, Sec. 4.6).
: "${STELLARGX_REPO:?set to the repository root}"
cd "${STELLARGX_WORK:?set to the work directory}" || exit 1
source "${STELLARGX_ENV:?set to a script that loads modules and activates python}"
export MIOPEN_USER_DB_PATH=/tmp/miopen_db MIOPEN_CUSTOM_CACHE_DIR=/tmp/miopen_cache
export PYTHONPATH=$STELLARGX_REPO:$PYTHONPATH
export OMP_NUM_THREADS=1  # the field-solve pool runs one numpy process per core
STAGE=${STAGE:-roll}
PRESET=${PRESET:-config/data-ONE.yaml}
case $STAGE in
truth)
    srun -N1 -n1 -c56 python -u -m stellargx.long_rollout truth --preset $PRESET --out $OUT --workers 54 ;;
score)
    mkdir -p $OUT
    srun -N1 -n1 -c8 python -u -m stellargx.long_rollout score --truth ${TRUTH:-long_rollout/one-truth} --out $OUT $DIRS ;;
*)
    MEMBERS=${MEMBERS:-1}
    LAT=""
    case $MODEL in
    lat:*)
        [ -n "$AE" ] || { echo "MODEL=lat:... needs AE=<AE run dir>"; exit 1; }
        LAT="--ae $AE --dec ${DEC:-frozen} --members $MEMBERS --seed ${SEED:-0} --xi-rho ${XI_RHO:-0}" ;;
    esac
    NW=${NWIN:-$((4 * MEMBERS))}
    if [ $NW -gt 8 ]; then echo "NWIN=$NW: at most 8 ranks (GPUs) per node; use fewer MEMBERS or windows"; exit 1; fi
    srun -N1 -n$NW -c$((56 / NW)) --ntasks-per-node=$NW --gres=gpu:$NW --gpu-bind=closest \
        bash -c "mkdir -p /tmp/miopen_db /tmp/miopen_cache; python -u -m stellargx.long_rollout roll --preset $PRESET \
            --model $MODEL --out $OUT --steps ${STEPS:-1000} --workers $((56 / NW - 2)) $LAT $EXTRA" ;;
esac
