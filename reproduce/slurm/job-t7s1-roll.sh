#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH -J hc-t7s1
#SBATCH -o logs/eval/t7s1-roll-%j.out
#SBATCH -e logs/eval/t7s1-roll-%j.out
#SBATCH -N 8
#SBATCH -t 1:30:00
# Example (Frontier, SLURM; site-specific, not a supported tool). See reproduce/slurm/README.md. Submit from STELLARGX_WORK.
# tab:budget, seeds 1 and 2: the second (and, with MODEL / OUTROOT overridden, third) all-stage training seed
# (ae3-d512-s5L5n-s1, epoch 59) rolled on the tab:budget checkpoints with the first seed's exact protocol:
# roll_unit.sh (= job-s4l-roll.sh, arm d512-ae3; 8 members, seed 0, --xi-rho 0, the AE's own frozen decoder,
# geometry-estimated levels level-head/fit1/levels-set{4,2}-geo.npz, same presets / start times / steps / truths), only MODEL differs.
# Units config/review/t7-seed1-units.txt = the level-head unit lists units-geo-s4.txt then units-geo-s2.txt, restricted to the 186
# independent runs of figdata/checkpoint-cases.csv (minus heldout-h1 / heldout-h3). One lane per node; claims as job-pflux-roll.sh.
# Out long_rollout/hc-t7s1/d512-ae3s1/<tag>-ep59-aedecm8f-s<set> (w0_m0..7.npz, the level-head layout).
# MODEL / OUTROOT / U overridable (seed 2: MODEL=lat:latent_step/ae3-d512-s5L5n-s2:ep59.pt OUTROOT=long_rollout/hc-t7s2/d512-ae3s2;
# the seed-0 reproduction check uses the first seed's MODEL and a separate OUTROOT).
: "${STELLARGX_REPO:?set to the repository root}"
cd "${STELLARGX_WORK:?set to the work directory}" || exit 1
source "${STELLARGX_ENV:?set to a script that loads modules and activates python}" > /dev/null 2>&1
export MIOPEN_USER_DB_PATH=/tmp/miopen_db MIOPEN_CUSTOM_CACHE_DIR=/tmp/miopen_cache PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
export PYTHONPATH=$STELLARGX_REPO:$PYTHONPATH
BUDGET=${BUDGET:-4500}
U=${U:-config/review/t7-seed1-units.txt}
MODEL=${MODEL:-lat:latent_step/ae3-d512-s5L5n-s1:ep59.pt}
AE=${AE_RUN:-logs/gx-vit/exp-aes2-XLdec-d512-5880262}
D=${OUTROOT:-long_rollout/hc-t7s1/d512-ae3s1}
mkdir -p $D
claim() {  # $1 = out dir; 0 if this job now owns it
  local c=$1.claim o
  if mkdir $c 2>/dev/null; then echo $SLURM_JOB_ID > $c/job; return 0; fi
  o=$(cat $c/job 2>/dev/null)
  [ "$o" == "$SLURM_JOB_ID" ] && return 1
  [ -n "$o" ] && squeue -h -j $o -o %T 2>/dev/null | grep -q . && return 1
  mv $c $c.stale-$SLURM_JOB_ID-$$ 2>/dev/null && mkdir $c 2>/dev/null && { echo $SLURM_JOB_ID > $c/job; return 0; }
  return 1
}
lane() {
  while read -r VAR LEV SET TAG PRESET ST STEPS TRUTH; do
    [ $SECONDS -gt $BUDGET ] && { echo "$(date +%T) lane $1: budget reached"; break; }
    OUT=$D/$TAG-ep59-aedecm8f-s$SET
    [ "$(ls $OUT/w0_m*.npz 2>/dev/null | wc -l)" -eq 8 ] && continue
    claim $OUT || continue
    [ "$(ls $OUT/w0_m*.npz 2>/dev/null | wc -l)" -eq 8 ] && continue
    rm -rf $OUT; mkdir -p $OUT
    t0=$SECONDS
    srun -N1 -n8 -c7 --gpus-per-task=1 --gpu-bind=closest --exact \
      bash -c "mkdir -p /tmp/miopen_db /tmp/miopen_cache; python -u -m stellargx.long_rollout roll --preset $PRESET --model $MODEL --out $OUT \
        --steps $STEPS --snap-every 100000 --workers 5 --ae $AE --dec frozen --members 8 --seed 0 --xi-rho 0 --start-times $ST --min-start-frame 1 \
        --ls-center $LEV --ls-truth $TRUTH/truth.npz --blowup-ref $TRUTH/truth.npz" < /dev/null > $OUT.log 2>&1
    echo "$(date +%T) lane $1 s$SET $TAG: $(ls $OUT/w0_m*.npz 2>/dev/null | wc -l) of 8 member files in $((SECONDS - t0)) s"
  done < $U
}
for k in $(seq 1 ${SLURM_NNODES:-1}); do lane $k & sleep 3; done
wait
echo "job end at $SECONDS s; done $(for d in $D/*-aedecm8f-s*; do [ -d $d ] && [ "$(ls $d/w0_m*.npz 2>/dev/null | wc -l)" -eq 8 ] && echo x; done | wc -l) of $(wc -l < $U)"
