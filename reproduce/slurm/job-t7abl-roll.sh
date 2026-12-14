#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH -J hc-t7abl
#SBATCH -o logs/eval/t7abl-%j.out
#SBATCH -e logs/eval/t7abl-%j.out
#SBATCH -N 8
#SBATCH -t 1:30:00
# Example (Frontier, SLURM; site-specific, not a supported tool). See reproduce/slurm/README.md. Submit from STELLARGX_WORK.
# Initial-state ablation of tab:budget at stage-4 onset (Sec. 4.7, "another run's state" / "training-mean state"), seed 0
# (ae3-d512-s5L5n, epoch 59), 186 runs (config/review/t7abl-units-s4.txt = the set-4 lines of t7-seed1-units.txt).
# Command = job-t7s1-roll.sh's (= roll_unit.sh) with one extra flag of python -m stellargx.long_rollout:
#   ARM=init     --save-init long_rollout/hc-t7abl/init/<tag>-s4.npz (encode the two start frames, save c; no roll; 8 one-GPU lanes per node)
#   ARM=shuffle  --init-c file:<donor's init npz>   (donor: config/review/t7abl-donors.csv, within-regime fixed-seed derangement)
#   ARM=mean     --init-c mean                      (c = 0, the training mean)
# l_t, geometry, predicted level, seeds, members, steps, decoder: the run's own, as the seed-0 rolls. Out long_rollout/hc-t7abl/<arm>/.
: "${STELLARGX_REPO:?set to the repository root}"
cd "${STELLARGX_WORK:?set to the work directory}" || exit 1
source "${STELLARGX_ENV:?set to a script that loads modules and activates python}" > /dev/null 2>&1
export MIOPEN_USER_DB_PATH=/tmp/miopen_db MIOPEN_CUSTOM_CACHE_DIR=/tmp/miopen_cache PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
export PYTHONPATH=$STELLARGX_REPO:$PYTHONPATH
ARM=${ARM:?ARM=init|shuffle|mean}
BUDGET=${BUDGET:-4500}
U=${U:-config/review/t7abl-units-s4.txt}
MODEL=${MODEL:-lat:latent_step/ae3-d512-s5L5n:ep59.pt}
AE=${AE_RUN:-logs/gx-vit/exp-aes2-XLdec-d512-5880262}
PY="-m stellargx.long_rollout"
I=long_rollout/hc-t7abl/init
D=long_rollout/hc-t7abl/$ARM
mkdir -p $D $I
claim() {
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
    COMMON="--preset $PRESET --model $MODEL --steps $STEPS --snap-every 100000 --workers 5 --ae $AE --dec frozen --members 8 --seed 0 --xi-rho 0 \
      --start-times $ST --min-start-frame 1 --ls-center $LEV --ls-truth $TRUTH/truth.npz --blowup-ref $TRUTH/truth.npz"
    if [ $ARM == init ]; then
      F=$I/$TAG-s$SET.npz
      [ -f $F ] && continue
      claim $F || continue
      [ -f $F ] && continue
      srun -N1 -n1 -c7 --gpus-per-task=1 --exact bash -c "mkdir -p /tmp/miopen_db /tmp/miopen_cache; python -u $PY roll $COMMON --out $D/$TAG-s$SET --save-init $F" \
        < /dev/null > $F.log 2>&1
      echo "$(date +%T) lane $1 init $TAG: $([ -f $F ] && echo ok || echo MISSING)"
      continue
    fi
    if [ $ARM == shuffle ]; then
      DON=$(awk -F, -v t=$TAG '$1 == t {print $3}' config/review/t7abl-donors.csv)
      [ -f $I/$DON-s$SET.npz ] || { echo "$(date +%T) lane $1 $TAG: donor $DON init missing; skipped"; continue; }
      INIT="file:$I/$DON-s$SET.npz"
    else
      INIT=mean
    fi
    OUT=$D/$TAG-ep59-aedecm8f-s$SET
    [ "$(ls $OUT/w0_m*.npz 2>/dev/null | wc -l)" -eq 8 ] && continue
    claim $OUT || continue
    [ "$(ls $OUT/w0_m*.npz 2>/dev/null | wc -l)" -eq 8 ] && continue
    rm -rf $OUT; mkdir -p $OUT
    t0=$SECONDS
    srun -N1 -n8 -c7 --gpus-per-task=1 --gpu-bind=closest --exact \
      bash -c "mkdir -p /tmp/miopen_db /tmp/miopen_cache; python -u $PY roll $COMMON --out $OUT --init-c $INIT" < /dev/null > $OUT.log 2>&1
    echo "$(date +%T) lane $1 $ARM $TAG: $(ls $OUT/w0_m*.npz 2>/dev/null | wc -l) of 8 member files in $((SECONDS - t0)) s"
  done < $U
}
NL=${SLURM_NNODES:-1}; [ $ARM == init ] && NL=$((8 * NL))
for k in $(seq 1 $NL); do lane $k & sleep 3; done
wait
if [ $ARM == init ]; then echo "job end at $SECONDS s; init files $(ls $I/*.npz 2>/dev/null | wc -l) of $(wc -l < $U)"
else echo "job end at $SECONDS s; done $(for d in $D/*-aedecm8f-s*; do [ -d $d ] && [ "$(ls $d/w0_m*.npz 2>/dev/null | wc -l)" -eq 8 ] && echo x; done | wc -l) of $(wc -l < $U)"; fi
