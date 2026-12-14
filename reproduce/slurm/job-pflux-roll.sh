#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH -J hc-pflux-roll
#SBATCH -o logs/eval/pflux-roll-%j.out
#SBATCH -e logs/eval/pflux-roll-%j.out
#SBATCH -N 4
#SBATCH -t 2:00:00
# Example (Frontier, SLURM; site-specific, not a supported tool). See reproduce/slurm/README.md. Submit from STELLARGX_WORK.
# Particle flux of the rollouts (Sec. 4.2): the d512-sst (seed-0 stochastic stepper, oracle centre = true level) population rolls
# of the 188 held-out runs REDONE with the particle flux recorded: python -m stellargx.long_rollout roll --pflux (same model, seeds,
# windows, members and flags as job-eval-roll.sh, so the rolled states and Q reproduce long_rollout/hc/d512-sst-oracle).
# Units config/review/pflux-roll-units.txt (from the d512 unit lists). One lane per node; a lane claims a unit with mkdir <out>.claim
# (holding the job id), so several jobs can run at once; a unit with 8 member files is done; a claim of a job no longer in
# the queue is taken over. No new unit starts after BUDGET s. Out long_rollout/hc-pflux/d512-sst-oracle/<tag>-ep395-aedec.
# ARM env (default d512-sst): d512-sst1 / d512-sst2 reroll the seed-1/-2 oracle rolls ("all three steppers"); Q must reproduce
# long_rollout/hc/<ARM>-oracle. Out long_rollout/hc-pflux/<ARM>-oracle. Summary: python -m reproduce.analysis.pflux_readout.
: "${STELLARGX_REPO:?set to the repository root}"
cd "${STELLARGX_WORK:?set to the work directory}" || exit 1
source "${STELLARGX_ENV:?set to a script that loads modules and activates python}"
export MIOPEN_USER_DB_PATH=/tmp/miopen_db MIOPEN_CUSTOM_CACHE_DIR=/tmp/miopen_cache
export PYTHONPATH=$STELLARGX_REPO:$PYTHONPATH
export OMP_NUM_THREADS=1
BUDGET=${BUDGET:-6300}
U=config/review/pflux-roll-units.txt
ARMS=${ARMS:-config/eval-launch/arms.txt}
ARMN=${ARM:-d512-sst}
D=long_rollout/hc-pflux/$ARMN-oracle
mkdir -p $D
row=$(awk -v a=$ARMN '$1 == a' $ARMS)
[ -n "$row" ] || { echo "arm $ARMN not in $ARMS"; exit 1; }
read -r _ MODEL AE STATE CK _PY XR <<< "$row"  # the roll-script column is historical: every d512 arm rolls with stellargx.long_rollout
claim() {  # $1 = out dir; 0 if this job now owns it
  local c=$1.claim o
  if mkdir $c 2>/dev/null; then echo $SLURM_JOB_ID > $c/job; return 0; fi
  o=$(cat $c/job 2>/dev/null)
  [ "$o" == "$SLURM_JOB_ID" ] && return 1  # another lane of this job
  [ -n "$o" ] && squeue -h -j $o -o %T 2>/dev/null | grep -q . && return 1
  # stale claim (job gone): one taker only (mv is atomic), then claim anew
  mv $c $c.stale-$SLURM_JOB_ID-$$ 2>/dev/null && mkdir $c 2>/dev/null && { echo $SLURM_JOB_ID > $c/job; return 0; }
  return 1
}
lane() {
  while read -r ARM CENT TAG PRESET TRUTH; do
    [ $SECONDS -gt $BUDGET ] && { echo "$(date +%T) lane $1: budget reached"; break; }
    OUT=$D/$TAG-$CK-aedec
    [ "$(ls $OUT/w*_m*.npz 2>/dev/null | wc -l)" -eq 8 ] && continue
    claim $OUT || continue
    [ "$(ls $OUT/w*_m*.npz 2>/dev/null | wc -l)" -eq 8 ] && continue
    rm -rf $OUT; mkdir -p $OUT
    echo "$(date +%T) lane $1 start $TAG"
    srun -N1 -n8 -c7 --ntasks-per-node=8 --gres=gpu:8 --gpu-bind=closest --exact \
      bash -c "mkdir -p /tmp/miopen_db /tmp/miopen_cache; python -u -m stellargx.long_rollout roll --pflux --preset $PRESET --model $MODEL --out $OUT \
        --steps 1000 --workers 5 --ae $AE --dec frozen --members 2 --seed 0 --xi-rho 0 --ls-center $STATE --ls-truth $TRUTH/truth.npz $XR" \
      < /dev/null > $OUT.log 2>&1
    echo "$(date +%T) lane $1 end $TAG: $(ls $OUT/w*_m*.npz 2>/dev/null | wc -l) of 8 member files"
  done < $U
}
for k in $(seq 1 ${SLURM_NNODES:-1}); do lane $k & sleep 3; done
wait
echo "job end at $SECONDS s; done $(for d in $D/*-aedec; do [ "$(ls $d/w*_m*.npz 2>/dev/null | wc -l)" -eq 8 ] && echo x; done | wc -l) of $(wc -l < $U)"
