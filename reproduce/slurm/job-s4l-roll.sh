#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH -J hc-s4l
#SBATCH -N 1
#SBATCH -t 1:10:00
#SBATCH -o logs/eval/s4l-%j.out
#SBATCH -e logs/eval/s4l-%j.out
# Example (Frontier, SLURM; site-specific, not a supported tool). See reproduce/slurm/README.md. Submit from STELLARGX_WORK.
# Start-stage rolls on the held-out population with true levels (Sec. 4.7; units from python -m reproduce.pipeline.make_s4l_units),
# one unit per line
#   <arm> <set> <tag> <preset> <start time> <steps> <truth dir>
# One start, 8 members on the 8 GPUs, seed 0, the AE's own frozen decoder, xi-rho 0, oracle centre (--ls-center the d512 state,
# --ls-truth the run's stage-4 truth), --min-start-frame 1, blow-ups against the run's truth.
# Out long_rollout/hc-s4l/<arm>/<tag>-<ck>-aedecm8f-s<set>/w0_m{0..7}.npz; done when all 8 exist. No score here
# (python -m reproduce.analysis.s4l_population scores them).
: "${STELLARGX_REPO:?set to the repository root}"
cd "${STELLARGX_WORK:?set to the work directory}" || exit 1
ARMS=${ARMS:-config/eval-launch/arms.txt}
[ -f $ARMS ] || { echo "no $ARMS (arm definitions)"; exit 1; }
source "${STELLARGX_ENV:?set to a script that loads modules and activates python}"
export MIOPEN_USER_DB_PATH=/tmp/miopen_db MIOPEN_CUSTOM_CACHE_DIR=/tmp/miopen_cache
export PYTHONPATH=$STELLARGX_REPO:$PYTHONPATH
export OMP_NUM_THREADS=1
BUDGET=${BUDGET:-3300}  # seconds after which no new unit starts
while read -r ARM SET TAG PRESET ST STEPS TRUTH; do
  [ -z "$ARM" ] && continue
  row=$(awk -v a="$ARM" '$1 == a' $ARMS)
  [ -n "$row" ] || { echo "unknown arm $ARM"; continue; }
  read -r _ MODEL AE STATE CK _ <<< "$row"
  OUT=long_rollout/hc-s4l/$ARM/$TAG-$CK-aedecm8f-s$SET
  if [ "$(ls $OUT/w0_m*.npz 2>/dev/null | wc -l)" -eq 8 ]; then echo "skip $ARM $SET $TAG (done)"; continue; fi
  if [ $SECONDS -gt $BUDGET ]; then echo "budget reached at $SECONDS s; $ARM $SET $TAG left"; break; fi
  echo "=== $(date +%T) $ARM s$SET $TAG start $ST steps $STEPS ($SECONDS s)"
  rm -rf $OUT; mkdir -p $OUT
  srun -N1 -n8 -c7 --ntasks-per-node=8 --gres=gpu:8 --gpu-bind=closest \
    bash -c "mkdir -p /tmp/miopen_db /tmp/miopen_cache; python -u -m stellargx.long_rollout roll --preset $PRESET --model $MODEL --out $OUT \
      --steps $STEPS --workers 5 --ae $AE --dec frozen --members 8 --seed 0 --xi-rho 0 --start-times $ST --min-start-frame 1 \
      --ls-center $STATE --ls-truth $TRUTH/truth.npz --blowup-ref $TRUTH/truth.npz" < /dev/null > $OUT.log 2>&1
  n=$(ls $OUT/w0_m*.npz 2>/dev/null | wc -l)
  [ "$n" -eq 8 ] && echo "done $ARM s$SET $TAG ($SECONDS s)" || echo "roll $ARM s$SET $TAG: $n of 8 member files (log $OUT.log)"
done < "$UNITS"
echo "job end at $SECONDS s"
