#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH -J ae2-pop
#SBATCH -N 1
#SBATCH -t 1:55:00
#SBATCH -o logs/pop/job-%j.out
#SBATCH -e logs/pop/job-%j.out
# Example (Frontier, SLURM; site-specific, not a supported tool). See reproduce/slurm/README.md. Submit from STELLARGX_WORK.
# Population rolls of one latent model on the 188 held-out runs (tab:pop row "HNODE", Sec. 4.6), the protocol of job-eval-roll.sh.
# UNITS=<file> (config/eval/pop/units-188.txt), one unit per line
#   <tag> <preset> <truth dir>
# ARM=<name> MODEL=lat:latent_step/<dir>:<ckpt> CK=<tag> MEMBERS=<n> (HNODE is deterministic: 1; the stochastic stepper arms: 2).
# Paper: ARM=hn-a0 MODEL=lat:latent_step/ae2-d512-hn-a0:last.pt (epoch 154) CK=ep154 MEMBERS=1.
# Per unit: 4 windows x MEMBERS x 1000 steps (500 units), the AE's own decoder (frozen), seed 0, oracle centring (--ls-center the
# release's state, --ls-truth the run's train frames), then the score. Rolls long_rollout/pop/<ARM>-oracle/<tag>-<CK>-aedec, scores
# long_rollout/prob-score/pop-<ARM>-oracle/<tag>-<CK>-aedec. A unit whose score.json exists is skipped. No new unit after BUDGET s.
# Target B of these rolls: stellargx.eval.targetb_arms; paired comparison: python -m reproduce.analysis.pop_targetb_paired.
: "${STELLARGX_REPO:?set to the repository root}"
cd "${STELLARGX_WORK:?set to the work directory}" || exit 1
source "${STELLARGX_ENV:?set to a script that loads modules and activates python}"
source "$STELLARGX_REPO/reproduce/slurm/release.sh" d512 || exit 1
export MIOPEN_USER_DB_PATH=/tmp/miopen_db MIOPEN_CUSTOM_CACHE_DIR=/tmp/miopen_cache
export PYTHONPATH=$STELLARGX_REPO:$PYTHONPATH
export OMP_NUM_THREADS=1
# POP_BUDGET, not BUDGET: release.sh exports that name (epoch multiplier)
BUDGET=${POP_BUDGET:-6000}; MEMBERS=${MEMBERS:-1}; NW=$((4 * MEMBERS)); STATE=latent_step/ae2-d512-state/states.npz
[ -n "$ARM" ] && [ -n "$MODEL" ] && [ -n "$CK" ] && [ -f "$UNITS" ] || { echo "need ARM MODEL CK UNITS"; exit 1; }
while read -r TAG PRESET TRUTH; do
  [ -z "$TAG" ] && continue
  NAME=$TAG-$CK-aedec; OUT=long_rollout/pop/$ARM-oracle/$NAME; SC=long_rollout/prob-score/pop-$ARM-oracle/$NAME
  if [ -f $SC/score.json ]; then echo "skip $TAG (scored)"; continue; fi
  if [ $SECONDS -gt $BUDGET ]; then echo "budget reached at $SECONDS s; $TAG left for the next job"; break; fi
  echo "=== $(date +%T) $ARM $TAG ($SECONDS s)"
  rm -rf $OUT; mkdir -p $OUT
  srun -N1 -n$NW -c$((56 / NW)) --ntasks-per-node=$NW --gres=gpu:$NW --gpu-bind=closest \
    bash -c "mkdir -p /tmp/miopen_db /tmp/miopen_cache; python -u -m stellargx.long_rollout roll --preset $PRESET --model $MODEL --out $OUT \
      --steps 1000 --workers $((56 / NW - 2)) --ae $AE_RUN --dec frozen --members $MEMBERS --seed 0 --xi-rho 0 \
      --ls-center $STATE --ls-truth $TRUTH/truth.npz" < /dev/null > $OUT.log 2>&1
  n=$(ls $OUT/w*_m*.npz 2>/dev/null | wc -l)
  if [ "$n" -ne $NW ]; then echo "roll $TAG: $n of $NW member files (log $OUT.log)"; continue; fi
  mkdir -p $SC
  srun -N1 -n1 -c8 python -u -m stellargx.long_rollout score --truth $TRUTH --out $SC $OUT < /dev/null > $SC.log 2>&1 \
    || echo "score $TAG failed (log $SC.log)"
  [ -f $SC/score.json ] && echo "done $TAG ($SECONDS s)"
done < "$UNITS"
echo "job end at $SECONDS s"
