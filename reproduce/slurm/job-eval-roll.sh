#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH -J hc-eval
#SBATCH -N 1
#SBATCH -t 1:55:00
#SBATCH -o logs/eval/job-%j.out
#SBATCH -e logs/eval/job-%j.out
# Example (Frontier, SLURM; site-specific, not a supported tool). See reproduce/slurm/README.md. Submit from STELLARGX_WORK.
# Packed population rolls of the held-out runs (tab:pop, tab:app-level): UNITS=<file>, one unit per line
#   <arm> <cent> <tag> <preset> <truth dir>
# arm: a row of $ARMS (default config/eval-launch/arms.txt: arm, MODEL, AE run, release state, checkpoint tag, roll script, extra roll
# flags); cent: oracle (true level: --ls-center state row or --ls-truth train frames)
# or win<W> (deployable: the W units of the run's history ending at each start, --ls-window W), or geo (predicted from the
# 12-number geometry, config/eval/centre/geo-gbm.npz of stellargx.eval.geo_baselines; no GX history of the run).
# Rolls and scores both use python -m stellargx.long_rollout (the roll-script column of arms.txt is historical and ignored;
# columns 7+ are extra roll flags, e.g. --store-latent).
# Per unit: 4 windows x 2 members x 1000 steps (500 units) on the 8 GPUs, the AE's own decoder (frozen), seed 0, then the score.
# A unit whose score.json exists is skipped, so a resubmitted chunk only does what is left. Stops starting units at ~100 min.
# The per-unit wall times of these jobs give the 0.120 node-hour cost of eight 500-unit continuations (Sec. 4.7).
: "${STELLARGX_REPO:?set to the repository root}"
cd "${STELLARGX_WORK:?set to the work directory}" || exit 1
ARMS=${ARMS:-config/eval-launch/arms.txt}
[ -f $ARMS ] || { echo "no $ARMS (arm definitions)"; exit 1; }
source "${STELLARGX_ENV:?set to a script that loads modules and activates python}"
export MIOPEN_USER_DB_PATH=/tmp/miopen_db MIOPEN_CUSTOM_CACHE_DIR=/tmp/miopen_cache
export PYTHONPATH=$STELLARGX_REPO:$PYTHONPATH
export OMP_NUM_THREADS=1
BUDGET=${BUDGET:-6000}  # seconds after which no new unit starts
while read -r ARM CENT TAG PRESET TRUTH; do
  [ -z "$ARM" ] && continue
  row=$(awk -v a="$ARM" '$1 == a' $ARMS)
  [ -n "$row" ] || { echo "unknown arm $ARM"; continue; }
  read -r _ MODEL AE STATE CK _PY XR <<< "$row"  # 6th column: roll script of the original runs (ignored); 7th+: extra roll flags
  NAME=$TAG-$CK-aedec
  OUT=long_rollout/hc/$ARM-$CENT/$NAME
  SC=long_rollout/prob-score/hc-$ARM-$CENT/$NAME
  if [ -f $SC/score.json ]; then echo "skip $ARM $CENT $TAG (scored)"; continue; fi
  if [ $SECONDS -gt $BUDGET ]; then echo "budget reached at $SECONDS s; $ARM $CENT $TAG left for the next job"; break; fi
  EXTRA="--ls-center $STATE --ls-truth $TRUTH/truth.npz"
  case $CENT in
    oracle) ;;
    win*) EXTRA="$EXTRA --ls-window ${CENT#win}" ;;
    geo) EXTRA="--ls-center config/eval/centre/geo-gbm.npz" ;;  # predicted from the geometry (geo_baselines); no --ls-truth: a miss fails
    *) echo "unknown centring $CENT"; continue ;;
  esac
  echo "=== $(date +%T) $ARM $CENT $TAG ($SECONDS s)"
  rm -rf $OUT; mkdir -p $OUT
  srun -N1 -n8 -c7 --ntasks-per-node=8 --gres=gpu:8 --gpu-bind=closest \
    bash -c "mkdir -p /tmp/miopen_db /tmp/miopen_cache; python -u -m stellargx.long_rollout roll --preset $PRESET --model $MODEL --out $OUT \
      --steps 1000 --workers 5 --ae $AE --dec frozen --members 2 --seed 0 --xi-rho 0 $EXTRA $XR" < /dev/null > $OUT.log 2>&1
  n=$(ls $OUT/w*_m*.npz 2>/dev/null | wc -l)
  if [ "$n" -ne 8 ]; then echo "roll $ARM $CENT $TAG: $n of 8 member files (log $OUT.log)"; continue; fi
  mkdir -p $SC
  srun -N1 -n1 -c8 python -u -m stellargx.long_rollout score --truth $TRUTH --out $SC $OUT < /dev/null > $SC.log 2>&1 \
    || echo "score $ARM $CENT $TAG failed (log $SC.log)"
  [ -f $SC/score.json ] && echo "done $ARM $CENT $TAG ($SECONDS s)"
done < "$UNITS"
echo "job end at $SECONDS s"
