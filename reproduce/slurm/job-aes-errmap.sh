#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH -J aes-errmap
#SBATCH -o job-%j.out
#SBATCH -e job-%j.out
#SBATCH -N 1
#SBATCH -t 2:00:00
# Example (Frontier, SLURM; site-specific, not a supported tool). See reproduce/slurm/README.md. Submit from STELLARGX_WORK.
# Autoencoder error map (tab:ae-coverage): python -m reproduce.analysis.aes_error_map for one AE release on every run of
# config/stages/bounds-c3-all.json, one shard per GPU of the allocation (-N 8: 64 shards, ~75 min). Resumable (a rerun skips the
# runs already in rows-*.jsonl). Table: python -m reproduce.analysis.aes_error_map_table.
# env: AE (run dir), LTAG (gates/<LTAG>/errmap), LIMIT (runs per shard, smoke), N4 / N2 (frames per run in stage 4 / stage 2).
: "${STELLARGX_REPO:?set to the repository root}"
cd "${STELLARGX_WORK:?set to the work directory}" || exit 1
source "${STELLARGX_ENV:?set to a script that loads modules and activates python}"
export MIOPEN_USER_DB_PATH=/tmp/miopen_db MIOPEN_CUSTOM_CACHE_DIR=/tmp/miopen_cache
export PYTHONPATH=$STELLARGX_REPO:$PYTHONPATH
[ -n "$AE" ] && [ -n "$LTAG" ] && [ -s "$AE/checkpoints/last.ckpt" ] || { echo "AE (with checkpoints/last.ckpt) and LTAG required; AE='$AE'"; exit 1; }
mkdir -p /tmp/miopen_db /tmp/miopen_cache gates/$LTAG/errmap
echo "aes-errmap $SLURM_JOB_ID: $LTAG ($AE), $(date)"
pids=()
NSH=$((SLURM_NNODES * 8))  # one shard per GPU; ~210 s per run (12 frames), so 1,360 runs = ~10 node-h per release
for i in $(seq 0 $((NSH - 1))); do
  srun -N1 -n1 -c7 --gres=gpu:1 --exact python -u -m reproduce.analysis.aes_error_map --ckpt-dir $AE --label $LTAG --shard $i/$NSH --n4 ${N4:-8} --n2 ${N2:-4} \
    --limit ${LIMIT:-0} --out-dir gates/$LTAG/errmap > gates/$LTAG/errmap/shard-$i-$SLURM_JOB_ID.log 2>&1 &
  pids+=($!)
done
for k in "${!pids[@]}"; do wait ${pids[$k]}; echo "shard $k rc $? $(date)"; done
grep -h '=== shard' gates/$LTAG/errmap/shard-*-$SLURM_JOB_ID.log
echo "rows: $(cat gates/$LTAG/errmap/rows-*.jsonl | wc -l), errors: $(grep -c '"error"' gates/$LTAG/errmap/rows-*.jsonl | awk -F: '{s+=$2} END{print s}')"
echo "=== done $(date)"
