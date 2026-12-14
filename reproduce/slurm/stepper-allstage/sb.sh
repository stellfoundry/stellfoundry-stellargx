#!/bin/bash
# Example (Frontier, SLURM; site-specific, not a supported tool). See reproduce/slurm/README.md.
# sb.sh <ids file> <key> <sbatch args...>: idempotent sbatch with retries; appends "<key> <jobid>" to the ids file.
# A key already in the ids file is not submitted again. DRY=1: print the sbatch command and record a fake id (nothing submitted).
IDS=$1; KEY=$2; shift 2
grep -q "^$KEY [0-9]" $IDS 2>/dev/null && { echo "$KEY already submitted"; exit 0; }
if [ "${DRY:-0}" = 1 ]; then id=9$(printf %06d $((RANDOM * 30 % 1000000))); echo "DRY sbatch $*"; echo "$KEY $id" >> $IDS; exit 0; fi  # dry run: nothing submitted
for try in 1 2 3 4 5; do
  out=$(timeout 120 sbatch "$@" 2>&1); id=$(echo "$out" | grep -oE '[0-9]{6,}' | head -1)
  [ -n "$id" ] && { echo "$KEY $id" >> $IDS; echo "$KEY $id"; exit 0; }
  echo "$KEY try $try: $out"; sleep 90
done
echo "$KEY FAILED" >> $IDS; exit 1
