#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH -J hc-al-truth
#SBATCH -N 4
#SBATCH -t 1:55:00
#SBATCH -o logs/eval/al-truth-%j.out
#SBATCH -e logs/eval/al-truth-%j.out
# Example (Frontier, SLURM; site-specific, not a supported tool). See reproduce/slurm/README.md. Submit from STELLARGX_WORK.
# All-stage GX truths of the held-out runs: for each tag of config/eval/al/need-truth.txt (python -m reproduce.pipeline.make_al_truths),
# python -m stellargx.long_rollout truth --preset config/truths/data-st-<tag>.yaml --out long_rollout/st-<tag>-truth
# (~1.5 min, CPU, 54 workers). One shard per node; a tag whose truth.npz exists is skipped, so a resubmitted job only does what is
# left. No shard starts a tag after ~100 min. Reads the GX runs named in the presets (STELLARGX_GX_DATA).
#   sbatch reproduce/slurm/job-al-truth.sh          (from the work directory, after make_al_truths)
: "${STELLARGX_REPO:?set to the repository root}"
cd "${STELLARGX_WORK:?set to the work directory}" || exit 1
[ -f config/eval/al/need-truth.txt ] || { echo "no config/eval/al/need-truth.txt: run python -m reproduce.pipeline.make_al_truths first"; exit 1; }
source "${STELLARGX_ENV:?set to a script that loads modules and activates python}" >/dev/null 2>&1
export PYTHONPATH=$STELLARGX_REPO:$PYTHONPATH
export OMP_NUM_THREADS=1
N=${SLURM_JOB_NUM_NODES:-1}
for s in $(seq 0 $((N - 1))); do
  srun -N1 -n1 -c56 --exclusive bash -c '
    s='$s'; N='$N'; t0=$(date +%s); n=0
    for k in $(awk -v s=$s -v N=$N "(NR - 1) % N == s" config/eval/al/need-truth.txt); do
      [ $(( $(date +%s) - t0 )) -gt 6000 ] && { echo "shard $s: 100 min, stopping before $k"; break; }
      O=long_rollout/st-$k-truth
      [ -f $O/truth.npz ] && continue
      [ -L $O ] && { echo "$O is a link: skipped"; continue; }
      python -u -m stellargx.long_rollout truth --preset config/truths/data-st-$k.yaml --out $O --workers 54 2>&1 | grep -viE warning | tail -1
      n=$((n + 1))
    done
    echo "shard $s / $N: $n truths in $(( ($(date +%s) - t0) / 60 )) min"' < /dev/null &
done
wait
echo "left: $(for k in $(cat config/eval/al/need-truth.txt); do [ -f long_rollout/st-$k-truth/truth.npz ] || echo $k; done | wc -l) of $(wc -l < config/eval/al/need-truth.txt)"
