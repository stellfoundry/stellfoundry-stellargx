#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH -J hc-pflux-or
#SBATCH -o logs/eval/pflux-oracle-%j.out
#SBATCH -e logs/eval/pflux-oracle-%j.out
#SBATCH -N 2
#SBATCH -t 1:30:00
# Example (Frontier, SLURM; site-specific, not a supported tool). See reproduce/slurm/README.md. Submit from STELLARGX_WORK.
# Particle flux of the d512 AE decoder on the true latents (Sec. 4.2), stage 4, 190 held-out runs + the four training reference
# runs ONE/B/C/D (config/review/pflux-runs.txt: tag tp_i probe preset), python -m reproduce.analysis.pflux_oracle, against GX's
# ParticleFlux_st. 8 streams per node, 1 GPU + 7 CPUs each; done runs skipped (resubmit to resume).
# Out stoch_decoder/hc-pflux/pflux_<tag>.npz; summary: python -m reproduce.analysis.pflux_readout.
: "${STELLARGX_REPO:?set to the repository root}"
cd "${STELLARGX_WORK:?set to the work directory}" || exit 1
source "${STELLARGX_ENV:?set to a script that loads modules and activates python}"
export MIOPEN_USER_DB_PATH=/tmp/miopen_db MIOPEN_CUSTOM_CACHE_DIR=/tmp/miopen_cache
export PYTHONPATH=$STELLARGX_REPO:$PYTHONPATH
export OMP_NUM_THREADS=1
mkdir -p /tmp/miopen_db /tmp/miopen_cache stoch_decoder/hc-pflux
L=config/review/pflux-runs.txt
stream() {
  grep -v '^#' $L | awk -v s=$1 -v ns=$NS '(NR - 1) % ns == s' | while read -r TAG TP PB PRE; do
    [ -f stoch_decoder/hc-pflux/pflux_$TAG.npz ] && continue
    srun -N1 -n1 -c7 --gres=gpu:1 --exact python -u -m reproduce.analysis.pflux_oracle --tag $TAG --probe $PB --preset $PRE \
      --workers 6 < /dev/null 2>&1 | grep -viE 'warning|GPTL|fontconfig' | tail -1
  done
}
NS=$((8 * ${SLURM_NNODES:-1}))
for s in $(seq 0 $((NS - 1))); do stream $s & sleep 1; done
wait
echo "done: $(ls stoch_decoder/hc-pflux/pflux_*.npz | wc -l) of $(grep -vc '^#' $L)"
