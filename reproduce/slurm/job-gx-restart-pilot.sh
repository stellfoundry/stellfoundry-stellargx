#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH -J hc-gxrp
#SBATCH -p extended
#SBATCH -N 4
#SBATCH -t 3:00:00
#SBATCH --no-requeue
#SBATCH -o logs/gx/job-gxrp-%j.out
#SBATCH -e logs/gx/job-gxrp-%j.out
# Example (Frontier, SLURM; site-specific, not a supported tool). See reproduce/slurm/README.md. Submit from STELLARGX_WORK.
# Restart pilot (Sec. 4.2, "restart from decoded state"): can a decoded G restart GX on heldout-h1?
# 1. python -m reproduce.pipeline.restart_pilot_states (1 GPU, a few min): G_true / G_dec (decoder on the true latent at t_c) /
#    G_step (d512-sst stepper after 100 units) -> hc-gx/restart-pilot-states.npz (skipped when it exists)
# 2. python -m reproduce.pipeline.restart_pilot_write: G into the copied checkpoints of hc-gx/branch/restart-pilot/{rp-trunc,rp-dec,
#    rp-dec0,rp-step0} (branch directories made by python -m reproduce.pipeline.make_branch)
# 3. GX, one node per run, in 25-unit segments, 100 units each (heldout-h1: ~1.25 min per unit on one node).
#    Resubmitting resumes from the last checkpoint (steps 1-2 are skipped once done).
# Readout: python -m reproduce.analysis.restart_pilot_readout.
# Step 3 runs reproduce/slurm/gx-branch-segments.sh (a copy of reproduce/campaign/job-gx-frontier.sh that runs only in branch
# directories and never starts from t = 0) with the GX executable from GX_EXE.
: "${STELLARGX_REPO:?set to the repository root}"
cd "${STELLARGX_WORK:?set to the work directory}" || exit 1
mkdir -p logs/gx
(
  source "${STELLARGX_ENV:?set to a script that loads modules and activates python}" >/dev/null 2>&1
  export MIOPEN_USER_DB_PATH=/tmp/miopen_db MIOPEN_CUSTOM_CACHE_DIR=/tmp/miopen_cache
  export PYTHONPATH=$STELLARGX_REPO:$PYTHONPATH
  export OMP_NUM_THREADS=4
  if [ ! -f hc-gx/restart-pilot-states.npz ]; then
    srun -N1 -n1 -c7 --gres=gpu:1 --exact bash -c "mkdir -p /tmp/miopen_db /tmp/miopen_cache; python -u -m reproduce.pipeline.restart_pilot_states" \
      2>&1 | grep -viE 'warning|GPTL'
  fi
  [ -f hc-gx/restart-pilot-states.npz ] || { echo "[gxrp] no states file"; exit 1; }
  python -m reproduce.pipeline.restart_pilot_write || exit 1
) || exit 1
# GX part: the same modules; numpy and netCDF4 for the driver's checks; no StellarGX imports
source "${STELLARGX_ENV}"
unset PYTHONPATH; hash -r
python -c "import numpy, netCDF4" || exit 1
export GX_EXE=${GX_EXE:?set to the GX executable (build with snapshot support)}
export HDF5_USE_FILE_LOCKING=OFF NP=8 TIMELEFT=${TIMELEFT:-2100} SEGSLEEP=2
for n in rp-trunc rp-dec rp-dec0 rp-step0; do
  W=hc-gx/branch/restart-pilot/$n
  [ -f $W/RESTART_G.txt ] || { echo "[gxrp] $W has no RESTART_G.txt: not run"; continue; }
  T=250; [ $n == rp-step0 ] && T=350
  ( echo "[gxrp] $(date +%T) start $W to $T"
    bash "$STELLARGX_REPO/reproduce/slurm/gx-branch-segments.sh" --segment 25 --tmax $T $W >> $W/driver-$SLURM_JOB_ID.log 2>&1
    echo "[gxrp] $(date +%T) end $W rc=$? last $(ls -v $W/gx.restart.nc.Time_*.nc | tail -n 1 | grep -oP 'Time_\K[0-9.]+')" ) &
  sleep 2
done
wait
echo "[gxrp] job end at $SECONDS s"
