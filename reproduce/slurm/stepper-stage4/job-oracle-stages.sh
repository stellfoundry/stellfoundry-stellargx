#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH -J GX-ORACLE
#SBATCH -o job-%j.out
#SBATCH -e job-%j.out
#SBATCH -N 1
#SBATCH -t 1:00:00
# Example (Frontier, SLURM; site-specific, not a supported tool). See reproduce/slurm/README.md. Submit from STELLARGX_WORK.
# Decoder oracles (Sec. 4.2): the untouched AE decoder and a generative decoder on the TRUE latents of one reference run's full
# run, per frame (python -m stellargx.stoch_decoder oracle). The block-test table of these oracles is
# python -m reproduce.analysis.oracle_block_test (deterministic decoder 0.021 / 0.026 with PCA; generative decoder 0.035).
# For the paper this ran once per reference run of the d512 release (source reproduce/slurm/release.sh d512 first), with
#   TAG=<ref> PRESET=$RDIR/st-<ref>.yaml PROBE=<the ref's d512 encoding> ODIR=stoch_decoder/ae2-d512-oracle-stages
#   DEC=<generative decoder>/decoder-final.pt DTAG=<suffix> [PCA=latent_step/ae2-d512-state/pca.pt for the 32-PC round trip]
# The defaults below are those of the original script.
: "${STELLARGX_REPO:?set to the repository root}"
cd "${STELLARGX_WORK:?set to the work directory}" || exit 1
source "${STELLARGX_ENV:?set to a script that loads modules and activates python}"
export MIOPEN_USER_DB_PATH=/tmp/miopen_db MIOPEN_CUSTOM_CACHE_DIR=/tmp/miopen_cache
export PYTHONPATH=$STELLARGX_REPO:$PYTHONPATH
AE=${AE:-${AE_RUN:?AE_RUN unset: source reproduce/slurm/release.sh <R>}}
TAG=${TAG:-one}; PROBE=${PROBE:-latent_probe/st-ref21-all/run_01.npz}; DEC=${DEC:-stoch_decoder/stoch4-pair/decoder-final.pt}; DTAG=${DTAG:-d4pfr09}
PRESET=${PRESET:-config/stages/data-st-$TAG.yaml}; ODIR=${ODIR:-stoch_decoder/oracle-stages}
# FINALIZE="<decoder dir> <epochs>": first copy the decoder's EMA weights to decoder-final.pt (hn-finalize.sh; found through
# STELLARGX_REPO because sbatch runs a spooled copy of this script)
if [ -n "$FINALIZE" ]; then bash "$STELLARGX_REPO/reproduce/slurm/stepper-stage4/hn-finalize.sh" $FINALIZE || exit 1; fi
[ -f $DEC ] || { echo "no decoder $DEC"; exit 1; }
mkdir -p /tmp/miopen_db /tmp/miopen_cache $ODIR
[ -n "$SKIP_UNTOUCHED" ] || srun -N1 -n1 -c56 --gres=gpu:1 python -u -m stellargx.stoch_decoder oracle --ae $AE --decoder untouched --preset $PRESET \
  --truth long_rollout/st-$TAG-truth/truth.npz --probe $PROBE --state none --physops gyroswin/$TAG/physops.npz --members 1 \
  --tag $TAG-untouched --out $ODIR --save-frames 2>&1 | grep -viE 'warning|fontconfig'
srun -N1 -n1 -c56 --gres=gpu:1 python -u -m stellargx.stoch_decoder oracle --ae $AE --decoder $DEC --xi-rho 0.9 --preset $PRESET \
  --truth long_rollout/st-$TAG-truth/truth.npz --probe $PROBE --state none --physops gyroswin/$TAG/physops.npz --members 4 \
  --tag $TAG-$DTAG --out $ODIR --save-frames 2>&1 | grep -viE 'warning|fontconfig'
# PCA=<state>/pca.pt: the same decoder on the latents' round trip through the state's PC basis (32 PCs)
if [ -n "$PCA" ]; then
  [ -f $PCA ] || { echo "no PC basis $PCA"; exit 1; }
  srun -N1 -n1 -c56 --gres=gpu:1 python -u -m stellargx.stoch_decoder oracle --ae $AE --decoder $DEC --xi-rho 0.9 --preset $PRESET \
    --truth long_rollout/st-$TAG-truth/truth.npz --probe $PROBE --state none --pca16 --pca $PCA --physops gyroswin/$TAG/physops.npz \
    --members 4 --tag $TAG-${DTAG}pc32 --out $ODIR --save-frames 2>&1 | grep -viE 'warning|fontconfig'
fi
ls $ODIR/
