#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH -J ae3-hn
#SBATCH -o job-%j.out
#SBATCH -e job-%j.out
#SBATCH -N 1
#SBATCH -t 2:00:00
# Example (Frontier, SLURM; site-specific, not a supported tool). See reproduce/slurm/README.md.
# One training link of hn-fit.sh (python -m stellargx.latent_step fit) of release $R, with one optional first-link step:
#   INIT=<ckpt> INIT_EP=<n>: start OUT from INIT (copied to OUT/init-ep<e>.pt and OUT/last.pt) if OUT/last.pt is missing; fails
#   unless INIT's epoch is >= INIT_EP (the parent chain ended short). INIT_SET_EPOCH=<e>: the copy gets epoch e, no optimizer state.
# Env from hn-fit.sh (--export=ALL): R, OUT, DATA, ARGS; STELLARGX_REPO, STELLARGX_WORK, STELLARGX_ENV; HNODE_SRC for --kind hnode_step.
: "${STELLARGX_REPO:?set to the repository root}"
cd "${STELLARGX_WORK:?set to the work directory}" || exit 1
source "${STELLARGX_ENV:?set to a script that loads modules and activates python}"
source "$STELLARGX_REPO/reproduce/slurm/release.sh" $R || exit 1
export MIOPEN_USER_DB_PATH=/tmp/miopen_db MIOPEN_CUSTOM_CACHE_DIR=/tmp/miopen_cache
export PYTHONPATH=$STELLARGX_REPO:$PYTHONPATH
[ -z "$OUT" ] && { echo "OUT=latent_step/<arm> is required"; exit 1; }
mkdir -p $OUT
if [ -n "$INIT" ] && [ ! -f $OUT/last.pt ]; then
  ep=$(python -c "import torch; print(torch.load('$INIT', map_location='cpu', weights_only=False)['epoch'])") || exit 1
  [ "$ep" -ge "${INIT_EP:-0}" ] || { echo "INIT $INIT at epoch $ep < $INIT_EP"; exit 1; }
  if [ -n "$INIT_SET_EPOCH" ]; then  # a fresh schedule from the snapshot: epoch rewritten, no optimizer state, best reset
    python -c "import torch; c = torch.load('$INIT', map_location='cpu', weights_only=False); c['epoch'] = int('$INIT_SET_EPOCH'); c.pop('opt', None); c['best_reset'] = False; c['init_from'] = '$INIT (epoch $ep)'; torch.save(c, '$OUT/init-ep$ep-set$INIT_SET_EPOCH.pt')" || exit 1
    cp $OUT/init-ep$ep-set$INIT_SET_EPOCH.pt $OUT/last.pt && echo "OUT $OUT started from $INIT (epoch $ep) with the epoch set to $INIT_SET_EPOCH, no optimizer state"
  else
    cp $INIT $OUT/init-ep$ep.pt && cp $INIT $OUT/last.pt && echo "OUT $OUT started from $INIT (epoch $ep)"
  fi
fi
# NGPU=8: one rank per GPU, gradients averaged in latent_step; batch sizes per rank (hn-fit.sh scales the all-stage arms' sizes to
# global sizes with --global-batch --term-parallel)
NGPU=${NGPU:-1}
export MASTER_ADDR=$(scontrol show hostnames $SLURM_NODELIST | head -1) MASTER_PORT=$((29500 + SLURM_JOB_ID % 1000))
srun -N1 -n$NGPU -c7 --ntasks-per-node=$NGPU --gres=gpu:$NGPU --gpu-bind=closest bash -c "mkdir -p /tmp/miopen_db /tmp/miopen_cache; python -u -m stellargx.latent_step fit --out $OUT --data $DATA --phys-ae $AE_RUN $ARGS"
