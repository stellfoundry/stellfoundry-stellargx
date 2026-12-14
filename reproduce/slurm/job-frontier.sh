#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH -J GX
#SBATCH -o job-%j.out
#SBATCH -e job-%j.out
#SBATCH -N 1
#SBATCH -t 2:00:00
# Example (Frontier, SLURM; site-specific, not a supported tool). See reproduce/slurm/README.md. Submit from STELLARGX_WORK.
# Autoencoder training (python -m stellargx.gx_vit fit) on all GPUs of the allocation, 8 ranks per node. Used for the d512
# autoencoder (Sec. 3, tab:conditioning) and, through job-aes2-io-ab.sh, for the I/O and scaling measurements (Sec. 4.8,
# fig:scaling). Run directory logs/gx-vit/exp<TAG>-<job id>; config/ holds the training configuration (copied from
# reproduce/configs by init_work.py).
# Requires the `ts` utility (moreutils) for the time-stamped train.log.

function cmd() {
    echo "$@"
    time $@
}

: "${STELLARGX_REPO:?set to the repository root}"
cd "${STELLARGX_WORK:?set to the work directory}" || exit 1
source "${STELLARGX_ENV:?set to a script that loads modules and activates python}"

export LOG_VERSION=exp${TAG}-${SLURM_JOB_ID:-$(date +%s)}
# glibc allocator: the DDStore preload's per-chunk temporaries were freed into arenas that glibc never returned,
# leaving each rank's RSS at ~2x its DDStore share (login-node probe: 11.8 GB for a 5.1 GB share -> 5.75 GB with these; distdataset.py
# _malloc_trim trims after every chunk as well). Allocations above 128 KB go through mmap and are returned on free; arenas capped.
export MALLOC_MMAP_THRESHOLD_=131072 MALLOC_TRIM_THRESHOLD_=0 MALLOC_ARENA_MAX=4
mkdir -p logs/gx-vit/${LOG_VERSION}

exec 3>&1
exec > >(ts '%Y-%m-%d %H:%M:%S' | tee logs/gx-vit/${LOG_VERSION}/train.log >&3 ) 2>&1

# DDStore fabric: on Frontier with libfabric 2.3.1, MPI restricts libfabric to the cxi provider in a multi-node step, so DDStore's
# default hsn path (tcp;ofi_rxm) finds no fabric; the native cxi path works. A single-node step has no VNI: add
# --network=single_node_vni to its srun, or set DDSTORE_FABRIC=hsn there.
export DDSTORE_FABRIC=${DDSTORE_FABRIC:-cxi}
# MPI NIC policy: Frontier's environment sets MPICH_OFI_NIC_POLICY=NUMA, and one to three ranks of a 4,480-rank step were at
# times "not confined to a single NUMA node" at MPI_Init, which aborts the step (the srun binding of every rank was the expected
# 7-CPU list). AES_NIC_POLICY=BLOCK assigns NICs by rank block instead and has no such check.
[ -n "$AES_NIC_POLICY" ] && export MPICH_OFI_NIC_POLICY=$AES_NIC_POLICY && echo "MPICH_OFI_NIC_POLICY=$MPICH_OFI_NIC_POLICY"
# Lightning's per-step SIGTERM broadcast off by default on 92+ nodes (560 nodes: step 2.33 -> 1.69 s, no training number
# changes, Lightning's all-rank stop on SIGTERM is lost). AES_NO_SIGTERM_BCAST=0 keeps the broadcast; =1 drops it at any size.
[ "${SLURM_NNODES:-0}" -ge 92 ] && export AES_NO_SIGTERM_BCAST=${AES_NO_SIGTERM_BCAST:-1}
echo "AES_NO_SIGTERM_BCAST=${AES_NO_SIGTERM_BCAST:-unset}"
# export MPICH_OFI_NIC_VERBOSE=1
# export FI_LOG_LEVEL=info

export MIOPEN_FIND_MODE=3
export MIOPEN_DISABLE_CACHE=0
export MIOPEN_USER_DB_PATH=/tmp/miopen_db
export MIOPEN_CUSTOM_CACHE_DIR=/tmp/miopen_cache
export PERSISTENT_MIOPEN_USER_DB_PATH=$PWD/miopen_db
export PERSISTENT_MIOPEN_CUSTOM_CACHE_DIR=$PWD/miopen_cache
# Create MIOpen cache dirs on every node before training starts
# Sync local node cache to persistent storage at the end of the script
mkdir -p $PERSISTENT_MIOPEN_USER_DB_PATH ${PERSISTENT_MIOPEN_CUSTOM_CACHE_DIR}
[ -n "$SLURM_NNODES" ] && SCMD1="srun -N $SLURM_NNODES -n $SLURM_NNODES -c7 --ntasks-per-node=1 -l" || SCMD1=""
$SCMD1 mkdir -p $MIOPEN_USER_DB_PATH $MIOPEN_CUSTOM_CACHE_DIR
$SCMD1 rsync -avq --ignore-existing $PERSISTENT_MIOPEN_USER_DB_PATH/ $MIOPEN_USER_DB_PATH/
$SCMD1 rsync -avq --ignore-existing $PERSISTENT_MIOPEN_CUSTOM_CACHE_DIR/ $MIOPEN_CUSTOM_CACHE_DIR/

export MASTER_ADDR=$(hostname)
# per-job rendezvous port: a fixed port failed with EADDRINUSE (a stale listener on the first node), and the clients that reached
# that listener got garbage ("Ping failed, invalid value returned from server").
export MASTER_PORT=$((50000 + ${SLURM_JOB_ID:-0} % 15000))

export PYTHONPATH=$STELLARGX_REPO:$PYTHONPATH

if [ -n "$CKPT_V_NUM" ]; then
    echo "Using checkpoint from $CKPT_V_NUM"
    CKPT_ARG="--config logs/gx-vit/${CKPT_V_NUM}/config.yaml --ckpt_path logs/gx-vit/${CKPT_V_NUM}/checkpoints/last.ckpt"
fi

# Model override: MODEL=<name> -> config/model-<name>.yaml (default: the base config/config.yaml)
#   MODEL=aes2w: the d512 autoencoder's encoder runs and the I/O benchmark (job-aes2-io-ab.sh); MODEL=aes2dec: its decoder retraining
[ -n "$MODEL" ] && MODEL_ARG="-c config/model-${MODEL}.yaml" || MODEL_ARG=""
# Data override: DATA=<name> -> config/data-<name>.yaml (default: the base config.yaml's data section)
#   DATA=C3-XLs1: the d512 autoencoder's training set; DATA=C3-XS2s1 / C3-L / C3-XLs1: the I/O and scaling runs
[ -n "$DATA" ] && DATA_ARG="-c config/data-${DATA}.yaml" || DATA_ARG=""
# Distributed strategy: STRATEGY=manual -> config/strategy-manual.yaml
# (ManualSyncStrategy, no FSDP; use for propagator_type=hnode). Default: FSDP.
[ -n "$STRATEGY" ] && STRATEGY_ARG="-c config/strategy-${STRATEGY}.yaml" || STRATEGY_ARG=""
[ -n "$EPOCHS" ] && EPOCHS_ARG="--trainer.max_epochs=$EPOCHS" || EPOCHS_ARG=""
[ -n "$DDSTORE" ] && DDSTORE_ARG="--data.use_ddstore=$DDSTORE" || DDSTORE_ARG=""
[ -n "$WORKERS" ] && WORKERS_ARG="--data.num_workers=$WORKERS" || WORKERS_ARG=""

NR=8
[ -n "$SLURM_NNODES" ] && SCMD="srun -N $SLURM_NNODES -n $(($SLURM_NNODES*NR)) -c7 --ntasks-per-node=$NR --gres=gpu:$NR -l" || SCMD=""
cmd $SCMD python -u -m stellargx.gx_vit fit -c config/config.yaml $MODEL_ARG $DATA_ARG $STRATEGY_ARG $CKPT_ARG $EPOCHS_ARG $DDSTORE_ARG $WORKERS_ARG \
    --trainer.logger.version="$LOG_VERSION" "$@"

sleep 5
## only rank 0
rsync -avq --ignore-existing $MIOPEN_USER_DB_PATH/ $PERSISTENT_MIOPEN_USER_DB_PATH/
rsync -avq --ignore-existing $MIOPEN_CUSTOM_CACHE_DIR/ $PERSISTENT_MIOPEN_CUSTOM_CACHE_DIR/
exec 1>&3
