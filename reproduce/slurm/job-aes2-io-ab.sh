#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH -J aes2-io-ab
#SBATCH -o job-%j.out
#SBATCH -e job-%j.out
#SBATCH -N 20
#SBATCH -t 1:00:00
# Example (Frontier, SLURM; site-specific, not a supported tool). See reproduce/slurm/README.md. Submit from STELLARGX_WORK.
# I/O and scaling measurements of autoencoder training (Sec. 4.8, fig:scaling). Each arm is one job-frontier.sh training run.
# DDStore against Lustre in training: the same nodes, preset (data-C3-XS2s1, 38,384 frames, 3.07 TB) and model (model-aes2w at
# latent 512), 120 training steps per arm, AES_STEP_TIMES on (per-step medians of fetch / barrier / forward / backward over all
# ranks). Arms in this order, so that no Lustre arm reads what an earlier arm left in the page cache:
#   L0  Lustre files, num_workers 0 (read in the training thread);   L2 / L6  Lustre files, 2 / 6 loader processes (6 = the cores a rank has
#   beside its own);   D2  DDStore, 2 loader threads (the production setting; its fill reads every frame, hence last).
#   D0  DDStore, reads in the training thread (add it with ARMS, e.g. ARMS="L2:false:2:12 L6:false:6:13 D0:true:0:1233 D2:true:2:1234").
# Each Lustre arm has its own seed: with one seed a rank would read the frames the arm before it cached on the same node. A node's cache can
# hold at most ~15% of this set and 0.2% of the XL set, so cold reads are the production case. Runs logs/gx-vit/exp-aes2io-<arm>-<jobid>.
# Other sizes: DATA (default C3-XS2s1) and sbatch -N. Start-up check at 91 nodes: ARMS="D2:true:2:1234" STEPS=60 -N 91.
# 560-node arms (4,480 GPUs; the paper's 1.31x): DATA=C3-XLs1 ARMS="L6:false:6:13 D2:true:2:1234" -N 560 -t 1:30:00.
# VAL_EVERY=2 skips the validation of the single epoch (a 560-node run was OOM-killed there before the step times were printed).
# Scaling points (fig:scaling(b)): DATA=C3-L (258,600 frames, 20.7 TB: enough steps per epoch at every node count)
# ARMS="D2:true:2:1234" VAL_EVERY=99 AES_NIC_POLICY=BLOCK, STEPS / EPOCHS for ~200 steps: -N 80 (STEPS=200), -N 160 (1 epoch
# = 202 steps), -N 320 (EPOCHS=2, 101 each). 560-node control: EPOCHS=4 (57 steps each) AES_REUSE_AFTER=114 AES_STEP_SPLIT=114: after
# step 114 every rank reuses its last sample (no fetch), and the phase medians are printed for both parts.
# Collective timers (Sec. 4.8, parameter gathers + gradient reductions): the same runs with AES_COMM_TIMES=1.
# EXTRA: more training options for every arm (e.g. --trainer.enable_progress_bar=false).
: "${STELLARGX_REPO:?set to the repository root}"
cd "${STELLARGX_WORK:?set to the work directory}" || exit 1
echo "aes2-io-ab $SLURM_JOB_ID: $SLURM_NNODES nodes, $(date)"
unset CKPT_V_NUM PREV_TAG
# BINDCHECK=1: before the arms, print how many ranks have each CPU list and name any rank whose list is not 7 CPUs wide (once three
# ranks of one node were not confined to one NUMA node and MPI_Init aborted the whole DDStore step).
if [ -n "$BINDCHECK" ]; then
  srun -N $SLURM_NNODES -n $((SLURM_NNODES*8)) -c7 --ntasks-per-node=8 --gres=gpu:8 bash -c \
    'echo "$(hostname) $(taskset -cp $$ | sed "s/.*: //")"' > bindcheck-$SLURM_JOB_ID.txt 2>&1
  awk '{print $2}' bindcheck-$SLURM_JOB_ID.txt | sort | uniq -c | sort -rn | head -20
fi
export AES_STEP_TIMES=1 DDSTORE_PROFILE=1
for cfg in ${ARMS:-L0:false:0:11 L2:false:2:12 L6:false:6:13 D2:true:2:1234}; do
  IFS=: read -r name dd w seed <<< "$cfg"
  echo "=== $name: use_ddstore $dd, num_workers $w, seed $seed, $(date)"
  TAG=-aes2io-$name MODEL=aes2w DATA=${DATA:-C3-XS2s1} DDSTORE=$dd EPOCHS=${EPOCHS:-1} WORKERS=$w bash "$STELLARGX_REPO/reproduce/slurm/job-frontier.sh" --seed_everything=$seed \
    --model.bottleneck_dim=512 --trainer.limit_train_batches=${STEPS:-120} --trainer.limit_val_batches=4 --trainer.check_val_every_n_epoch=${VAL_EVERY:-1} $EXTRA
  echo "=== $name rc $? $(date)"
done
echo "=== done $(date)"
