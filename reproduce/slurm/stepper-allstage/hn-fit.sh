#!/bin/bash
# Example (Frontier, SLURM; site-specific, not a supported tool). See reproduce/slurm/README.md.
# Latent models of release R on its state (1-node 2-h links, --max-minutes 110, each resumes from last.pt):
#   bash reproduce/slurm/stepper-allstage/hn-fit.sh <R> a0    H-a0: HNODE (HNODEStep --det, lr 1e-3, 60 x BUDGET epochs, 512 windows of 32 per epoch,
#                                            window curriculum to 80 frames = 40 units, EMA 0.99); NLINK=3. The paper's HNODE
#                                            baseline (ae2-d512-hn-a0). Needs HNODE (HNODE_SRC, external).
#   bash reproduce/slurm/stepper-allstage/hn-fit.sh <R> s     H-s: H-a0 plus the long-rollout statistics terms of the stochastic stepper (per-run
#                                            targets, std / ACF of the PCs and the log-amplitudes, the flux proxy and its memory
#                                            --stat-q-acf 3, the decoded flux through 3a's decoder-final.pt), from H-a0's last.pt
#                                            once it is at epoch >= 30 (on an untrained HNODE those terms are ~1e22), on a cosine
#                                            to epoch 120 x BUDGET; first link afterany H-a0's link 1; NLINK=6
# Both refuse before the state exists; H-s also before 3a's decoder-final.pt (the decoder gate comes first).
# Stochastic stepper (StochStep), self-contained, from scratch:
#   bash reproduce/slurm/stepper-allstage/hn-fit.sh <R> ss       SS-base: StochStep (fair CRPS + ES + temporal), stage-4 windows, 60 x BUDGET epochs; NLINK=2
#   bash reproduce/slurm/stepper-allstage/hn-fit.sh <R> ss-stat  SS-stat: statistics terms, 4 members, decoded flux through 3a, geometry jitter 0.3,
#                                               from SS-base's last.pt (epoch >= EA0 - 1) on its cosine to EA0 + 240
#                                               (SS_STAT_EPOCHS overrides the end); afterany SS-base's last link; NLINK=12.
#                                               The paper's stage-4 stepper (ae2-d512-ss-stat-xtq3-s{0,1,2}) is this recipe with
#                                               --phys-xi-traj --stat-q 3 and --seed 0/1/2 added (see README.md).
# Outputs latent_step/<P>-<R>-ss[-stat], ids keys and job names <P>-<R>-ss[-stat] (no -hn-). The paper's HNODE baseline and
# stage-4 steppers were trained with the earlier generation, ../stepper-stage4/hn-fit.sh (prefix ae2: ae2-d512-hn-a0, ae2-d512-ss-stat-xtq3-s*).
# Mean-prediction arms (std / memory reported, not fitted): every output, ids key and job name is <P>-<R>-* with P=ae3;
# the state, encodings and decoders are the ae2-<R>-* ones. Two mean-only arms:
#   bash reproduce/slurm/stepper-allstage/hn-fit.sh <R> a0m   H-a0 + the mean-only statistics term (per-run targets on stage-4 starts: the
#                                            pooled latent mean, the flux-proxy mean, the late-window level --stat-late; no
#                                            std, ACF or decoded-flux part, so no decoder is needed) from H-a0's last.pt at
#                                            epoch >= 30 (afterany H-a0's link A0_LINK, default 2), cosine to EA0M (120 x BUDGET/2.6); NLINK=5
#   bash reproduce/slurm/stepper-allstage/hn-fit.sh <R> ssm   SS-base + the same mean-only term (2 members) from SS-base's last.pt, cosine to
#                                            EA0 + SSM_EXTRA (100); afterany SS-base's last link; NLINK=3
# After the seven-reference gate:
#   bash reproduce/slurm/stepper-allstage/hn-fit.sh <R> a0mf  H-a0m from H-a0's FINAL last.pt (epoch EA0 - 1; starting from epoch ~62 made the
#                                            mean term 30-300 x mse and the gate worse), lambda-stat LAM (default 0.03), cosine to
#                                            EA0 + A0MF_EXTRA (30); no dependency (H-a0 done); NLINK=7 (EXT=1: one extended job)
#   bash reproduce/slurm/stepper-allstage/hn-fit.sh <R> s5ma  all-stage phase b with the mean-only term (no decoder, no std / ACF / jitter): stages 1-4,
#                                            the 128-step transient term, from S5_FROM (default ssm:last.pt), epoch set to -1, lr 3e-4
#                                            cosine over 100 stopped at 25; NLINK=2
#   bash reproduce/slurm/stepper-allstage/hn-fit.sh <R> s5m   phase c: from s5ma's epoch-25 snapshot set to 29, lr 1.2e-4 to 100; afterany s5ma; NLINK=4
#   s5L ... s5L5n: the all-stage stepper (see the case below). The paper's all-stage stepper is ae3-d512-s5L5n (seed 0) and
#   ae3-d512-s5L5n-s1 / -s2 (SEED=1 / 2 with ARM_SUF=-s1 / -s2), run with NGPU=8.
#
# The paper's all-stage stepper (release d512; ARGS.txt of each arm records the arguments, followed by a description):
#   prerequisite: the stage-4 stepper ae2-d512-ss-stat-xtq3-s0 (../stepper-stage4) under the name this generation reads,
#     ln -s ae2-d512-ss-stat-xtq3-s0 latent_step/ae3-d512-ss-par
#   ae3-d512-s5L5n (seed 0; the paper uses ep59.pt):  NGPU=8 TLIM=80 S5_FROM=ss-par:last.pt bash hn-fit.sh d512 s5L5n
#   ae3-d512-s5L5n-s1 / -s2 (seeds 1, 2):            NGPU=8 TLIM=35 S5_FROM=ss-par:last.pt SEED=1 ARM_SUF=-s1 bash hn-fit.sh d512 s5L5n
#                                                    (SEED=2 ARM_SUF=-s2 for the third seed)
# (TLIM only sets the link length and --max-minutes; it does not change the training.)
# Every link is a job-hn-fit.sh job: with INIT=<ckpt> INIT_EP=<n> it starts OUT from INIT (INIT_SET_EPOCH rewrites the epoch and
# drops the optimizer state) if OUT/last.pt is missing, then runs, from the work directory,
#   srun -N1 -n$NGPU ... python -u -m stellargx.latent_step fit --out $OUT --data $DATA --phys-ae $AE_RUN $ARGS
# hn-common.sh (this directory) sets P=ae3, STATE=latent_step/ae2-<R>-state, DEC3=stoch_decoder/ae2-<R>-stoch3, BUDGET (release env;
# d512: 2.6), the epoch budgets EA0=round(60*BUDGET) and ES=round(120*BUDGET) (d512: 156 and 312), S and IDS, and defines readme,
# chain, chain_more and lastid.
source "$(dirname "${BASH_SOURCE[0]}")/hn-common.sh" "$1" || exit 1
ARM=$2; case $ARM in ss*|s5*) NAME=$ARM ;; *) NAME=hn-$ARM ;; esac; NAME=$NAME${ARM_SUF:-}; A=latent_step/$P-$R-$NAME  # ARM_SUF: a second arm of the same recipe (e.g. another seed)
[ -f $STATE/states.npz ] || { echo "hn-fit: no $STATE/states.npz (build the state first)"; exit 1; }
MEAN="--stat-stage4-only --per-run-targets --lambda-stat 1 --stat-steps 1000 --stat-burn 200 --stat-batch 4 --stat-every 2 --stat-lags 16 32 64 128 256 400 --stat-tbptt 32 --stat-w-std 0 --stat-w-acf-term 0 --stat-q 1 --stat-q-std 0 --stat-late 1 --reset-best"  # mean-only term
BASE="--all-runs --kind hnode_step --det --train-stages 4 --lr 1e-3 --epoch-windows 512 --batch 32 --H-max 80 --ema 0.99 --val-windows 64 --stats-members 1 --max-minutes 110"
case $ARM in
a0|a0d) ARGS="$BASE --epochs $EA0"; NL=${NLINK:-$(python3 -c "print(max(3, round(5 * $BUDGET / 2.6)))")}; DEP=""; unset INIT INIT_EP
    # a0d: the same recipe from scratch in its own directory, run with NGPU=8 (batch sizes per rank)
    WHAT="H-a0: HNODEStep (deterministic) on $STATE, stage-4 windows." ;;
s)  [ -f $DEC3/decoder-final.pt ] || { echo "hn-fit: no $DEC3/decoder-final.pt (step 3a, decoder gate)"; exit 1; }
    d=$(lastid $P-$R-hn-a0-link${A0_LINK:-1}); [ -n "$d" ] || { echo "hn-fit s: submit a0 first"; exit 1; }  # A0_LINK: the H-a0 link that passes epoch 30
    ARGS="$BASE --epochs $ES --reset-best --stat-stage4-only --per-run-targets --lambda-stat 1 --stat-steps 1000 --stat-burn 200 --stat-batch 4 --stat-members 1 --stat-every 2 --stat-lags 16 32 64 128 256 400 --stat-tbptt 32 --stat-ls-weight 1 --stat-q 1 --stat-corr-q 1.0 --stat-q-acf 3 --phys-dec $DEC3/decoder-final.pt --lambda-phys 1 --phys-grad-rel 1 --phys-every 4 --phys-tbptt 32 --stat-one-frac 0"
    NL=${NLINK:-6}; DEP=afterany:$d; export INIT=latent_step/$P-$R-hn-a0/last.pt INIT_EP=30
    WHAT="H-s: H-a0's recipe plus the statistics terms of the stochastic stepper (one change: no geometry jitter), from H-a0's last.pt at epoch >= 30, cosine to $ES." ;;
a0m) d=$(lastid $P-$R-hn-a0-link${A0_LINK:-2}); [ -n "$d" ] || { echo "hn-fit a0m: submit a0 first"; exit 1; }
    EA0M=${EA0M:-$(python3 -c "print(round(120 * $BUDGET / 2.6))")}
    ARGS="$BASE --epochs $EA0M $MEAN --stat-members 1"; NL=${NLINK:-5}; DEP=afterany:$d; export INIT=latent_step/$P-$R-hn-a0/last.pt INIT_EP=30
    WHAT="Mean arm H-a0m: H-a0's recipe plus the mean-only statistics term (pooled latent mean, flux-proxy mean, late-window level; no std / ACF / decoded-flux part), from H-a0's last.pt at epoch >= 30, cosine to $EA0M." ;;
a0mf) [ -f latent_step/$P-$R-hn-a0/last.pt ] || { echo "hn-fit a0mf: no H-a0 last.pt"; exit 1; }
    E2=$((EA0 + ${A0MF_EXTRA:-30})); LAM=${LAM:-0.03}
    ARGS="$BASE --epochs $E2 ${MEAN/--lambda-stat 1/--lambda-stat $LAM} --stat-members 1"; NL=${NLINK:-7}; DEP=""
    d=$(awk -v k="$P-$R-hn-a0-link" 'index($1, k) == 1 {id = $2} END {print id}' $IDS)  # wait for H-a0's last link while it is queued
    [ -n "$d" ] && squeue -h -j $d 2>/dev/null | grep -q . && DEP=afterok:$d
    export INIT=latent_step/$P-$R-hn-a0/last.pt INIT_EP=$((EA0 - 1))
    WHAT="Mean arm H-a0m (final start): H-a0's recipe plus the mean-only statistics term at lambda-stat $LAM, from H-a0's final last.pt (epoch $((EA0 - 1))), cosine to $E2." ;;
ou) [ -f latent_step/$P-$R-hn-a0/last.pt ] || { echo "hn-fit ou: no H-a0 last.pt"; exit 1; }
    ARGS="--all-runs --kind hnode_ou --drift-ckpt latent_step/$P-$R-hn-a0/last.pt --drift-lr-mult 0 --train-stages 4 --lr 1e-2 --wd 0 --M 4 --epoch-windows 512 --batch 32 --H-max 80 --ema 0.99 --val-windows 64 --stats-members 1 --max-minutes 110 --epochs ${EOU:-30} ${MEAN/--stat-w-std 0/--stat-w-std 1} --stat-members 1"
    NL=${NLINK:-3}; DEP=""; unset INIT INIT_EP
    WHAT="HNODE + OU forcing: H-a0's final network frozen (--drift-lr-mult 0), only the per-dimension AR(1) acceleration forcing (a, tau: 2 x 34 scalars, a <= 1 sd_a) trained at lr 1e-2, no weight decay, fair CRPS + ES with 4 members plus the mean-only term with its per-dim log-std part on (a long-run variance penalty), stage-4 windows, curriculum 16 / 64, $((${EOU:-30})) epochs." ;;
s5ma|s5m)  # all-stage training with the mean-only term: as s5a / s5 below but MEAN (2 members) in place of SS-stat's terms and no --phys-dec
    S5M="--all-runs --train-stages 1 2 3 4 $MEAN --stat-members 2 --trans-H 128 --trans-every 2 --trans-batch 4 --trans-members 4 --max-minutes 110"
    if [ $ARM = s5ma ]; then
        FROM=${S5_FROM:-ssm:last.pt}; FA=latent_step/$P-$R-${FROM%%:*}; FC=${FROM#*:}
        [ -f $FA/$FC ] || { echo "hn-fit s5ma: no $FA/$FC (S5_FROM=<arm>:<ckpt>)"; exit 1; }
        ARGS="$S5M --epochs 100 --lr 3e-4 --stop-epoch 25"; NL=${NLINK:-2}; DEP=""
        export INIT=$FA/$FC INIT_EP=0 INIT_SET_EPOCH=-1
        WHAT="All-stage phase b, mean-only: StochStep on stages 1-4 (short windows from every stage, the 128-step transient term from stage 1-3 starts, the mean-only term on stage-4 starts; no decoder) from $FA/$FC with its epoch set to -1 and no optimizer state, cosine lr 3e-4 over 100 epochs stopped at epoch 25."
    else
        d=$(awk -v k="$P-$R-s5ma-link" 'index($1, k) == 1 {id = $2} END {print id}' $IDS); [ -n "$d" ] || { echo "hn-fit s5m: submit s5ma first"; exit 1; }
        ARGS="$S5M --epochs 100 --lr 1.2e-4"; NL=${NLINK:-4}; DEP=afterany:$d
        export INIT=latent_step/$P-$R-s5ma/last.pt INIT_EP=25 INIT_SET_EPOCH=29
        WHAT="All-stage phase c, mean-only: phase b's epoch-25 snapshot with its epoch set to 29 (H 128 from the first epoch), cosine lr 1.2e-4 to epoch 100; same terms as phase b."
    fi ;;
s5L|s5L2|s5G|s5L3|s5Lg|s5L4|s5L5|s5L5G|s5L5n)  # all-stage stepper: from the final s5m, the transient term over 400 steps (growth
    #   and saturation in one window) and the mean-only level term also on rolls from stage 1-3 starts (<= 400 steps before stage 4,
    #   scored after 500 steps against the run's stage-4 targets); H 128 from the first epoch; run with NGPU=8 (batch sizes per rank)
    #   s5L2: from s5L's ep39.pt, early-term weight 3, 60 epochs
    #   s5G: s5L2 plus each run's growth rate gamma (bounds-c3-all.json, z-scored) as a 13th conditioning
    #   column, widened from s5L's ep39.pt with zero weights; the run's own measured gamma, held-out references included
    #   s5L3: from s5L2's ep59.pt, the stage-4 mean term at weight 2 (was 1), early weight 3, 60 epochs
    #   s5Lg: s5L3 plus the growth term (--trans-growth 1: ion log-scale slope over each transient window's stage-2 frames)
    #   s5L4: from s5L3's ep59.pt, early weight 6 (was 3), stage-4 weight 2, 60 epochs
    #   s5L5: from s5L4's ep59.pt, early weight 10, stage-4 weight 3 (s5L4 failed the stage-4 gate on one reference only)
    #   s5L5G: s5L5's recipe plus the gamma column of s5G, widened from s5L5's ep59.pt with zero weights (every model saturated at a
    #   near-fixed time whatever the run's truth: the step needs the run's growth)
    #   s5L5n (the paper's all-stage stepper): s5L5's recipe (early weight 10, stage-4 weight 3, 60 epochs) WITHOUT gamma, from the
    #   stage-4 statistics stepper (S5_FROM=ss-par:<ckpt>, latent_step/ae3-<R>-ss-par); S5_FROM required
    #   Chaining: when S5_FROM's file is missing but its arm has queued links, the new chain waits for the last
    #   one (afterany) and starts from it; FROM_EP=<n> makes the first link fail unless that parent reached epoch n.
    GA=""; case $ARM in s5G|s5L5G) GA="--gamma-input config/stages/bounds-c3-all.json" ;; esac
    MS=$MEAN; case $ARM in s5L3|s5Lg|s5L4) MS=${MEAN/--lambda-stat 1/--lambda-stat ${LAMS4:-2}} ;; s5L5|s5L5G|s5L5n) MS=${MEAN/--lambda-stat 1/--lambda-stat ${LAMS4:-3}} ;; esac
    [ $ARM = s5Lg ] && GA="--trans-growth ${LAMG:-1}"
    case $ARM in s5L) F0=s5m:last.pt; LE=${LAM5L:-1}; E5=${ES5L:-40} ;; s5L2|s5G) F0=s5L:ep39.pt; LE=${LAM5L:-3}; E5=${ES5L:-60} ;;
                 s5L4) F0=s5L3:ep59.pt; LE=${LAM5L:-6}; E5=${ES5L:-60} ;;
                 s5L5) F0=s5L4:ep59.pt; LE=${LAM5L:-10}; E5=${ES5L:-60} ;;
                 s5L5G) F0=s5L5:ep59.pt; LE=${LAM5L:-10}; E5=${ES5L:-60} ;;
                 s5L5n) [ -n "${S5_FROM:-}" ] || { echo "hn-fit s5L5n: set S5_FROM=ss-par:<ckpt> (the stage-4 statistics stepper)"; exit 1; }
                        F0=$S5_FROM; LE=${LAM5L:-10}; E5=${ES5L:-60} ;;
                 *) F0=s5L2:ep59.pt; LE=${LAM5L:-3}; E5=${ES5L:-60} ;; esac
    FROM=${S5_FROM:-$F0}; FA=latent_step/$P-$R-${FROM%%:*}; FC=${FROM#*:}
    DEP0=""  # wait for the parent arm's last link while it is queued or running (its checkpoint may exist but be partial)
    d=$(awk -v k="$P-$R-${FROM%%:*}-link" 'index($1, k) == 1 {id = $2} END {print id}' $IDS)
    if [ -n "$d" ] && squeue -h -j $d 2>/dev/null | grep -q .; then
        [ -n "${FROM_EP:-}" ] || { echo "hn-fit $ARM: parent $P-$R-${FROM%%:*} still queued (link $d): set FROM_EP"; exit 1; }
        DEP0=afterany:$d
    elif [ ! -f $FA/$FC ]; then
        echo "hn-fit $ARM: no $FA/$FC (S5_FROM=<arm>:<ckpt>)"; exit 1
    fi
    ARGS="--all-runs --train-stages 1 2 3 4 $MS --stat-members 2 --trans-H 400 --trans-every 2 --trans-batch 4 --trans-members 4 --stat-early-batch 4 --stat-early-lead 400 --stat-early-burn 500 --lambda-stat-early $LE $GA --no-curriculum --max-minutes 110 --epochs $E5 --lr ${LR5L:-1.2e-4}"
    NL=${NLINK:-4}; DEP=$DEP0; export INIT=$FA/$FC INIT_EP=${FROM_EP:-0} INIT_SET_EPOCH=-1
    WHAT="All-stage stepper: from $FA/$FC (epoch set to -1, no optimizer state), stages 1-4, the transient term over 400 steps, the mean-only term on stage-4 starts and on stage 1-3 starts after a 500-step burn (the level after saturation), stage-4 term ${MS#*--lambda-stat }, early-term weight $LE${GA:+, plus $GA}, H 128 throughout, cosine lr ${LR5L:-1.2e-4} over $E5 epochs." ;;
ssm) d=$(awk -v k="$P-$R-ss-link" 'index($1, k) == 1 {id = $2} END {print id}' $IDS); [ -n "$d" ] || { echo "hn-fit ssm: submit ss first"; exit 1; }
    ESM=$((EA0 + ${SSM_EXTRA:-100}))
    ARGS="--all-runs --train-stages 4 --epochs $ESM --max-minutes 110 $MEAN --stat-members 2"; NL=${NLINK:-3}; DEP=afterany:$d
    export INIT=latent_step/$P-$R-ss/last.pt INIT_EP=$((EA0 - 1))
    WHAT="Mean arm SS-m: SS-base's recipe plus the mean-only statistics term (2 members), from SS-base's last.pt (epoch $((EA0 - 1))) on the cosine to $ESM." ;;
ss) ARGS="--all-runs --train-stages 4 --epochs $EA0 --max-minutes 110"; NL=${NLINK:-2}; DEP=""; unset INIT INIT_EP
    WHAT="StochStep SS-base: fair CRPS + ES + temporal terms, from scratch on $STATE, stage-4 windows, $EA0 epochs." ;;
ss-stat) [ -f $DEC3/decoder-final.pt ] || { echo "hn-fit: no $DEC3/decoder-final.pt (step 3a, decoder gate)"; exit 1; }
    d=$(awk -v k="$P-$R-ss-link" 'index($1, k) == 1 {id = $2} END {print id}' $IDS); [ -n "$d" ] || { echo "hn-fit ss-stat: submit ss first"; exit 1; }
    ESS=${SS_STAT_EPOCHS:-$((EA0 + 240))}
    ARGS="--all-runs --train-stages 4 --stat-stage4-only --per-run-targets --lambda-stat 1 --stat-steps 1000 --stat-burn 200 --stat-batch 4 --stat-members 4 --stat-every 2 --stat-lags 16 32 64 128 256 400 --reset-best --stat-tbptt 32 --stat-ls-weight 0 --stat-q 1 --stat-corr-q 1.0 --stat-q-acf 3 --phys-dec $DEC3/decoder-final.pt --lambda-phys 1 --phys-grad-rel 1 --phys-every 4 --phys-tbptt 32 --stat-one-frac 0.5 --geo-jitter 0.3 --epochs $ESS --max-minutes 110"
    NL=${NLINK:-12}; DEP=afterany:$d; export INIT=latent_step/$P-$R-ss/last.pt INIT_EP=$((EA0 - 1))
    WHAT="StochStep SS-stat: the statistics recipe with --phys-dec $DEC3/decoder-final.pt, from SS-base's last.pt (epoch $((EA0 - 1))) on the cosine to $ESS." ;;
s5a|s5)  # StochStep on all four stages: SS-stat's stationary terms (stage-4 starts only) + the 128-step transient term from stage 1-3
    # starts, short windows from every stage (uniform over the frames, no --stage-mix).
    #   s5a (phase b): from S5_FROM (<arm>:<ckpt>, default ss-stat:last.pt) with its epoch set to -1 and no optimizer state, a fresh
    #       cosine lr 3e-4 over 100 epochs stopped at epoch 25 (H 16 -> 64; an earlier run went unstable at H 128 under this lr); NLINK=2
    #   s5  (phase c): from s5a's last.pt (epoch 25) with the epoch set to 29 (H 128 from the first epoch), cosine lr 1.2e-4 to 100;
    #       afterany s5a's last link; NLINK=4. Outputs latent_step/<P>-<R>-s5a, -s5.
    [ -f $DEC3/decoder-final.pt ] || { echo "hn-fit: no $DEC3/decoder-final.pt (step 3a, decoder gate)"; exit 1; }
    S5BASE="--all-runs --train-stages 1 2 3 4 --stat-stage4-only --per-run-targets --lambda-stat 1 --stat-steps 1000 --stat-burn 200 --stat-batch 4 --stat-members 4 --stat-every 2 --stat-lags 16 32 64 128 256 400 --reset-best --stat-tbptt 32 --stat-ls-weight 0 --stat-q 1 --stat-corr-q 1.0 --stat-q-acf 3 --phys-dec $DEC3/decoder-final.pt --lambda-phys 1 --phys-grad-rel 1 --phys-every 4 --phys-tbptt 32 --stat-one-frac 0.5 --geo-jitter 0.3 --trans-H 128 --trans-every 2 --trans-batch 4 --trans-members 4 --max-minutes 110"
    if [ $ARM = s5a ]; then
        FROM=${S5_FROM:-ss-stat:last.pt}; FA=latent_step/$P-$R-${FROM%%:*}; FC=${FROM#*:}
        [ -f $FA/$FC ] || { echo "hn-fit s5a: no $FA/$FC (S5_FROM=<arm>:<ckpt>)"; exit 1; }
        ARGS="$S5BASE --epochs 100 --lr 3e-4 --stop-epoch 25"; NL=${NLINK:-2}; DEP=""
        export INIT=$FA/$FC INIT_EP=0 INIT_SET_EPOCH=-1
        WHAT="All-stage phase b: StochStep on stages 1-4 (short windows from every stage, the 128-step transient term from stage 1-3 starts, SS-stat's stationary and decoded-flux terms on stage-4 starts) from $FA/$FC with its epoch set to -1 and no optimizer state, cosine lr 3e-4 over 100 epochs stopped at epoch 25 (before the H-128 phase)."
    else
        d=$(awk -v k="$P-$R-s5a-link" 'index($1, k) == 1 {id = $2} END {print id}' $IDS); [ -n "$d" ] || { echo "hn-fit s5: submit s5a first"; exit 1; }
        ARGS="$S5BASE --epochs 100 --lr 1.2e-4"; NL=${NLINK:-4}; DEP=afterany:$d
        export INIT=latent_step/$P-$R-s5a/last.pt INIT_EP=25 INIT_SET_EPOCH=29
        WHAT="All-stage phase c: phase b's epoch-25 snapshot with its epoch set to 29 (H 128 from the first epoch, no optimizer state), cosine lr 1.2e-4 to epoch 100; same terms as phase b."
    fi ;;
*) echo "usage: $0 <R> a0|a0d|a0m|a0mf|ou|s|ss|ssm|ss-stat|s5a|s5|s5ma|s5m|s5L|s5L2|s5G|s5L3|s5Lg|s5L4|s5L5|s5L5G|s5L5n"; exit 1 ;;
esac
# EXT=1: the arm as ONE job on the extended partition (Frontier's -p extended runs one job per user at a time), wall EXT_T
# (default 12:00:00), --max-minutes = wall - 10 min.
XP=""
# TLIM=<minutes> (backfill): links of TLIM minutes (--max-minutes TLIM - 10) instead of 2 h
if [ -n "${TLIM:-}" ]; then ARGS=${ARGS/--max-minutes 110/--max-minutes $((TLIM - 10))}; XP="-t $TLIM"; fi
# SEED=<n>: latent_step --seed n (n != 0 also changes the training windows); pair it with ARM_SUF (e.g. -s1) so the seed gets its
# own arm dir. Unset = seed 0.
if [ -n "${SEED:-}" ]; then ARGS="$ARGS --seed $SEED"; WHAT="$WHAT Seed $SEED."; fi
# LSOFF=<sd>: latent_step --ls-offset-sd sd, a random per-trajectory level offset (log units per species) on every training rollout
if [ -n "${LSOFF:-}" ]; then ARGS="$ARGS --ls-offset-sd $LSOFF"; WHAT="$WHAT Level offsets, sd $LSOFF log units."; fi
# LSOFF_TERMS=stage4: the offsets only on the stage-4 statistics / phys terms (--ls-offset-terms stage4)
if [ -n "${LSOFF_TERMS:-}" ]; then ARGS="$ARGS --ls-offset-terms $LSOFF_TERMS"; WHAT="$WHAT Offsets on the $LSOFF_TERMS terms only."; fi
if [ "${EXT:-0}" = 1 ]; then
  ET=${EXT_T:-12:00:00}; EM=$(python3 -c "h, m, s = map(int, '$ET'.split(':')); print(h * 60 + m - 10)")
  ARGS=${ARGS/--max-minutes 110/--max-minutes $EM}; NL=1; XP="-p extended -t $ET"; WHAT="$WHAT One job on -p extended ($ET)."
fi
# GPU use: on >= 4 GPUs the all-stage StochStep arms run term-parallel at the per-rank recipe's global sizes (each per-rank size
# present in ARGS x NGPU: the same data per step, ~2.3x per epoch), and the HNODE --det arms shard their epoch-end evaluation over
# the ranks (same scores, evaluation ~2x). TPAR=0 / ESHARD=0: the single-rank path.
scale() {  # scale <flag> <default or ""> -> "<flag> <value x NGPU>" when the flag is set (or has a default) and nonzero
  local v; v=$(echo " $ARGS " | grep -oE -- " $1 [0-9]+" | tail -1 | awk '{print $2}'); [ -z "$v" ] && v=$2
  [ -n "$v" ] && [ "$v" != 0 ] && echo "$1 $((v * NGPU))"
}
case $ARM in
s5ma|s5m|s5L|s5L2|s5G|s5L3|s5Lg|s5L4|s5L5|s5L5G|s5L5n)
  if [ "${NGPU:-1}" -ge 4 ] && [ "${TPAR:-1}" = 1 ]; then
    ARGS="$ARGS --global-batch --term-parallel $(scale --batch 32) $(scale --epoch-windows 2048) $(scale --trans-batch "") $(scale --stat-batch "") $(scale --stat-early-batch "")"
    WHAT="$WHAT Term-parallel on $NGPU GPUs (--global-batch --term-parallel; global batch sizes $NGPU x the per-rank recipe's)."
  fi ;;
a0|a0d|a0m|a0mf)
  if [ "${NGPU:-1}" -gt 1 ] && [ "${ESHARD:-1}" = 1 ]; then ARGS="$ARGS --eval-shard"; WHAT="$WHAT Epoch-end evaluation sharded over the ranks."; fi ;;
esac
[ "${NGPU:-1}" != 1 ] && WHAT="$WHAT DDP on $NGPU GPUs (batch sizes per rank)."
if [ "${DRY:-0}" = 1 ]; then echo "DRY $A: $WHAT Args: $ARGS"; else  # a dry run writes no README / ARGS.txt into the arm
readme $A "$WHAT Args: $ARGS"
[ -f $A/ARGS.txt ] || echo "$ARGS ($WHAT)" > $A/ARGS.txt
fi
export OUT=$A DATA=$STATE ARGS
# MORE_LINKS=n (not MORE: the pager variable of the login shell): n more links after the recorded ones of this arm (a chain that ended short), then exit
if [ -n "${MORE_LINKS:-}" ]; then chain_more $P-$R-$NAME $MORE_LINKS --export=ALL -N 1 $XP -J $P-$R-$NAME $S/job-hn-fit.sh || exit 1; grep "^$P-$R-$NAME-link" $IDS; exit 0; fi
chain $P-$R-$NAME $NL "$DEP" --export=ALL -N 1 $XP -J $P-$R-$NAME $S/job-hn-fit.sh || exit 1
grep "^$P-$R-$NAME-link" $IDS
