#!/bin/bash
# Example (Frontier, SLURM; site-specific, not a supported tool). See reproduce/slurm/README.md.
# Stage-4 latent models of release R on its state (1-node 2-h links, --max-minutes 110, each resumes from last.pt); every link is a
# job-hn-fit.sh job running python -m stellargx.latent_step fit --out <arm> --data <state> --phys-ae $AE_RUN <args>.
#   bash reproduce/slurm/stepper-stage4/hn-fit.sh <R> a0    H-a0: HNODE (HNODEStep --det, lr 1e-3, 60 x BUDGET epochs, 512 windows of
#                                                 32 per epoch, window curriculum to 80 frames = 40 units, EMA 0.99); NLINK=3.
#                                                 Needs HNODE (HNODE_SRC, external).
#   bash reproduce/slurm/stepper-stage4/hn-fit.sh <R> s     H-s: H-a0 plus the long-rollout statistics terms of the stochastic stepper
#                                                 (per-run targets, std / ACF of the PCs and the log-amplitudes, the flux proxy and its
#                                                 memory --stat-q-acf 3, the decoded flux through 3a's decoder-final.pt), from H-a0's
#                                                 last.pt once it is at epoch >= 30 (on an untrained HNODE those terms are ~1e22), on a
#                                                 cosine to epoch 120 x BUDGET; first link afterany H-a0's link 1; NLINK=6
# Both refuse before the state exists; H-s also before 3a's decoder-final.pt (the decoder gate comes first).
# Stochastic stepper (StochStep), from scratch:
#   bash reproduce/slurm/stepper-stage4/hn-fit.sh <R> ss       SS-base: StochStep (fair CRPS + ES + temporal), stage-4 windows, 60 x BUDGET epochs; NLINK=2
#   bash reproduce/slurm/stepper-stage4/hn-fit.sh <R> ss-stat  SS-stat: statistics terms, 4 members, decoded flux through 3a, geometry
#                                                    jitter 0.3, from SS-base's last.pt (epoch >= EA0 - 1) on its cosine to EA0 + 240
#                                                    (SS_STAT_EPOCHS overrides the end); afterany SS-base's last link; NLINK=12.
#                                                    SS_FROM=<SS-base arm> with ARM_SUF=<suffix>: several SS-stat arms (seeds) from one SS-base.
# Outputs latent_step/ae2-<R>-<arm><ARM_SUF> (HNODE arms: ae2-<R>-hn-<arm>), ids keys and job names ae2-<R>-<name>.
#
# The paper's checkpoints (release d512; ARGS.txt of each arm records the arguments, followed by a description in parentheses):
#   ae2-d512-hn-a0 (HNODE baseline):     TLIM=120 bash hn-fit.sh d512 a0
#   ae2-d512-ss (stepper base):          TLIM=117 bash hn-fit.sh d512 ss
#   ae2-d512-ss-stat-xtq3-s<k>, k=0,1,2 (stage-4 stepper, three seeds; the paper uses last.pt = epoch 395):
#     SS_FROM=ss ARM_SUF=-xtq3-s<k> FIT_EXTRA="--phys-xi-traj --stat-q 3 --seed <k>" bash hn-fit.sh d512 ss-stat
# (TLIM only sets the link length and --max-minutes; it does not change the training.)
source "$(dirname "${BASH_SOURCE[0]}")/hn-common.sh" "$1" || exit 1
ARM=$2; case $ARM in ss*|s5*) NAME=$ARM${ARM_SUF:-} ;; *) NAME=hn-$ARM${ARM_SUF:-} ;; esac; A=latent_step/ae2-$R-$NAME  # ARM_SUF: another arm of the same recipe (seed, state variant with STATE_SUF)
[ -f $STATE/states.npz ] || { echo "hn-fit: no $STATE/states.npz (build the state first)"; exit 1; }
BASE="--all-runs --kind hnode_step --det --train-stages 4 --lr 1e-3 --epoch-windows 512 --batch 32 --H-max 80 --ema 0.99 --val-windows 64 --stats-members 1 --max-minutes 110"
case $ARM in
a0) ARGS="$BASE --epochs $EA0"; NL=${NLINK:-3}; DEP=""; unset INIT INIT_EP
    WHAT="H-a0: HNODEStep (deterministic) on $STATE, stage-4 windows." ;;
s)  [ -f $DEC3/decoder-final.pt ] || { echo "hn-fit: no $DEC3/decoder-final.pt (step 3a, decoder gate)"; exit 1; }
    d=$(lastid ae2-$R-hn-a0-link${A0_LINK:-1}); [ -n "$d" ] || { echo "hn-fit s: submit a0 first"; exit 1; }  # A0_LINK: the H-a0 link that passes epoch 30
    ARGS="$BASE --epochs $ES --reset-best --stat-stage4-only --per-run-targets --lambda-stat 1 --stat-steps 1000 --stat-burn 200 --stat-batch 4 --stat-members 1 --stat-every 2 --stat-lags 16 32 64 128 256 400 --stat-tbptt 32 --stat-ls-weight 1 --stat-q 1 --stat-corr-q 1.0 --stat-q-acf 3 --phys-dec $DEC3/decoder-final.pt --lambda-phys 1 --phys-grad-rel 1 --phys-every 4 --phys-tbptt 32 --stat-one-frac 0"
    NL=${NLINK:-6}; DEP=afterany:$d; export INIT=latent_step/ae2-$R-hn-a0/last.pt INIT_EP=30
    WHAT="H-s: H-a0's recipe plus the statistics terms of the stochastic stepper (one change: no geometry jitter), from H-a0's last.pt at epoch >= 30, cosine to $ES." ;;
ss) ARGS="--all-runs --train-stages 4 --epochs $EA0 --max-minutes 110"; NL=${NLINK:-2}; DEP=""; unset INIT INIT_EP
    WHAT="StochStep SS-base: fair CRPS + ES + temporal terms, from scratch on $STATE, stage-4 windows, $EA0 epochs." ;;
ss-stat) [ -f $DEC3/decoder-final.pt ] || { echo "hn-fit: no $DEC3/decoder-final.pt (step 3a, decoder gate)"; exit 1; }
    SSB=${SS_FROM:-ss${ARM_SUF:-}}  # SS_FROM=ss with ARM_SUF=-xtq3-s1 ...: several SS-stat arms (seeds) from one SS-base
    d=$(awk -v k="ae2-$R-$SSB-link" 'index($1, k) == 1 {id = $2} END {print id}' $IDS); [ -n "$d" ] || { echo "hn-fit ss-stat: submit ss first"; exit 1; }
    ESS=${SS_STAT_EPOCHS:-$((EA0 + 240))}
    ARGS="--all-runs --train-stages 4 --stat-stage4-only --per-run-targets --lambda-stat 1 --stat-steps 1000 --stat-burn 200 --stat-batch 4 --stat-members 4 --stat-every 2 --stat-lags 16 32 64 128 256 400 --reset-best --stat-tbptt 32 --stat-ls-weight 0 --stat-q 1 --stat-corr-q 1.0 --stat-q-acf 3 --phys-dec $DEC3/decoder-final.pt --lambda-phys 1 --phys-grad-rel 1 --phys-every 4 --phys-tbptt 32 --stat-one-frac 0.5 --geo-jitter 0.3 --epochs $ESS --max-minutes 110"
    NL=${NLINK:-12}; DEP=afterany:$d; export INIT=latent_step/ae2-$R-$SSB/last.pt INIT_EP=$((EA0 - 1))
    WHAT="StochStep SS-stat: the statistics recipe with --phys-dec $DEC3/decoder-final.pt, from SS-base's last.pt (epoch $((EA0 - 1))) on the cosine to $ESS." ;;
s5a|s5|s5d|s5a-*|s5-*|s5d-*)  # StochStep on all four stages (an earlier all-stage recipe; the paper's all-stage stepper is in ../stepper-allstage).
    # A suffix (s5a-st / s5-st) names a second run of the same release from another checkpoint; s5-<suf> follows s5a-<suf>.
    # SS-stat's stationary terms (stage-4 starts only) + the 128-step transient term from stage 1-3 starts, short windows from every
    # stage (uniform over the frames, no --stage-mix).
    #   s5a (phase b): from S5_FROM (<arm>:<ckpt>, default ss-stat:last.pt) with its epoch set to -1 and no optimizer state, a fresh
    #       cosine lr 3e-4 over 100 epochs stopped at epoch 25 (H 16 -> 64; an earlier run went unstable at H 128 under this lr); NLINK=2
    #   s5  (phase c): from s5a's last.pt (epoch 25) with the epoch set to 29 (H 128 from the first epoch), cosine lr 1.2e-4 to 100;
    #       afterany s5a's last link; NLINK=4. Outputs latent_step/ae2-<R>-s5a, -s5.
    [ -f $DEC3/decoder-final.pt ] || { echo "hn-fit: no $DEC3/decoder-final.pt (step 3a, decoder gate)"; exit 1; }
    S5BASE="--all-runs --train-stages 1 2 3 4 --stat-stage4-only --per-run-targets --lambda-stat 1 --stat-steps 1000 --stat-burn 200 --stat-batch 4 --stat-members 4 --stat-every 2 --stat-lags 16 32 64 128 256 400 --reset-best --stat-tbptt 32 --stat-ls-weight 0 --stat-q 1 --stat-corr-q 1.0 --stat-q-acf 3 --phys-dec $DEC3/decoder-final.pt --lambda-phys 1 --phys-grad-rel 1 --phys-every 4 --phys-tbptt 32 --stat-one-frac 0.5 --geo-jitter 0.3 --trans-H 128 --trans-every 2 --trans-batch 4 --trans-members 4 --max-minutes 110"
    if [ ${ARM%%-*} = s5a ]; then
        FROM=${S5_FROM:-ss-stat:last.pt}; FA=latent_step/ae2-$R-${FROM%%:*}; FC=${FROM#*:}
        [ -f $FA/$FC ] || { echo "hn-fit s5a: no $FA/$FC (S5_FROM=<arm>:<ckpt>)"; exit 1; }
        ARGS="$S5BASE --epochs 100 --lr 3e-4 --stop-epoch 25"; NL=${NLINK:-2}; DEP=""
        export INIT=$FA/$FC INIT_EP=0 INIT_SET_EPOCH=-1
        WHAT="All-stage phase b: StochStep on stages 1-4 (short windows from every stage, the 128-step transient term from stage 1-3 starts, SS-stat's stationary and decoded-flux terms on stage-4 starts) from $FA/$FC with its epoch set to -1 and no optimizer state, cosine lr 3e-4 over 100 epochs stopped at epoch 25 (before the H-128 phase)."
    elif [ ${ARM%%-*} = s5d ]; then
        # Phase d: phase c's end state under stronger stationary terms: lambda-stat 3, 8 stat members, a fresh cosine lr 6e-5 over
        # 40 epochs (epoch set to -1, no optimizer state), H 128 throughout. From the matching phase c's last.pt (s5d -> s5,
        # s5d-st -> s5-st), epoch >= S5D_FROM_EP (default 90). Output latent_step/ae2-<R>-s5d[-suf]; NLINK=7.
        SUF=${ARM#s5d}; PC=s5$SUF; FA=latent_step/ae2-$R-$PC
        [ -f $FA/last.pt ] || { echo "hn-fit $ARM: no $FA/last.pt (phase c first)"; exit 1; }
        S5D=${S5BASE/--lambda-stat 1 /--lambda-stat 3 }; S5D=${S5D/--stat-members 4 /--stat-members 8 }
        # --no-curriculum: H 128 from epoch 0 (the 16 / 64 / 128 curriculum is keyed on the epoch number, which the reset puts at 0)
        ARGS="$S5D --no-curriculum --epochs 40 --lr 6e-5"; NL=${NLINK:-7}; DEP=""
        export INIT=$FA/last.pt INIT_EP=${S5D_FROM_EP:-90} INIT_SET_EPOCH=-1
        WHAT="All-stage phase d: phase c's last.pt ($FA) with its epoch set to -1 and no optimizer state, lambda-stat 3 and 8 stat members (phase c: 1 and 4), cosine lr 6e-5 over 40 epochs at H 128 from the first epoch (--no-curriculum); the other terms as phase c."
    else
        SUF=${ARM#s5}; PB=s5a$SUF  # the matching phase b (s5 -> s5a, s5-st -> s5a-st)
        d=$(awk -v k="ae2-$R-$PB-link" 'index($1, k) == 1 {id = $2} END {print id}' $IDS); [ -n "$d" ] || { echo "hn-fit $ARM: submit $PB first"; exit 1; }
        ARGS="$S5BASE --epochs 100 --lr 1.2e-4"; NL=${NLINK:-4}; DEP=afterany:$d
        export INIT=latent_step/ae2-$R-$PB/last.pt INIT_EP=25 INIT_SET_EPOCH=29
        WHAT="All-stage phase c: phase b's epoch-25 snapshot with its epoch set to 29 (H 128 from the first epoch, no optimizer state), cosine lr 1.2e-4 to epoch 100; same terms as phase b."
    fi ;;
*) echo "usage: $0 <R> a0|s|ss|ss-stat|s5a|s5|s5d"; exit 1 ;;
esac
# TLIM=<minutes>: each link asks for TLIM minutes and stops itself 6 min before (--max-minutes); NLINK to cover the rest
ARGS="$ARGS${FIT_EXTRA:+ $FIT_EXTRA}"  # FIT_EXTRA: extra fit args of this arm (e.g. ARM_SUF=-ddpb4 NGPU=8 FIT_EXTRA="--batch 4": 8 GPUs at the single-GPU global batch)
TOPT=""; if [ -n "${TLIM:-}" ]; then ARGS=${ARGS/--max-minutes 110/--max-minutes $((TLIM - 6))}; TOPT="-t $TLIM"; fi
readme $A "$WHAT Args: $ARGS"
[ -f $A/ARGS.txt ] || echo "$ARGS ($WHAT)" > $A/ARGS.txt
export OUT=$A DATA=$STATE ARGS
# MORE_LINKS=n (not MORE: the pager variable of the login shell): n more links after the recorded ones of this arm (a chain that ended short), then exit
if [ -n "${MORE_LINKS:-}" ]; then chain_more ae2-$R-$NAME $MORE_LINKS $TOPT --export=ALL -N 1 -J ae2-$R-$NAME $S/job-hn-fit.sh || exit 1; grep "^ae2-$R-$NAME-link" $IDS; exit 0; fi
chain ae2-$R-$NAME $NL "$DEP" $TOPT --export=ALL -N 1 -J ae2-$R-$NAME $S/job-hn-fit.sh || exit 1
grep "^ae2-$R-$NAME-link" $IDS
