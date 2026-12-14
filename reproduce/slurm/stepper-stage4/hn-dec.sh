#!/bin/bash
# Example (Frontier, SLURM; site-specific, not a supported tool). See reproduce/slurm/README.md.
# Decoders of release R, one chain (4-node 2-h links, --max-minutes 110, each resumes from last.ckpt):
#   3a ae2-<R>-stoch3: the flux-term decoder (stoch3 recipe) from scratch, 60 epochs (budget-scaled), on the training runs' full
#      runs ($RDIR/st-train-dec.yaml, t 0-600 at stride 4), frames before stage 4 weighted 3;  NLINK3=6. Its decoder-final.pt is the
#      --phys-dec of the stepper's decoded-flux loss (hn-fit.sh).
#   3b ae2-<R>-pair2: the generative decoder (pair2 recipe: pairs, AR(1) rho 0.9, w_dq 10, lr 3e-5, --q-floor 0.05, 20 epochs) from
#      3a's decoder-final.pt, which its first link makes;  NLINK2=4
#   bash reproduce/slurm/stepper-stage4/hn-dec.sh <R>
# Each link is a job-hn-dec.sh job: with FINALIZE="<dir> <epochs>" it first copies <dir>/decoder.pt (EMA) to decoder-final.pt once
# the chain reached <epochs> (hn-finalize.sh), then runs python -m stellargx.stoch_decoder fit --ae $AE_RUN --out $OUT $EXTRA.
# hn-common.sh (this directory) sets DEC3, DECP, DECPRESET, TRAIN_RUNS, NRUN, the epoch budgets E3=round(60*45/NRUN*DEC_BUDGET) and
# E2=round(20*45/NRUN*DEC_BUDGET), S and IDS, and defines readme, chain and chain_more.
source "$(dirname "${BASH_SOURCE[0]}")/hn-common.sh" "$1" || exit 1
P=$DECPRESET; NN=${NODES:-${DEC_NODES:-4}}  # DEC_NODES of the release env (d512: 16); ONLY=stoch3 | pair2 submits one chain
# links of 110 min from the training rates per 4 nodes (stoch3 7.5, pair2 12 min per epoch of 45 runs) x1.2 (measured: 4 nodes
# ~19 min per epoch with validation, 16 nodes 53-60 min) with ~100 min of training per link (16-node setup ~10 min), +1 spare
# in whole epochs per link (a budget stop mid-epoch may redo that epoch on resume): links = ceil(epochs / epochs per link) + 1
read NL3 NL2 < <(python3 -c "
import math; n=$NRUN; f=4/$NN
def nl(E, m):
    em = 1.2 * m * n / 45 * f; return math.ceil(E / max(1, int(100 // em))) + 1 if em < 100 else E + 1
print(nl($E3, 7.5), nl($E2, 12))")
A3="--multi-run --runs-from-preset --preset $P --es-rel --s-lowk 4 --w-zon 1 --ema-warmup 10 --workers ${WORKERS:-8} --w-pre 3 --epochs $E3 --val-every 2 --ckpt-every 1"
AP="--multi-run --runs-from-preset --preset $P --es-rel --s-lowk 4 --w-zon 1 --ema-warmup 10 --workers ${WORKERS:-8} --pair-rho 0.9 --w-dq 10 --init-decoder $DEC3/decoder-final.pt --w-pre 3 --epochs $E2 --lr 3e-5 --q-floor 0.05 --val-every 2 --ckpt-every 1"
readme $DEC3 "Step 3a: the flux-term decoder (stoch3 recipe), $E3 epochs on the $NRUN training runs of $TRAIN_RUNS (budget x$BUDGET). Args: $A3. decoder-final.pt = decoder.pt (EMA) at epoch $E3."
readme $DECP "Step 3b: the evaluation decoder (pair2 recipe) from $DEC3/decoder-final.pt, $E2 epochs (budget x$BUDGET). Args: $AP. decoder-final.pt = decoder.pt at epoch $E2; the decoder of every gate roll (rho 0.9)."
[ -f $DEC3/ARGS.txt ] || echo "$A3" > $DEC3/ARGS.txt; [ -f $DECP/ARGS.txt ] || echo "$AP" > $DECP/ARGS.txt
export ARM=ae2-$R-stoch3 OUT=$DEC3 EXTRA="$A3"; unset FINALIZE
# MORE3=n: n more stoch3 links after the recorded ones (a chain that ended short), then exit
# WORKERS=n: DataLoader workers per rank (default 8); 4 avoids the SIGBUS ("insufficient shared memory") seen with 8 on 16 nodes
if [ -n "${MORE3:-}" ]; then chain_more ae2-$R-stoch3 $MORE3 --export=ALL -N $NN -J ae2-$R-stoch3 $S/job-hn-dec.sh || exit 1; grep "^ae2-$R-stoch3" $IDS; exit 0; fi
[ "${ONLY:-}" = pair2 ] || chain ae2-$R-stoch3 ${NLINK3:-$NL3} "" --export=ALL -N $NN -J ae2-$R-stoch3 $S/job-hn-dec.sh || exit 1
export ARM=ae2-$R-pair2 OUT=$DECP EXTRA="$AP" FINALIZE="$DEC3 $E3"
D3=$(awk -v k="ae2-$R-stoch3-link" 'index($1, k) == 1 {id = $2} END {print id}' $IDS)
# no dependency once Slurm has purged a finished stoch3 link (sbatch rejects a dependency on an unknown job id)
scontrol show job $D3 2>&1 | grep -q 'Invalid job id' && { echo "hn-dec: stoch3 link $D3 is gone from Slurm; pair2 without a dependency"; D3=; }
[ "${ONLY:-}" = stoch3 ] || chain ae2-$R-pair2 ${NLINK2:-$NL2} "${D3:+afterany:$D3}" --export=ALL -N $NN -J ae2-$R-pair2 $S/job-hn-dec.sh || exit 1
grep "^ae2-$R-\(stoch3\|pair2\)" $IDS
