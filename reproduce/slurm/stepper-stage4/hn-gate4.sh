#!/bin/bash
# Example (Frontier, SLURM; site-specific, not a supported tool). See reproduce/slurm/README.md.
# Seven-reference stage-4 gate of one latent-model checkpoint of release R (Sec. 4.1 selection numbers 0.046 / 0.044, Sec. 4.6
# HNODE / deterministic / stochastic strict passes, Sec. 4.6 block test through 500 units):
# per reference 4 windows x 2 members x 1000 steps (500 units) from the release's stage-4 preset ($RDIR/s4-<tag>.yaml), decoded by
# the generative decoder (pair2 decoder-final.pt, XI_RHO 0.9, suffix dp2r09; the deterministic HNODE's members differ by the decoder
# noise only), centred on this release's state (--ls-center), then python -m stellargx.long_rollout score (afterok).
# Rolls and scores are job-long-rollout.sh jobs. Tables: stellargx.eval.eval_suite; block test: stellargx.eval.rollout_breaktime.
#   bash reproduce/slurm/stepper-stage4/hn-gate4.sh <R> <arm a0|s|ss|ss-stat> <ckpt.pt> <tag>      e.g. hn-gate4.sh d512 ss-stat-xtq3-s0 last.pt ep395
# AE-decoder control: the same rolls also decoded by the release's own frozen decoder (--dec frozen, 1 member: the HNODE is
# deterministic, so frozen members would be identical), outputs *-aedec; DECS="pair2" or "ae" for one only.
# REFS="..." a subset; XEXTRA adds roll args (DECS=pair2 SUF0=dp2r09lat XEXTRA=--store-latent NOSCORE=1 for the latent diagnostic).
# Score dirs long_rollout/prob-score/<arm>/<ref>-<tag>-<suffix>.
# hn-common.sh (this directory) sets STATE, DECP, RDIR, TAGS, AE_RUN, S and IDS and defines lastid; sb.sh submits idempotently.
source "$(dirname "${BASH_SOURCE[0]}")/hn-common.sh" "$1" || exit 1
case $2 in ss*|s5*) ARM=ae2-$R-$2 ;; *) ARM=ae2-$R-hn-$2 ;; esac;  # ss / ss-stat / s5a / s5: StochStep (hn-fit.sh)
 CK=$3; TAG=$4; [ -n "$CK" ] && [ -n "$TAG" ] || { echo "usage: $0 <R> <a0|s|ss|ss-stat> <ckpt.pt> <tag>"; exit 1; }
[ -f latent_step/$ARM/$CK ] || { echo "no latent_step/$ARM/$CK"; exit 1; }
# the pair2 decoder is required only when it scores: releases whose rolls score through the AE decoder alone use DECS=ae
case " ${DECS:-pair2 ae} " in *" pair2 "*) [ -f $DECP/decoder-final.pt ] || { echo "no $DECP/decoder-final.pt (decoder gate first)"; exit 1; } ;; esac
CENTER=${CENTER_NPZ:-$STATE/states.npz}  # CENTER_NPZ=<npz with l_bar_run, run_path> SUF0=aedec-geoc: the geometry-predicted centre, no --ls-truth fallback
for d in ${DECS:-pair2 ae}; do
case $d in
  pair2) DEC=$DECP/decoder-final.pt; SUF=${SUF0:-dp2r09}; XR=0.9; MEM=2 ;;
  ae)    DEC=frozen; SUF=${SUF0:-aedec}; XR=0; MEM=1; case $2 in ss*) MEM=2 ;; esac ;;  # StochStep is stochastic: 2 members, as pair2
  *) echo "DECS: pair2 and / or ae"; exit 1 ;;
esac
for r in ${REFS:-$TAGS}; do
  OUT=long_rollout/$r-$ARM-$TAG-$SUF
  K=$ARM-gate-$TAG-$r-$SUF
  env PRESET=$RDIR/s4-$r.yaml MODEL=lat:latent_step/$ARM:$CK AE=$AE_RUN DEC=$DEC XI_RHO=$XR MEMBERS=$MEM OUT=$OUT \
    EXTRA="--ls-center $CENTER $([ -n "${CENTER_NPZ:-}" ] || echo --ls-truth long_rollout/$r-truth/truth.npz) ${XEXTRA:-}" \
    bash $S/sb.sh $IDS $K-roll --export=ALL -J ae2-$R-gate4 -t ${T_ROLL:-0:20:00} "$STELLARGX_REPO/reproduce/slurm/job-long-rollout.sh"  # rolls took <= 6.5 min; short limits backfill
  [ -n "${NOSCORE:-}" ] && continue
  rid=$(lastid $K-roll)
  env STAGE=score TRUTH=long_rollout/$r-truth OUT=long_rollout/prob-score/$ARM/$r-$TAG-$SUF DIRS=$OUT \
    bash $S/sb.sh $IDS $K-score --dependency=afterok:$rid --export=ALL -J ae2-$R-gate4 -t ${T_SCORE:-0:15:00} "$STELLARGX_REPO/reproduce/slurm/job-long-rollout.sh"
done
done
grep "^$ARM-gate-$TAG-" $IDS
