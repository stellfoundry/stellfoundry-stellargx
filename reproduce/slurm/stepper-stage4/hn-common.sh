#!/bin/bash
# Example (Frontier, SLURM; site-specific, not a supported tool). See reproduce/slurm/README.md.
# Sourced by the launchers of this directory (stage-4 stepper generation): source hn-common.sh <R>.
# Changes to the work directory, sources reproduce/slurm/release.sh <R> (AE_RUN, GEO_NORM, AES_COMMIT, BUDGET, RDIR), sets the paths
# of the shared inputs of release R and the epoch budgets, and defines readme(), chain(), chain_more() and lastid().
# IDS: a text file of "<key> <jobid>" lines (one per submitted job; default logs/ids/stepper-stage4.ids in the work directory);
# DRY=1 with IDS=<scratch file> for a dry run (nothing submitted).
: "${STELLARGX_REPO:?set to the repository root}"
S=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)  # this directory (before the cd: BASH_SOURCE may be relative)
cd "${STELLARGX_WORK:?set to the work directory}" || exit 1
IDS=${IDS:-$STELLARGX_WORK/logs/ids/stepper-stage4.ids}
mkdir -p "$(dirname "$IDS")"
source "$STELLARGX_REPO/reproduce/slurm/release.sh" "${1:?usage: <launcher> <R>}" || exit 1
ENC=${ENC_DIR:-latent_probe/ae2-$R-st-ref21-all}      # step 1: encodings every 0.5 units; ENC_DIR of the release env
STATE=latent_step/ae2-$R-state${STATE_SUF:-}        # step 2: PC basis + state of the release's training runs; STATE_SUF: alternative states
DEC3=stoch_decoder/ae2-$R-stoch3                     # step 3a: flux-term decoder (the stepper's --phys-dec)
DECP=${DECP_DIR:-stoch_decoder/ae2-$R-pair2}         # step 3b: evaluation (generative) decoder; DECP_DIR=<dir> with SUF0=<suffix> rolls gate 4 through another one
ORC=stoch_decoder/ae2-$R-oracle-stages               # decoder oracles (job-oracle-stages.sh)
# encode files: run_NN.npz with NN >= 100 for the tiers (three digits), so never glob run_??.npz; NENC = runs of the encode preset
nenc_of() { ls $ENC/run_*.npz 2>/dev/null | grep -vc '_sh[0-9]*\.npz$'; }
if [ -n "${ENC_DIR:-}" ] && [ -f $RDIR/st-enc.yaml ]; then NENC=$(grep -c '^    - "exp4' $RDIR/st-enc.yaml); else NENC=80; fi
TAGS="one c3xs-b c3xs-c c3xs-d heldout-h1 heldout-h2 heldout-h3"   # the seven reference runs (four training, three held out)
# The release presets ($RDIR) ship in reproduce/configs/releases/<R>/ (init_work.py copies them); the original generated them
# with a private make_release_presets.py when missing.
[ -d $RDIR ] || { echo "hn-common: no $RDIR (copy reproduce/configs/releases/$R into the work directory's config/)"; return 1 2>/dev/null || exit 1; }
# The tier: the stepper, state and decoders train on the runs the release's autoencoder was trained on ($RDIR/RUNS-train.txt,
# $RDIR/st-train-dec.yaml from its config.yaml). Budget: the 45-run reference budget (stoch3 60 epochs, pair2 20, H-a0 60, H-s 120)
# times BUDGET (config/releases/<R>.env: 1 for XS / S, 1.7 for L, 2.6 for XL); the decoders keep their samples
# (epochs x 45 / n_runs x BUDGET), the latent models their epochs x BUDGET (an epoch is 512 windows).
TRAIN_RUNS=$RDIR/RUNS-train.txt; DECPRESET=$RDIR/st-train-dec.yaml
[ -f $TRAIN_RUNS ] && [ -f $DECPRESET ] || { echo "hn-common: $TRAIN_RUNS / $DECPRESET missing"; return 1 2>/dev/null || exit 1; }
# DEC_BUDGET (env, default BUDGET): the decoders' factor alone
NRUN=$(grep -c . $TRAIN_RUNS); BUDGET=${BUDGET:-1}; DEC_BUDGET=${DEC_BUDGET:-$BUDGET}
read E3 E2 EA0 ES < <(python3 -c "b=float('$BUDGET'); d=float('$DEC_BUDGET'); n=$NRUN; print(round(60*45/n*d), round(20*45/n*d), round(60*b), round(120*b))")
# HS_EPOCHS (env): the H-s end epoch in place of 120 x BUDGET
ES=${HS_EPOCHS:-$ES}
readme() {  # readme <dir> <what>: provenance of a shared output (release, autoencoder run dir, code versions)
  mkdir -p $1; [ -f $1/README.md ] && return 0
  cat > $1/README.md <<EOR
# $1

$2

- Release: **$R** (config/releases/$R.env)
- AE run dir (read-only): \`$AE_RUN\`
- Geometry statistics: \`$GEO_NORM\`
- Autoencoder code version: $AES_COMMIT; StellarGX commit at launch: $(git -C "$STELLARGX_REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)
- Written by reproduce/slurm/stepper-stage4 ($(date +%F)).
EOR
}
chain() {  # chain <key> <nlink> <first-dependency or ""> <sbatch args...>: links 1..n, link k afterany link k-1
  local key=$1 n=$2 dep=$3; shift 3
  bash $S/sb.sh $IDS $key-link1 ${dep:+--dependency=$dep} "$@" || return 1
  local prev=$(awk -v k=$key-link1 '$1==k{print $2}' $IDS)
  for k in $(seq 2 $n); do
    bash $S/sb.sh $IDS $key-link$k --dependency=afterany:$prev "$@" || return 1
    prev=$(awk -v k=$key-link$k '$1==k{print $2}' $IDS)
  done
}
chain_more() {  # chain_more <key> <nmore> <sbatch args...>: links k+1..k+n after the last recorded link k of <key>
  local key=$1 n=$2; shift 2
  local k=$(awk -v k=$key-link 'index($1, k) == 1 {sub(k, "", $1); if ($1 + 0 > m) m = $1 + 0} END {print m + 0}' $IDS)
  [ "$k" -gt 0 ] || { echo "chain_more: no $key links in $IDS"; return 1; }
  local prev=$(awk -v k=$key-link$k '$1==k{print $2}' $IDS) j
  # a finished link purged from Slurm cannot be a dependency (sbatch: "Invalid job id"): the first added link goes without one
  scontrol show job $prev 2>&1 | grep -q 'Invalid job id' && { echo "chain_more: link $k ($prev) is gone from Slurm; link $((k + 1)) without a dependency"; prev=; }
  for j in $(seq $((k + 1)) $((k + n))); do
    bash $S/sb.sh $IDS $key-link$j ${prev:+--dependency=afterany:$prev} "$@" || return 1
    prev=$(awk -v k=$key-link$j '$1==k{print $2}' $IDS)
  done
}
lastid() { awk -v k=$1 '$1==k{print $2}' $IDS; }
