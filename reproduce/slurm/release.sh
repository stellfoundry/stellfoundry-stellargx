#!/bin/bash
# Example (Frontier, SLURM; site-specific, not a supported tool). See reproduce/slurm/README.md.
# source reproduce/slurm/release.sh <R>   (from the work directory, STELLARGX_WORK)
# Exports R, AE_RUN (the autoencoder release's run dir, read-only), GEO_NORM, AES_COMMIT and RDIR=config/releases/<R> (the
# generated presets) from config/releases/<R>.env. The latent-model launchers (hn-*.sh, job-pop-roll.sh, job-oracle-stages.sh)
# source it, and the Python defaults (stellargx.stoch_decoder --ae, stellargx.latent_step --phys-ae) read AE_RUN.
# The paper's release is R=d512 (AE_RUN=logs/gx-vit/exp-aes2-XLdec-d512-5880262, the d512 autoencoder; paths relative to the
# work directory).
# Refuses a release whose env says RELEASED=no, unless SMOKE=1 (CPU smoke tests, nothing kept).
_rel=${1:?usage: source reproduce/slurm/release.sh <R>}
_env=${STELLARGX_WORK:-.}/config/releases/$_rel.env
[ -f $_env ] || { echo "release.sh: no $_env"; return 1 2>/dev/null || exit 1; }
source $_env
if [ "$RELEASED" != yes ] && [ "${SMOKE:-0}" != 1 ]; then
  echo "release.sh: $R is not marked released (RELEASED=$RELEASED in $_env); SMOKE=1 for smoke tests only"; return 1 2>/dev/null || exit 1
fi
[ -f $AE_RUN/checkpoints/last.ckpt ] && [ -f $AE_RUN/config.yaml ] || { echo "release.sh: $AE_RUN lacks checkpoints/last.ckpt or config.yaml"; return 1 2>/dev/null || exit 1; }
export R AE_RUN GEO_NORM AES_COMMIT RDIR=config/releases/$R
echo "release $R: AE_RUN=$AE_RUN GEO_NORM=$GEO_NORM autoencoder code $AES_COMMIT (RELEASED=$RELEASED)"
