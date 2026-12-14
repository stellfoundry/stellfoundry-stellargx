#!/bin/bash
# Example (Frontier, SLURM; site-specific, not a supported tool). See reproduce/slurm/README.md.
# hn-finalize.sh <decoder dir> <epochs>: copy decoder.pt (EMA) to decoder-final.pt once its epoch reached <epochs>; exit 1 if
# the chain ended short (so a dependent job fails visibly instead of reading a half-trained decoder).
# Runs in the work directory with the Python environment active (job-hn-dec.sh, job-oracle-stages.sh).
D=$1; E=$2
[ -f $D/decoder-final.pt ] && exit 0
[ -f $D/decoder.pt ] || { echo "hn-finalize: no $D/decoder.pt"; exit 1; }
# epochs done = the fit loop's processed count in last.ckpt (decoder.pt's 'epoch' was current_epoch, E - 1 when the last save was
# the periodic one inside the last epoch's end hook), or decoder.pt's epoch if larger
ep=$(python -c "
import torch
d = torch.load('$D/decoder.pt', map_location='cpu', weights_only=False)['epoch']
c = torch.load('$D/last.ckpt', map_location='cpu', weights_only=False, mmap=True)['loops']['fit_loop']['epoch_progress']['total']['processed']
print(max(d, c))" 2>/dev/null) || exit 1
[ "$ep" -ge "$E" ] || { echo "hn-finalize: $D/decoder.pt at epoch $ep < $E (chain ended short)"; exit 1; }
# Two jobs can start together and both reach this cp (on Lustre: "cannot create ... File exists"); the loser accepts the winner's file.
if cp $D/decoder.pt $D/decoder-final.pt; then echo "hn-finalize: $D/decoder-final.pt = decoder.pt (epoch $ep)"
else [ -f $D/decoder-final.pt ] && echo "hn-finalize: $D/decoder-final.pt made by a concurrent job" || exit 1; fi
