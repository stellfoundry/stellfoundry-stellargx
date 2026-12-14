#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH -J hc-d512-ho
#SBATCH -o logs/eval/job-d512-ho-%j.out
#SBATCH -e logs/eval/job-d512-ho-%j.out
#SBATCH -N 1
#SBATCH -t 1:00:00
# Example (Frontier, SLURM; site-specific, not a supported tool). See reproduce/slurm/README.md. Submit from STELLARGX_WORK.
# The d512 AE's own decoder on the TRUE latents of the held-out runs (Sec. 4.2 decoder check; inputs of tab:matched-fluct).
# Per run of logs/eval/d512-ho-index.txt (python -m reproduce.analysis.d512_ho_index; electron-driven first):
# python -m stellargx.stoch_decoder oracle --decoder untouched --save-frames on the d512 encoding (all 1200 frames, M 1).
# 8 streams, 1 GPU each; resumable (done files skipped); no new unit starts after ~MAXMIN minutes.
# Out: stoch_decoder/hc-d512-ho/oracle_<tag>-untouched_M1_*.{npz,json}.
# The original job also ran a decoder-texture diagnostic and a block-test table per run (private scripts decoder_texture.py and
# d512_ho_blocktest.py, not in the release; no paper number depends on them). Those calls are kept below, commented out.
: "${STELLARGX_REPO:?set to the repository root}"
cd "${STELLARGX_WORK:?set to the work directory}" || exit 1
source "${STELLARGX_ENV:?set to a script that loads modules and activates python}"
export MIOPEN_USER_DB_PATH=/tmp/miopen_db MIOPEN_CUSTOM_CACHE_DIR=/tmp/miopen_cache
export PYTHONPATH=$STELLARGX_REPO:$PYTHONPATH
export AE_RUN=${AE_RUN:-logs/gx-vit/exp-aes2-XLdec-d512-5880262}
export BREAKTIME_BOUNDS=config/eval/al/bounds.json
# export TEXTURE_PRESET=config/truths/data-st-{tag}.yaml   # decoder_texture.py only (not in the release)
O=stoch_decoder/hc-d512-ho
IX=${INDEX:-logs/eval/d512-ho-index.txt}  # or a shard of it (several jobs at once, disjoint runs)
MAXMIN=${MAXMIN:-45}
mkdir -p /tmp/miopen_db /tmp/miopen_cache $O
T0=$(date +%s)
echo "$(date +%T) $(wc -l < $IX) runs in the index"
stream() {  # $1 = stream index 0-7
  awk -v s=$1 '(NR - 1) % 8 == s' $IX | while read -r TAG TP PB; do
    [ $(( ($(date +%s) - T0) / 60 )) -ge $MAXMIN ] && { echo "$(date +%T) time: stop before $TAG"; break; }
    if ! ls $O/oracle_$TAG-untouched_M1*.npz > /dev/null 2>&1; then
      srun -N1 -n1 -c7 --gres=gpu:1 --exact python -u -m stellargx.stoch_decoder oracle --ae $AE_RUN --decoder untouched \
        --preset config/truths/data-st-$TAG.yaml --truth long_rollout/st-$TAG-truth/truth.npz --probe $PB --state none \
        --physops gyroswin/$TAG/physops.npz --members 1 --tag $TAG-untouched --out $O --save-frames < /dev/null 2>&1 \
        | grep -viE 'warning|fontconfig' | tail -2
    fi
    # Not in the release (private decoder-texture diagnostic):
    # if [ ! -s $O/texture-$TAG.json ]; then
    #   srun -N1 -n1 -c7 --gres=gpu:1 --exact python -u script/decoder_texture.py --release d512 --decoders AE=untouched \
    #     --refs $TAG --frames 12 --out $O/texture-$TAG.json < /dev/null 2>&1 | grep -viE 'warning|fontconfig' | grep -E "^$TAG|Error|error" | tail -2
    # fi
    echo "$(date +%T) stream $1: $TAG (tp_i $TP) done"
  done
}
for s in 0 1 2 3 4 5 6 7; do stream $s > logs/eval/d512-ho-s$s-${SLURM_JOB_ID}.log 2>&1 & sleep 2; done
wait
echo "$(date +%T) all streams done"
# Not in the release (private block-test table of these oracles):
# python3 script/eval-launch/d512_ho_blocktest.py --dir $O 2>&1 | tail -25
