#!/bin/bash
# Example (site-specific, not a supported tool). See reproduce/campaign/README.md.
# Prints the 17 generate_vmec_eik_files.py commands of the GX campaign (one per W7-X equilibrium); each makes the 80 run
# directories exp4-w7x_ref_<ref>/exp-n125-s<s>-z<zeta0>-fp<fp>-<fp>-tp<tpi>-<tpe>/ (gx.in, eik.nc, wout.nc link) in the current
# directory. Run from the GX campaign directory (STELLARGX_GX_DATA); VMEC_BASE_DIR holds base-w7x_ref_<ref>/{wout.nc,gx.in}.
#   cd "$STELLARGX_GX_DATA" && bash "$STELLARGX_REPO/reproduce/campaign/gen-exp4.sh" | bash      # or feed the lines to a task runner
: "${STELLARGX_REPO:?set to the repository root}"
B=${VMEC_BASE_DIR:-.}
# all refs
for b in base-w7x_ref_{3,9,15,17,18,20,21,23,27,29,40,42,43,45,46,48,172}; do
    echo python "$STELLARGX_REPO/reproduce/campaign/generate_vmec_eik_files.py" $B/$b --expname exp4 --newbdry --restart_interval 50 \
        --snapshot_interval 0.25 --snapshot_nm 4
done
