#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH -J GX
#SBATCH -o job-%j.out
#SBATCH -e job-%j.out
#SBATCH -t 12:00:00
#SBATCH -N 184
#SBATCH --no-requeue
# Example (Frontier, SLURM; site-specific, not a supported tool). See reproduce/campaign/README.md.
# NOT RUNNABLE AS SHIPPED: the task runner it calls (parallelcmd.py) is an external tool, not part of the release.
# The GX campaign's main job: many GX runs in one allocation, one run per NP GPUs (NP=8: one Frontier node per run), drawn from a
# task database of 1,360 commands "./job-gx-frontier.sh exp4-w7x_ref_<ref>/<run dir>" (one per run directory; job-gx-frontier.sh
# runs GX in 50-unit segments to t = 600 and resumes from the last checkpoint, so a task that ends early is simply rerun).
# Up to 480 nodes per job were used. The hook my_slurm_hook.py (this directory) stops a worker from starting a new task when less
# than 1.5 h of the allocation is left. Run from the GX campaign directory (STELLARGX_GX_DATA), with job-gx-frontier.sh copied or
# linked there. What the runner must provide is described in README.md; any runner that starts one job-gx-frontier.sh per node can
# replace it.

[ -z $NP ] && NP=8 ## num. of GPUs per GX run
[ -z $PARDB ] && PARDB=pardb
export PARDB=$PARDB
echo "PARDB: $PARDB"

# External task runner (not in the release): nodes x 8 / NP workers, each task run as "NP=<n> <command>", a worker with no task
# left waits up to 300 s for new ones, and the hook is called before every task. PARDB names its task database.
# parallelcmd.py exec -j $((SLURM_JOB_NUM_NODES*8/NP)) --prefix="NP=$NP" --wait=300 --hook="${STELLARGX_REPO:?}/reproduce/campaign/my_slurm_hook.py"
echo "job-frontier.sh: the task runner (parallelcmd.py) is not in the release; see reproduce/campaign/README.md" >&2
exit 1
