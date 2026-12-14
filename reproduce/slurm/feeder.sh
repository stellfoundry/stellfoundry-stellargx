#!/bin/bash
# Example (Frontier, SLURM; site-specific, not a supported tool). See reproduce/slurm/README.md.
# Level head rolls, adaptive feeder: starts the next unit (roll_unit.sh) of <list> only while the allocation has more than MARGIN
# free nodes, so that other work sharing job $JOBID (in the paper: GX branch runs) always finds a node for its next segment.
# One unit = one node. Stops launching at $DEADLINE (HH:MM).
#   JOBID=<allocation> nohup setsid reproduce/slurm/feeder.sh <list> > <log> &
# <list>: one roll_unit.sh argument line per unit (path relative to the current directory).
# NODES: the allocation's node count (the paper's allocation had 184).
HERE=$(cd "$(dirname "$0")" && pwd)
JOBID=${JOBID:?set JOBID to the allocation the units run in}; NODES=${NODES:-184}; MARGIN=${MARGIN:-10}; DEADLINE=${DEADLINE:-23:59}
export JOBID DEADLINE
while read -r line; do
  [ -z "$line" ] && continue
  while true; do
    [[ "$(date +%H:%M)" > "$DEADLINE" ]] && { echo "$(date +%T) deadline; feeder stops"; wait; exit 0; }
    used=$(squeue -s -j $JOBID -h -o %j 2>/dev/null | grep -vc 'batch\|extern') || used=$NODES
    [ "${used:-$NODES}" -eq 0 ] && used=$NODES   # an empty answer is a failed query, not an empty job
    [ $((NODES - used)) -gt $MARGIN ] && break
    sleep 30
  done
  $HERE/roll_unit.sh $line &
  sleep 8
done < "$1"
wait
echo "$(date +%T) feeder done"
