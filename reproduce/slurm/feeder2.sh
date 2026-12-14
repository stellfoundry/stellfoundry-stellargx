#!/bin/bash
# Example (Frontier, SLURM; site-specific, not a supported tool). See reproduce/slurm/README.md.
# As feeder.sh, for any unit script: starts the next unit of <list> only while the allocation has more than MARGIN free nodes.
#   JOBID=<allocation> UNIT=roll_unit_pop.sh SLEEP=2 reproduce/slurm/feeder2.sh <list>
# UNIT: a script name in reproduce/slurm/ or a path (default roll_unit.sh).
HERE=$(cd "$(dirname "$0")" && pwd)
JOBID=${JOBID:?set JOBID to the allocation the units run in}; NODES=${NODES:-184}; MARGIN=${MARGIN:-10}; DEADLINE=${DEADLINE:-23:59}
UNIT=${UNIT:-roll_unit.sh}; SLEEP=${SLEEP:-4}
[ -x "$UNIT" ] || UNIT=$HERE/${UNIT#./}
export JOBID DEADLINE
while read -r line; do
  [ -z "$line" ] && continue
  while true; do
    [[ "$(date +%H:%M)" > "$DEADLINE" ]] && { echo "$(date +%T) deadline; feeder stops"; wait; exit 0; }
    used=$(squeue -s -j $JOBID -h -o %j 2>/dev/null | grep -vc 'batch\|extern') || used=$NODES
    [ "${used:-$NODES}" -eq 0 ] && used=$NODES
    [ $((NODES - used)) -gt $MARGIN ] && break
    sleep 15
  done
  $UNIT $line &
  sleep $SLEEP
done < "$1"
wait
echo "$(date +%T) feeder done"
