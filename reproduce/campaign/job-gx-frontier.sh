#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH -J GX
#SBATCH -o job-%j.out
#SBATCH -e job-%j.out
#SBATCH -t 2:00:00
#SBATCH -p batch
#SBATCH -N 1
##SBATCH -C nvme
# Example (Frontier, SLURM; site-specific, not a supported tool). See reproduce/campaign/README.md and --help below.
# One GX run directory in 50-unit segments with checkpoint-aware resume; the campaign ran it once per run directory inside
# job-frontier.sh allocations. GX_EXE: the GX executable (a build with G snapshot support, [Restart] snapshot_interval /
# snapshot_nm). Uses the node-local NVMe (/mnt/bb/$USER) when the allocation has it (-C nvme).

cmd() {
    echo time "$@"
    time "$@"
}

# Get time left for *this* job in seconds
timeleft_s() {
  # squeue time format: "MM:SS" or "HH:MM:SS" or "DD-HH:MM:SS"
  local t
  t=$(squeue -h -j "$SLURM_JOB_ID" -o "%L" | tr -d ' ')
  [[ -z "$t" || "$t" == "N/A" ]] && echo 999999 && return 0

  awk -v t="$t" 'BEGIN{
    d=0; h=0; m=0; s=0
    if (t ~ /-/) { split(t,a,"-"); d=a[1]; t=a[2] }
    n=split(t,b,":")
    if (n==3) { h=b[1]; m=b[2]; s=b[3] }
    else if (n==2) { m=b[1]; s=b[2] }
    else { s=b[1] }
    print d*86400 + h*3600 + m*60 + s
  }'
}

# Format a time as a TOML float (always with a decimal point): GX reads t_max with
# find_or<float>, which silently falls back to its default (1e20, i.e. no limit)
# when the value is a TOML integer such as "t_max = 10".
tomlfloat() { awk -v x="$1" 'BEGIN { s = sprintf("%.10g", x); if (s !~ /[.eE]/) s = s ".0"; print s }'; }

# set_gx SECTION KEY VALUE: set KEY = VALUE in gx.in and print the old and new value.
# Replaces an existing "KEY =" line (anchored, so "restart" does not match "save_for_restart"),
# else adds the key under [SECTION], else appends the section.
set_gx() {
    local sec=$1 key=$2 val=$3 old
    old=$(grep -oP "^\s*$key\s*=\s*\K.*" gx.in | tail -n 1)
    if [ -n "$old" ]; then
        sed -i "s/^\( *\)$key *=.*/\1$key = $val/" gx.in
    elif grep -q "^\[$sec\]" gx.in; then
        sed -i "/^\[$sec\]/a\\ $key = $val" gx.in
    else
        printf '\n[%s]\n %s = %s\n' "$sec" "$key" "$val" >> gx.in
    fi
    echo "[GX-EXP] gx.in: $key: ${old:-(unset)} -> $val"
}

dojob() {
    echo "[GX-EXP] Starting job in directory: $(pwd)"

    LAST=$(ls -v gx.restart.nc.*.nc | tail -n 1)
    VAL=$(grep -oP 'Time_\K[0-9]+(\.[0-9]+)?' <<< "$LAST")
    if [ -z $LAST ]; then
        # Anchor to the key name so save_for_restart is not rewritten too
        set_gx Restart restart false
        set_gx Time t_max $(tomlfloat $SEGMENT)
    else
        ln -snf $LAST gx.restart.nc
        set_gx Restart restart true
        echo "[GX-EXP] Restart from $LAST"

        VAL=$(grep -oP 'Time_\K[0-9]+(\.[0-9]+)?' <<< "$LAST")
        [ ! -f gx.out.nc.Time_$VAL.nc ] && [ -f gx.out.nc ] && mv gx.out.nc gx.out.nc.Time_$VAL.nc
        [ ! -f gx.big.nc.Time_$VAL.nc ] && [ -f gx.big.nc ] && mv gx.big.nc gx.big.nc.Time_$VAL.nc
        [ ! -f gx.gdist.nc.Time_$VAL.nc ] && [ -f gx.gdist.nc ] && mv gx.gdist.nc gx.gdist.nc.Time_$VAL.nc

        NEXT=$(tomlfloat $(awk -v v="$VAL" -v s="$SEGMENT" 'BEGIN { printf "%.10g\n", int(v/s)*s+s }'))
        if awk -v v="$VAL" -v t="$TMAX" 'BEGIN { exit !(v >= t) }'; then
            echo "[GX-EXP] Reached maximum time limit ($TMAX). Exiting."
            exit
        else
            echo "[GX-EXP] Setting the next t_max: $NEXT"
            set_gx Time t_max $NEXT
        fi
    fi

    set -e -o pipefail

    [ -z $NP ] && NP=8
    TAG=$(date +"%Y%m%dT%H%M%S")
    if [ -d /mnt/bb/$USER ]; then
        pushd $NVMDIR
        ## Fix for permission error
        export HDF5_USE_FILE_LOCKING=OFF

        echo ">>> running:" $(pwd)
        echo "test data" > dummy.txt
        ls -al 

        cmd srun -N$(((NP-1)/8+1)) -n$NP -c7 --gpus-per-task=1 -l -u $GX_EXE gx.in 2>&1 | ts | tee run-$TAG.log
        rsync -av --no-links ./ $SRCDIR/
        popd
    else
        cmd srun -N$(((NP-1)/8+1)) -n$NP -c7 --gpus-per-task=1 -l -u $GX_EXE gx.in 2>&1 | ts | tee run-$TAG.log
    fi
}


usage() {
    cat <<EOF
Usage: $0 [OPTIONS] [WDIR]

Run GX gyrokinetic simulation in WDIR in segments of --segment time units
(each GX run stops at the next multiple of it and the next one restarts from
its checkpoint) up to t = --tmax. Stops early if NaN is detected in the run log.

Arguments:
  WDIR              experiment directory (default: current directory)

Options:
  --segment T       run GX up to the next multiple of T per run (default: 50).
                    Also sets restart_interval = T in gx.in, so each run ends
                    with one checkpoint.
  --tmax T          stop once the latest checkpoint time is >= T (default: 600).
                    Must be a multiple of --segment.
  --snapshot T      set snapshot_interval = T in gx.in: save G (m < snapshot_nm)
                    to gx.gdist.nc every T time units; 0 turns snapshots off
                    (default: keep the value in gx.in)
  --reset           only clean up WDIR (see below), then exit without running GX
  --force T         roll back to the checkpoint at time T: restart files later
                    than T (and their outputs) are moved to saved/ even if
                    valid. T matches a restart file up to T+0.02 (checkpoints
                    land slightly past their target, e.g. Time_250.001216).
                    With --reset: roll back only; otherwise resume from T.
  --no-nancheck     skip the NaN check (see below)
  -n, --dry-run     print what the cleanup would move/rename, change nothing,
                    and exit without running GX

Every run first cleans up after an interruption, then resumes from the last
valid checkpoint: invalid (truncated/unreadable) restart files, outputs newer
than the last valid restart, and an unfinished segment's gx.out.nc/gx.big.nc/
gx.gdist.nc are moved to WDIR/saved/reset-<date>T<time>/ (a finished segment's
unrenamed outputs are renamed .Time_<t> instead). Nothing is deleted; inputs,
valid restart files, completed gx.*.nc.Time_* outputs and logs stay.

NaN check (default): before that, HeatFlux_st in gx.out.nc.Time_* and gx.out.nc
is checked. If any has NaN/Inf, the script reports it and the last clean
checkpoint and exits with status 3 without changing anything; a GX run that
hits NaN also ends the script with status 3. Roll back with --reset --force <t>
or skip the check with --no-nancheck. (GX runs are deterministic, so resuming
from a checkpoint before the NaN reaches the same NaN again.)
  -h, --help        show this help message and exit

Environment variables:
  GX_EXE            GX executable (required)
  NP=8              number of GPUs per GX run
  TIMELEFT=3600     stop loop when SLURM time remaining < TIMELEFT seconds

Example:
  sbatch $0 exp4-w7x_ref_21/exp-n125-s0.042-z0.0-fp0.5-0.5-tp1.0-3.0    # the campaign's task (segment 50, tmax 600)
  sbatch $0 --segment 10 --tmax 20 --snapshot 0.25 exp4-w7x_ref_21/exp-n125-s0.042-z0.0-fp0.5-0.5-tp1.0-3.0
  $0 --reset exp4-w7x_ref_21/exp-n125-s0.042-z0.0-fp0.5-0.5-tp1.0-3.0   # clean only
  $0 --reset --force 250 --dry-run <WDIR>   # show what a rollback to t=250 would do
EOF
}

RESET=0
SEGMENT=50
TMAX=600
SNAPSHOT=
FORCE=
NANCHECK=1
DRYRUN=0
WDIR=
while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --reset) RESET=1; shift ;;
        --segment) SEGMENT=$2; shift 2 ;;
        --tmax) TMAX=$2; shift 2 ;;
        --snapshot) SNAPSHOT=$2; shift 2 ;;
        --force) FORCE=$2; shift 2 ;;
        --nancheck) NANCHECK=1; shift ;;
        --no-nancheck) NANCHECK=0; shift ;;
        -n|--dry-run) DRYRUN=1; shift ;;
        -*) echo "Unknown option: $1" >&2; usage; exit 1 ;;
        *) WDIR=$1; shift ;;
    esac
done

export FI_MR_CACHE_MONITOR=kdreg2     # Required to avoid a deadlock.
export FI_CXI_DEFAULT_CQ_SIZE=131072  # Ask the network stack to allocate additional space to process message completions.
export FI_CXI_DEFAULT_TX_SIZE=2048    # Ask the network stack to allocate additional space to hold pending outgoing messages.
export FI_CXI_RX_MATCH_MODE=hybrid    # Allow the network stack to transition to software mode if necessary.

export NCCL_NET_GDR_LEVEL=3           # Typically improves performance, but remove this setting if you encounter a hang/crash.
export NCCL_CROSS_NIC=1               # On large systems, this NCCL setting has been found to improve performance
export NCCL_SOCKET_IFNAME=hsn0        # NCCL/RCCL will use the high speed network to coordinate startup.
# export TORCH_NCCL_HIGH_PRIORITY=1     # Use high priority stream for the NCCL/RCCL Communicator.

export MIOPEN_DISABLE_CACHE=1
export FI_MR_CACHE_MONITOR=memhooks
export FI_MR_CACHE_MAX_COUNT=0

# export NCCL_PROTO=Simple
# export MIOPEN_USER_DB_PATH=/tmp/$JOBID
# mkdir -p $MIOPEN_USER_DB_PATH
# export PYTHONNOUSERSITE=1
# export MIOPEN_DEBUG_AMD_WINOGRAD_MPASS_WORKSPACE_MAX=-1
# export MIOPEN_DEBUG_AMD_MP_BD_WINOGRAD_WORKSPACE_MAX=-1
# export MIOPEN_DEBUG_CONV_WINOGRAD=0

## Lock
WDIR=${WDIR%/}
if [[ "$WDIR" == /* ]]; then
    LOCKFILE=$WDIR.lock
else
    LOCKFILE=$PWD/$WDIR.lock
fi
exec 99> $LOCKFILE
flock -n 99 || { echo "Lock busy: $WDIR"; exit 1; }

cleanup() {
  # Release lock explicitly (optional; will also release when FD closes on exit)
  flock -u 99 || true
  exec 99>&- || true
  rm -f $LOCKFILE || true
}
trap cleanup EXIT INT TERM

## Main
[ ! -z $WDIR ] && pushd $WDIR

# cleanup_interrupted: make the run directory safe to resume after an interruption (job
# killed, node or filesystem failure). Like reset-checkpoint.sh, nothing is deleted: files
# that may be incomplete are moved to saved/reset-<date>T<time>/. With T = the newest valid
# restart file (of the usual size, readable by ncdump -h, with its time written):
#   - newer, invalid restart files                      -> saved/
#   - renamed outputs gx.{out,big,gdist}.nc.Time_X, X > T -> saved/
#   - unrenamed gx.{out,big,gdist}.nc:
#       gx.out.nc.Time_T.nc exists -> from an unfinished segment after T -> saved/
#       otherwise                  -> the finished segment ending at T   -> renamed .Time_T
#   - gx.restart.nc symlink to a moved restart file     -> saved/ (re-created on restart)
# Inputs, valid restart files, completed .Time_* outputs and logs stay.
run_cmd() {
    if (( DRYRUN )); then echo "[GX-EXP][DRYRUN] $*"; else "$@"; fi
}

# nan_scan FILE...: print "<status> <file>" per gx.out file, status = clean | nan | unreadable
# (one python process for all files: HeatFlux_st all finite / has NaN or Inf / cannot be read)
nan_scan() {
    python3 - "$@" <<'PYEOF' 2>/dev/null
import sys
import numpy as np
for f in sys.argv[1:]:
    try:
        try:
            import netCDF4
            with netCDF4.Dataset(f) as d:
                v = np.asarray(d["Diagnostics"]["HeatFlux_st"][:], dtype=float)
        except ImportError:
            import h5py
            with h5py.File(f, "r") as h:
                v = h["Diagnostics/HeatFlux_st"][:]
        print("clean" if np.all(np.isfinite(v)) else "nan", f)
    except Exception:
        print("unreadable", f)
PYEOF
}

cleanup_interrupted() {
    local SAVEDIR=saved/reset-$(date +%Y%m%dT%H%M%S) f ok tgt rc CUT="$FORCE"
    tstamp() { grep -oP 'Time_\K[0-9]+(\.[0-9]+)?' <<< "$1"; }


    local REF_SIZE=$(ls -v gx.restart.nc.Time_*.nc 2>/dev/null | xargs -r stat -c %s | sort | uniq -c | sort -rn | awk 'NR==1{print $2}')
    local VALID="" MOVE=()
    for f in $(ls -vr gx.restart.nc.Time_*.nc 2>/dev/null); do
        # --force T / --nancheck: roll back past valid checkpoints later than the cut
        if [ -n "$CUT" ] && awk -v a="$(tstamp "$f")" -v b="$CUT" 'BEGIN{exit !(a > b + 0.02)}'; then
            echo "[GX-EXP] rollback (to t = $CUT): $f"
            MOVE+=("$f"); continue
        fi
        ok=1
        [ "$(stat -c %s "$f")" != "$REF_SIZE" ] && ok=0
        if (( ok )) && command -v ncdump >/dev/null && ! ncdump -h "$f" >/dev/null 2>&1; then ok=0; fi
        # killed during restart_write: full size and a readable header, but time never written
        if (( ok )) && command -v ncdump >/dev/null && ncdump -v time "$f" 2>/dev/null | grep -q '^ *time = _'; then ok=0; fi
        if (( ok )); then VALID=$(tstamp "$f"); break; fi
        echo "[GX-EXP] invalid restart file: $f"
        MOVE+=("$f")
    done
    echo "[GX-EXP] Checking $(pwd): last valid checkpoint t = ${VALID:-none (start over)}"

    for f in gx.out.nc.Time_*.nc gx.big.nc.Time_*.nc gx.gdist.nc.Time_*.nc; do
        [ -e "$f" ] || continue
        if [ -z "$VALID" ] || awk -v a="$(tstamp "$f")" -v b="$VALID" 'BEGIN{exit !(a > b)}'; then MOVE+=("$f"); fi
    done
    # decide once, before renaming anything: are the unrenamed outputs a finished segment?
    local finished=0
    [ -n "$VALID" ] && [ ! -e gx.out.nc.Time_$VALID.nc ] && finished=1
    for f in gx.out.nc gx.big.nc gx.gdist.nc; do
        [ -e "$f" ] || continue
        if (( finished )) && [ ! -e ${f}.Time_$VALID.nc ]; then
            echo "[GX-EXP]   $f -> ${f}.Time_$VALID.nc (finished segment)"
            run_cmd mv "$f" "${f}.Time_$VALID.nc"
        else
            MOVE+=("$f")
        fi
    done
    if [ -L gx.restart.nc ]; then
        tgt=$(readlink gx.restart.nc)
        for f in "${MOVE[@]}"; do [ "$f" == "$tgt" ] && MOVE+=(gx.restart.nc) && break; done
    fi

    if (( ${#MOVE[@]} == 0 )); then
        echo "[GX-EXP] Nothing to move."
    else
        run_cmd mkdir -p "$SAVEDIR"
        for f in "${MOVE[@]}"; do echo "[GX-EXP]   $f -> $SAVEDIR/"; done
        run_cmd mv -t "$SAVEDIR" "${MOVE[@]}"
    fi
}

# Guard against touching a directory that is not a GX run dir
if [[ ! -f gx.in || ! -e eik.nc ]]; then
    echo "[GX-EXP] $(pwd) has no gx.in/eik.nc, not a GX run directory." >&2
    exit 1
fi

if [ -n "$FORCE" ] && ! [[ "$FORCE" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
    echo "[GX-EXP] Error: --force must be a time >= 0, got '$FORCE'" >&2
    exit 1
fi

# NaN check: stop (status 3) if any gx.out has NaN/Inf in HeatFlux_st, unless the
# --force rollback moves all of those files anyway
if (( NANCHECK )); then
    NAN_FILES=(); LAST_CLEAN=""
    OUT_FILES=$(ls -v gx.out.nc.Time_*.nc 2>/dev/null; [ -e gx.out.nc ] && echo gx.out.nc)
    if [ -n "$OUT_FILES" ]; then
        while read -r st f; do
            t=$(grep -oP 'Time_\K[0-9]+(\.[0-9]+)?' <<< "$f")
            if [ "$st" == nan ]; then
                # moved by the --force rollback: newer than T, or the unfinished gx.out.nc
                if [ -n "$FORCE" ] && { [ -z "$t" ] || awk -v a="$t" -v b="$FORCE" 'BEGIN{exit !(a > b + 0.02)}'; }; then continue; fi
                NAN_FILES+=("$f")
            elif [ "$st" == clean ] && [ -n "$t" ] && (( ${#NAN_FILES[@]} == 0 )); then
                LAST_CLEAN=$t
            fi
        done < <(nan_scan $OUT_FILES)
    fi
    if (( ${#NAN_FILES[@]} > 0 )); then
        echo "[GX-EXP] NaN/Inf in HeatFlux_st: ${NAN_FILES[*]}"
        echo "[GX-EXP] Last clean completed segment ends at t = ${LAST_CLEAN:-none}."
        echo "[GX-EXP] Not running (GX would reach the same NaN again). To roll back:"
        echo "[GX-EXP]   $0 --reset --force ${LAST_CLEAN:-0} ${WDIR:-.}"
        echo "[GX-EXP] or rerun with --no-nancheck to skip this check."
        exit 3
    fi
fi

cleanup_interrupted
if (( DRYRUN )); then
    echo "[GX-EXP] Dry run: nothing changed; not running GX."
    exit 0
fi
if (( RESET )); then
    echo "[GX-EXP] Reset done; not running GX."
    exit 0
fi
[ -x "$GX_EXE" ] || { echo "[GX-EXP] Error: GX_EXE ('$GX_EXE') is not an executable; set it to the GX binary" >&2; exit 1; }
## Check --segment / --tmax
is_positive() { [[ "$1" =~ ^[0-9]+([.][0-9]+)?$ ]] && awk -v x="$1" 'BEGIN { exit !(x > 0) }'; }
# 0 if $1 is an integer multiple of $2 (to round-off)
is_multiple() { awk -v a="$1" -v b="$2" 'BEGIN { r = a/b; d = r - int(r + 0.5); exit !(d < 1e-9 && d > -1e-9) }'; }

for v in "$SEGMENT" "$TMAX"; do
    is_positive "$v" || { echo "[GX-EXP] Error: --segment/--tmax must be positive numbers, got '$v'" >&2; exit 1; }
done
if [ -n "$SNAPSHOT" ] && ! [[ "$SNAPSHOT" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
    echo "[GX-EXP] Error: --snapshot must be a number >= 0, got '$SNAPSHOT'" >&2
    exit 1
fi
if ! is_multiple "$TMAX" "$SEGMENT"; then
    echo "[GX-EXP] Error: --tmax $TMAX is not a multiple of --segment $SEGMENT" >&2
    exit 1
fi

# GX writes checkpoints only at multiples of restart_interval (the end-of-run write is
# disabled), so set restart_interval = segment: one checkpoint at the end of each segment.
echo "[GX-EXP] segment = $SEGMENT, tmax = $TMAX"
set_gx Restart restart_interval $(tomlfloat $SEGMENT)

# G snapshots (gx.gdist.nc) every --snapshot time units; 0 turns them off
if [ -n "$SNAPSHOT" ]; then
    set_gx Restart snapshot_interval $(tomlfloat $SNAPSHOT)
fi

if [ -d /mnt/bb/$USER ]; then
    SRCDIR=$(pwd)
    NVMDIR=/mnt/bb/$USER/$WDIR
    echo "Using NVMe directory: $NVMDIR"
    mkdir -p $NVMDIR
    pushd $NVMDIR 
    ln -snf $SRCDIR/gx.in .
    ln -snf $SRCDIR/eik.nc .
    ln -snf $SRCDIR/gx.restart.nc .
    ln -snf $SRCDIR/wout.nc .
    popd
fi

[ -z $TIMELEFT ] && TIMELEFT=3600

for _ in $(seq 1 1000); do
    left=$(timeleft_s)
    if (( left < TIMELEFT )); then
        echo "Time left ${left}s < ${TIMELEFT}s, stopping loop. Adjust TIMELEFT if needed."
        break
    fi
    dojob
    latest_log=$(ls -t run-*.log 2>/dev/null | head -1)
    if [ -n "$latest_log" ] && grep -qE "= -?nan" "$latest_log"; then
        echo "[GX-EXP] NaN detected in $latest_log — stopping (exit 3)."
        exit 3
    fi
    sleep 100
done

[ ! -z $WDIR ] && popd
