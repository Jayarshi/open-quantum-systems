#!/usr/bin/env bash
# Bash owns admission. One Python controller/Julia uniTEMPO solver per pinned core.
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
trap 'python "$HERE/refresh_summary.py"' EXIT
# Use the environment already activated by the caller.  Normal use is simply
# `bash run_UniTEMPO.sh`; TEMPO_PYTHON is only an optional override.
if [[ -n ${TEMPO_PYTHON:-} ]]; then
    PYTHON=$TEMPO_PYTHON
elif [[ -n ${CONDA_PREFIX:-} && -x "$CONDA_PREFIX/bin/python" ]]; then
    PYTHON="$CONDA_PREFIX/bin/python"
else
    PYTHON=$(command -v python || true)
fi
if [[ -n ${TEMPO_JULIA:-} ]]; then
    JULIA=$TEMPO_JULIA
else
    JULIA=$(command -v julia || true)
fi
CONFIG="$HERE/UniTEMPO_config.json"
SAMPLES="$HERE/oqs_parameter_dataset.csv"
DATA_ROOT="$HERE/data"
MODE=run
TRIAL_LIMIT=0
MAX_PARALLEL_WORKERS=${TEMPO_MAX_PARALLEL_WORKERS:-999999}
usage() {
    cat <<'EOF'
Usage: bash unitempo_pilot_12/run_UniTEMPO.sh [options]
  --dry-run                     Prepare/review queues without computing trajectories
  --status                      Summarize existing results
  --config FILE                 Complete JSON configuration
  --samples FILE                TEMPO sample CSV (default: oqs_parameter_dataset.csv)
  --data-root DIRECTORY         Persistent campaign directory
  --max-trials-this-run N        Stop admitting work after N trials (0: unlimited)
  --help
Environment: TEMPO_PYTHON, TEMPO_JULIA, TEMPO_CPU_LIMIT, TEMPO_MEMORY_LIMIT_GIB,
             TEMPO_MAX_PARALLEL_WORKERS (default: all available physical cores).
CPU/RAM overrides are optional ceilings; they cannot increase detected resources.
The active Conda/virtualenv environment supplies Python automatically.
TEMPO_PYTHON may optionally override it.
TEMPO_JULIA may optionally select the Julia executable.
EOF
}
while (($#)); do
    case "$1" in
        --dry-run) MODE=dry; shift ;;
        --status) MODE=status; shift ;;
        --config|--samples|--data-root|--max-trials-this-run)
            (($# >= 2)) || { usage >&2; exit 1; }
            case "$1" in
                --config) CONFIG=$2 ;;
                --samples) SAMPLES=$2 ;;
                --data-root) DATA_ROOT=$2 ;;
                --max-trials-this-run) TRIAL_LIMIT=$2 ;;
            esac
            shift 2 ;;
        --help|-h) usage; exit 0 ;;
        *) usage >&2; exit 1 ;;
    esac
done
[[ $TRIAL_LIMIT =~ ^[0-9]+$ ]] || { echo 'Trial limit must be a nonnegative integer' >&2; exit 1; }
[[ -n $PYTHON ]] || { echo 'No Python interpreter found in the active environment.' >&2; exit 1; }
[[ -n $JULIA ]] || { echo 'No Julia interpreter found; set TEMPO_JULIA or put julia on PATH.' >&2; exit 1; }
[[ $MAX_PARALLEL_WORKERS =~ ^[1-9][0-9]*$ ]] || {
    echo 'TEMPO_MAX_PARALLEL_WORKERS must be a positive integer' >&2
    exit 1
}
((BASH_VERSINFO[0] >= 4)) || { echo 'Bash 4+ required' >&2; exit 1; }
for program in "$PYTHON" "$JULIA" taskset flock setsid; do
    command -v "$program" >/dev/null || { echo "Missing executable: $program" >&2; exit 1; }
done
"$PYTHON" -c 'import numpy, oqupy' >/dev/null 2>&1 || {
    echo "Active Python ($PYTHON) cannot import numpy and oqupy; campaign not started." >&2
    echo 'Activate the oqs_hops environment, then run: bash run_UniTEMPO.sh' >&2
    exit 1
}
"$JULIA" --startup-file=no --project="$HERE" \
    -e 'using UniformTEMPO, NPZ, SpecialFunctions' >/dev/null 2>&1 || {
    echo "Julia ($JULIA) cannot load this campaign's UniformTEMPO environment." >&2
    echo 'Run: julia --project=. install_dependencies.jl' >&2
    exit 1
}
export TEMPO_JULIA=$JULIA
mkdir -p -- "$DATA_ROOT"
DATA_ROOT=$(cd -- "$DATA_ROOT" && pwd)
exec 9>"$DATA_ROOT/.UniTEMPO.launcher.lock"
if [[ $MODE != status ]]; then
    flock -n 9 || { echo 'This campaign already has an active launcher' >&2; exit 1; }
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1 MPLBACKEND=Agg
export JULIA_NUM_THREADS=1
export MPLCONFIGDIR="$DATA_ROOT/.matplotlib"
mkdir -p -- "$MPLCONFIGDIR" "$DATA_ROOT/logs"
COMMON=(--config "$CONFIG" --samples "$SAMPLES" --data-root "$DATA_ROOT")
if [[ $MODE == status ]]; then
    "$PYTHON" "$HERE/UniTEMPO_controller.py" summary "${COMMON[@]}"
    exit $?
fi
settings=$("$PYTHON" "$HERE/UniTEMPO_controller.py" settings "${COMMON[@]}")
IFS=$'\t' read -r RESERVE_MIB OVERHEAD WAIT_SECONDS <<< "$settings"
declare -A ID_BY_PID=() CORE_BY_PID=() RESERVATION_BY_PID=()
SERIAL_ACTIVE_ID=
SERIAL_ACTIVE_CEILING=
read_resources() {
    local values
    values=$("$PYTHON" "$HERE/UniTEMPO_resources.py" --shell --reserve-mib "$RESERVE_MIB" --pids "${!ID_BY_PID[@]}")
    IFS=$'\t' read -r TOTAL AVAILABLE RESERVED POOL FREE NCORES CPU_CSV OWNED_RSS <<< "$values"
    IFS=',' read -ra CPUS <<< "$CPU_CSV"
    if ((NCORES > MAX_PARALLEL_WORKERS)); then
        NCORES=$MAX_PARALLEL_WORKERS
        CPUS=("${CPUS[@]:0:MAX_PARALLEL_WORKERS}")
    fi
    # Use one live limit for admission, execution and memory classification.
    # MemAvailable already deducts RAM occupied by VS Code and other processes;
    # FREE additionally deducts the fixed safety reserve.
    LIVE_CEILING=$((FREE-OVERHEAD))
    ((LIVE_CEILING > 0)) || LIVE_CEILING=1
    ((NCORES > 0)) || { echo 'No usable CPU allocation' >&2; return 1; }
}
read_resources
CEILING=$LIVE_CEILING
echo "Detected: $NCORES usable physical cores; RAM ${TOTAL}MiB, available ${AVAILABLE}MiB."
echo "Occupied by system/other processes $((TOTAL-AVAILABLE))MiB; safety reserve ${RESERVED}MiB."
echo "uniTEMPO usable ${FREE}MiB; session worker ceiling ${CEILING}MiB; output $DATA_ROOT"
"$PYTHON" "$HERE/UniTEMPO_controller.py" record-resources "${COMMON[@]}" --ceiling "$CEILING" \
    --total-mib "$TOTAL" --available-mib "$AVAILABLE" --reserve-mib "$RESERVED" --usable-mib "$FREE"
"$PYTHON" "$HERE/UniTEMPO_controller.py" prepare "${COMMON[@]}" --ceiling "$CEILING"
if [[ $MODE == dry ]]; then
    echo 'Ready queue: ID  requested-worker-MiB (admission also requires coordinator overhead and free RAM)'
    "$PYTHON" "$HERE/UniTEMPO_controller.py" queue "${COMMON[@]}" --ceiling "$CEILING"
    exit 0
fi
cleanup() {
    local pid
    trap '' INT TERM
    for pid in "${!ID_BY_PID[@]}"; do kill -TERM "$pid" 2>/dev/null || true; done
    for pid in "${!ID_BY_PID[@]}"; do wait "$pid" 2>/dev/null || true; done
    if [[ -n ${SERIAL_ACTIVE_ID:-} ]]; then
        "$PYTHON" "$HERE/UniTEMPO_controller.py" serial-finalize "${COMMON[@]}" \
            --sample-id "$SERIAL_ACTIVE_ID" --ceiling "$SERIAL_ACTIVE_CEILING" \
            >/dev/null 2>&1 || true
        SERIAL_ACTIVE_ID=
        SERIAL_ACTIVE_CEILING=
    fi
}
trap 'cleanup; exit 130' INT
trap 'cleanup; exit 143' TERM
trap 'cleanup' EXIT
launched=0
idle_since=0
resource_stopped=0
while :; do
    for pid in "${!ID_BY_PID[@]}"; do
        if ! kill -0 "$pid" 2>/dev/null; then
            if ! wait "$pid"; then
                failed_id=${ID_BY_PID[$pid]}
                echo "Controller failed for ID $failed_id; other IDs will continue. Rerun later to recover this ID." >&2
                printf 'launcher controller_failed cpu=%s; saved state will be recovered on the next invocation\n' \
                    "${CORE_BY_PID[$pid]}" >>"$DATA_ROOT/logs/${failed_id}.out"
                unset 'ID_BY_PID[$pid]' 'CORE_BY_PID[$pid]' 'RESERVATION_BY_PID[$pid]'
                continue
            fi
            tail -n 1 "$DATA_ROOT/logs/${ID_BY_PID[$pid]}.out"
            unset 'ID_BY_PID[$pid]' 'CORE_BY_PID[$pid]' 'RESERVATION_BY_PID[$pid]'
        fi
    done
    read_resources
    # The live RAM ceiling changes as other node processes start/finish. Keep
    # controller classification and scheduler admission on the same ceiling.
    CEILING=$LIVE_CEILING
    "$PYTHON" "$HERE/UniTEMPO_controller.py" record-resources "${COMMON[@]}" --ceiling "$CEILING" \
        --total-mib "$TOTAL" --available-mib "$AVAILABLE" --reserve-mib "$RESERVED" --usable-mib "$FREE"
    # A separate application/cgroup can consume RAM after admission. Interrupt
    # one active stage without calling it an intrinsic sample memory failure.
    if ((AVAILABLE < RESERVED && ${#ID_BY_PID[@]} > 0)); then
        largest_pid= largest=0
        for pid in "${!ID_BY_PID[@]}"; do
            if ((RESERVATION_BY_PID[$pid] > largest)); then
                largest=${RESERVATION_BY_PID[$pid]}; largest_pid=$pid
            fi
        done
        echo "External memory pressure: interrupting ID ${ID_BY_PID[$largest_pid]} safely."
        kill -USR1 "$largest_pid" 2>/dev/null || true
        sleep 1
        continue
    fi
    reserved_workers=0
    for pid in "${!ID_BY_PID[@]}"; do reserved_workers=$((reserved_workers+RESERVATION_BY_PID[$pid])); done
    # MemAvailable already excludes current RSS. Reserve only the unspent part
    # of admitted workers' budgets when estimating remaining headroom.
    unspent=$((reserved_workers-OWNED_RSS))
    ((unspent >= 0)) || unspent=0
    headroom=$((FREE-unspent))
    pool_room=$((POOL-reserved_workers))
    ((headroom <= pool_room)) || headroom=$pool_room
    queue=$("$PYTHON" "$HERE/UniTEMPO_controller.py" queue "${COMMON[@]}" --ceiling "$CEILING")
    queue_left=0
    while IFS=$'\t' read -r queued_id queued_budget; do
        [[ -z $queued_id ]] || queue_left=$((queue_left+1))
    done <<< "$queue"
    pending=0
    admitted=0
    while IFS=$'\t' read -r sample_id budget; do
        [[ -n $sample_id ]] || continue
        remaining=$queue_left
        queue_left=$((queue_left-1))
        pending=$((pending+1))
        ((TRIAL_LIMIT == 0 || launched < TRIAL_LIMIT)) || continue
        ((budget+OVERHEAD <= headroom)) || continue
        cpu= active_id=0
        for pid in "${!ID_BY_PID[@]}"; do
            [[ ${ID_BY_PID[$pid]} != "$sample_id" ]] || active_id=1
        done
        ((active_id == 0)) || continue
        for candidate_cpu in "${CPUS[@]}"; do
            busy=0
            for pid in "${!ID_BY_PID[@]}"; do
                [[ ${CORE_BY_PID[$pid]} != "$candidate_cpu" ]] || busy=1
            done
            if ((busy == 0)); then cpu=$candidate_cpu; break; fi
        done
        [[ -n $cpu ]] || continue
        # Give admitted workers a fair share of currently usable RAM, subject to
        # their measured/prior minimum. This avoids needless 768MiB failures on
        # a roomy HPC node, and gives a lone difficult sample the available pool.
        slots=$((NCORES-${#ID_BY_PID[@]}))
        ((slots <= remaining)) || slots=$remaining
        share=$((headroom/slots-OVERHEAD))
        ((budget >= share)) || budget=$share
        ((budget <= CEILING)) || budget=$CEILING
        logfile="$DATA_ROOT/logs/${sample_id}.out"
        errfile="$DATA_ROOT/logs/${sample_id}.err"
        : >>"$errfile"
        echo "ID $sample_id: computing on CPU $cpu (${budget}MiB reserved)"
        printf 'launcher cpu=%s grant=%sMiB active_workers=%s/%s\n' \
            "$cpu" "$budget" "$(( ${#ID_BY_PID[@]} + 1 ))" "$NCORES" >>"$logfile"
        setsid taskset -c "$cpu" "$PYTHON" "$HERE/UniTEMPO_controller.py" run-one "${COMMON[@]}" \
            --sample-id "$sample_id" --budget "$budget" --ceiling "$CEILING" >>"$logfile" 2>>"$errfile" 9>&- &
        pid=$!
        ID_BY_PID[$pid]=$sample_id
        CORE_BY_PID[$pid]=$cpu
        RESERVATION_BY_PID[$pid]=$((budget+OVERHEAD))
        headroom=$((headroom-budget-OVERHEAD))
        launched=$((launched+1))
        admitted=$((admitted+1))
    done <<< "$queue"
    if ((${#ID_BY_PID[@]} == 0)); then
        ((pending > 0)) || break
        if ((TRIAL_LIMIT > 0 && launched >= TRIAL_LIMIT)); then
            echo "Reached this invocation's trial limit; pending work is saved."
            resource_stopped=1; break
        fi
        ((idle_since > 0)) || idle_since=$SECONDS
        # WAIT_SECONDS can be fractional in JSON; compare with Python-free Bash integer time.
        wait_integer=${WAIT_SECONDS%%.*}
        if ((SECONDS-idle_since >= wait_integer)); then
            echo "Ready work cannot fit the current ${CEILING}MiB worker ceiling. See summary.txt."
            resource_stopped=1; break
        fi
    else
        idle_since=0
    fi
    sleep 1
done
serial_pass() {
    local candidates serial_status sample_id reason cpu logfile errfile pid run_status
    # Do not rescue anything until the ordinary parallel sweep has actually
    # touched every sample and has no ready/running/interrupted state left.
    if candidates=$("$PYTHON" "$HERE/UniTEMPO_controller.py" serial-candidates "${COMMON[@]}"); then
        :
    else
        serial_status=$?
        # An incomplete sweep is reported by the normal summary and remains
        # resumable on the next invocation; it must not enter the serial pass.
        ((serial_status == 2)) && return 0
        return "$serial_status"
    fi
    [[ -n $candidates ]] || {
        echo 'No terminal timeout/extra-ceiling samples require a serial retry.'
        return 0
    }
    echo 'Parallel sweep complete; retrying hard samples serially at the full live ceiling.'
    while IFS=$'\t' read -r sample_id reason; do
        [[ -n $sample_id ]] || continue
        read_resources
        CEILING=$LIVE_CEILING
        "$PYTHON" "$HERE/UniTEMPO_controller.py" record-resources "${COMMON[@]}" --ceiling "$CEILING" \
            --total-mib "$TOTAL" --available-mib "$AVAILABLE" --reserve-mib "$RESERVED" --usable-mib "$FREE"
        "$PYTHON" "$HERE/UniTEMPO_controller.py" serial-prepare "${COMMON[@]}" \
            --sample-id "$sample_id" --ceiling "$CEILING"
        cpu=${CPUS[0]}
        logfile="$DATA_ROOT/logs/${sample_id}.out"
        errfile="$DATA_ROOT/logs/${sample_id}.err"
        : >>"$errfile"
        echo "Serial retry ID $sample_id ($reason) on CPU $cpu (${CEILING}MiB reserved)"
        printf 'launcher serial_retry cpu=%s grant=%sMiB reason=%s\n' \
            "$cpu" "$CEILING" "$reason" >>"$logfile"
        setsid taskset -c "$cpu" "$PYTHON" "$HERE/UniTEMPO_controller.py" run-one "${COMMON[@]}" \
            --sample-id "$sample_id" --budget "$CEILING" --ceiling "$CEILING" \
            >>"$logfile" 2>>"$errfile" 9>&- &
        pid=$!
        ID_BY_PID[$pid]=$sample_id
        CORE_BY_PID[$pid]=$cpu
        RESERVATION_BY_PID[$pid]=$CEILING
        SERIAL_ACTIVE_ID=$sample_id
        SERIAL_ACTIVE_CEILING=$CEILING
        run_status=0
        if wait "$pid"; then
            :
        else
            run_status=$?
        fi
        tail -n 1 "$logfile" || true
        unset 'ID_BY_PID[$pid]' 'CORE_BY_PID[$pid]' 'RESERVATION_BY_PID[$pid]'
        # Whether run-one converged, exhausted its search, or exited abruptly,
        # this is the final attempt for this sample in the current setup.
        "$PYTHON" "$HERE/UniTEMPO_controller.py" serial-finalize "${COMMON[@]}" \
            --sample-id "$sample_id" --ceiling "$CEILING"
        SERIAL_ACTIVE_ID=
        SERIAL_ACTIVE_CEILING=
        if ((run_status != 0)); then
            echo "Serial controller exited with status $run_status for ID $sample_id; finalized as a failed serial retry." >&2
        fi
    done <<< "$candidates"
}
serial_failed=0
if ((resource_stopped == 0)); then
    if ! serial_pass; then
        serial_failed=1
        echo 'Serial rescue phase failed before all selected samples were finalized.' >&2
    fi
fi
if "$PYTHON" "$HERE/UniTEMPO_controller.py" summary "${COMMON[@]}"; then
    ((serial_failed == 0)) || exit 3
    exit 0
else
    result=$?
    ((resource_stopped == 0 && serial_failed == 0)) || result=3
    exit "$result"
fi
