#!/usr/bin/env bash

set -o pipefail

MODE="run"
POSITIONAL_ARGS=()
while [ "$#" -gt 0 ]; do
    case "$1" in
        --status) MODE="status"; shift ;;
        --dry-run) MODE="dry-run"; shift ;;
        --help|-h)
            cat <<'EOF'
Usage: bash run_HEOM.sh [options] [SAMPLE_ID ...]
  --status       Regenerate the aggregate HEOM report without launching work.
  --dry-run      Classify and display the pending HEOM queue without launching.
  --help         Show this help text.

With no sample IDs, all HEOM rows in the local dataset are selected. Repeating
the command resumes unfinished or retryable samples from the persistent data
root. Numerical retries use a new solver profile, and memory retries raise the
ceiling in stages unless MEMORY_FRACTION is explicitly supplied.
EOF
            exit 0
            ;;
        --) shift; POSITIONAL_ARGS+=("$@"); break ;;
        -*) echo "Unknown option: $1" >&2; exit 2 ;;
        *) POSITIONAL_ARGS+=("$1"); shift ;;
    esac
done
set -- "${POSITIONAL_ARGS[@]}"

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA_ROOT="${DATA_ROOT:-$BASE_DIR/data}"
DESIGN_FILE="${DESIGN_FILE:-$BASE_DIR/oqs_parameter_dataset.csv}"
HEOM_WRAPPER="${HEOM_WRAPPER:-$BASE_DIR/HEOM_runner.py}"

# Use the Python selected by the caller's current PATH/environment.
# PYTHON_BIN remains available only as an explicit caller override.
PYTHON_BIN="${PYTHON_BIN:-python}"

REPORT_DIR="$DATA_ROOT/reports"
LOG_DIR="$DATA_ROOT/logs"
TRAJECTORY_DIR="$DATA_ROOT/trajectories"
QUEUE_DIR="$DATA_ROOT/reports/queues"

# Three memory levels provide hysteresis:
# - stop launching at 75%
# - resume only after usage falls below 70%
# - terminate the largest worker at the staged emergency ceiling
if [ -n "${MEMORY_FRACTION+x}" ]; then
    MEMORY_FRACTION_EXPLICIT=1
else
    MEMORY_FRACTION_EXPLICIT=0
    MEMORY_FRACTION="0.875"
fi
MEMORY_MAX_FRACTION="${MEMORY_MAX_FRACTION:-0.98}"
MEMORY_RETRY_STEP="${MEMORY_RETRY_STEP:-0.05}"
MEMORY_LAUNCH_FRACTION="${MEMORY_LAUNCH_FRACTION:-0.75}"
MEMORY_RESUME_FRACTION="${MEMORY_RESUME_FRACTION:-0.70}"
LAUNCH_HEADROOM_GIB="${LAUNCH_HEADROOM_GIB:-1}"
POLL_SECONDS="${POLL_SECONDS:-1}"
LAUNCH_INTERVAL_SECONDS="${LAUNCH_INTERVAL_SECONDS:-5}"
MEMORY_KILL_GRACE_SECONDS="${MEMORY_KILL_GRACE_SECONDS:-10}"
HEOM_MAX_DEPTH="${HEOM_MAX_DEPTH:-10}"
HEOM_MAX_ATTEMPTS="${HEOM_MAX_ATTEMPTS:-6}"
HEOM_REPORT_INTERVAL_SECONDS="${HEOM_REPORT_INTERVAL_SECONDS:-60}"
HEOM_LOCK_STALE_SECONDS="${HEOM_LOCK_STALE_SECONDS:-900}"

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    echo "Python executable not found: $PYTHON_BIN" >&2
    exit 2
fi
if [ ! -r "$DESIGN_FILE" ]; then
    echo "Parameter dataset is not readable: $DESIGN_FILE" >&2
    exit 2
fi
if [ ! -r "$HEOM_WRAPPER" ]; then
    echo "HEOM wrapper is not readable: $HEOM_WRAPPER" >&2
    exit 2
fi
for setting in POLL_SECONDS LAUNCH_INTERVAL_SECONDS MEMORY_KILL_GRACE_SECONDS \
    HEOM_MAX_DEPTH HEOM_MAX_ATTEMPTS HEOM_REPORT_INTERVAL_SECONDS \
    HEOM_LOCK_STALE_SECONDS; do
    value="${!setting}"
    if ! [[ "$value" =~ ^[1-9][0-9]*$ ]]; then
        echo "Invalid $setting=$value; expected a positive integer." >&2
        exit 2
    fi
done
for setting in MEMORY_FRACTION MEMORY_LAUNCH_FRACTION \
    MEMORY_RESUME_FRACTION MEMORY_MAX_FRACTION MEMORY_RETRY_STEP \
    LAUNCH_HEADROOM_GIB; do
    value="${!setting}"
    if ! [[ "$value" =~ ^[0-9]+([.][0-9]+)?$ ]] \
        || ! awk -v number="$value" 'BEGIN { exit !(number > 0) }'; then
        echo "Invalid $setting=$value; expected a positive number." >&2
        exit 2
    fi
done
if ! awk -v hard="$MEMORY_FRACTION" \
    -v maximum="$MEMORY_MAX_FRACTION" \
    -v launch="$MEMORY_LAUNCH_FRACTION" \
    -v resume="$MEMORY_RESUME_FRACTION" \
    -v step="$MEMORY_RETRY_STEP" \
    'BEGIN { exit !(resume > 0 && resume <= launch && launch < hard && hard <= maximum && maximum < 1 && step > 0) }'; then
    echo "Memory fractions must satisfy 0 < resume <= launch < hard <= maximum < 1." >&2
    exit 2
fi

SAMPLE_IDS=()
if [ "$#" -gt 0 ]; then
    SAMPLE_IDS=("$@")
else
    SAMPLE_ID_OUTPUT=$(
        "$PYTHON_BIN" - "$DESIGN_FILE" <<'PY'
import csv
import sys
from pathlib import Path

path = Path(sys.argv[1])
with path.open(newline="", encoding="utf-8-sig") as handle:
    reader = csv.DictReader(handle)
    missing = {"sample_id", "Type"}.difference(reader.fieldnames or ())
    if missing:
        raise KeyError(f"CSV is missing required columns: {sorted(missing)}")
    for row in reader:
        if str(row["Type"]).strip().upper() == "HEOM":
            print(int(row["sample_id"]))
PY
    )
    if [ "$?" -ne 0 ]; then
        echo "Failed to select HEOM sample IDs from $DESIGN_FILE." >&2
        exit 2
    fi
    if [ -n "$SAMPLE_ID_OUTPUT" ]; then
        mapfile -t SAMPLE_IDS <<<"$SAMPLE_ID_OUTPUT"
    fi
fi

if [ "${#SAMPLE_IDS[@]}" -eq 0 ]; then
    echo "No HEOM sample IDs were selected." >&2
    exit 2
fi

declare -A SEEN_IDS=()
for sample_id in "${SAMPLE_IDS[@]}"; do
    if ! [[ "$sample_id" =~ ^[0-9]+$ ]]; then
        echo "Invalid sample ID: $sample_id" >&2
        exit 2
    fi
    if [ -n "${SEEN_IDS[$sample_id]:-}" ]; then
        echo "Duplicate sample ID: $sample_id" >&2
        exit 2
    fi
    SEEN_IDS[$sample_id]=1
done

# A later invocation gets a larger shared ceiling for samples that survived
# the previous attempt.  An explicit MEMORY_FRACTION remains authoritative.
# The ceiling is bounded below the detected node/cgroup limit by
# MEMORY_MAX_FRACTION, so this is not an unbounded memory request.
if [ "$MEMORY_FRACTION_EXPLICIT" -eq 0 ]; then
    MAX_SAVED_ATTEMPT=$(
        "$PYTHON_BIN" - "$REPORT_DIR" "${SAMPLE_IDS[@]}" <<'PY'
import json
import sys
from pathlib import Path

report_dir = Path(sys.argv[1])
largest = 1
for raw_id in sys.argv[2:]:
    try:
        report = json.loads((report_dir / str(int(raw_id)) / f"{int(raw_id)}.json").read_text())
        largest = max(largest, int(report.get("attempt", 1)))
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        pass
print(largest)
PY
    )
    if ! [[ "$MAX_SAVED_ATTEMPT" =~ ^[1-9][0-9]*$ ]]; then
        echo "Could not determine the saved HEOM attempt number." >&2
        exit 2
    fi
    MEMORY_FRACTION=$(awk -v base="$MEMORY_FRACTION" \
        -v step="$MEMORY_RETRY_STEP" -v attempt="$MAX_SAVED_ATTEMPT" \
        -v maximum="$MEMORY_MAX_FRACTION" \
        'BEGIN { value = base + step * (attempt - 1); if (value > maximum) value = maximum; printf "%.6f", value }')
fi

CPU_SOURCE="nproc --all"
AVAILABLE_CPUS=$(nproc --all)
PBS_NODEFILE_CPUS=0
if [ -n "${PBS_NODEFILE:-}" ] && [ -r "$PBS_NODEFILE" ]; then
    PBS_NODEFILE_CPUS=$(awk 'NF { count += 1 } END { print count + 0 }' "$PBS_NODEFILE")
    if [[ "$PBS_NODEFILE_CPUS" =~ ^[1-9][0-9]*$ ]] \
        && [ "$PBS_NODEFILE_CPUS" -gt "$AVAILABLE_CPUS" ]; then
        AVAILABLE_CPUS="$PBS_NODEFILE_CPUS"
        CPU_SOURCE="PBS_NODEFILE"
    fi
fi
if ! [[ "$AVAILABLE_CPUS" =~ ^[1-9][0-9]*$ ]]; then
    echo "Could not determine available CPUs." >&2
    exit 2
fi

TOTAL_MEMORY_BYTES=$(awk '/^MemTotal:/ { printf "%.0f", $2 * 1024; exit }' /proc/meminfo)
if ! [[ "$TOTAL_MEMORY_BYTES" =~ ^[1-9][0-9]*$ ]]; then
    echo "Could not determine total memory from /proc/meminfo." >&2
    exit 2
fi
CGROUP_RELATIVE_PATH=$(awk -F: '$1 == "0" { print $3; exit }' /proc/self/cgroup)
CGROUP_MEMORY_FILE="/sys/fs/cgroup${CGROUP_RELATIVE_PATH}/memory.max"
CGROUP_MEMORY_CURRENT_FILE="/sys/fs/cgroup${CGROUP_RELATIVE_PATH}/memory.current"
MEMORY_SOURCE="/proc/meminfo"
if [ -r "$CGROUP_MEMORY_FILE" ]; then
    CGROUP_MEMORY_BYTES=$(sed -n '1p' "$CGROUP_MEMORY_FILE")
    if [[ "$CGROUP_MEMORY_BYTES" =~ ^[1-9][0-9]*$ ]] \
        && [ "$CGROUP_MEMORY_BYTES" -lt "$TOTAL_MEMORY_BYTES" ]; then
        TOTAL_MEMORY_BYTES="$CGROUP_MEMORY_BYTES"
        MEMORY_SOURCE="cgroup memory.max"
    fi
fi

TOTAL_MEMORY_MIB=$((TOTAL_MEMORY_BYTES / 1024 / 1024))
MEMORY_CAP_MIB=$(awk -v total="$TOTAL_MEMORY_MIB" -v fraction="$MEMORY_FRACTION" \
    'BEGIN { printf "%d", total * fraction }')
MEMORY_MAX_CAP_MIB=$(awk -v total="$TOTAL_MEMORY_MIB" -v fraction="$MEMORY_MAX_FRACTION" \
    'BEGIN { printf "%d", total * fraction }')
MEMORY_LAUNCH_MIB=$(awk -v total="$TOTAL_MEMORY_MIB" -v fraction="$MEMORY_LAUNCH_FRACTION" \
    'BEGIN { printf "%d", total * fraction }')
MEMORY_RESUME_MIB=$(awk -v total="$TOTAL_MEMORY_MIB" -v fraction="$MEMORY_RESUME_FRACTION" \
    'BEGIN { printf "%d", total * fraction }')
LAUNCH_HEADROOM_MIB=$(awk -v gib="$LAUNCH_HEADROOM_GIB" \
    'BEGIN { printf "%d", gib * 1024 }')
if [ "$LAUNCH_HEADROOM_MIB" -ge "$MEMORY_LAUNCH_MIB" ]; then
    echo "LAUNCH_HEADROOM_GIB must be smaller than the launch watermark." >&2
    exit 2
fi

MAX_PARALLEL="$AVAILABLE_CPUS"
SYSTEM_RESERVE_MIB=$((TOTAL_MEMORY_MIB - MEMORY_CAP_MIB))
export HEOM_MAX_DEPTH HEOM_MAX_ATTEMPTS HEOM_REPORT_INTERVAL_SECONDS HEOM_LOCK_STALE_SECONDS
unset HEOM_PROCESS_MEMORY_LIMIT_GIB

mkdir -p "$REPORT_DIR" "$LOG_DIR" "$TRAJECTORY_DIR" "$QUEUE_DIR"

if [ "$MODE" = "status" ]; then
    exec "$PYTHON_BIN" "$HEOM_WRAPPER" --master-report \
        --csv-file "$DESIGN_FILE" \
        --data-root "$DATA_ROOT"
fi

CURRENT_JOB_ID="${PBS_JOBID:-${SLURM_JOB_ID:-${LSB_JOBID:-${JOB_ID:-}}}}"
CLASSIFICATION_OUTPUT=$(
    "$PYTHON_BIN" - \
        "$REPORT_DIR" "$TRAJECTORY_DIR" "$HEOM_MAX_ATTEMPTS" \
        "$HEOM_LOCK_STALE_SECONDS" "$CURRENT_JOB_ID" "${SAMPLE_IDS[@]}" <<'PY'
import json
import shutil
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

report_dir = Path(sys.argv[1])
trajectory_dir = Path(sys.argv[2])
max_attempts = int(sys.argv[3])
stale_seconds = int(sys.argv[4])
current_job_id = sys.argv[5]
sample_ids = [int(value) for value in sys.argv[6:]]
hostname = socket.gethostname()
job_cache = {}


def read_json(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None, "missing"
    except (OSError, json.JSONDecodeError):
        return None, "invalid"
    return (data, "ok") if isinstance(data, dict) else (None, "invalid")


def valid_npz(path, sample_id):
    try:
        if not path.is_file() or path.stat().st_size == 0:
            return False
        with np.load(path, allow_pickle=False) as archive:
            if not {"id", "times", "rho"}.issubset(archive.files):
                return False
            if int(np.asarray(archive["id"]).item()) != sample_id:
                return False
            times = np.asarray(archive["times"])
            rho = np.asarray(archive["rho"])
            return times.ndim == 1 and rho.ndim == 3 and rho.shape[0] == times.size
    except (OSError, ValueError, KeyError, TypeError):
        return False


def process_start_id(pid):
    try:
        text = Path(f"/proc/{int(pid)}/stat").read_text(encoding="utf-8")
        return text[text.rfind(")") + 2 :].split()[19]
    except (OSError, ValueError, IndexError):
        return ""


def scheduler_active(job_id):
    if not job_id:
        return None
    if job_id in job_cache:
        return job_cache[job_id]
    if current_job_id and job_id == current_job_id:
        job_cache[job_id] = True
        return True
    qstat = shutil.which("qstat")
    if qstat:
        try:
            result = subprocess.run(
                [qstat, job_id], stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL, timeout=10, check=False,
            )
            job_cache[job_id] = result.returncode == 0
            return job_cache[job_id]
        except (OSError, subprocess.TimeoutExpired):
            pass
    squeue = shutil.which("squeue")
    if squeue:
        try:
            result = subprocess.run(
                [squeue, "-h", "-j", job_id], capture_output=True,
                text=True, timeout=10, check=False,
            )
            job_cache[job_id] = result.returncode == 0 and bool(result.stdout.strip())
            return job_cache[job_id]
        except (OSError, subprocess.TimeoutExpired):
            pass
    job_cache[job_id] = None
    return None


def report_is_active(report, report_path, sample_id):
    report_host = str(report.get("hostname", ""))
    expected_start = str(report.get("process_start_id", ""))
    if report_host == hostname and expected_start:
        try:
            pid = int(report.get("pid"))
        except (TypeError, ValueError):
            return False
        actual_start = process_start_id(pid)
        return bool(actual_start) and actual_start == expected_start

    owner_path = report_dir / str(sample_id) / "locks" / f"{sample_id}.lock" / "owner.json"
    owner, owner_state = read_json(owner_path)
    owner = owner if owner_state == "ok" else {}
    owner_host = str(owner.get("hostname", ""))
    owner_start = str(owner.get("process_start_id", ""))
    if owner_host == hostname and owner_start:
        try:
            owner_pid = int(owner.get("pid"))
        except (TypeError, ValueError):
            return False
        actual_start = process_start_id(owner_pid)
        return bool(actual_start) and actual_start == owner_start

    job_id = str(owner.get("job_id", report.get("job_id", "")))
    active = scheduler_active(job_id)
    if active is not None:
        return active
    try:
        age = datetime.now(timezone.utc).timestamp() - report_path.stat().st_mtime
    except OSError:
        return False
    return age <= stale_seconds


def legacy_fields(report):
    remarks = str(report.get("remarks", report.get("status", ""))).lower()
    if remarks.startswith("memory") or "memory cap" in remarks:
        return "failed", "memory", False
    if "running" in remarks:
        return "running", "", True
    if "walltime" in remarks or "sigterm" in remarks or "cancelled" in remarks:
        return "failed", "walltime_or_sigterm", True
    if "success" in remarks or "elapsed time" in remarks:
        return "success", "", False
    if "failed" in remarks:
        return "failed", "transient_error", True
    return "unknown", "", True


for sample_id in sample_ids:
    if valid_npz(trajectory_dir / f"{sample_id}.npz", sample_id):
        print(sample_id, "completed", "skip", 0, sep="\t")
        continue

    report_path = report_dir / str(sample_id) / f"{sample_id}.json"
    report, report_state = read_json(report_path)
    if report_state == "missing":
        print(sample_id, "pending", "run_pending", 0, sep="\t")
        continue
    if report_state == "invalid":
        print(sample_id, "invalid_report", "run_retry", 0, sep="\t")
        continue

    try:
        attempt = max(0, int(report.get("attempt", 1)))
    except (TypeError, ValueError):
        attempt = 1
    state = str(report.get("state", "")).strip().lower()
    remarks = str(report.get("remarks", report.get("status", ""))).strip()
    reason = str(report.get("reason", "")).strip().lower()
    if not reason and remarks.lower().startswith("memory"):
        reason = "memory"
    if not reason:
        prefix = remarks.partition(":")[0].strip().lower()
        if prefix in {
            "memory", "walltime_or_sigterm", "interrupted",
            "parameter_or_data", "transient_error",
            "integrator_nsteps", "system_transient",
            "system_error", "numerical_failure", "unexpected_error",
        }:
            reason = prefix
    retryable = report.get("retryable") is True
    if not state:
        state, reason, retryable = legacy_fields(report)

    if state == "skipped":
        print(sample_id, "permanently_skipped", "skip", attempt, sep="\t")
    elif state == "running":
        if report_is_active(report, report_path, sample_id):
            print(sample_id, "active", "skip_active", attempt, sep="\t")
        else:
            action = "run_retry" if attempt < max_attempts else "review"
            classification = "interrupted_stale" if action == "run_retry" else "retry_limit"
            print(sample_id, classification, action, attempt, sep="\t")
    elif state == "failed" and reason == "memory":
        if retryable and attempt < max_attempts:
            print(sample_id, "memory_retry", "run_retry", attempt, sep="\t")
        else:
            print(sample_id, "resource_failure", "resource", attempt, sep="\t")
    elif state == "failed" and not retryable:
        print(sample_id, "problematic", "review", attempt, sep="\t")
    elif state == "failed":
        action = "run_retry" if attempt < max_attempts else "review"
        classification = "retryable" if action == "run_retry" else "retry_limit"
        print(sample_id, classification, action, attempt, sep="\t")
    elif state == "success":
        action = "run_retry" if attempt < max_attempts else "review"
        print(sample_id, "success_without_valid_npz", action, attempt, sep="\t")
    else:
        action = "run_retry" if attempt < max_attempts else "review"
        print(sample_id, "unknown_report", action, attempt, sep="\t")
PY
)
if [ "$?" -ne 0 ]; then
    echo "Failed to classify existing HEOM results." >&2
    exit 2
fi

RETRY_IDS=()
PENDING_IDS=()
RESOURCE_IDS=()
REVIEW_IDS=()
ACTIVE_IDS=()
COMPLETED_COUNT=0
SKIPPED_COUNT=0
while IFS=$'\t' read -r sample_id classification action attempt; do
    [ -n "$sample_id" ] || continue
    case "$action" in
        run_retry)
            RETRY_IDS+=("$sample_id")
            echo "Retry sample_id=$sample_id classification=$classification attempt=$attempt"
            ;;
        run_pending)
            PENDING_IDS+=("$sample_id")
            ;;
        resource)
            RESOURCE_IDS+=("$sample_id")
            echo "Held sample_id=$sample_id classification=resource_failure" >&2
            ;;
        review)
            REVIEW_IDS+=("$sample_id")
            echo "Held sample_id=$sample_id classification=$classification attempt=$attempt" >&2
            ;;
        skip_active)
            ACTIVE_IDS+=("$sample_id")
            ;;
        skip)
            if [ "$classification" = "completed" ]; then
                COMPLETED_COUNT=$((COMPLETED_COUNT + 1))
            else
                SKIPPED_COUNT=$((SKIPPED_COUNT + 1))
            fi
            ;;
    esac
done <<<"$CLASSIFICATION_OUTPUT"

write_queue_atomic() {
    local destination="$1"
    shift
    local temporary="${destination}.$$.$RANDOM.tmp"
    : > "$temporary"
    if [ "$#" -gt 0 ]; then
        printf '%s\n' "$@" >> "$temporary"
    fi
    mv -f "$temporary" "$destination"
}
write_queue_atomic "$QUEUE_DIR/resource_failure_ids.txt" "${RESOURCE_IDS[@]}"
write_queue_atomic "$QUEUE_DIR/review_ids.txt" "${REVIEW_IDS[@]}"
write_queue_atomic "$QUEUE_DIR/active_ids.txt" "${ACTIVE_IDS[@]}"
RUN_IDS=("${RETRY_IDS[@]}" "${PENDING_IDS[@]}")

if [ "$MODE" = "dry-run" ]; then
    printf 'HEOM queue summary: completed=%s skipped=%s active=%s resource_failures=%s review=%s retry=%s pending=%s runnable=%s\n' \
        "$COMPLETED_COUNT" "$SKIPPED_COUNT" "${#ACTIVE_IDS[@]}" \
        "${#RESOURCE_IDS[@]}" "${#REVIEW_IDS[@]}" "${#RETRY_IDS[@]}" \
        "${#PENDING_IDS[@]}" "${#RUN_IDS[@]}"
    printf '%s\n' "${RUN_IDS[@]}"
    exit 0
fi

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-${TMPDIR:-/tmp}/heom-matplotlib-$UID}"
mkdir -p "$MPLCONFIGDIR"

write_memory_failure() {
    local sample_id="$1"
    local worker_pid="$2"
    "$PYTHON_BIN" - "$REPORT_DIR/$sample_id/$sample_id.json" "$sample_id" \
        "$MEMORY_CAP_MIB" "$MEMORY_MAX_CAP_MIB" "$HEOM_MAX_ATTEMPTS" \
        "$worker_pid" <<'PY'
import json
import os
import socket
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

path = Path(sys.argv[1])
sample_id = int(sys.argv[2])
cap_mib = int(sys.argv[3])
max_cap_mib = int(sys.argv[4])
max_attempts = int(sys.argv[5])
worker_pid = int(sys.argv[6])
try:
    old = json.loads(path.read_text(encoding="utf-8"))
except (OSError, json.JSONDecodeError):
    old = {}
now = datetime.now(timezone.utc).isoformat(timespec="seconds")
attempt = max(1, int(old.get("attempt", 1)))
retryable = attempt < max_attempts and cap_mib < max_cap_mib
payload = {
    "sample_id": sample_id,
    "state": "failed",
    "retryable": retryable,
    "attempt": attempt,
    "reason": "memory",
    "hostname": old.get("hostname", socket.gethostname()),
    "pid": old.get("pid", worker_pid),
    "process_start_id": old.get("process_start_id", ""),
    "started_at_utc": old.get("started_at_utc", now),
    "remarks": (
        f"memory: stopped at the combined ceiling of {cap_mib} MiB; "
        f"retryable={retryable}; maximum retry ceiling={max_cap_mib} MiB"
    ),
}
temporary = path.with_name(f".{path.stem}.{os.getpid()}.{time.time_ns()}.tmp.json")
temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
os.replace(temporary, path)
PY
}

PIDS=()
declare -A SAMPLE_BY_PID=()
declare -A MEMORY_KILLED_BY_PID=()
FAILED=0
TOTAL_RSS_MIB=0
AVAILABLE_MEMORY_MIB="$TOTAL_MEMORY_MIB"
LARGEST_RSS_MIB=0
LARGEST_RSS_PID=""
MEMORY_PRESSURE=0

read_available_memory() {
    local available_kib current_bytes available_bytes
    if [ "$MEMORY_SOURCE" = "cgroup memory.max" ] \
        && [ -r "$CGROUP_MEMORY_CURRENT_FILE" ]; then
        current_bytes=$(sed -n '1p' "$CGROUP_MEMORY_CURRENT_FILE")
        if [[ "$current_bytes" =~ ^[0-9]+$ ]]; then
            available_bytes=$((TOTAL_MEMORY_BYTES - current_bytes))
            [ "$available_bytes" -lt 0 ] && available_bytes=0
            AVAILABLE_MEMORY_MIB=$((available_bytes / 1024 / 1024))
            return
        fi
    fi
    available_kib=$(awk '/^MemAvailable:/ { print $2; exit }' /proc/meminfo)
    if [[ "$available_kib" =~ ^[0-9]+$ ]]; then
        AVAILABLE_MEMORY_MIB=$((available_kib / 1024))
    else
        AVAILABLE_MEMORY_MIB=0
    fi
}

pending_memory_kill() {
    local pid
    for pid in "${!MEMORY_KILLED_BY_PID[@]}"; do
        kill -0 "$pid" 2>/dev/null && return 0
    done
    return 1
}

measure_worker_memory() {
    local pid rss_kib rss_mib
    TOTAL_RSS_MIB=0
    LARGEST_RSS_MIB=0
    LARGEST_RSS_PID=""
    for pid in "${PIDS[@]}"; do
        [ -r "/proc/$pid/status" ] || continue
        rss_kib=$(awk '/^VmRSS:/ { print $2; exit }' "/proc/$pid/status")
        [[ "$rss_kib" =~ ^[0-9]+$ ]] || continue
        rss_mib=$(((rss_kib + 1023) / 1024))
        TOTAL_RSS_MIB=$((TOTAL_RSS_MIB + rss_mib))
        if [ "$rss_mib" -gt "$LARGEST_RSS_MIB" ]; then
            LARGEST_RSS_MIB="$rss_mib"
            LARGEST_RSS_PID="$pid"
        fi
    done
    read_available_memory
}

memory_allows_launch() {
    local committed_mib
    measure_worker_memory
    pending_memory_kill && return 1
    if [ "$MEMORY_PRESSURE" -eq 1 ]; then
        if [ "$TOTAL_RSS_MIB" -le "$MEMORY_RESUME_MIB" ] \
            && [ "$AVAILABLE_MEMORY_MIB" -ge $((SYSTEM_RESERVE_MIB + LAUNCH_HEADROOM_MIB)) ]; then
            MEMORY_PRESSURE=0
            echo "Memory recovered: combined=${TOTAL_RSS_MIB}MiB available=${AVAILABLE_MEMORY_MIB}MiB; launches resumed"
        else
            return 1
        fi
    fi
    committed_mib=$((TOTAL_RSS_MIB + LAUNCH_HEADROOM_MIB * (${#PIDS[@]} + 1)))
    [ "$committed_mib" -le "$MEMORY_LAUNCH_MIB" ] \
        && [ "$AVAILABLE_MEMORY_MIB" -ge $((SYSTEM_RESERVE_MIB + LAUNCH_HEADROOM_MIB)) ]
}

enforce_memory_cap() {
    local pid record kill_state kill_time now sample_id
    measure_worker_memory
    now=$(date +%s)

    for pid in "${!MEMORY_KILLED_BY_PID[@]}"; do
        kill -0 "$pid" 2>/dev/null || continue
        record="${MEMORY_KILLED_BY_PID[$pid]}"
        kill_state="${record%%:*}"
        kill_time="${record#*:}"
        if [ "$kill_state" = "term" ] \
            && [ $((now - kill_time)) -ge "$MEMORY_KILL_GRACE_SECONDS" ]; then
            echo "Memory victim did not stop after ${MEMORY_KILL_GRACE_SECONDS}s; sending SIGKILL to pid=$pid" >&2
            kill -KILL "$pid" 2>/dev/null || true
            MEMORY_KILLED_BY_PID["$pid"]="kill:$now"
        fi
    done

    if [ "$TOTAL_RSS_MIB" -le "$MEMORY_CAP_MIB" ] \
        && [ "$AVAILABLE_MEMORY_MIB" -ge "$SYSTEM_RESERVE_MIB" ]; then
        return
    fi
    MEMORY_PRESSURE=1
    if pending_memory_kill || [ -z "$LARGEST_RSS_PID" ]; then
        return
    fi
    sample_id="${SAMPLE_BY_PID[$LARGEST_RSS_PID]}"
    MEMORY_KILLED_BY_PID["$LARGEST_RSS_PID"]="term:$now"
    echo "Emergency memory ceiling reached: stopping sample_id=$sample_id pid=$LARGEST_RSS_PID rss=${LARGEST_RSS_MIB}MiB combined=${TOTAL_RSS_MIB}MiB available=${AVAILABLE_MEMORY_MIB}MiB" >&2
    kill -TERM "$LARGEST_RSS_PID" 2>/dev/null || true
}

stop_children() {
    local exit_code="$1" pid
    trap - INT TERM
    for pid in "${PIDS[@]}"; do
        kill -0 "$pid" 2>/dev/null && kill -TERM "$pid" 2>/dev/null || true
    done
    wait 2>/dev/null || true
    exit "$exit_code"
}
trap 'stop_children 130' INT
trap 'stop_children 143' TERM

report_says_memory_failure() {
    local sample_id="$1"
    [ -r "$REPORT_DIR/$sample_id/$sample_id.json" ] \
        && grep -Eqi '"remarks"[[:space:]]*:[[:space:]]*"memory' "$REPORT_DIR/$sample_id/$sample_id.json"
}

reap_finished() {
    local pid sample_id exit_code memory_failure
    local kept=()
    for pid in "${PIDS[@]}"; do
        if kill -0 "$pid" 2>/dev/null; then
            kept+=("$pid")
            continue
        fi
        sample_id="${SAMPLE_BY_PID[$pid]}"
        exit_code=0
        memory_failure=0
        if wait "$pid"; then
            echo "Completed sample_id=$sample_id pid=$pid"
        else
            exit_code=$?
            if [ "$exit_code" -eq 75 ]; then
                echo "Not claimed sample_id=$sample_id; another live job owns it"
            elif [ -n "${MEMORY_KILLED_BY_PID[$pid]:-}" ] \
                || [ "$exit_code" -eq 137 ] \
                || report_says_memory_failure "$sample_id"; then
                memory_failure=1
                echo "Resource failure sample_id=$sample_id pid=$pid exit_code=$exit_code; continuing queue" >&2
            else
                echo "Failed sample_id=$sample_id pid=$pid exit_code=$exit_code" >&2
                FAILED=1
            fi
        fi
        [ -n "${MEMORY_KILLED_BY_PID[$pid]:-}" ] && memory_failure=1
        if [ "$memory_failure" -eq 1 ]; then
            MEMORY_PRESSURE=1
            write_memory_failure "$sample_id" "$pid"
            if ! grep -Fqx "$sample_id" "$QUEUE_DIR/resource_failure_ids.txt"; then
                printf '%s\n' "$sample_id" >> "$QUEUE_DIR/resource_failure_ids.txt"
            fi
        fi
        unset 'MEMORY_KILLED_BY_PID[$pid]'
        unset 'SAMPLE_BY_PID[$pid]'
    done
    PIDS=("${kept[@]}")
}

launch() {
    local sample_id="$1" pid
    (
        # A worker is a better kernel OOM victim than the supervising launcher.
        if [ -w /proc/self/oom_score_adj ]; then
            printf '500\n' > /proc/self/oom_score_adj 2>/dev/null || true
        fi
        exec "$PYTHON_BIN" "$HEOM_WRAPPER" "$sample_id" \
            --csv-file "$DESIGN_FILE" \
            --data-root "$DATA_ROOT"
    ) >"$LOG_DIR/$sample_id.out" 2>"$LOG_DIR/$sample_id.err" &
    pid=$!
    PIDS+=("$pid")
    SAMPLE_BY_PID["$pid"]="$sample_id"
    echo "Started sample_id=$sample_id pid=$pid"
}

printf 'CPU cap                  : %s processes\n' "$MAX_PARALLEL"
printf 'CPU source               : %s\n' "$CPU_SOURCE"
if [ "$PBS_NODEFILE_CPUS" -gt 0 ]; then
    printf 'PBS nodefile entries     : %s\n' "$PBS_NODEFILE_CPUS"
fi
printf 'total visible memory     : %s MiB (%s)\n' "$TOTAL_MEMORY_MIB" "$MEMORY_SOURCE"
printf 'memory launch watermark  : %s MiB (fraction %s)\n' "$MEMORY_LAUNCH_MIB" "$MEMORY_LAUNCH_FRACTION"
printf 'memory resume watermark  : %s MiB (fraction %s)\n' "$MEMORY_RESUME_MIB" "$MEMORY_RESUME_FRACTION"
printf 'emergency memory ceiling : %s MiB (fraction %s)\n' "$MEMORY_CAP_MIB" "$MEMORY_FRACTION"
printf 'maximum retry ceiling    : %s MiB (fraction %s)\n' "$MEMORY_MAX_CAP_MIB" "$MEMORY_MAX_FRACTION"
printf 'system memory reserve    : %s MiB\n' "$SYSTEM_RESERVE_MIB"
printf 'per-worker headroom      : %s MiB\n' "$LAUNCH_HEADROOM_MIB"
printf 'launch interval          : %s seconds\n' "$LAUNCH_INTERVAL_SECONDS"
printf 'memory kill grace        : %s seconds\n' "$MEMORY_KILL_GRACE_SECONDS"
printf 'solver maximum depth     : %s\n' "$HEOM_MAX_DEPTH"
printf 'maximum attempts         : %s\n' "$HEOM_MAX_ATTEMPTS"
printf 'selected HEOM samples    : %s\n' "${#SAMPLE_IDS[@]}"
printf 'completed trajectories   : %s\n' "$COMPLETED_COUNT"
printf 'permanently skipped      : %s\n' "$SKIPPED_COUNT"
printf 'active elsewhere         : %s\n' "${#ACTIVE_IDS[@]}"
printf 'resource-failure queue   : %s\n' "${#RESOURCE_IDS[@]}"
printf 'review queue             : %s\n' "${#REVIEW_IDS[@]}"
printf 'retry queue              : %s\n' "${#RETRY_IDS[@]}"
printf 'pending queue            : %s\n' "${#PENDING_IDS[@]}"
printf 'run queue                : %s\n' "${#RUN_IDS[@]}"

for sample_id in "${RUN_IDS[@]}"; do
    while true; do
        reap_finished
        enforce_memory_cap
        if [ "${#PIDS[@]}" -lt "$MAX_PARALLEL" ] && memory_allows_launch; then
            break
        fi
        sleep "$POLL_SECONDS"
    done
    launch "$sample_id"
    sleep "$LAUNCH_INTERVAL_SECONDS"
done

while [ "${#PIDS[@]}" -gt 0 ]; do
    reap_finished
    enforce_memory_cap
    [ "${#PIDS[@]}" -gt 0 ] && sleep "$POLL_SECONDS"
done

if ! "$PYTHON_BIN" "$HEOM_WRAPPER" --master-report \
    --csv-file "$DESIGN_FILE" \
    --data-root "$DATA_ROOT"; then
    echo "Failed to generate the HEOM master report." >&2
    FAILED=1
else
    cp "$REPORT_DIR/MASTER_REPORT.txt" "$DATA_ROOT/reports/HEOM_summary.txt"
    echo "Master reports: $REPORT_DIR/MASTER_REPORT.txt and MASTER_REPORT.json"
fi

"$PYTHON_BIN" "$BASE_DIR/refresh_summary.py"
exit "$FAILED"
