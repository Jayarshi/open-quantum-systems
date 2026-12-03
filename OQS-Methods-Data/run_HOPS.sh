#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
python_bin=${PYTHON_BIN:-python}
config_file=${HOPS_CONFIG:-"$script_dir/HOPS_config.json"}
samples_file=${HOPS_SAMPLES:-"$script_dir/oqs_parameter_dataset.csv"}
data_root=${HOPS_DATA_ROOT:-"$script_dir/data/reports"}
prepare_workers=${HOPS_PREPARE_WORKERS:-10}

[[ $prepare_workers =~ ^[1-9][0-9]*$ ]] || {
  echo "HOPS_PREPARE_WORKERS must be a positive integer" >&2
  exit 2
}
((BASH_VERSINFO[0] > 4 ||
  (BASH_VERSINFO[0] == 4 && BASH_VERSINFO[1] >= 3))) || {
  echo "HOPS rolling preparation requires Bash 4.3 or newer" >&2
  exit 2
}

mkdir -p -- "$data_root/../logs"
prepare_status_dir="$data_root/.prepare_status.$$"
mkdir -p -- "$prepare_status_dir"
write_summary() {
  "$python_bin" "$script_dir/HOPS_controller.py" --config "$config_file" \
    --samples "$samples_file" --data-root "$data_root" --status \
    >"$data_root/HOPS_summary.txt" || true
  "$python_bin" "$script_dir/refresh_summary.py" || true
}
finish_run() {
  rm -rf -- "$prepare_status_dir"
  write_summary
}
trap finish_run EXIT

mapfile -t sample_ids < <(
  "$python_bin" -c \
    'import sys; sys.path.insert(0, sys.argv[1]); import HOPS_controller as controller; print(*[r["sample_id"] for r in controller.rows_from_csv(__import__("pathlib").Path(sys.argv[2]))], sep="\n")' \
    "$script_dir" "$samples_file"
)

if ((${#sample_ids[@]} == 0)); then
  echo "No HOPS samples found in $samples_file" >&2
  exit 1
fi

echo "Preparing ${#sample_ids[@]} samples through stage 6 with up to $prepare_workers concurrent samples"
declare -a prepared_ids=()
prepare_failed=0
active_preparations=0
for sample_id in "${sample_ids[@]}"; do
  (
    if "$python_bin" "$script_dir/HOPS_controller.py" \
      --config "$config_file" --samples "$samples_file" \
      --data-root "$data_root" --sample-id "$sample_id" --prepare-only \
      >"$data_root/../logs/${sample_id}.out" 2>"$data_root/../logs/${sample_id}.err"; then
      : >"$prepare_status_dir/${sample_id}.ok"
    else
      : >"$prepare_status_dir/${sample_id}.failed"
      exit 2
    fi
  ) &
  prepare_pid=$!
  active_preparations=$((active_preparations + 1))
  echo "sample $sample_id preparation PID $prepare_pid"
  if ((active_preparations >= prepare_workers)); then
    wait -n || prepare_failed=1
    active_preparations=$((active_preparations - 1))
  fi
done

while ((active_preparations > 0)); do
  wait -n || prepare_failed=1
  active_preparations=$((active_preparations - 1))
done

for sample_id in "${sample_ids[@]}"; do
  if [[ -f $prepare_status_dir/${sample_id}.ok ]]; then
    prepared_ids+=("$sample_id")
  else
    echo "sample $sample_id failed during stages 1-6; see ${sample_id}.err" >&2
    prepare_failed=1
  fi
done
if ((prepare_failed)); then
  echo "Some samples were not prepared; continuing stage 7 for the successful samples." >&2
fi

if ((${#prepared_ids[@]} == 0)); then
  echo "No sample reached stage 6; stage 7 cannot start." >&2
  exit 2
fi

echo "Starting stage 7 serially for ${#prepared_ids[@]} prepared samples"
ensemble_failed=0
for sample_id in "${prepared_ids[@]}"; do
  echo "starting stage 7 for sample $sample_id"
  if ! "$python_bin" "$script_dir/HOPS_controller.py" \
    --config "$config_file" --samples "$samples_file" \
    --data-root "$data_root" --sample-id "$sample_id" --ensemble-only \
    >>"$data_root/../logs/${sample_id}.out" 2>>"$data_root/../logs/${sample_id}.err"; then
    echo "sample $sample_id failed during stage 7; continuing with later samples" >&2
    ensemble_failed=1
  fi
done

if ((prepare_failed || ensemble_failed)); then
  echo "HOPS campaign completed with sample failures; inspect data/logs and data/reports." >&2
  exit 2
fi

echo "All HOPS samples converged."

