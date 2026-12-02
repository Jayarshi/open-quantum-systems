#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
python_bin=${PYTHON_BIN:-python}
config_file=${HOPS_CONFIG:-"$script_dir/HOPS_config.json"}
samples_file=${HOPS_SAMPLES:-"$script_dir/oqs_parameter_dataset.csv"}
data_root=${HOPS_DATA_ROOT:-"$script_dir/data/reports"}

mkdir -p -- "$data_root/../logs"
write_summary() {
  "$python_bin" "$script_dir/HOPS_controller.py" --config "$config_file" \
    --samples "$samples_file" --data-root "$data_root" --status \
    >"$data_root/HOPS_summary.txt" || true
  "$python_bin" "$script_dir/refresh_summary.py" || true
}
trap write_summary EXIT

mapfile -t sample_ids < <(
  "$python_bin" -c \
    'import sys; sys.path.insert(0, sys.argv[1]); import HOPS_controller as controller; print(*[r["sample_id"] for r in controller.rows_from_csv(__import__("pathlib").Path(sys.argv[2]))], sep="\n")' \
    "$script_dir" "$samples_file"
)

if ((${#sample_ids[@]} == 0)); then
  echo "No HOPS samples found in $samples_file" >&2
  exit 1
fi

echo "Preparing ${#sample_ids[@]} samples in parallel through stage 6"
declare -a prepare_pids=()
for sample_id in "${sample_ids[@]}"; do
  "$python_bin" "$script_dir/HOPS_controller.py" \
    --config "$config_file" --samples "$samples_file" \
    --data-root "$data_root" --sample-id "$sample_id" --prepare-only \
    >"$data_root/../logs/${sample_id}.out" 2>"$data_root/../logs/${sample_id}.err" &
  prepare_pid=$!
  prepare_pids+=("$prepare_pid")
  echo "sample $sample_id preparation PID $prepare_pid"
done

prepare_failed=0
for index in "${!prepare_pids[@]}"; do
  if ! wait "${prepare_pids[$index]}"; then
    echo "sample ${sample_ids[$index]} failed during stages 1-6; see ${sample_ids[$index]}.err" >&2
    prepare_failed=1
  fi
done
if ((prepare_failed)); then
  echo "Stage 7 was not started because at least one sample was not prepared." >&2
  exit 2
fi

echo "All samples reached stage 6; starting stage 7 serially"
for sample_id in "${sample_ids[@]}"; do
  echo "starting stage 7 for sample $sample_id"
  "$python_bin" "$script_dir/HOPS_controller.py" \
    --config "$config_file" --samples "$samples_file" \
    --data-root "$data_root" --sample-id "$sample_id" --ensemble-only \
    >>"$data_root/../logs/${sample_id}.out" 2>>"$data_root/../logs/${sample_id}.err"
done

echo "All HOPS samples converged."

