#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
data="$here/data"
mkdir -p "$data/trajectories" "$data/reports" "$data/logs"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mapfile -t ids < <(python - "$here/oqs_parameter_dataset.csv" <<'PY'
import csv, sys
with open(sys.argv[1], newline='') as stream:
    print(*(row['sample_id'] for row in csv.DictReader(stream)
            if row['Type'] == 'GKSL'), sep='\n')
PY
)
complete=0
failed=0
for id in "${ids[@]}"; do
    if [[ -f "$data/trajectories/$id.npz" ]]; then
        ((complete+=1))
        continue
    fi
    if python "$here/GKSL_dataset_wrapper.py" --sample-id "$id" \
        >"$data/logs/$id.out" 2>"$data/logs/$id.err"; then
        ((complete+=1))
    else
        ((failed+=1))
    fi
done
printf 'GKSL: completed=%s failed=%s total=%s\n' "$complete" "$failed" "${#ids[@]}" | tee "$data/reports/GKSL_summary.txt"
python "$here/refresh_summary.py"
((failed == 0))
