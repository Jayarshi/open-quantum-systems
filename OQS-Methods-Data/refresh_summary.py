"""Refresh the shared campaign summary from the one dataset and output tree."""
from __future__ import annotations

import csv
import fcntl
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
METHODS = ('GKSL', 'HEOM', 'PT-TEMPO', 'UniTEMPO', 'HOPS')


def main() -> None:
    DATA.mkdir(exist_ok=True)
    with (DATA / '.summary.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with (ROOT / 'oqs_parameter_dataset.csv').open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        lines = []
        for method in METHODS:
            ids = [row['sample_id'] for row in rows if row['Type'] == method]
            completed = sum((DATA / 'trajectories' / f'{sample_id}.npz').is_file()
                            for sample_id in ids)
            lines.append(f'{method}: completed={completed}/{len(ids)}')
        temporary = DATA / f'.summary.{os.getpid()}.tmp'
        try:
            temporary.write_text('\n'.join(lines) + '\n')
            os.replace(temporary, DATA / 'summary.txt')
        finally:
            temporary.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
