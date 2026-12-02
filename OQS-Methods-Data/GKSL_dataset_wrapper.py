"""Run one GKSL row and publish the common OQS trajectory schema."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np
import pandas as pd

from GKSL_solver import GKSL_wrapper

HERE = Path(__file__).resolve().parent


def run_sample(sample_id: int, csv_file: Path, output_root: Path,
               omega0: float = 1.0, n_times: int = 1001) -> Path:
    frame = pd.read_csv(csv_file)
    rows = frame.loc[frame['sample_id'].eq(sample_id) & frame['Type'].eq('GKSL')]
    if len(rows) != 1:
        raise ValueError(f'expected exactly one GKSL row for sample {sample_id}')
    row = rows.iloc[0]
    d = int(row['system_d'])
    alpha = float(row['coupling_alpha'])
    s = float(row['spectral_s'])
    omega_c = omega0 / float(row['Memory'])
    temperature = omega0 / float(row['beta'])
    t_max = float(row['t_max'])
    if d < 2 or not np.isfinite(t_max) or t_max <= 0:
        raise ValueError('invalid dimension or t_max in input row')
    start = time.perf_counter()
    times, states, details = GKSL_wrapper(
        d=d, omega0=omega0, omegaC=omega_c, tmax=t_max,
        Temperature=temperature, alpha=alpha, s=s, n_times=n_times,
        return_details=True)
    runtime = time.perf_counter() - start
    rho = np.stack([state.full() if hasattr(state, 'full') else np.asarray(state)
                    for state in states]).astype(np.complex128)
    physical = dict(alpha=alpha, d=d, omega0=omega0, omega_c=omega_c,
                    T=temperature, s=s, t_max=t_max)
    convergence = dict(
        gksl_confidence=float(row['gksl_confidence']),
        n_times=n_times,
        method='secular_GKSL',
        gamma_down=float(details['gamma_down']),
        gamma_up=float(details['gamma_up']),
        population_relaxation_gap=float(details['population_relaxation_gap']),
        equilibrium_tolerance_percent=float(details['equilibrium_tolerance_percent']),
        reconstruction_error=float(details['reconstruction_error']),
    )
    destination = output_root / 'trajectories' / f'{sample_id}.npz'
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, suffix='.npz',
                                     delete=False) as handle:
        temporary = Path(handle.name)
    try:
        np.savez_compressed(
            temporary, id=np.asarray(sample_id), method=np.asarray('GKSL'),
            times=np.asarray(times, dtype=np.float64), rho=rho,
            physical_parameters=np.asarray(json.dumps(physical, sort_keys=True)),
            convergence_parameters=np.asarray(json.dumps(convergence, sort_keys=True)),
            runtime=np.asarray(runtime, dtype=np.float64))
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    report = output_root / 'reports' / str(sample_id) / f'{sample_id}.json'
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(dict(id=sample_id, status='completed',
                                     output=str(destination), runtime=runtime,
                                     convergence_parameters=convergence), indent=2) + '\n')
    return destination


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--sample-id', required=True, type=int)
    parser.add_argument('--csv-file', type=Path, default=HERE / 'oqs_parameter_dataset.csv')
    parser.add_argument('--output-root', type=Path, default=HERE / 'data')
    parser.add_argument('--omega0', type=float, default=1.0)
    parser.add_argument('--n-times', type=int, default=1001)
    args = parser.parse_args()
    print(run_sample(args.sample_id, args.csv_file, args.output_root,
                     args.omega0, args.n_times))
