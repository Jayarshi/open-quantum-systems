"""Physical model, immutable trial command, and trajectory validation.

Physics matches TEMPO_data_HPC/Code/TEMPO_core.py: truncated harmonic
oscillator H=omega0*a.dag()*a, coupling a+a.dag(), initial ground state,
exponential power-law bath. The numerical kernel is UniformTEMPO.jl. Only the
controller chooses computational settings.
"""
from __future__ import annotations

import math
import numpy as np
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


HERE = Path(__file__).resolve().parent


def system_arrays(d, omega0):
    a = np.diag(np.sqrt(np.arange(1, d, dtype=float)), 1).astype(complex)
    rho0 = np.zeros((d, d), dtype=complex)
    rho0[0, 0] = 1.0
    return omega0 * a.conj().T @ a, a + a.conj().T, rho0


def physical_parameters(row, omega0=1.0):
    d = int(row["system_d"])
    alpha, s, memory, beta = (float(row[k]) for k in
                              ("coupling_alpha", "spectral_s", "Memory", "beta"))
    if str(row["Type"]).upper() != "UNITEMPO" or d < 2:
        raise ValueError("Expected a TEMPO row and system_d >= 2")
    if any(not math.isfinite(v) or v <= 0 for v in (omega0, alpha, s, memory)):
        raise ValueError("omega0, alpha, s and Memory must be positive and finite")
    if math.isnan(beta) or beta <= 0:
        raise ValueError("beta must be positive; +inf denotes zero temperature")
    return {"d": d, "alpha": alpha, "s": s, "omega0": omega0,
            "omega_c": omega0 / memory, "temperature": omega0 / beta,
            "t_max": float(row["t_max"])}


def end_time(physical, config):
    """Use the horizon supplied by the dataset."""
    if not math.isfinite(physical["t_max"]) or physical["t_max"] <= 0:
        raise ValueError("t_max must be finite and positive")
    return physical["t_max"]


def parameters(theta, tend):
    n, k, eps = int(theta["n_steps"]), int(theta["memory_steps"]), float(theta["epsrel"])
    if n < 2 or not 1 <= k <= n or not math.isfinite(eps) or not 0 < eps < 1:
        raise ValueError("Invalid computational parameter tuple")
    if not math.isfinite(tend) or tend <= 0:
        raise ValueError("tend must be positive and finite")
    dt = tend/n
    return {"dt": dt, "tcut": k*dt, "epsrel": eps, "n_steps": n,
            "memory_steps": k, "uniform_memory": True}


def build_problem(physical):
    import oqupy as oq
    h, coupling, rho0 = system_arrays(physical['d'], physical['omega0'])
    evaluator = oq.PowerLawSD
    if physical['temperature'] == 0:
        from UniTEMPO_correlations import ZeroTemperaturePowerLaw
        evaluator = ZeroTemperaturePowerLaw
    correlations = evaluator(alpha=physical['alpha'] / 2.0, zeta=physical['s'],
                                 cutoff=physical['omega_c'], cutoff_type='exponential',
                                 temperature=physical['temperature'])
    return oq.System(h), oq.Bath(coupling, correlations), rho0


def guessed_parameters(physical, tend, tolerance):
    """Retain the exact OQuPy bath-based seed used by tempo_pilot_12.

    OQuPy is used only for this inexpensive initial estimate. Every trajectory
    is computed by UniformTEMPO.jl; its uniform process tensor chooses the bath
    memory internally, so the guessed dkmax is preserved as controller metadata
    but never imposed on the Julia backend.
    """
    import oqupy as oq
    import warnings
    _, bath, _ = build_problem(physical)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        guessed = oq.guess_tempo_parameters(bath=bath, start_time=0., end_time=tend,
                                            tolerance=tolerance)
    # The oscillator's coupling connects adjacent levels, spaced by omega0.
    dt = min(guessed.dt, 2*math.pi/(20*physical['omega0']))
    n = max(2, math.ceil(tend/dt))
    dt = tend/n
    tcut = tend if guessed.dkmax is None else min(tend, guessed.dkmax*guessed.dt)
    k = min(n, max(1, math.ceil(tcut/dt)))
    theta = {'n_steps': n, 'memory_steps': k, 'epsrel': float(f'{guessed.epsrel:.12g}')}
    return theta, {'method': 'oqupy.guess_tempo_parameters_seed_only', 'dt': guessed.dt,
                   'dkmax': guessed.dkmax, 'epsrel': guessed.epsrel,
                   'correlation_evaluator': 'exact_zero_temperature' if physical['temperature'] == 0 else 'oqupy_finite_temperature',
                   'tolerance': tolerance, 'aligned': parameters(theta, tend),
                   'backend_memory': 'UniformTEMPO auto_nc; legacy dkmax is not used'}


def julia_trial_command(physical, theta, tend, output, julia=None):
    """Build the immutable UniformTEMPO.jl command for one trajectory.

    `memory_steps` is passed only so the Julia kernel can record and validate
    the complete controller tuple. It is deliberately not mapped to `n_c`:
    UniformTEMPO's `auto_nc=true` provides the uniform infinite-process-tensor
    representation that removes the finite `tcut/dt` tensor-chain bottleneck.
    """
    p = parameters(theta, tend)
    executable = julia or os.environ.get('TEMPO_JULIA') or shutil.which('julia')
    if not executable:
        raise RuntimeError('Julia not found; set TEMPO_JULIA or put julia on PATH')
    values = (
        physical['d'], physical['alpha'], physical['s'], physical['omega0'],
        physical['omega_c'], physical['temperature'], p['n_steps'],
        p['memory_steps'], p['epsrel'], tend,
    )
    return [str(executable), '--startup-file=no', f'--project={HERE}',
            str(HERE/'UniTEMPO_trial.jl'), str(Path(output).resolve()),
            *(format(value, '.17g') if isinstance(value, float) else str(value)
              for value in values)]


def compute_trial(physical, theta, tend):
    """Run one direct UniformTEMPO.jl trial (convenience/test entry point)."""
    with tempfile.TemporaryDirectory() as folder:
        output = Path(folder)/'candidate.npz'
        subprocess.run(julia_trial_command(physical, theta, tend, output), check=True)
        with np.load(output, allow_pickle=False) as data:
            times = np.array(data['times'], dtype=float, copy=True)
            rho = np.array(data['rho'], dtype=complex, copy=True)
    check_trajectory(times, rho, physical['d'], tend, int(theta['n_steps']))
    return times, rho


def check_trajectory(times, rho, d, tend, n_steps):
    """Reject malformed solver output; convergence is assessed separately."""
    times, rho = np.asarray(times), np.asarray(rho)
    if (times.shape != (n_steps+1,) or rho.shape != (n_steps+1, d, d)
            or not np.all(np.isfinite(times)) or not np.all(np.isfinite(rho))
            or not np.allclose(times, np.linspace(0, tend, n_steps+1), atol=1e-9, rtol=1e-9)):
        raise ValueError('Solver trajectory has invalid shape, grid, or nonfinite values')


def compare_trajectories(times_a, rho_a, times_b, rho_b):
    """Full-interval comparison on the union grid, not just coarse sample points.

    Linear interpolation is a conservative extra resolution check. It is not a
    rigorous continuum error bound; the controller also imposes timescale guards.
    SVD trace norm retains non-Hermitian error rather than symmetrising it away.
    """
    if not (np.isclose(times_a[0], times_b[0], atol=1e-12, rtol=0)
            and np.isclose(times_a[-1], times_b[-1], atol=1e-10, rtol=1e-10)):
        raise ValueError("Trajectories must cover the same full interval")
    times = np.unique(np.concatenate((times_a, times_b)))
    d = rho_a.shape[1]
    def interpolate(source_times, states):
        result = np.empty((len(times), d, d), dtype=complex)
        for i in range(d):
            for j in range(d):
                v = states[:, i, j]
                result[:, i, j] = np.interp(times, source_times, v.real) + 1j*np.interp(times, source_times, v.imag)
        return result
    delta = interpolate(times_a, rho_a)-interpolate(times_b, rho_b)
    return float(np.max(np.sum(np.linalg.svd(delta, compute_uv=False), axis=1)/2))
