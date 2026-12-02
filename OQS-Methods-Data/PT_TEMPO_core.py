"""One numerical calculation, with no retries, parameter mutation or file I/O.

Physics matches TEMPO_data_HPC/Code/TEMPO_core.py: truncated harmonic
oscillator H=omega0*a.dag()*a, coupling a+a.dag(), initial ground state,
exponential power-law bath. Only the controller chooses computational settings.
"""
from __future__ import annotations

import math
import numpy as np


def system_arrays(d, omega0):
    a = np.diag(np.sqrt(np.arange(1, d, dtype=float)), 1).astype(complex)
    rho0 = np.zeros((d, d), dtype=complex)
    rho0[0, 0] = 1.0
    return omega0 * a.conj().T @ a, a + a.conj().T, rho0


def physical_parameters(row, omega0=1.0):
    d = int(row["system_d"])
    alpha, s, memory, beta = (float(row[k]) for k in
                              ("coupling_alpha", "spectral_s", "Memory", "beta"))
    if str(row["Type"]).upper() != "PT-TEMPO" or d < 2:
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
    return {"dt": dt, "tcut": k*dt, "epsrel": eps, "n_steps": n, "memory_steps": k}


def build_problem(physical):
    import oqupy as oq
    h, coupling, rho0 = system_arrays(physical['d'], physical['omega0'])
    evaluator = oq.PowerLawSD
    if physical['temperature'] == 0:
        from PT_TEMPO_correlations import ZeroTemperaturePowerLaw
        evaluator = ZeroTemperaturePowerLaw
    correlations = evaluator(alpha=physical['alpha'] / 2.0, zeta=physical['s'],
                                 cutoff=physical['omega_c'], cutoff_type='exponential',
                                 temperature=physical['temperature'])
    return oq.System(h), oq.Bath(coupling, correlations), rho0


def guessed_parameters(physical, tend, tolerance):
    """Actual OQuPy bath-based guess, aligned to the full simulation horizon."""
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
    return theta, {'method': 'oqupy.guess_tempo_parameters', 'dt': guessed.dt,
                   'dkmax': guessed.dkmax, 'epsrel': guessed.epsrel,
                   'correlation_evaluator': 'exact_zero_temperature' if physical['temperature'] == 0 else 'oqupy_finite_temperature',
                   'tolerance': tolerance, 'aligned': parameters(theta, tend)}


def compute_trial(physical, theta, tend):
    """The sole solver entry point. One direct TEMPO trajectory calculation.

    No candidate is normalised, clipped or silently repaired. progress_type is
    silent so exception paths cannot leave OQuPy's recurring progress timers alive.
    """
    import oqupy as oq
    p = parameters(theta, tend)
    system, bath, rho0 = build_problem(physical)
    tempo_parameters = oq.TempoParameters(dt=p["dt"], dkmax=p["memory_steps"],
                                           epsrel=p["epsrel"])
    # OQuPy floors (end-start)/dt. This sub-step numerical guard ensures exactly
    # N steps despite division rounding; the saved horizon is still N*dt=tend.
    dynamics = oq.tempo_compute(system=system, bath=bath, initial_state=rho0,
                               start_time=0.0, end_time=tend+p['dt']*1e-8,
                               parameters=tempo_parameters, unique=True,
                               progress_type='silent')
    times = np.asarray(dynamics.times, dtype=float)
    rho = np.asarray(dynamics.states, dtype=complex)
    check_trajectory(times, rho, physical["d"], tend, p["n_steps"])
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
