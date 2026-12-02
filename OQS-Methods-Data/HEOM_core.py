#!/usr/bin/env python3
"""Run and save one HEOM trajectory from the parameter dataset.

Examples
--------
    python HEOM_wrapper.py 1400
    %run HEOM_wrapper.py 1400

By default, the dataset is read from the directory containing this file and
outputs are written below ``data`` in that same directory.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import sys
import threading
import time
import warnings
from datetime import datetime, timezone
from math import ceil, comb
from pathlib import Path
from typing import Any, Sequence, TypeAlias

import numpy as np
import pandas as pd
import qutip as qt
from qutip.core.environment import OhmicEnvironment
from qutip.solver.heom import BosonicBath, HEOMSolver


RunOutput: TypeAlias = tuple[np.ndarray, np.ndarray, dict[str, Any]]

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CSV_FILE = SCRIPT_DIR / "oqs_parameter_dataset.csv"
DEFAULT_DATA_ROOT = SCRIPT_DIR / "data"
REPORT_INTERVAL_SECONDS = 3600.0
MAX_DEPTH_LIMIT = int(os.environ.get("HEOM_MAX_DEPTH", "10"))
MEMORY_SAFETY_FACTOR = float(os.environ.get("HEOM_MEMORY_SAFETY_FACTOR", "1.25"))
PROCESS_MEMORY_LIMIT_GIB = float(
    os.environ.get("HEOM_PROCESS_MEMORY_LIMIT_GIB", "0")
)


def apply_process_memory_limit() -> None:
    """Apply the configured hard address-space limit on Unix systems."""
    if PROCESS_MEMORY_LIMIT_GIB <= 0.0:
        return
    import resource

    limit_bytes = int(PROCESS_MEMORY_LIMIT_GIB * 1024**3)
    _, hard_limit = resource.getrlimit(resource.RLIMIT_AS)
    if hard_limit != resource.RLIM_INFINITY:
        limit_bytes = min(limit_bytes, hard_limit)
    resource.setrlimit(resource.RLIMIT_AS, (limit_bytes, hard_limit))


def load_parameters(
    sample_id: int,
    csv_file: str | Path = DEFAULT_CSV_FILE,
    *,
    omega0: float = 1.0,
) -> tuple[str, dict[str, Any]]:
    """Load and validate one sample from the parameter dataset."""
    if isinstance(sample_id, bool) or not isinstance(sample_id, (int, np.integer)):
        raise TypeError("sample_id must be an integer.")

    omega0 = float(omega0)
    if not np.isfinite(omega0) or omega0 <= 0.0:
        raise ValueError("omega0 must be finite and positive.")

    csv_file = Path(csv_file)
    if not csv_file.is_file():
        raise FileNotFoundError(f"Parameter dataset not found: {csv_file}")

    frame = pd.read_csv(csv_file)
    required_columns = {
        "sample_id",
        "Type",
        "coupling_alpha",
        "spectral_s",
        "Memory",
        "beta",
        "system_d",
        "t_max",
    }
    missing = required_columns.difference(frame.columns)
    if missing:
        raise KeyError(f"CSV is missing required columns: {sorted(missing)}")

    rows = frame.loc[frame["sample_id"].eq(int(sample_id))]
    if rows.empty:
        raise KeyError(f"No row has sample_id={sample_id}.")
    if len(rows) > 1:
        raise ValueError(f"Multiple rows have sample_id={sample_id}.")

    row = rows.iloc[0]
    method = str(row["Type"]).strip().upper()
    d = int(row["system_d"])
    alpha = float(row["coupling_alpha"])
    beta = float(row["beta"])
    memory = float(row["Memory"])
    s = float(row["spectral_s"])

    if d < 2:
        raise ValueError(f"system_d must be at least 2, got {d}.")
    if not np.isfinite(alpha) or alpha < 0.0:
        raise ValueError(f"coupling_alpha must be finite and non-negative, got {alpha}.")
    if not np.isfinite(s) or s <= 0.0:
        raise ValueError(f"spectral_s must be finite and positive, got {s}.")
    if not np.isfinite(beta) or beta <= 0.0:
        raise ValueError(f"beta must be finite and positive, got {beta}.")
    if not np.isfinite(memory) or memory <= 0.0:
        raise ValueError(f"Memory must be finite and positive, got {memory}.")

    t_max = float(row["t_max"])
    if not np.isfinite(t_max) or t_max <= 0:
        raise ValueError("t_max must be finite and positive.")

    physical_parameters: dict[str, Any] = {
        "omega0": omega0,
        "coupling_alpha": alpha,
        "spectral_s": s,
        "system_d": d,
        "omega_c": float(omega0 / memory),
        "temperature": float(omega0 / beta),
        "t_max": t_max,
    }
    return method, physical_parameters


def spectral_density(omega: float, alpha: float, omega_c: float, s: float) -> float:
    """Power-law spectral density with exponential cutoff."""
    omega = float(omega)
    alpha = float(alpha)
    omega_c = float(omega_c)
    s = float(s)
    if omega < 0.0:
        raise ValueError("omega must be non-negative.")
    if alpha < 0.0:
        raise ValueError("alpha must be non-negative.")
    if omega_c <= 0.0:
        raise ValueError("omega_c must be positive.")
    if s <= 0.0:
        raise ValueError("s must be positive.")
    return float(
        alpha * omega_c ** (1.0 - s) * omega**s * np.exp(-omega / omega_c)
    )


def bose_occupation(omega: float, temperature: float) -> float:
    """Return the Bose occupation, including the zero-temperature limit."""
    omega = float(omega)
    temperature = float(temperature)
    if omega <= 0.0:
        raise ValueError("omega must be positive.")
    if temperature < 0.0:
        raise ValueError("temperature must be non-negative.")
    if temperature == 0.0 or omega / temperature > 700.0:
        return 0.0
    return float(1.0 / np.expm1(omega / temperature))


def _bath_rates(
    omega0: float,
    omega_c: float,
    temperature: float,
    alpha: float,
    s: float,
) -> tuple[float, float, float, float]:
    j0 = spectral_density(omega0, alpha, omega_c, s)
    n_thermal = bose_occupation(omega0, temperature)
    gamma_down = float(2.0 * np.pi * j0 * (n_thermal + 1.0))
    gamma_up = float(2.0 * np.pi * j0 * n_thermal)
    return j0, n_thermal, gamma_down, gamma_up


def _population_relaxation_gap(
    d: int,
    gamma_down: float,
    gamma_up: float,
) -> float:
    """Return the spectral gap of the finite birth-death generator."""
    if gamma_down < 0.0 or gamma_up < 0.0:
        raise ValueError("GKSL rates must be non-negative.")
    if gamma_down == 0.0 and gamma_up == 0.0:
        return 0.0

    generator = np.zeros((d, d), dtype=float)
    for n in range(d):
        if n >= 1:
            rate_down = gamma_down * n
            generator[n - 1, n] += rate_down
            generator[n, n] -= rate_down
        if n <= d - 2:
            rate_up = gamma_up * (n + 1)
            generator[n + 1, n] += rate_up
            generator[n, n] -= rate_up

    eigenvalues = np.linalg.eigvals(generator)
    decay_rates = -np.real(eigenvalues[np.real(eigenvalues) < -1.0e-12])
    return 0.0 if decay_rates.size == 0 else float(np.min(decay_rates))


def estimate_equilibration_time(
    d: int,
    omega0: float,
    omega_c: float,
    temperature: float,
    alpha: float,
    s: float,
    *,
    tolerance: float = 2.0,
) -> float:
    """Estimate when ``tolerance`` percent of the deviation remains."""
    if isinstance(d, bool) or not isinstance(d, (int, np.integer)) or d < 2:
        raise ValueError("d must be an integer greater than or equal to 2.")
    tolerance = float(tolerance)
    if not np.isfinite(tolerance) or not 0.0 < tolerance < 100.0:
        raise ValueError("tolerance must satisfy 0 < tolerance < 100 percent.")

    _, _, gamma_down, gamma_up = _bath_rates(
        omega0, omega_c, temperature, alpha, s
    )
    slow_rate = _population_relaxation_gap(d, gamma_down, gamma_up)
    if slow_rate <= 0.0:
        return float(np.inf)
    return float(np.log(100.0 / tolerance) / slow_rate)


def construct_system(system_d: int, omega0: float) -> dict[str, qt.Qobj]:
    if system_d < 2:
        raise ValueError("System dimension must be >= 2.")
    annihilation = qt.destroy(system_d)
    return {
        "H_sys": omega0 * annihilation.dag() * annihilation,
        "System_coupling": annihilation + annihilation.dag(),
        "Initial_State": qt.fock_dm(system_d, 0),
    }


def trajectories_converged(
    rho_t: np.ndarray,
    rho_prime_t: np.ndarray,
    *,
    tolerance: float = 1.0e-3,
    return_error: bool = False,
) -> bool | tuple[bool, float]:
    """Compare two trajectories using the maximum trace distance."""
    rho_t = np.asarray(rho_t, dtype=np.complex128)
    rho_prime_t = np.asarray(rho_prime_t, dtype=np.complex128)
    if rho_t.ndim != 3 or rho_prime_t.ndim != 3:
        raise ValueError("trajectories must have shape (n_times, d, d).")
    if rho_t.shape != rho_prime_t.shape:
        raise ValueError(
            f"The trajectories must have identical shapes; got {rho_t.shape} "
            f"and {rho_prime_t.shape}."
        )
    if rho_t.shape[1] != rho_t.shape[2]:
        raise ValueError("Each density matrix must be square.")
    tolerance = float(tolerance)
    if not np.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("tolerance must be finite and non-negative.")
    if not np.all(np.isfinite(rho_t)) or not np.all(np.isfinite(rho_prime_t)):
        raise ValueError("trajectories contain non-finite values.")

    maximum_trace_distance = 0.0
    for rho, rho_prime in zip(rho_t, rho_prime_t):
        difference = rho - rho_prime
        difference = 0.5 * (difference + difference.conj().T)
        distance = 0.5 * np.sum(np.abs(np.linalg.eigvalsh(difference)))
        maximum_trace_distance = max(maximum_trace_distance, float(distance))

    converged = maximum_trace_distance <= tolerance
    if return_error:
        return converged, maximum_trace_distance
    return converged


def converge_Nr_and_method(
    physical_parameters: dict[str, Any],
    *,
    methods: Sequence[str] = ("esprit", "espira-II", "espira-I", "prony"),
    relative_tolerance: float = 1.0e-3,
    successive_tolerance: float = 5.0e-3,
    maximum_tolerance: float = 5.0e-3,
    base_fit_n_times: int = 1001,
    validation_n_times: int = 2001,
    fit_correlation_times: float = 10.0,
    combine_exponents: bool = True,
    max_consecutive_total_failures: int = 8,
    verbose: bool = True,
) -> tuple[int, str]:
    """Converge the requested correlation order and approximation method."""
    supported_methods = {"prony", "esprit", "espira-I", "espira-II"}
    methods = tuple(methods)
    if not methods:
        raise ValueError("At least one approximation method must be supplied.")
    unsupported = set(methods) - supported_methods
    if unsupported:
        raise ValueError(f"Unsupported approximation methods: {sorted(unsupported)}.")

    tolerances = {
        "relative_tolerance": float(relative_tolerance),
        "successive_tolerance": float(successive_tolerance),
        "maximum_tolerance": float(maximum_tolerance),
    }
    for name, value in tolerances.items():
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be finite and positive.")
    if (
        isinstance(base_fit_n_times, bool)
        or not isinstance(base_fit_n_times, (int, np.integer))
        or base_fit_n_times < 20
    ):
        raise ValueError("base_fit_n_times must be an integer of at least 20.")
    if (
        isinstance(validation_n_times, bool)
        or not isinstance(validation_n_times, (int, np.integer))
        or validation_n_times < 20
    ):
        raise ValueError("validation_n_times must be an integer of at least 20.")

    omega0 = float(physical_parameters["omega0"])
    d = int(physical_parameters["system_d"])
    alpha = float(physical_parameters["coupling_alpha"])
    s = float(physical_parameters["spectral_s"])
    omega_c = float(physical_parameters["omega_c"])
    temperature = float(physical_parameters["temperature"])
    for name, value in {
        "omega0": omega0,
        "coupling_alpha": alpha,
        "spectral_s": s,
        "omega_c": omega_c,
        "temperature": temperature,
    }.items():
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be finite and positive; received {value}.")
    if d < 2:
        raise ValueError(f"system_d must be at least 2; received {d}.")

    tmax_value = float(physical_parameters["t_max"])
    if not np.isfinite(tmax_value) or tmax_value <= 0.0:
        raise ValueError("The estimated tmax is not finite and positive.")

    tau_correlation = max(1.0 / omega_c, 1.0 / (2.0 * np.pi * temperature))
    fit_tmax = min(
        tmax_value,
        max(fit_correlation_times * tau_correlation, 10.0 / max(omega_c, omega0)),
    )
    validation_dt = fit_tmax / int(validation_n_times)
    validation_times = (
        np.arange(int(validation_n_times), dtype=np.float64) + 0.5
    ) * validation_dt
    validation_times = np.concatenate(
        ([0.0], validation_times, [fit_tmax])
    ).astype(np.float64)

    # QuTiP uses J(w)=alpha_qt*w**s*wc**(1-s)*exp(-w/wc), so
    # alpha_qt=pi*alpha reproduces the model convention after QuTiP's 1/pi
    # correlation-function integral.
    environment = OhmicEnvironment(T=temperature, alpha=np.pi * alpha, wc=omega_c, s=s)
    exact_correlation = np.asarray(
        environment.correlation_function(validation_times), dtype=np.complex128
    )
    if not np.all(np.isfinite(exact_correlation)):
        raise RuntimeError("The exact correlation function contains NaNs or infinities.")

    integrate = getattr(np, "trapezoid", np.trapz)
    tiny = np.finfo(np.float64).tiny
    exact_l2 = np.sqrt(
        max(
            float(
                np.real(
                    integrate(np.abs(exact_correlation) ** 2, x=validation_times)
                )
            ),
            tiny,
        )
    )
    exact_maximum = max(float(np.max(np.abs(exact_correlation))), tiny)
    previous_by_method: dict[str, np.ndarray] = {}
    nr = 4
    consecutive_total_failures = 0

    while True:
        fit_n_times = max(int(base_fit_n_times), 12 * nr + 1)
        if fit_n_times % 2 == 0:
            fit_n_times += 1
        fit_times = np.linspace(0.0, fit_tmax, fit_n_times, dtype=np.float64)
        candidates: list[dict[str, Any]] = []
        successful_methods = 0
        if verbose:
            print(f"\nTesting Nr={nr}", flush=True)

        for approximation_method in methods:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    exponential_environment, _ = environment.approximate(
                        approximation_method,
                        tlist=fit_times,
                        separate=False,
                        Nr=nr,
                        combine=bool(combine_exponents),
                    )
                fitted = np.asarray(
                    exponential_environment.correlation_function(validation_times),
                    dtype=np.complex128,
                )
                if not np.all(np.isfinite(fitted)):
                    raise FloatingPointError("The fitted correlation is non-finite.")
                exponents = exponential_environment.exponents
                if not exponents:
                    raise RuntimeError("The fit returned no exponents.")
                decay_rates = np.asarray(
                    [complex(exponent.vk) for exponent in exponents],
                    dtype=np.complex128,
                )
                if not np.all(np.isfinite(decay_rates)):
                    raise FloatingPointError("The fitted decay rates are non-finite.")
                if np.any(np.real(decay_rates) < -1.0e-12):
                    raise FloatingPointError(
                        "The fit contains exponentially growing correlation terms."
                    )

                difference = fitted - exact_correlation
                relative_error = np.sqrt(
                    max(
                        float(
                            np.real(
                                integrate(np.abs(difference) ** 2, x=validation_times)
                            )
                        ),
                        0.0,
                    )
                ) / exact_l2
                maximum_error = float(np.max(np.abs(difference))) / exact_maximum
                previous = previous_by_method.get(approximation_method)
                if previous is None:
                    successive_error = np.inf
                else:
                    fitted_l2 = np.sqrt(
                        max(
                            float(
                                np.real(
                                    integrate(np.abs(fitted) ** 2, x=validation_times)
                                )
                            ),
                            tiny,
                        )
                    )
                    successive_error = np.sqrt(
                        max(
                            float(
                                np.real(
                                    integrate(
                                        np.abs(fitted - previous) ** 2,
                                        x=validation_times,
                                    )
                                )
                            ),
                            0.0,
                        )
                    ) / fitted_l2

                candidate = {
                    "Nr": nr,
                    "method": approximation_method,
                    "n_exponents": len(exponents),
                    "relative_error": float(relative_error),
                    "maximum_error": float(maximum_error),
                    "successive_error": float(successive_error),
                    "converged": bool(
                        previous is not None
                        and relative_error <= tolerances["relative_tolerance"]
                        and maximum_error <= tolerances["maximum_tolerance"]
                        and successive_error <= tolerances["successive_tolerance"]
                    ),
                }
                candidates.append(candidate)
                successful_methods += 1
                previous_by_method[approximation_method] = fitted
                if verbose:
                    print(
                        f"  {approximation_method:9s} | K={len(exponents):3d} | "
                        f"L2={relative_error:.3e} | Linf={maximum_error:.3e} | "
                        f"successive={successive_error:.3e}",
                        flush=True,
                    )
            except Exception as exception:
                if verbose:
                    print(
                        f"  {approximation_method:9s} | failed: "
                        f"{type(exception).__name__}: {exception}",
                        flush=True,
                    )

        consecutive_total_failures = (
            consecutive_total_failures + 1 if successful_methods == 0 else 0
        )
        if consecutive_total_failures >= max_consecutive_total_failures:
            raise RuntimeError(
                "Every approximation method failed for "
                f"{max_consecutive_total_failures} consecutive Nr values."
            )

        converged_candidates = [item for item in candidates if item["converged"]]
        if converged_candidates:
            selected = min(
                converged_candidates,
                key=lambda item: (
                    item["n_exponents"],
                    item["relative_error"],
                    item["maximum_error"],
                    item["successive_error"],
                ),
            )
            if verbose:
                print(
                    "\nConverged correlation approximation:"
                    f"\n  Nr = {selected['Nr']}"
                    f"\n  method = {selected['method']}"
                    f"\n  final exponent count = {selected['n_exponents']}"
                    f"\n  relative L2 error = {selected['relative_error']:.3e}"
                    f"\n  maximum error = {selected['maximum_error']:.3e}"
                    f"\n  successive error = {selected['successive_error']:.3e}",
                    flush=True,
                )
            return int(selected["Nr"]), str(selected["method"])
        nr += 1


def estimate_heom_memory_gib(
    n_exponents: int,
    max_depth: int,
    system_d: int,
    *,
    safety_factor: float = MEMORY_SAFETY_FACTOR,
) -> float:
    """Conservatively estimate peak memory for one QuTiP HEOM solve.

    This accounts for the hierarchy state, sparse hierarchy RHS, solver work
    vectors, temporary sparse-matrix copies, and a fixed process allowance.
    It is an admission estimate rather than an exact profiler measurement.
    """
    for name, value, minimum in (
        ("n_exponents", n_exponents, 1),
        ("max_depth", max_depth, 1),
        ("system_d", system_d, 2),
    ):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise TypeError(f"{name} must be an integer.")
        if int(value) < minimum:
            raise ValueError(f"{name} must be at least {minimum}.")
    safety_factor = float(safety_factor)
    if not np.isfinite(safety_factor) or safety_factor < 1.0:
        raise ValueError("safety_factor must be finite and at least 1.0.")

    n_exponents = int(n_exponents)
    max_depth = int(max_depth)
    system_d = int(system_d)
    n_ados = comb(n_exponents + max_depth, max_depth)
    n_hierarchy_edges = n_exponents * comb(
        n_exponents + max_depth - 1,
        max_depth - 1,
    )

    coupling_block_nnz = 4 * system_d * (system_d - 1)
    diagonal_block_nnz = 2 * system_d * system_d
    rhs_nnz_upper = (
        n_ados * diagonal_block_nnz
        + 2 * n_hierarchy_edges * coupling_block_nnz
    )

    # complex128 value plus a conservative 64-bit sparse index.
    sparse_rhs_bytes = (
        rhs_nnz_upper * 24 + (n_ados * system_d * system_d + 1) * 8
    )
    hierarchy_state_bytes = n_ados * system_d * system_d * 16
    estimated_bytes = (
        3.0 * sparse_rhs_bytes
        + 12.0 * hierarchy_state_bytes
        + 512.0 * 1024**2
    )
    return float(safety_factor * estimated_bytes / 1024**3)


def _fit_exponential_environment(
    physical_parameters: dict[str, Any],
    nr: int,
    approximation_method: str,
    *,
    tmax: float,
    fit_n_times: int = 1001,
    fit_correlation_times: float = 10.0,
    combine_exponents: bool = True,
) -> tuple[Any, float, int]:
    """Build the converged exponential bath used by estimation and solving."""
    omega0 = float(physical_parameters["omega0"])
    omega_c = float(physical_parameters["omega_c"])
    temperature = float(physical_parameters["temperature"])
    alpha = float(physical_parameters["coupling_alpha"])
    spectral_s = float(physical_parameters["spectral_s"])
    tau_correlation = max(1.0 / omega_c, 1.0 / (2.0 * np.pi * temperature))
    fit_tmax = min(
        float(tmax),
        max(
            float(fit_correlation_times) * tau_correlation,
            10.0 / max(omega_c, omega0),
        ),
    )
    actual_fit_n_times = max(int(fit_n_times), 12 * int(nr) + 1)
    if actual_fit_n_times % 2 == 0:
        actual_fit_n_times += 1
    fit_times = np.linspace(
        0.0, fit_tmax, actual_fit_n_times, dtype=np.float64
    )
    environment = OhmicEnvironment(
        T=temperature,
        alpha=np.pi * alpha,
        wc=omega_c,
        s=spectral_s,
    )
    exponential_environment, _ = environment.approximate(
        approximation_method,
        tlist=fit_times,
        separate=False,
        Nr=int(nr),
        combine=bool(combine_exponents),
    )
    return exponential_environment, float(fit_tmax), actual_fit_n_times


def estimate_sample_memory_gib(
    sample_id: int,
    csv_file: str | Path = DEFAULT_CSV_FILE,
    *,
    max_depth: int = MAX_DEPTH_LIMIT,
) -> tuple[float, dict[str, Any]]:
    """Fit one sample's bath and estimate its max-depth memory requirement."""
    method, physical_parameters = load_parameters(sample_id, csv_file)
    if method != "HEOM":
        raise ValueError(f"Sample {sample_id} is assigned to {method!r}, not 'HEOM'.")

    nr, approximation_method = converge_Nr_and_method(
        physical_parameters,
        relative_tolerance=1.0e-2,
        successive_tolerance=5.0e-3,
        maximum_tolerance=5.0e-2,
        verbose=False,
    )
    d = int(physical_parameters["system_d"])
    tmax = float(physical_parameters["t_max"])
    exponential_environment, _, _ = _fit_exponential_environment(
        physical_parameters,
        nr,
        approximation_method,
        tmax=tmax,
    )
    n_exponents = len(exponential_environment.exponents)
    memory_gib = estimate_heom_memory_gib(n_exponents, int(max_depth), d)
    return memory_gib, {
        "Nr": int(nr),
        "approximation_method": str(approximation_method),
        "n_exponents": int(n_exponents),
        "max_depth": int(max_depth),
        "system_d": d,
    }


def HEOM_run(
    sample_id: int,
    csv_file: str | Path = DEFAULT_CSV_FILE,
    *,
    omega0: float = 1.0,
    n_times: int = 1001,
    tmax: float | None = None,
    equilibrium_tolerance: float = 2.0,
    fit_n_times: int = 1001,
    fit_correlation_times: float = 10.0,
    combine_exponents: bool = True,
    max_ados: int | None = None,
    solver_options: dict[str, Any] | None = None,
    Nr_relative_tolerance: float = 1.0e-2,
    Nr_successive_tolerance: float = 5.0e-3,
    Nr_maximum_tolerance: float = 5.0e-2,
    Nr_verbose: bool = True,
    max_depth_verbose: bool = True,
) -> RunOutput:
    """Run one HEOM sample with automatic Nr and hierarchy-depth convergence."""
    if isinstance(n_times, bool) or not isinstance(n_times, (int, np.integer)) or n_times < 2:
        raise ValueError("n_times must be an integer greater than 1.")
    if (
        isinstance(fit_n_times, bool)
        or not isinstance(fit_n_times, (int, np.integer))
        or fit_n_times < 20
    ):
        raise ValueError("fit_n_times must be an integer of at least 20.")

    initial_max_depth = 3
    max_depth_tolerance = 1.0e-2
    max_depth_limit = MAX_DEPTH_LIMIT
    n_times = int(n_times)
    fit_n_times = int(fit_n_times)
    if max_ados is not None:
        if isinstance(max_ados, bool) or not isinstance(max_ados, (int, np.integer)) or max_ados < 1:
            raise ValueError("max_ados must be a positive integer or None.")
        max_ados = int(max_ados)

    method, physical_parameters = load_parameters(sample_id, csv_file, omega0=omega0)
    if method != "HEOM":
        raise ValueError(f"Sample {sample_id} is assigned to {method!r}, not 'HEOM'.")
    start_time = time.perf_counter()

    nr, approximation_method = converge_Nr_and_method(
        physical_parameters,
        methods=("esprit", "espira-II", "espira-I", "prony"),
        relative_tolerance=Nr_relative_tolerance,
        successive_tolerance=Nr_successive_tolerance,
        maximum_tolerance=Nr_maximum_tolerance,
        base_fit_n_times=fit_n_times,
        fit_correlation_times=fit_correlation_times,
        combine_exponents=combine_exponents,
        verbose=Nr_verbose,
    )

    d = int(physical_parameters["system_d"])
    omega0_value = float(physical_parameters["omega0"])
    omega_c = float(physical_parameters["omega_c"])
    temperature = float(physical_parameters["temperature"])
    alpha = float(physical_parameters["coupling_alpha"])
    s = float(physical_parameters["spectral_s"])
    system = construct_system(d, omega0_value)

    if tmax is None:
        tmax_value = float(physical_parameters["t_max"])
    else:
        tmax_value = float(tmax)
    if not np.isfinite(tmax_value) or tmax_value <= 0.0:
        raise ValueError(
            "tmax must be finite and positive. Provide tmax explicitly when "
            "the automatic estimate is not finite."
        )

    times = np.linspace(0.0, tmax_value, n_times, dtype=np.float64)
    exponential_environment, fit_tmax, actual_fit_n_times = (
        _fit_exponential_environment(
            physical_parameters,
            nr,
            approximation_method,
            tmax=tmax_value,
            fit_n_times=fit_n_times,
            fit_correlation_times=fit_correlation_times,
            combine_exponents=combine_exponents,
        )
    )
    n_exponents = len(exponential_environment.exponents)
    bath = BosonicBath.from_environment(
        exponential_environment, system["System_coupling"]
    )

    options = {"store_states": True, "store_ados": False}
    if solver_options is not None:
        options.update(solver_options)
    options["store_states"] = True
    options["store_ados"] = False
    expected_shape = (n_times, d, d)

    def run_at_depth(depth: int) -> tuple[np.ndarray, np.ndarray, int]:
        estimated_n_ados = comb(n_exponents + depth, depth)
        if max_ados is not None and estimated_n_ados > max_ados:
            raise RuntimeError(
                f"Depth {depth} needs about {estimated_n_ados:,} ADOs, "
                f"exceeding max_ados={max_ados:,}."
            )
        solver = HEOMSolver(
            system["H_sys"], bath, max_depth=depth, options=options
        )
        result = solver.run(system["Initial_State"], times, e_ops=None)
        result_times = np.asarray(result.times, dtype=np.float64)
        rho_t = np.asarray(
            [state.full() for state in result.states], dtype=np.complex128
        )
        if result_times.shape != times.shape or not np.allclose(
            result_times, times, rtol=0.0, atol=0.0
        ):
            raise RuntimeError(
                f"HEOM returned an unexpected time grid at max_depth={depth}."
            )
        if rho_t.shape != expected_shape:
            raise RuntimeError(
                f"Unexpected trajectory shape {rho_t.shape} at max_depth={depth}; "
                f"expected {expected_shape}."
            )
        if not np.all(np.isfinite(rho_t)):
            raise RuntimeError(f"HEOM returned non-finite states at max_depth={depth}.")
        return result_times, rho_t, estimated_n_ados

    current_depth = initial_max_depth
    _, current_rho_t, _ = run_at_depth(current_depth)
    convergence_history: list[dict[str, Any]] = []
    number_of_heom_runs = 1
    while True:
        trial_depth = current_depth + 1
        if trial_depth > max_depth_limit:
            last_error = (
                convergence_history[-1]["maximum_trace_distance"]
                if convergence_history
                else float("nan")
            )
            raise RuntimeError(
                "Max-depth convergence was not reached through "
                f"max_depth_limit={max_depth_limit}. Last error: {last_error:.6e}."
            )
        trial_times, trial_rho_t, trial_n_ados = run_at_depth(trial_depth)
        number_of_heom_runs += 1
        converged, maximum_trace_distance = trajectories_converged(
            current_rho_t,
            trial_rho_t,
            tolerance=max_depth_tolerance,
            return_error=True,
        )
        convergence_history.append(
            {
                "lower_depth": current_depth,
                "higher_depth": trial_depth,
                "maximum_trace_distance": float(maximum_trace_distance),
                "converged": bool(converged),
            }
        )
        if max_depth_verbose:
            status = "converged" if converged else "not converged"
            print(
                f"HEOM max_depth {current_depth} -> {trial_depth}: "
                f"max trace distance = {maximum_trace_distance:.6e} ({status})",
                flush=True,
            )
        if converged:
            result_times = trial_times
            rho_s_t = trial_rho_t
            converged_max_depth = trial_depth
            estimated_n_ados = trial_n_ados
            break
        current_depth = trial_depth
        current_rho_t = trial_rho_t

    runtime = time.perf_counter() - start_time
    details: dict[str, Any] = {
        "sample_id": int(sample_id),
        "method": "HEOM",
        "physical_parameters": physical_parameters,
        "solver_parameters": {
            "Nr": int(nr),
            "n_exponents": int(n_exponents),
            "initial_max_depth": int(initial_max_depth),
            "max_depth": int(converged_max_depth),
            "estimated_n_ados": int(estimated_n_ados),
            "estimated_memory_gib": float(
                estimate_heom_memory_gib(n_exponents, converged_max_depth, d)
            ),
            "memory_safety_factor": float(MEMORY_SAFETY_FACTOR),
            "approximation_method": str(approximation_method),
            "integrator_options": {
                str(key): value
                for key, value in options.items()
                if key not in {"store_states", "store_ados"}
            },
            "n_times": int(n_times),
            "tmax": float(tmax_value),
            "max_depth_tolerance": float(max_depth_tolerance),
            "max_depth_limit": int(max_depth_limit),
            "number_of_heom_runs": int(number_of_heom_runs),
            "max_depth_convergence_error": float(
                convergence_history[-1]["maximum_trace_distance"]
            ),
            "max_depth_convergence_history": convergence_history,
            "qutip_version": str(qt.__version__),
            "numpy_version": str(np.__version__),
        },
        "runtime": float(runtime),
    }
    return result_times, rho_s_t, details


def _write_json_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.stem}.{os.getpid()}.tmp.json")
    try:
        temporary.write_text(
            json.dumps(data, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


class RunStatusReporter:
    """Write compact hourly heartbeats and terminal failure states."""

    def __init__(
        self,
        sample_id: int,
        report_path: Path,
        *,
        interval_seconds: float = REPORT_INTERVAL_SECONDS,
    ) -> None:
        if interval_seconds <= 0.0:
            raise ValueError("interval_seconds must be positive.")
        self.sample_id = int(sample_id)
        self.report_path = Path(report_path)
        self.interval_seconds = float(interval_seconds)
        self.started_at_utc = datetime.now(timezone.utc)
        self.started_at_monotonic = time.monotonic()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._write_lock = threading.Lock()

    def start(self) -> None:
        # A new attempt must not inherit a stale status from an earlier run.
        self.report_path.unlink(missing_ok=True)
        self._thread = threading.Thread(
            target=self._heartbeat_loop,
            name=f"heom-status-{self.sample_id}",
            daemon=True,
        )
        self._thread.start()

    def elapsed_seconds(self) -> float:
        return max(0.0, time.monotonic() - self.started_at_monotonic)

    def _heartbeat_loop(self) -> None:
        while not self._stop_event.wait(self.interval_seconds):
            elapsed_hours = self.elapsed_seconds() / 3600.0
            self.write_status(f"running for {elapsed_hours:.2f} hours")

    def write_status(self, status: str) -> None:
        report = {
            "hostname": socket.gethostname(),
            "pid": os.getpid(),
            "sample_id": self.sample_id,
            "started_at_utc": self.started_at_utc.isoformat(timespec="seconds"),
            "status": status,
        }
        with self._write_lock:
            _write_json_atomic(self.report_path, report)

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join()

    def record_success(self) -> None:
        self.stop()
        elapsed_seconds = self.elapsed_seconds()
        if elapsed_seconds >= self.interval_seconds:
            self.write_status(
                "success with elapsed time "
                f"{elapsed_seconds / 3600.0:.2f} hours"
            )
        else:
            # Usually absent already; this also handles a near-boundary race.
            self.report_path.unlink(missing_ok=True)

    def record_failure(self, exception: BaseException) -> None:
        self.stop()
        elapsed_hours = self.elapsed_seconds() / 3600.0
        reason = " ".join(str(exception).split())
        if len(reason) > 500:
            reason = reason[:497] + "..."
        if isinstance(exception, MemoryError):
            status = f"skipped due to huge memory after {elapsed_hours:.2f} hours"
        else:
            status = (
                f"failed due to {type(exception).__name__}: {reason} "
                f"after {elapsed_hours:.2f} hours"
            )
        self.write_status(status)

    def record_cancellation(self, signal_name: str) -> None:
        self.stop()
        elapsed_hours = self.elapsed_seconds() / 3600.0
        self.write_status(
            f"cancelled after {elapsed_hours:.2f} hours "
            f"(received {signal_name}; possible walltime)"
        )


def save_trajectory(
    sample_id: int,
    times: np.ndarray,
    rho_s_t: np.ndarray,
    details: dict[str, Any],
    trajectory_dir: Path,
) -> Path:
    """Atomically save the trajectory and run metadata."""
    trajectory_dir.mkdir(parents=True, exist_ok=True)
    output_path = trajectory_dir / f"{int(sample_id)}.npz"
    temporary = trajectory_dir / f".{int(sample_id)}.{os.getpid()}.tmp.npz"

    convergence_parameters = {
        key: value for key, value in details["solver_parameters"].items()
        if key != "tmax"
    }

    try:
        np.savez_compressed(
            temporary,
            id=np.asarray(int(sample_id), dtype=np.int64),
            method=np.asarray("HEOM", dtype=np.str_),
            times=np.asarray(times, dtype=np.float64),
            rho=np.asarray(rho_s_t, dtype=np.complex128),
            physical_parameters=np.asarray(json.dumps({
                "alpha": details["physical_parameters"]["coupling_alpha"],
                "d": details["physical_parameters"]["system_d"],
                "omega0": details["physical_parameters"]["omega0"],
                "omega_c": details["physical_parameters"]["omega_c"],
                "T": details["physical_parameters"]["temperature"],
                "s": details["physical_parameters"]["spectral_s"],
                "t_max": details["solver_parameters"]["tmax"],
            }, sort_keys=True)),
            convergence_parameters=np.asarray(
                json.dumps(convergence_parameters, sort_keys=True)
            ),
            runtime=np.asarray(details["runtime"], dtype=np.float64),
        )
        os.replace(temporary, output_path)
    finally:
        if temporary.exists():
            temporary.unlink()

    return output_path


def run_and_save(
    sample_id: int,
    *,
    csv_file: str | Path = DEFAULT_CSV_FILE,
    data_root: str | Path = DEFAULT_DATA_ROOT,
) -> Path:
    """Run one sample, save its trajectory, and report only when needed."""
    sample_id = int(sample_id)
    data_root = Path(data_root)
    report_path = data_root / "reports" / str(sample_id) / f"{sample_id}.json"
    trajectory_dir = data_root / "trajectories"
    reporter = RunStatusReporter(sample_id, report_path)
    reporter.start()

    previous_signal_handlers: dict[int, Any] = {}

    def handle_cancellation(signum: int, _frame: Any) -> None:
        signal_name = signal.Signals(signum).name
        reporter.record_cancellation(signal_name)
        raise SystemExit(128 + signum)

    for signum in (signal.SIGINT, signal.SIGTERM):
        previous_signal_handlers[signum] = signal.getsignal(signum)
        signal.signal(signum, handle_cancellation)

    try:
        times, rho_s_t, details = HEOM_run(sample_id, csv_file=csv_file)
        output_path = save_trajectory(sample_id, times, rho_s_t, details, trajectory_dir)
    except Exception as exception:
        reporter.record_failure(exception)
        raise
    finally:
        for signum, previous_handler in previous_signal_handlers.items():
            signal.signal(signum, previous_handler)

    reporter.record_success()
    print(f"Saved trajectory: {output_path}", flush=True)
    return output_path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("sample_id", nargs="?", type=int, help="sample_id to run")
    action.add_argument(
        "--estimate-memory",
        metavar="SAMPLE_ID",
        type=int,
        help="fit the bath and print a memory estimate without solving",
    )
    parser.add_argument(
        "--csv-file",
        type=Path,
        default=Path(os.environ.get("DESIGN_FILE", DEFAULT_CSV_FILE)),
        help="parameter dataset (default: next to this script)",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(os.environ.get("DATA_ROOT", DEFAULT_DATA_ROOT)),
        help="output root containing reports and trajectories",
    )
    parser.add_argument(
        "--memory-depth",
        type=int,
        default=MAX_DEPTH_LIMIT,
        help=f"hierarchy depth used for estimation (default: {MAX_DEPTH_LIMIT})",
    )
    parser.add_argument(
        "--memory-unit",
        choices=("gib", "mib"),
        default="gib",
        help="unit printed by --estimate-memory (default: gib)",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    if args.memory_depth < 1:
        raise ValueError("--memory-depth must be positive.")
    if args.estimate_memory is not None:
        memory_gib, _ = estimate_sample_memory_gib(
            args.estimate_memory,
            csv_file=args.csv_file,
            max_depth=args.memory_depth,
        )
        if args.memory_unit == "mib":
            print(ceil(memory_gib * 1024.0))
        else:
            print(f"{memory_gib:.6f}")
        return

    apply_process_memory_limit()
    try:
        run_and_save(
            args.sample_id,
            csv_file=args.csv_file,
            data_root=args.data_root,
        )
    except Exception as exception:
        print(
            f"HEOM sample {args.sample_id} failed: "
            f"{type(exception).__name__}: {exception}",
            file=sys.stderr,
            flush=True,
        )
        raise


if __name__ == "__main__":
    main()
