"""One-seed MesoHOPS wrapper for the project oscillator model."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import qutip as qt

from HOPS_core import (
    Deadline,
    HOPSInputs,
    HOPSProblem,
    NumericalControls,
    SystemDefinition,
    fit_bath,
)


def construct_system(system_d: int, omega0: float) -> dict[str, qt.Qobj]:
    """Construct the project-standard truncated oscillator system."""
    if isinstance(system_d, bool) or not isinstance(system_d, (int, np.integer)):
        raise TypeError("system_d must be an integer")
    if system_d < 2:
        raise ValueError("System dimension must be >= 2.")
    omega0 = float(omega0)
    if not np.isfinite(omega0) or omega0 <= 0:
        raise ValueError("omega0 must be finite and positive")

    annihilation = qt.destroy(int(system_d))
    return {
        "H_sys": omega0 * annihilation.dag() * annihilation,
        "System_coupling": annihilation + annihilation.dag(),
        "Initial_State": qt.fock_dm(int(system_d), 0),
    }


def _pure_state_from_density_matrix(rho0: qt.Qobj) -> np.ndarray:
    """Return the ket of a pure density matrix or reject a mixed state."""
    matrix = np.asarray(rho0.full(), dtype=complex)
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    if not np.isclose(eigenvalues[-1], 1.0, atol=1e-12) or np.any(
        eigenvalues[:-1] > 1e-12
    ):
        raise ValueError(
            "Initial_State is mixed; a one-wavefunction HOPS run requires a "
            "pure initial state or an additional initial-state ensemble."
        )
    return eigenvectors[:, -1]


def run_hops_single_seed(
    *,
    omega0: float,
    alpha: float,
    omega_c: float,
    temperature: float,
    spectral_s: float,
    system_d: int,
    seed: int,
    t_end: float,
    dt: float = 1e-2,
    hierarchy_depth: int = 1,
    bath_l2_tolerance: float = 1e-3,
    bath_max_tolerance: float = 1e-3,
    bath_max_nr: int = 20,
    walltime_seconds: float = 24 * 3600,
    verbose: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Run one normalized nonlinear HOPS realization.

    The physical inputs follow the same spectral-density convention as
    ``heom_final/HEOM_core.py``:

        J(w) = alpha*omega_c**(1-s)*w**s*exp(-w/omega_c).

    Returns
    -------
    times
        Dimensionless time axis with shape ``(steps + 1,)``.
    psi_one_seed
        Normalized stochastic system wavefunction with shape
        ``(steps + 1, system_d)``. This is one realization, not ``rho(t)``.
    """
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise TypeError("seed must be an integer")
    if hierarchy_depth < 1:
        raise ValueError("hierarchy_depth must be positive")
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be finite and positive")

    inputs = HOPSInputs(
        coupling_alpha=float(alpha),
        omega_cutoff=float(omega_c),
        omega0=float(omega0),
        temperature=float(temperature),
        system_dimension=int(system_d),
        spectral_number=float(spectral_s),
        t_end=float(t_end),
    )
    inputs.validate()

    qutip_system = construct_system(int(system_d), float(omega0))
    system = SystemDefinition(
        hamiltonian=np.asarray(qutip_system["H_sys"].full(), dtype=complex),
        coupling_operator=np.asarray(
            qutip_system["System_coupling"].full(), dtype=complex
        ),
        initial_state=_pure_state_from_density_matrix(
            qutip_system["Initial_State"]
        ),
    )

    controls = NumericalControls(
        bath_rel_l2_tol=float(bath_l2_tolerance),
        bath_rel_max_tol=float(bath_max_tolerance),
        bath_nr_max=int(bath_max_nr),
        walltime_seconds=float(walltime_seconds),
    )
    started = time.perf_counter()
    modes, bath_report, _ = fit_bath(inputs.as_physical_model(), controls)
    problem = HOPSProblem(
        inputs.as_physical_model(),
        controls,
        modes,
        Deadline(float(walltime_seconds)),
        system,
    )

    dt = problem.snap_dt(float(dt))
    steps, _ = problem.grid(dt)
    noise_tau = controls.noise_tau_factor * dt
    noise_tlen = float(t_end) + 2 * dt
    _, psi_one_seed = problem.run(
        int(hierarchy_depth),
        dt,
        int(seed),
        noise_tau,
        noise_tlen,
    )
    times = np.arange(steps + 1, dtype=float) * dt

    if verbose:
        elapsed = time.perf_counter() - started
        print(
            f"one-seed HOPS complete: seed={seed}, d={system_d}, "
            f"steps={steps}, dt={dt:g}, active_modes={len(modes)}, "
            f"Nr={bath_report['Nr']}, runtime={elapsed:.2f} s"
        )
    return times, np.asarray(psi_one_seed, dtype=complex)


__all__ = ["construct_system", "run_hops_single_seed"]
