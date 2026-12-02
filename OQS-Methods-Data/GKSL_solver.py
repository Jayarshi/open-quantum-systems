"""GKSL solver for a finite harmonic ladder coupled to a bosonic bath.

The finite-dimensional system is

    a    = qutip.destroy(d)
    Hsys = omega0 * a.dag() * a
    S    = a + a.dag()

For this model, the secular decomposition is known analytically:

    S_{+omega0} = a       (downward/emission channel)
    S_{-omega0} = a.dag() (upward/absorption channel)

The bath spectral density is

    J(omega) = alpha * omegaC**(1-s) * omega**s * exp(-omega/omegaC)

with hbar = k_B = 1.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import qutip as qt

__all__ = [
    "GKSL_wrapper",
    "estimate_equilibration_time",
    "spectral_density",
    "bose_occupation",
]


def spectral_density(
    omega: float,
    alpha: float,
    omegaC: float,
    s: float,
) -> float:
    """Return the power-law spectral density J(omega) for omega >= 0."""
    omega = float(omega)
    alpha = float(alpha)
    omegaC = float(omegaC)
    s = float(s)

    if omega < 0.0:
        raise ValueError("spectral_density expects omega >= 0.")
    if alpha < 0.0:
        raise ValueError("alpha must be non-negative.")
    if omegaC <= 0.0:
        raise ValueError("omegaC must be positive.")
    if s <= 0.0:
        raise ValueError("s must be positive.")

    return float(
        alpha
        * omegaC ** (1.0 - s)
        * omega**s
        * np.exp(-omega / omegaC)
    )


def bose_occupation(omega: float, Temperature: float) -> float:
    """Return n_B(omega) stably, including the zero-temperature limit."""
    omega = float(omega)
    Temperature = float(Temperature)

    if omega <= 0.0:
        raise ValueError("bose_occupation expects omega > 0.")
    if Temperature < 0.0:
        raise ValueError("Temperature must be non-negative.")
    if Temperature == 0.0:
        return 0.0

    x = omega / Temperature
    if x > 700.0:
        return 0.0
    return float(1.0 / np.expm1(x))


def _bath_rates(
    omega0: float,
    omegaC: float,
    Temperature: float,
    alpha: float,
    s: float,
) -> tuple[float, float, float, float]:
    """Return J(omega0), n_B(omega0), gamma_down, and gamma_up."""
    J0 = spectral_density(omega0, alpha=alpha, omegaC=omegaC, s=s)
    n_thermal = bose_occupation(omega0, Temperature)
    gamma_down = float(2.0 * np.pi * J0 * (n_thermal + 1.0))
    gamma_up = float(2.0 * np.pi * J0 * n_thermal)
    return J0, n_thermal, gamma_down, gamma_up


def _population_relaxation_gap(
    d: int,
    gamma_down: float,
    gamma_up: float,
) -> float:
    """Return the exact population-generator spectral gap for finite d.

    The diagonal populations form a finite birth-death process.  Computing its
    d x d generator is much cheaper than diagonalizing the full d^2 x d^2
    Liouvillian and is exact for an energy-diagonal initial state.
    """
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
    decay_rates = -np.real(eigenvalues[np.real(eigenvalues) < -1e-12])

    if decay_rates.size == 0:
        return 0.0
    return float(np.min(decay_rates))


def estimate_equilibration_time(
    d: int,
    omega0: float,
    omegaC: float,
    Temperature: float,
    alpha: float,
    s: float,
    tolerance: float = 2.0,
    include_initial_coherences: bool = False,
) -> float:
    """Estimate the time at which only ``tolerance`` percent remains.

    Parameters
    ----------
    tolerance
        Percentage of the initial deviation from equilibrium that may remain.
        For example, ``tolerance=5`` means 5 percent remains, while
        ``tolerance=1`` means 1 percent remains.
    include_initial_coherences
        False uses the exact spectral gap of the finite population generator.
        This is exact for the wrapper's default ground state and for any state
        diagonal in the energy basis.  True uses a conservative coherence-decay
        estimate for a general initial state.

    Returns
    -------
    float
        Estimated equilibration time. ``np.inf`` is returned if alpha=0 and
        the bath therefore cannot relax the system.
    """
    if not isinstance(d, (int, np.integer)) or isinstance(d, bool) or d < 2:
        raise ValueError("d must be an integer greater than or equal to 2.")

    tolerance = float(tolerance)
    if not np.isfinite(tolerance) or not 0.0 < tolerance < 100.0:
        raise ValueError("tolerance must satisfy 0 < tolerance < 100 percent.")

    _, _, gamma_down, gamma_up = _bath_rates(
        omega0=float(omega0),
        omegaC=float(omegaC),
        Temperature=float(Temperature),
        alpha=float(alpha),
        s=float(s),
    )

    if include_initial_coherences:
        if d == 2:
            # Exact TLS coherence decay rate.
            slow_rate = 0.5 * (gamma_down + gamma_up)
        else:
            # Conservative harmonic-ladder coherence rate.  Finite truncation
            # generally makes relaxation faster, not slower, than this limit.
            slow_rate = 0.5 * (gamma_down - gamma_up)
    else:
        slow_rate = _population_relaxation_gap(
            d=int(d),
            gamma_down=gamma_down,
            gamma_up=gamma_up,
        )

    if slow_rate <= 0.0:
        return float(np.inf)

    return float(np.log(100.0 / tolerance) / slow_rate)


def _validate_inputs(
    d: int,
    omega0: float,
    omegaC: float,
    tmax: float | None,
    Temperature: float,
    alpha: float,
    s: float,
    n_times: int,
) -> tuple[int, float, float, float | None, float, float, float, int]:
    """Validate and normalize scalar inputs."""
    if not isinstance(d, (int, np.integer)) or isinstance(d, bool) or d < 2:
        raise ValueError("d must be an integer greater than or equal to 2.")
    if (
        not isinstance(n_times, (int, np.integer))
        or isinstance(n_times, bool)
        or n_times < 2
    ):
        raise ValueError("n_times must be an integer greater than or equal to 2.")

    omega0 = float(omega0)
    omegaC = float(omegaC)
    Temperature = float(Temperature)
    alpha = float(alpha)
    s = float(s)

    if tmax is not None:
        tmax = float(tmax)

    if not np.isfinite(omega0) or omega0 <= 0.0:
        raise ValueError("omega0 must be finite and positive.")
    if not np.isfinite(omegaC) or omegaC <= 0.0:
        raise ValueError("omegaC must be finite and positive.")
    if tmax is not None and (not np.isfinite(tmax) or tmax <= 0.0):
        raise ValueError("tmax must be None or a finite positive number.")
    if not np.isfinite(Temperature) or Temperature < 0.0:
        raise ValueError("Temperature must be finite and non-negative.")
    if not np.isfinite(alpha) or alpha < 0.0:
        raise ValueError("alpha must be finite and non-negative.")
    if not np.isfinite(s) or s <= 0.0:
        raise ValueError("s must be finite and positive.")

    return (
        int(d),
        omega0,
        omegaC,
        tmax,
        Temperature,
        alpha,
        s,
        int(n_times),
    )


def _validate_density_matrix(
    rho0: qt.Qobj,
    Hsys: qt.Qobj,
    trace_tol: float = 1e-10,
    herm_tol: float = 1e-10,
    positivity_tol: float = 1e-10,
) -> tuple[qt.Qobj, dict[str, Any]]:
    """Validate an initial ket or density operator."""
    if not isinstance(rho0, qt.Qobj):
        raise TypeError("rho0 must be a qutip.Qobj ket or density operator.")

    if rho0.isket:
        rho0 = qt.ket2dm(rho0)
    if not rho0.isoper:
        raise ValueError("rho0 must be a ket or square density operator.")
    if rho0.shape != Hsys.shape or rho0.dims != Hsys.dims:
        raise ValueError("rho0 and Hsys must have the same shape and QuTiP dims.")

    hermiticity_error = float((rho0 - rho0.dag()).norm())
    if hermiticity_error > herm_tol:
        raise ValueError(
            "rho0 is not Hermitian: "
            f"||rho0-rho0.dag()|| = {hermiticity_error:.3e}."
        )

    trace_value = complex(rho0.tr())
    trace_error = float(abs(trace_value - 1.0))
    if trace_error > trace_tol:
        raise ValueError(f"Tr(rho0) must equal one; current trace is {trace_value}.")

    eigenvalues = np.linalg.eigvalsh(rho0.full())
    minimum_eigenvalue = float(np.min(eigenvalues).real)
    if minimum_eigenvalue < -positivity_tol:
        raise ValueError(
            "rho0 is not positive semidefinite; "
            f"minimum eigenvalue is {minimum_eigenvalue:.3e}."
        )

    diagnostics: dict[str, Any] = {
        "trace": trace_value,
        "trace_error": trace_error,
        "hermiticity_error": hermiticity_error,
        "minimum_eigenvalue": minimum_eigenvalue,
        "eigenvalues": eigenvalues,
    }
    return rho0, diagnostics


def _has_energy_basis_coherences(rho: qt.Qobj, tol: float = 1e-12) -> bool:
    """Return True when rho has off-diagonal entries in the number basis."""
    matrix = np.asarray(rho.full(), dtype=complex)
    off_diagonal = matrix - np.diag(np.diag(matrix))
    return bool(np.linalg.norm(off_diagonal) > tol)


def GKSL_wrapper(
    d: int,
    omega0: float,
    omegaC: float,
    tmax: float | None,
    Temperature: float,
    alpha: float,
    s: float,
    rho0: qt.Qobj | None = None,
    n_times: int = 1001,
    return_details: bool = False,
    equilibrium_tolerance: float = 1.0,
):
    """Solve the secular GKSL dynamics of a finite harmonic ladder.

    Set ``tmax=None`` to estimate it automatically.  In that case,
    ``equilibrium_tolerance`` is interpreted as a percentage: 5.0 means that
    5 percent of the initial deviation from equilibrium may remain at tmax.

    The system operators are constructed internally as

        a    = qutip.destroy(d)
        Hsys = omega0 * a.dag() * a
        S    = a + a.dag()
    """
    (
        d,
        omega0,
        omegaC,
        tmax,
        Temperature,
        alpha,
        s,
        n_times,
    ) = _validate_inputs(
        d=d,
        omega0=omega0,
        omegaC=omegaC,
        tmax=tmax,
        Temperature=Temperature,
        alpha=alpha,
        s=s,
        n_times=n_times,
    )

    # Finite ladder operators.
    a = qt.destroy(d)
    adag = a.dag()
    number_operator = adag * a
    Hsys = omega0 * number_operator
    S = a + adag

    if rho0 is None:
        rho0 = qt.ket2dm(qt.basis(d, 0))
    rho0, rho0_info = _validate_density_matrix(rho0, Hsys)
    initial_has_coherences = _has_energy_basis_coherences(rho0)

    # Exact secular channels for Hsys = omega0*a^dagger*a and S = a+a^dagger.
    J0, n_thermal, gamma_down, gamma_up = _bath_rates(
        omega0=omega0,
        omegaC=omegaC,
        Temperature=Temperature,
        alpha=alpha,
        s=s,
    )

    tmax_was_estimated = tmax is None
    if tmax is None:
        estimated_t_eq = estimate_equilibration_time(
            d=d, omega0=omega0, omegaC=omegaC,
            Temperature=Temperature, alpha=alpha, s=s,
            tolerance=equilibrium_tolerance,
            include_initial_coherences=initial_has_coherences,
        )
        if not np.isfinite(estimated_t_eq):
            raise ValueError(
                "Automatic tmax is infinite because the relaxation rate is zero. "
                "Provide a finite tmax explicitly or use alpha > 0."
            )
        tmax = estimated_t_eq
    else:
        estimated_t_eq = None

    S_omega = {
        -omega0: adag,
        +omega0: a,
    }
    rates = {
        -omega0: gamma_up,
        +omega0: gamma_down,
    }

    collapse_operators: list[qt.Qobj] = []
    collapse_data: list[dict[str, Any]] = []

    for omega, operator, rate, process in (
        (+omega0, a, gamma_down, "downward/emission"),
        (-omega0, adag, gamma_up, "upward/absorption"),
    ):
        if rate > 0.0:
            collapse_operators.append(np.sqrt(rate) * operator)
            status = "included"
        else:
            status = "skipped_zero_rate"

        collapse_data.append(
            {
                "omega": float(omega),
                "gamma": float(rate),
                "process": process,
                "status": status,
                "S_omega_norm": float(operator.norm()),
            }
        )

    times = np.linspace(0.0, tmax, n_times, dtype=float)

    result = qt.mesolve(
        H=Hsys,
        rho0=rho0,
        tlist=times,
        c_ops=collapse_operators,
        e_ops=[],
    )

    rho_S_t = np.stack([rho.full() for rho in result.states], axis=0).astype(np.complex128)
    if len(rho_S_t) != len(times):
        raise RuntimeError("QuTiP did not return one state per requested time.")

    if return_details:
        reconstructed_S = S_omega[-omega0] + S_omega[+omega0]
        population_gap = _population_relaxation_gap(d, gamma_down, gamma_up)
        details: dict[str, Any] = {
            "a": a,
            "Hsys": Hsys,
            "S": S,
            "number_operator": number_operator,
            "rho0": rho0,
            "rho0_info": rho0_info,
            "initial_has_coherences": initial_has_coherences,
            "bohr_frequencies": sorted(S_omega),
            "S_omega": S_omega,
            "rates": rates,
            "gamma_down": gamma_down,
            "gamma_up": gamma_up,
            "population_relaxation_gap": population_gap,
            "thermal_occupation": n_thermal,
            "spectral_density_at_omega0": J0,
            "equilibrium_tolerance_percent": float(equilibrium_tolerance),
            "estimated_equilibration_time": estimated_t_eq,
            "tmax": float(tmax),
            "tmax_was_estimated": tmax_was_estimated,
            "collapse_operators": collapse_operators,
            "collapse_data": collapse_data,
            "reconstruction_error": float((S - reconstructed_S).norm()),
            "qutip_result": result,
        }
        return times, rho_S_t, details

    return times, rho_S_t
