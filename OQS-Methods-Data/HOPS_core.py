"""Minimal single-process HOPS trajectory core.

This module performs no automatic convergence search and makes no accuracy
claims.  The notebook explicitly controls bath, time-step, hierarchy, and
ensemble convergence.
"""

from __future__ import annotations

import contextlib
import io
from importlib.metadata import version
import time
import warnings
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations_with_replacement
from math import comb
from typing import Any

import numpy as np
try:
    from mesohops.trajectory.exp_noise import bcf_exp
    from mesohops.trajectory.hops_trajectory import HopsTrajectory
    _GENERALIZED_L = True
except ImportError:  # MesoHOPS <= 1.5 compatibility
    from mesohops.dynamics.bath_corr_functions import bcf_exp
    from mesohops.dynamics.hops_trajectory import HopsTrajectory
    _GENERALIZED_L = False
from mesohops.util.physical_constants import hbar
from qutip.core.environment import OhmicEnvironment
from scipy import sparse


@dataclass(frozen=True)
class PhysicalModel:
    omega0: float
    alpha: float
    omega_c: float
    spectral_s: float
    temperature: float
    t_end: float


@dataclass(frozen=True)
class HOPSInputs:
    coupling_alpha: float
    omega_cutoff: float
    omega0: float
    temperature: float
    system_dimension: int
    spectral_number: float
    t_end: float

    def validate(self) -> None:
        for name in ("omega_cutoff", "omega0", "spectral_number", "t_end"):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not np.isfinite(self.coupling_alpha) or self.coupling_alpha < 0:
            raise ValueError("coupling_alpha must be finite and non-negative")
        if not np.isfinite(self.temperature) or self.temperature < 0:
            raise ValueError("temperature must be finite and non-negative")
        if isinstance(self.system_dimension, bool) or self.system_dimension < 2:
            raise ValueError("system_dimension must be an integer of at least two")

    def as_physical_model(self) -> PhysicalModel:
        self.validate()
        return PhysicalModel(
            omega0=float(self.omega0),
            alpha=float(self.coupling_alpha),
            omega_c=float(self.omega_cutoff),
            spectral_s=float(self.spectral_number),
            temperature=float(self.temperature),
            t_end=float(self.t_end),
        )


@dataclass(frozen=True)
class SystemDefinition:
    hamiltonian: np.ndarray
    coupling_operator: np.ndarray
    initial_state: np.ndarray


@dataclass(frozen=True)
class NumericalControls:
    bath_rel_l2_tol: float = 1e-3
    bath_rel_max_tol: float = 1e-3
    bath_nr_max: int = 14
    bath_fit_points: int = 1001
    bath_method: str = "espira-I"
    bath_fixed_nr: int | None = None
    bath_fit_tmax: float | None = None
    noise_tau_factor: float = 0.25
    max_noise_points: int = 500_000
    max_time_points: int = 250_000
    max_auxiliaries: int = 50_000
    walltime_seconds: float = 24 * 3600
    energy_scale: float = 100.0
    check_rk4_stability: bool = True


class Deadline:
    def __init__(self, seconds: float) -> None:
        self.deadline = time.monotonic() + seconds

    def check(self) -> None:
        if time.monotonic() >= self.deadline:
            raise TimeoutError("HOPS wall-time limit reached")


def _max_hierarchy_depth(phi_new: np.ndarray, aux_list: list[Any],
                         state_list: list[int], **_: Any) -> int:
    """Deepest numerically populated tier without storing auxiliary lists."""
    if not aux_list:
        return 0
    amplitudes = np.asarray(phi_new).reshape(
        (len(state_list), len(aux_list)), order="F"
    )
    occupied = np.sum(np.abs(amplitudes) ** 2, axis=0) > 1e-14
    return max((int(aux.sum()) for aux, keep in zip(aux_list, occupied) if keep),
               default=0)


def _relative_errors(reference: np.ndarray, approximation: np.ndarray) -> tuple[float, float]:
    difference = approximation - reference
    tiny = np.finfo(float).tiny
    l2 = np.sqrt(np.mean(np.abs(difference) ** 2)) / max(
        np.sqrt(np.mean(np.abs(reference) ** 2)), tiny
    )
    maximum = np.max(np.abs(difference)) / max(np.max(np.abs(reference)), tiny)
    return float(l2), float(maximum)


def fit_bath(
    model: PhysicalModel,
    controls: NumericalControls,
) -> tuple[list[tuple[complex, complex]], dict[str, Any], OhmicEnvironment]:
    bath = OhmicEnvironment(
        T=model.temperature,
        # HEOM_core uses pi*alpha for QuTiP's OhmicEnvironment so that its
        # correlation integral follows the project spectral-density convention.
        alpha=np.pi * model.alpha,
        wc=model.omega_c,
        s=model.spectral_s,
    )
    # Resolve the fast bath before extending to a long system trajectory.
    thermal_time = 1 / (2 * np.pi * model.temperature) if model.temperature > 0 else 0
    fit_tmax = controls.bath_fit_tmax
    if fit_tmax is None:
        fit_tmax = min(model.t_end, max(10 * thermal_time, 10 / model.omega_c))
        if model.temperature == 0:
            fit_tmax = model.t_end
    n_fit = controls.bath_fit_points
    if n_fit > 20001:
        raise ValueError("Bath fit requires over 20001 samples; shorten bath_fit_tmax explicitly")
    fit_times = np.linspace(0, fit_tmax, n_fit)
    exact = np.asarray(bath.correlation_function(fit_times), dtype=complex)
    validation_times = np.unique(np.r_[
        np.linspace(0, min(model.t_end, 10 / model.omega_c), 1001),
        np.geomspace(min(1 / model.omega_c, model.t_end), model.t_end, 1001),
    ])
    validation_exact = np.asarray(bath.correlation_function(validation_times), complex)
    orders = ([controls.bath_fixed_nr] if controls.bath_fixed_nr is not None
              else range(2, controls.bath_nr_max + 1, 2))
    previous_validation = None
    for nr in orders:
        approximation, _ = bath.approximate(
            controls.bath_method, tlist=fit_times, separate=False, Nr=nr, combine=True
        )
        fitted = np.asarray(approximation.correlation_function(fit_times), dtype=complex)
        relative_l2, relative_max = _relative_errors(exact, fitted)
        validation_fit = np.asarray(approximation.correlation_function(validation_times), complex)
        validation_l2, validation_max = _relative_errors(validation_exact, validation_fit)
        successive_l2 = (float('inf') if previous_validation is None else
                         _relative_errors(validation_fit, previous_validation)[0])
        print(f"bath Nr={nr}: fit_L2={relative_l2:.3e}, "
              f"fit_max={relative_max:.3e}, "
              f"validation_L2={validation_l2:.3e}, "
              f"validation_max={validation_max:.3e}", flush=True)
        if (relative_l2 <= controls.bath_rel_l2_tol
                and relative_max <= controls.bath_rel_max_tol
                and validation_l2 <= controls.bath_rel_l2_tol
                and validation_max <= controls.bath_rel_max_tol):
            raw_modes = [
                (complex(item.coefficient), complex(item.exponent))
                for item in approximation.exponents
            ]
            scale = max((abs(g) for g, _ in raw_modes), default=0.0)
            cutoff = max(np.finfo(float).eps * scale, np.finfo(float).tiny)
            modes = [(g, w) for g, w in raw_modes if abs(g) > cutoff]
            if not modes:
                raise RuntimeError("bath fit contains no nonzero modes")
            return modes, {
                "Nr": nr,
                "raw_n_modes": len(raw_modes),
                "n_modes": len(modes),
                "discarded_zero_weight_modes": len(raw_modes) - len(modes),
                "relative_l2": relative_l2,
                "relative_max": relative_max,
                "validation_relative_max": validation_max,
                "validation_relative_l2": validation_l2,
                "successive_relative_l2": successive_l2 if previous_validation is not None else None,
                "fit_tmax": fit_tmax,
                "fit_points": n_fit,
                "method": controls.bath_method,
                "selection_basis": "error_against_exact_correlation",
                "qutip_ohmic_alpha": float(np.pi * model.alpha),
            }, bath
        previous_validation = validation_fit
    raise RuntimeError("bath expansion did not meet its convergence tolerances")


class HOPSProblem:
    def __init__(
        self,
        model: PhysicalModel,
        controls: NumericalControls,
        modes: list[tuple[complex, complex]],
        deadline: Deadline,
        system: SystemDefinition,
    ) -> None:
        self.model = model
        self.controls = controls
        self.modes = modes
        self.deadline = deadline
        self.dimension = system.initial_state.size
        expected = (self.dimension, self.dimension)
        if system.hamiltonian.shape != expected or system.coupling_operator.shape != expected:
            raise ValueError(f"system matrices must have shape {expected}")
        hamiltonian = np.asarray(system.hamiltonian, complex)
        coupling = np.asarray(system.coupling_operator, complex)
        if not np.allclose(coupling, coupling.conj().T, rtol=0, atol=1e-12):
            raise ValueError("adaptive HOPS requires a Hermitian system coupling operator")
        off_diagonal = coupling - np.diag(np.diag(coupling))
        needs_transform = not np.allclose(off_diagonal, 0, rtol=0, atol=1e-12)
        self.basis_transformed = bool(needs_transform and not _GENERALIZED_L)
        if self.basis_transformed:
            eigenvalues, eigenvectors = np.linalg.eigh(coupling)
            self._to_physical_basis = eigenvectors
            hamiltonian = eigenvectors.conj().T @ hamiltonian @ eigenvectors
            # MesoHOPS 1.5's adaptive flux code allocates real work arrays for
            # diagonal Hermitian coupling values. Keep this exactly real to
            # avoid lossy complex-to-real casts and their warnings.
            coupling = np.diag(eigenvalues)
            initial_state = eigenvectors.conj().T @ np.asarray(system.initial_state, complex)
        else:
            self._to_physical_basis = np.eye(self.dimension, dtype=complex)
            initial_state = np.asarray(system.initial_state, complex)
        self.psi0 = initial_state.reshape(-1)
        self.psi0 /= np.linalg.norm(self.psi0)

        scale = controls.energy_scale
        operator = sparse.coo_matrix(coupling)
        system_hamiltonian = (sparse.coo_matrix(hamiltonian) if _GENERALIZED_L
                              else hamiltonian)
        scaled_modes = [(g * scale**2, w * scale) for g, w in modes]
        operators = [operator.copy() for _ in modes]
        self.system_parameters = {
            "HAMILTONIAN": system_hamiltonian * scale,
            "GW_SYSBATH": scaled_modes,
            "L_HIER": operators,
            "L_NOISE1": [item.copy() for item in operators],
            "ALPHA_NOISE1": bcf_exp,
            "PARAM_NOISE1": scaled_modes,
        }
        self.time_scale_fs = hbar / scale
        self.mesohops_version = version("mesohops")
        self.generalized_coupling = _GENERALIZED_L

    def snap_dt(self, candidate: float) -> float:
        return self.model.t_end / max(1, int(np.ceil(self.model.t_end / candidate)))

    def grid(self, dt: float) -> tuple[int, np.ndarray]:
        steps = int(round(self.model.t_end / dt))
        return steps, np.arange(steps + 1) * dt

    @lru_cache(maxsize=32)
    def rk4_damping_amplification(self, hierarchy_depth: int, dt: float) -> float:
        """Necessary stability check for all retained bare hierarchy poles.

        Stability of these poles is necessary, not sufficient, for the full
        nonlinear stochastic equation's accuracy and stability.
        """
        rates = np.asarray([w for _, w in self.modes], complex)
        worst = 0.0
        for tier in range(1, hierarchy_depth+1):
            poles = np.asarray([
                sum(rates[list(indices)])
                for indices in combinations_with_replacement(range(len(rates)), tier)
            ])
            z = -dt*poles
            amplification = np.abs(1+z+z**2/2+z**3/6+z**4/24)
            worst = max(worst, float(amplification.max()))
        return worst

    def _preflight(self, hierarchy_depth: int, dt: float, noise_tau: float,
                   noise_tlen: float | None = None,
                   adaptive: bool = False) -> int:
        steps, _ = self.grid(dt)
        if noise_tlen is None:
            noise_tlen = self.model.t_end + 2 * dt
        noise_points = int(np.ceil(noise_tlen / noise_tau)) + 1
        auxiliaries = comb(len(self.modes) + hierarchy_depth, hierarchy_depth)
        if steps + 1 > self.controls.max_time_points:
            raise RuntimeError("time grid exceeds configured limit")
        if noise_points > self.controls.max_noise_points:
            raise RuntimeError("noise grid exceeds configured limit")
        # Adaptive MesoHOPS constructs only the active hierarchy. The full
        # triangular count is relevant only for non-adaptive propagation.
        if not adaptive and auxiliaries > self.controls.max_auxiliaries:
            raise RuntimeError("hierarchy exceeds configured limit")
        if self.controls.check_rk4_stability:
            factor = self.rk4_damping_amplification(hierarchy_depth, dt)
            if factor > 1+1e-10:
                raise ValueError(
                    f"RK4 is unstable for the retained hierarchy: "
                    f"maximum bare-pole amplification={factor:.6g}>1, "
                    f"K={hierarchy_depth}, dt={dt:.6g}. Reduce dt before "
                    "running seeds; normalization can hide this instability."
                )
        return steps

    def run(
        self,
        hierarchy_depth: int,
        dt: float,
        seed: int,
        noise_tau: float,
        noise_tlen: float,
        delta_a: float | None = None,
        delta_s: float = 0.0,
        adaptive_update_step: int = 1,
        adaptive_f_discard: float = 0.2,
        collect_diagnostics: bool = False,
    ) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        self.deadline.check()
        steps = self._preflight(hierarchy_depth, dt, noise_tau, noise_tlen,
                                adaptive=delta_a is not None)
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            hops = HopsTrajectory(
                system_param=self.system_parameters,
                eom_param={"EQUATION_OF_MOTION": "NORMALIZED NONLINEAR"},
                noise_param={
                    "SEED": int(seed),
                    "MODEL": "FFT_FILTER",
                    "TLEN": noise_tlen * self.time_scale_fs,
                    "TAU": noise_tau * self.time_scale_fs,
                    "INTERPOLATE": False,
                },
                hierarchy_param={"MAXHIER": hierarchy_depth},
                # Adaptive MesoHOPS otherwise stores a copy of every active
                # auxiliary vector at every time point.  The ensemble only
                # needs the physical wavefunction (and its small state-index
                # map), so explicitly disable that potentially dominant
                # bookkeeping.
                storage_param={
                    "psi_traj": True,
                    "t_axis": True,
                    "phi_traj": False,
                    "aux_list": False,
                    "state_list": True,
                    "list_nhier": collect_diagnostics,
                    "list_nstate": collect_diagnostics,
                    "max_hierarchy_depth": (_max_hierarchy_depth
                                              if collect_diagnostics else False),
                },
                integration_param={
                    "INTEGRATOR": "RUNGE_KUTTA",
                    "EFFECTIVE_NOISE_INTEGRATION": False,
                },
            )
            if delta_a is not None:
                hops.make_adaptive(
                    float(delta_a), float(delta_s),
                    update_step=int(adaptive_update_step),
                    f_discard=float(adaptive_f_discard),
                )
            hops.initialize(self.psi0)
            hops.propagate(
                np.nextafter(steps * dt * self.time_scale_fs, 0.0),
                dt * self.time_scale_fs,
            )
        self.last_noise_warning = output.getvalue() if "WARNING:" in output.getvalue() else ""
        if self.last_noise_warning and not getattr(self, "_noise_warning_reported", False):
            warnings.warn(self.last_noise_warning, RuntimeWarning)
            self._noise_warning_reported = True
        psi = np.asarray(hops.storage["psi_traj"], dtype=complex)
        psi = psi @ self._to_physical_basis.T
        _, times = self.grid(dt)
        if psi.shape != (times.size, self.dimension) or not np.all(np.isfinite(psi)):
            raise RuntimeError(f"invalid trajectory output {psi.shape}")
        if not collect_diagnostics:
            return times, psi
        nstate = np.asarray(hops.storage["list_nstate"], dtype=int)
        nhier = np.asarray(hops.storage["list_nhier"], dtype=int)
        occupied = np.asarray(hops.storage["max_hierarchy_depth"], dtype=int)
        diagnostics = {
            "max_active_states": int(nstate.max()),
            "mean_active_states": float(nstate.mean()),
            "max_active_state_fraction": float(nstate.max() / self.dimension),
            "mean_active_state_fraction": float(nstate.mean() / self.dimension),
            "max_active_auxiliaries": int(nhier.max()),
            "mean_active_auxiliaries": float(nhier.mean()),
            "max_occupied_hierarchy_depth": int(occupied.max()),
            "hierarchy_boundary_hit": bool(occupied.max() >= hierarchy_depth),
            "mesohops_version": self.mesohops_version,
            "generalized_offdiagonal_coupling": bool(self.generalized_coupling),
        }
        return times, psi, diagnostics


def psi_to_rho(psi: np.ndarray) -> np.ndarray:
    return np.einsum("ti,tj->tij", psi, psi.conj(), optimize=True)


def trace_distance_curve(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    delta = a - b
    delta = (delta + np.swapaxes(delta.conj(), -1, -2)) / 2
    return 0.5 * np.sum(np.abs(np.linalg.eigvalsh(delta)), axis=-1)


def exact_pure_dephasing_reference(
    times: np.ndarray,
    inputs: HOPSInputs,
    bath: OhmicEnvironment,
) -> np.ndarray:
    model = inputs.as_physical_model()
    correlation = np.asarray(bath.correlation_function(times), dtype=complex).real
    delta_t = np.diff(times)
    integral_c = np.zeros_like(times)
    integral_tc = np.zeros_like(times)
    integral_c[1:] = np.cumsum((correlation[1:] + correlation[:-1]) * delta_t / 2)
    weighted = times * correlation
    integral_tc[1:] = np.cumsum((weighted[1:] + weighted[:-1]) * delta_t / 2)
    dephasing = times * integral_c - integral_tc
    coherence = 0.5 * np.exp(-1j * model.omega0 * times - dephasing)
    rho = np.zeros((times.size, 2, 2), complex)
    rho[:, 0, 0] = rho[:, 1, 1] = 0.5
    rho[:, 0, 1] = coherence
    rho[:, 1, 0] = coherence.conj()
    return rho
