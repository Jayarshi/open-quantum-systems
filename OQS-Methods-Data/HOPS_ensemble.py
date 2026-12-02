"""Memory-bounded parallel ensemble averaging for MesoHOPS trajectories."""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from HOPS_single_seed import construct_system
from HOPS_core import (
    Deadline,
    HOPSInputs,
    HOPSProblem,
    NumericalControls,
    SystemDefinition,
    fit_bath,
    psi_to_rho,
)


_WORKER_PROBLEM: HOPSProblem | None = None
_WORKER_DEPTH = 1
_WORKER_DT = 0.01
_WORKER_NOISE_TAU = 0.0025
_WORKER_NOISE_TLEN = 20.02
_WORKER_STRIDE = 1
_WORKER_DELTA_A: float | None = None
_WORKER_DELTA_S = 0.0
_WORKER_ADAPTIVE_UPDATE_STEP = 1
_WORKER_ADAPTIVE_F_DISCARD = 0.2


def _initial_state_ket(system_d: int) -> np.ndarray:
    state = construct_system(system_d, 1.0)["Initial_State"].full()
    eigenvalues, eigenvectors = np.linalg.eigh(np.asarray(state, complex))
    if not np.isclose(eigenvalues[-1], 1.0, atol=1e-12):
        raise ValueError("Initial_State must be pure for trajectory propagation")
    return eigenvectors[:, -1]


def _initialize_worker(
    model: Any,
    controls: NumericalControls,
    modes: list[tuple[complex, complex]],
    hamiltonian: np.ndarray,
    coupling: np.ndarray,
    initial_state: np.ndarray,
    hierarchy_depth: int,
    dt: float,
    noise_tau: float,
    noise_tlen: float,
    output_stride: int,
    delta_a: float | None,
    delta_s: float,
    adaptive_update_step: int,
    adaptive_f_discard: float,
) -> None:
    global _WORKER_PROBLEM, _WORKER_DEPTH, _WORKER_DT
    global _WORKER_NOISE_TAU, _WORKER_NOISE_TLEN
    global _WORKER_STRIDE
    global _WORKER_DELTA_A, _WORKER_DELTA_S
    global _WORKER_ADAPTIVE_UPDATE_STEP, _WORKER_ADAPTIVE_F_DISCARD
    system = SystemDefinition(hamiltonian, coupling, initial_state)
    _WORKER_PROBLEM = HOPSProblem(
        model, controls, modes, Deadline(controls.walltime_seconds), system
    )
    _WORKER_DEPTH = hierarchy_depth
    _WORKER_DT = dt
    _WORKER_NOISE_TAU = noise_tau
    _WORKER_NOISE_TLEN = noise_tlen
    _WORKER_STRIDE = output_stride
    _WORKER_DELTA_A = delta_a
    _WORKER_DELTA_S = delta_s
    _WORKER_ADAPTIVE_UPDATE_STEP = adaptive_update_step
    _WORKER_ADAPTIVE_F_DISCARD = adaptive_f_discard


def _run_worker_seed(seed: int) -> np.ndarray:
    if _WORKER_PROBLEM is None:
        raise RuntimeError("HOPS worker was not initialized")
    _, psi = _WORKER_PROBLEM.run(
        _WORKER_DEPTH,
        _WORKER_DT,
        int(seed),
        _WORKER_NOISE_TAU,
        _WORKER_NOISE_TLEN,
        _WORKER_DELTA_A,
        _WORKER_DELTA_S,
        _WORKER_ADAPTIVE_UPDATE_STEP,
        _WORKER_ADAPTIVE_F_DISCARD,
    )
    return psi_to_rho(psi[::_WORKER_STRIDE])


def _run_worker_batch(seeds: list[int]) -> dict[str, Any]:
    """Summarize a small batch in the worker, retaining all its samples."""
    rho_sum = rho_abs2_sum = observable_sum = observable_sumsq = None
    warnings_found: set[str] = set()
    for seed in seeds:
        projector = _run_worker_seed(seed)
        d = projector.shape[1]
        # Diagonals plus Re/Im coherence; for a qubit these determine all
        # Pauli expectations and allow their sampling errors to be reported.
        observables = np.concatenate([
            np.diagonal(projector, axis1=1, axis2=2).real,
            projector[:, np.triu_indices(d, 1)[0], np.triu_indices(d, 1)[1]].real,
            projector[:, np.triu_indices(d, 1)[0], np.triu_indices(d, 1)[1]].imag,
        ], axis=1)
        if rho_sum is None:
            rho_sum = np.zeros_like(projector)
            rho_abs2_sum = np.zeros_like(projector.real)
            observable_sum = np.zeros_like(observables)
            observable_sumsq = np.zeros_like(observables)
        rho_sum += projector
        rho_abs2_sum += np.abs(projector)**2
        observable_sum += observables
        observable_sumsq += observables**2
        warning = getattr(_WORKER_PROBLEM, "last_noise_warning", "")
        if warning:
            # Only keep the covariance warning; seed/integration printouts
            # would otherwise differ for every trajectory.
            warnings_found.add(warning[warning.index("WARNING:"):].split("Integration")[0])
    return {"count": len(seeds), "rho_sum": rho_sum, "rho_abs2_sum": rho_abs2_sum,
            "observable_sum": observable_sum, "observable_sumsq": observable_sumsq,
            "worker_pid": os.getpid(), "noise_warnings": sorted(warnings_found)}


def _atomic_checkpoint(path: Path, **arrays: Any) -> None:
    temporary = path.with_name(f".{path.stem}.{os.getpid()}.tmp.npz")
    try:
        np.savez_compressed(temporary, **arrays)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _compatible_signature(saved: str, current: str) -> bool:
    """Allow harmless fit roundoff across BLAS thread counts on resume."""
    old, new = json.loads(saved), json.loads(current)
    old_modes, new_modes = np.asarray(old.pop("modes")), np.asarray(new.pop("modes"))
    old_fit, new_fit = old.pop("bath_fit_report"), new.pop("bath_fit_report")
    for key in ("Nr", "method", "fit_tmax", "fit_points"):
        if old_fit.get(key) != new_fit.get(key):
            return False
    return bool(old == new and old_modes.shape == new_modes.shape
                and np.allclose(old_modes, new_modes, rtol=1e-7, atol=1e-9))


def _sampling_uncertainty(
    completed: int,
    rho_sum: np.ndarray,
    rho_abs2_sum: np.ndarray,
    observable_sum: np.ndarray,
    observable_sumsq: np.ndarray,
    convergence_metric: str,
) -> tuple[float, float]:
    """Return density-element and selected-metric pointwise 2SE maxima."""
    variance = np.maximum(
        (rho_abs2_sum - np.abs(rho_sum) ** 2 / completed) / (completed - 1), 0.0
    )
    max_2se = float(np.max(2 * np.sqrt(variance / completed)))
    component_variance = np.maximum(
        (observable_sumsq - observable_sum**2 / completed) / (completed - 1), 0.0
    )
    observable_2se = 2 * np.sqrt(component_variance / completed)
    metric_2se = (max_2se if convergence_metric == "density_elements"
                  else float(2 * observable_2se.max()))
    return max_2se, metric_2se


def _next_convergence_check(
    completed: int,
    estimated_n: int,
    pilot_trajectories: int,
    minimum_trajectories: int,
    maximum_trajectories: int,
    workers: int,
) -> int:
    """Schedule sparse early checks and progressively closer target checks."""
    if completed < pilot_trajectories:
        return min(pilot_trajectories, maximum_trajectories)
    target = min(maximum_trajectories, max(minimum_trajectories, estimated_n))
    if completed < 0.75 * target:
        milestone = int(np.ceil(0.8 * target / workers)) * workers
        return min(target, max(completed + workers, milestone))
    near_step = max(2 * workers, min(100, int(np.ceil(0.1 * target / workers)) * workers))
    return min(maximum_trajectories, max(completed + workers,
                                         min(target, completed + near_step)))


def run_hops_ensemble(
    *,
    omega0: float,
    alpha: float,
    omega_c: float,
    temperature: float,
    spectral_s: float,
    system_d: int,
    seed: int,
    t_end: float,
    target_2se: float = 2e-2,
    minimum_trajectories: int = 128,
    batch_size: int = 400,
    variance_pilot_trajectories: int = 64,
    checkpoint_interval: int = 50,
    maximum_trajectories: int = 4096,
    max_workers: int = 4,
    dt: float = 1e-2,
    hierarchy_depth: int = 1,
    bath_l2_tolerance: float = 1e-3,
    bath_max_tolerance: float = 1e-3,
    bath_max_nr: int = 20,
    output_dir: str | Path = "HOPS_ensemble_data",
    resume: bool = True,
    bath_method: str = "espira-I",
    bath_fixed_nr: int | None = None,
    bath_fit_tmax: float | None = None,
    noise_tau_factor: float = 0.25,
    noise_tau: float | None = None,
    noise_tlen: float | None = None,
    delta_a: float | None = None,
    delta_s: float = 0.0,
    adaptive_update_step: int = 1,
    adaptive_f_discard: float = 0.2,
    prefit: tuple[list[tuple[complex, complex]], dict[str, Any]] | None = None,
    output_stride: int = 1,
    reference_times: np.ndarray | None = None,
    reference_rho: np.ndarray | None = None,
    reference_tolerance: float = 0.02,
    raise_on_unconverged: bool = True,
    convergence_metric: str = "density_elements",
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Average independent HOPS seeds until the requested pointwise 2SE target passes.

    ``seed`` is the reproducible master seed used to generate independent
    trajectory seeds. The returned ``rho`` is constructed from projectors,
    never by averaging wavefunctions.
    """
    if target_2se <= 0 or not np.isfinite(target_2se):
        raise ValueError("target_2se must be finite and positive")
    if convergence_metric not in ("density_elements", "qubit_expectations"):
        raise ValueError("convergence_metric must be density_elements or qubit_expectations")
    if convergence_metric == "qubit_expectations" and system_d != 2:
        raise ValueError("qubit_expectations requires system_d=2")
    if minimum_trajectories < 2:
        raise ValueError("minimum_trajectories must be at least two")
    if batch_size < 2 or maximum_trajectories < minimum_trajectories:
        raise ValueError("invalid batch or trajectory limits")
    if (variance_pilot_trajectories < 2
            or variance_pilot_trajectories > maximum_trajectories
            or checkpoint_interval < 1):
        raise ValueError("invalid ensemble pilot or checkpoint interval")
    if max_workers < 1:
        raise ValueError("max_workers must be positive")
    if output_stride < 1 or int(output_stride) != output_stride:
        raise ValueError("output_stride must be a positive integer")
    if hierarchy_depth < 1 or not np.isfinite(dt) or dt <= 0:
        raise ValueError("hierarchy_depth and dt must be positive")
    if (reference_times is None) != (reference_rho is None):
        raise ValueError("reference_times and reference_rho must be supplied together")

    inputs = HOPSInputs(
        float(alpha), float(omega_c), float(omega0), float(temperature),
        int(system_d), float(spectral_s), float(t_end),
    )
    inputs.validate()
    controls = NumericalControls(
        bath_rel_l2_tol=float(bath_l2_tolerance),
        bath_rel_max_tol=float(bath_max_tolerance),
        bath_nr_max=int(bath_max_nr),
        walltime_seconds=24 * 3600,
        bath_method=bath_method,
        bath_fixed_nr=bath_fixed_nr,
        bath_fit_tmax=bath_fit_tmax,
        noise_tau_factor=noise_tau_factor,
    )
    if not np.isfinite(noise_tau_factor) or noise_tau_factor <= 0:
        raise ValueError("noise_tau_factor must be finite and positive")
    if delta_a is not None and (not np.isfinite(delta_a) or delta_a < 0):
        raise ValueError("delta_a must be non-negative and finite")
    if not np.isfinite(delta_s) or delta_s < 0:
        raise ValueError("delta_s must be non-negative and finite")
    if adaptive_update_step < 1 or int(adaptive_update_step) != adaptive_update_step:
        raise ValueError("adaptive_update_step must be a positive integer")
    if not np.isfinite(adaptive_f_discard) or not 0 <= adaptive_f_discard < 1:
        raise ValueError("adaptive_f_discard must be in [0, 1)")
    model = inputs.as_physical_model()
    if prefit is None:
        modes, bath_report, _ = fit_bath(model, controls)
    else:
        modes, bath_report = prefit

    qsystem = construct_system(int(system_d), float(omega0))
    hamiltonian = np.asarray(qsystem["H_sys"].full(), complex)
    coupling = np.asarray(qsystem["System_coupling"].full(), complex)
    initial_state = _initial_state_ket(int(system_d))
    parent_problem = HOPSProblem(
        model,
        controls,
        modes,
        Deadline(controls.walltime_seconds),
        SystemDefinition(hamiltonian, coupling, initial_state),
    )
    dt = parent_problem.snap_dt(float(dt))
    steps, full_times = parent_problem.grid(dt)
    times = full_times[::output_stride]
    noise_tau = controls.noise_tau_factor * dt if noise_tau is None else float(noise_tau)
    noise_tlen = float(t_end) + 2 * dt if noise_tlen is None else float(noise_tlen)
    if not np.isfinite(noise_tau) or noise_tau <= 0 or not np.isfinite(noise_tlen) or noise_tlen <= t_end:
        raise ValueError("invalid noise grid")
    parent_problem._preflight(
        int(hierarchy_depth), dt, noise_tau, noise_tlen,
        adaptive=delta_a is not None
    )

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    checkpoint = destination / "ensemble_checkpoint.npz"
    signature_data = {
        # Version 5 uses MesoHOPS' generalized sparse coupling directly in the
        # physical basis.  It must never resume a transformed-basis checkpoint.
        "schema_version": 6,
        "mesohops_version": parent_problem.mesohops_version,
        "generalized_coupling": parent_problem.generalized_coupling,
        "propagation_basis": "original_sparse_basis",
        "inputs": asdict(inputs),
        "master_seed": int(seed),
        "dt": dt,
        "hierarchy_depth": int(hierarchy_depth),
        "bath_tolerances": [bath_l2_tolerance, bath_max_tolerance, bath_max_nr],
        "modes": [[g.real, g.imag, w.real, w.imag] for g, w in modes],
        "noise_tau_factor": noise_tau_factor,
        "noise_tau": noise_tau,
        "noise_tlen": noise_tlen,
        "delta_a": delta_a,
        "delta_s": delta_s,
        "adaptive_update_step": adaptive_update_step,
        "adaptive_f_discard": adaptive_f_discard,
        "output_stride": output_stride,
        "bath_fit_report": bath_report,
    }
    signature = json.dumps(signature_data, sort_keys=True)

    shape = (times.size, int(system_d), int(system_d))
    rho_sum = np.zeros(shape, complex)
    rho_abs2_sum = np.zeros(shape, float)
    observable_shape = (times.size, int(system_d)**2)
    observable_sum = np.zeros(observable_shape)
    observable_sumsq = np.zeros(observable_shape)
    batch_counts: list[int] = []
    worker_pids: set[int] = set()
    noise_warnings: set[str] = set()
    reference = None
    if reference_times is not None:
        reference_times = np.asarray(reference_times, float)
        reference_rho = np.asarray(reference_rho, complex)
        if (reference_times.ndim != 1 or reference_times.size < 2
                or np.any(np.diff(reference_times) <= 0)
                or reference_rho.shape != (reference_times.size, system_d, system_d)):
            raise ValueError("Reference needs increasing times and shape (n_times,d,d)")
        if times[0] < reference_times[0] or times[-1] > reference_times[-1] + 1e-10:
            raise ValueError("Reference does not cover the requested trajectory")
        reference = np.empty(shape, complex)
        for a in range(system_d):
            for b in range(system_d):
                reference[:, a, b] = np.interp(times, reference_times, reference_rho[:, a, b])
    history: list[list[float]] = []
    completed = 0
    elapsed_before = 0.0
    if resume and checkpoint.exists():
        try:
            with np.load(checkpoint, allow_pickle=False) as saved:
                if _compatible_signature(str(saved["signature"].item()), signature):
                    saved_count = int(saved["completed"])
                    if (saved_count < 2 or saved_count > maximum_trajectories
                            or saved["rho_sum"].shape != shape
                            or saved["rho_abs2_sum"].shape != shape
                            or saved["observable_sum"].shape != observable_shape
                            or saved["observable_sumsq"].shape != observable_shape
                            or int(saved["batch_counts"].sum()) != saved_count):
                        raise ValueError("Invalid checkpoint count, shapes or batch counts")
                    completed = saved_count
                    rho_sum[:] = saved["rho_sum"]
                    rho_abs2_sum[:] = saved["rho_abs2_sum"]
                    elapsed_before = float(saved["elapsed"])
                    history = saved["history"].tolist()
                    observable_sum[:] = saved["observable_sum"]
                    observable_sumsq[:] = saved["observable_sumsq"]
                    batch_counts = saved["batch_counts"].tolist()
                    worker_pids.update(saved["worker_pids"].tolist())
                    noise_warnings.update(saved["noise_warnings"].tolist())
                    print(f"resuming ensemble from N={completed}", flush=True)
                else:
                    raise RuntimeError("Checkpoint belongs to different numerical settings; choose a new output_dir")
        except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
            raise RuntimeError(
                "Checkpoint could not be safely resumed; choose a different "
                "output_dir or explicitly use resume=False."
            ) from exc

    rng = np.random.default_rng(int(seed))
    trajectory_seeds = rng.integers(
        0, np.iinfo(np.uint32).max, maximum_trajectories, dtype=np.uint32
    )
    started = time.perf_counter()
    converged = False
    max_2se = np.inf
    metric_2se = np.inf
    estimated_n = maximum_trajectories
    if completed >= variance_pilot_trajectories:
        max_2se, metric_2se = _sampling_uncertainty(
            completed, rho_sum, rho_abs2_sum, observable_sum,
            observable_sumsq, convergence_metric)
        estimated_n = max(
            completed,
            int(np.ceil(completed * (metric_2se / target_2se) ** 2)),
        )
        converged = (
            completed >= minimum_trajectories and metric_2se <= target_2se
        )
        if converged:
            print(
                f"checkpoint already converged: N={completed}, "
                f"{convergence_metric} max 2SE={metric_2se:.5g}",
                flush=True,
            )

    # Prevent every process from creating its own multithreaded BLAS pool.
    thread_variables = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
    previous_environment = {name: os.environ.get(name) for name in thread_variables}
    for name in thread_variables:
        os.environ[name] = "1"
    try:
        if not converged and completed < maximum_trajectories:
            context = mp.get_context("spawn")
            worker_count = min(int(max_workers), os.cpu_count() or 1)
            with ProcessPoolExecutor(
                max_workers=worker_count,
                mp_context=context,
                initializer=_initialize_worker,
                initargs=(
                    model, controls, modes, hamiltonian, coupling, initial_state,
                    int(hierarchy_depth), dt, noise_tau, noise_tlen, int(output_stride),
                    delta_a, delta_s, adaptive_update_step, adaptive_f_discard,
                ),
            ) as executor:
                next_submit = completed
                next_commit = completed
                last_checkpoint = completed
                ready: dict[int, dict[str, Any]] = {}
                pending = {}
                next_check = _next_convergence_check(
                    completed, estimated_n, variance_pilot_trajectories,
                    minimum_trajectories, maximum_trajectories, worker_count)

                def submit_until_full() -> None:
                    nonlocal next_submit
                    while (not converged
                           and next_submit - next_commit < 2 * worker_count
                           and next_submit < maximum_trajectories):
                        index = next_submit
                        future = executor.submit(
                            _run_worker_batch, [int(trajectory_seeds[index])])
                        pending[future] = index
                        next_submit += 1

                def save_checkpoint() -> None:
                    nonlocal last_checkpoint
                    if completed > last_checkpoint:
                        batch_counts.append(completed - last_checkpoint)
                    elapsed = elapsed_before + time.perf_counter() - started
                    _atomic_checkpoint(
                        checkpoint, completed=np.asarray(completed),
                        rho_sum=rho_sum, rho_abs2_sum=rho_abs2_sum,
                        elapsed=np.asarray(elapsed), history=np.asarray(history),
                        signature=np.asarray(signature),
                        observable_sum=observable_sum,
                        observable_sumsq=observable_sumsq,
                        batch_counts=np.asarray(batch_counts),
                        worker_pids=np.asarray(sorted(worker_pids)),
                        noise_warnings=np.asarray(sorted(noise_warnings)))
                    last_checkpoint = completed

                submit_until_full()
                while pending and not converged:
                    finished, _ = wait(pending, return_when=FIRST_COMPLETED)
                    for future in finished:
                        index = pending.pop(future)
                        ready[index] = future.result()
                    while next_commit in ready:
                        partial = ready.pop(next_commit)
                        rho_sum += partial["rho_sum"]
                        rho_abs2_sum += partial["rho_abs2_sum"]
                        observable_sum += partial["observable_sum"]
                        observable_sumsq += partial["observable_sumsq"]
                        worker_pids.add(partial["worker_pid"])
                        noise_warnings.update(partial["noise_warnings"])
                        next_commit += 1
                        completed = next_commit

                    checked = False
                    if completed >= next_check:
                        max_2se, metric_2se = _sampling_uncertainty(
                            completed, rho_sum, rho_abs2_sum, observable_sum,
                            observable_sumsq, convergence_metric)
                        elapsed = elapsed_before + time.perf_counter() - started
                        estimated_n = max(completed, int(np.ceil(
                            completed * (metric_2se / target_2se) ** 2)))
                        eta_target = min(estimated_n, maximum_trajectories)
                        eta = max(0, eta_target - completed) * elapsed / completed
                        history.append([completed, max_2se, elapsed, estimated_n])
                        print(
                            f"N={completed:5d}  density 2SE={max_2se:.5g}  "
                            f"{convergence_metric} 2SE={metric_2se:.5g}  "
                            f"estimated N={estimated_n}  elapsed={elapsed/60:.1f} min  "
                            f"ETA={eta/60:.1f} min", flush=True)
                        if reference is not None:
                            from HOPS_core import trace_distance_curve
                            curve = trace_distance_curve(rho_sum / completed, reference)
                            print(f"    HEOM trace distance: max={curve.max():.5g}, "
                                  f"RMS={np.sqrt(np.mean(curve**2)):.5g}", flush=True)
                        converged = (completed >= minimum_trajectories
                                     and metric_2se <= target_2se)
                        checked = True
                        if not converged:
                            next_check = _next_convergence_check(
                                completed, estimated_n, variance_pilot_trajectories,
                                minimum_trajectories, maximum_trajectories,
                                worker_count)

                    if (checked or completed - last_checkpoint >= checkpoint_interval
                            or completed >= maximum_trajectories):
                        save_checkpoint()
                    if not converged:
                        submit_until_full()

                if converged:
                    for future in pending:
                        future.cancel()
                    save_checkpoint()
    finally:
        for name, value in previous_environment.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value

    rho = rho_sum / completed
    elapsed = elapsed_before + time.perf_counter() - started
    trace_error = float(np.max(np.abs(np.trace(rho, axis1=1, axis2=2) - 1)))
    hermiticity_error = float(np.max(np.abs(rho - np.swapaxes(rho.conj(), -1, -2))))
    minimum_eigenvalue = min(float(np.linalg.eigvalsh(rho[i:i+1024]).min())
                             for i in range(0, len(rho), 1024))
    physical_ok = (trace_error <= 1e-8 and hermiticity_error <= 1e-8
                   and minimum_eigenvalue >= -1e-8)
    report = {
        "statistically_converged": converged,
        "sampling_target_met": converged,
        "number_of_trajectories": completed,
        "estimated_trajectories_required": estimated_n,
        "target_max_2se": target_2se,
        "measured_max_2se": max_2se,
        "convergence_metric": convergence_metric,
        "measured_convergence_metric_2se": metric_2se,
        "runtime_seconds": elapsed,
        "workers": min(int(max_workers), os.cpu_count() or 1),
        "worker_pids": sorted(worker_pids),
        "noise_covariance_warnings": sorted(noise_warnings),
        "pointwise_uncertainty_only": True,
        "physicality": {
            "trace_error": trace_error,
            "hermiticity_error": hermiticity_error,
            "minimum_eigenvalue": minimum_eigenvalue,
            "passed": physical_ok,
        },
        "deterministic_convergence_checked": False,
        "history_columns": ["N", "density_element_max_2se", "elapsed_seconds", "estimated_N_at_that_run"],
        "history": history,
        "batch_counts": batch_counts,
        "physical_parameters": asdict(inputs),
        "bath_fit": bath_report,
        "numerical_parameters": {
            "mesohops_version": parent_problem.mesohops_version,
            "generalized_offdiagonal_coupling": parent_problem.generalized_coupling,
            "propagation_basis": "original_sparse_basis",
            "dt": dt,
            "steps": steps,
            "hierarchy_depth": int(hierarchy_depth),
            "batch_size": batch_size,
            "variance_pilot_trajectories": variance_pilot_trajectories,
            "checkpoint_interval": checkpoint_interval,
            "output_stride": output_stride,
            "noise_tau": noise_tau,
            "noise_tlen": noise_tlen,
            "delta_a": delta_a,
            "delta_s": delta_s,
            "adaptive_update_step": adaptive_update_step,
            "adaptive_f_discard": adaptive_f_discard,
            "rk4_bare_pole_amplification": parent_problem.rk4_damping_amplification(int(hierarchy_depth),dt),
        },
        "warning": (
            "The finite-ensemble 2SE is pointwise only. Deterministic convergence "
            "requires separate scans; see convergence_stages when provided."
        ),
    }
    component_variance = np.maximum((observable_sumsq - observable_sum**2/completed)/(completed-1), 0)
    component_2se = 2*np.sqrt(component_variance/completed)
    report["observable_2se"] = {
        "max_population": float(component_2se[:,:system_d].max()),
    }
    if system_d == 2:
        report["observable_2se"].update({
            "max_sigma_z": float(2*component_2se[:,0].max()),
            "max_sigma_x": float(2*component_2se[:,2].max()),
            "max_sigma_y": float(2*component_2se[:,3].max()),
        })
    arrays = dict(times=times, rho=rho, density_element_2se=2*np.sqrt(np.maximum(
        (rho_abs2_sum-np.abs(rho_sum)**2/completed)/(completed-1),0)/completed),
        component_2se=component_2se,
        batch_counts=np.asarray(batch_counts), trajectory_seeds=trajectory_seeds[:completed])
    if reference is not None:
        from HOPS_core import trace_distance_curve
        curve = trace_distance_curve(rho, reference)
        report["reference_comparison"] = {
            "max_trace_distance": float(curve.max()),
            "rms_trace_distance": float(np.sqrt(np.mean(curve**2))),
            "tolerance": reference_tolerance,
            "point_estimate_within_absolute_tolerance": bool(curve.max() <= reference_tolerance),
            "compared_until": float(times[-1]),
        }
        if system_d == 2:
            population_error = np.abs(rho[:, 1, 1].real-reference[:, 1, 1].real)
            coupling_error = np.abs(2*(rho[:, 0, 1].real-reference[:, 0, 1].real))
            population_width = component_2se[:, 1]
            coupling_width = 2*component_2se[:, 2]
            report["reference_comparison"]["pointwise_2se_diagnostics"] = {
                "population_outside_indices": np.flatnonzero(
                    population_error > population_width + 1e-12
                ).tolist(),
                "coupling_outside_indices": np.flatnonzero(
                    coupling_error > coupling_width + 1e-12
                ).tolist(),
                "max_population_error": float(population_error.max()),
                "max_coupling_error": float(coupling_error.max()),
                "pointwise_bands_are_not_simultaneous_confidence_bands": True,
            }
        report["benchmark_pass"] = bool(converged and not noise_warnings and curve.max() <= reference_tolerance)
        arrays.update(rho_reference=reference, trace_distance=curve)
    np.savez_compressed(destination / "rho_result.npz", **arrays)
    (destination / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    if not converged and raise_on_unconverged:
        raise RuntimeError(
            f"statistical convergence not reached by N={completed}; "
            f"{convergence_metric} max 2SE={metric_2se:.6g}, target={target_2se:.6g}; "
            f"estimated N={estimated_n}. Partial rho and checkpoint were saved."
        )
    return times, rho, report


__all__ = ["run_hops_ensemble"]
