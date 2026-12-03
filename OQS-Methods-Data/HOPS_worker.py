"""Converge one MesoHOPS 1.7 sample, then average parallel trajectories."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import resource
import shutil
import sys
from dataclasses import replace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from HOPS_ensemble import run_hops_ensemble, _initial_state_ket
from HOPS_single_seed import construct_system
from HOPS_core import (Deadline, HOPSInputs, HOPSProblem, NumericalControls,
                       SystemDefinition, fit_bath, psi_to_rho,
                       trace_distance_curve)
from HOPS_resources import process_tree_memory


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    os.replace(temporary, path)


def settings(depth: int, dt: float, tau: float, tlen: float,
             delta: float | None, delta_s: float = 0.0,
             adaptive_update_step: int = 1,
             adaptive_f_discard: float = 0.2) -> dict:
    return dict(depth=int(depth), dt=float(dt), tau=float(tau), tlen=float(tlen),
                delta=None if delta is None else float(delta),
                delta_s=float(delta_s),
                adaptive_update_step=int(adaptive_update_step),
                adaptive_f_discard=float(adaptive_f_discard))


def hierarchy_depth_schedule(cfg: dict) -> list[int]:
    """Use coarse K increments through the configured boundary, then K+1."""
    coarse = list(range(
        cfg['hierarchy_start'], cfg['hierarchy_fine_start'] + 1,
        cfg['hierarchy_step']))
    fine = list(range(cfg['hierarchy_fine_start'] + 1,
                      cfg['hierarchy_limit'] + 1))
    return coarse + fine


def noise_quality(modes, tau: float, tlen: float, max_points: int) -> dict:
    """Measure the covariance change from FFT circulant-eigenvalue clipping."""
    count = math.ceil(tlen / tau) + 1
    if count > max_points:
        raise RuntimeError(f'FFT noise grid needs {count} points, limit is {max_points}')
    time_axis = np.arange(count) * tau
    correlation = sum(g * np.exp(-w * time_axis) for g, w in modes)
    angles = np.angle(correlation)
    rotation = np.exp(-1j * angles[-1] * np.arange(count) / (count - 1))
    rotated = correlation * rotation
    embedding = np.r_[rotated, np.conj(rotated[1:-1][::-1])]
    spectrum = np.fft.fft(embedding).real
    reconstructed = np.fft.ifft(np.maximum(spectrum, 0))[:count] / rotation
    difference = reconstructed - correlation
    tiny = np.finfo(float).tiny
    scale = max(float(np.max(np.abs(correlation))), tiny)
    return dict(noise_points=count,
                clipped_eigenvalues=int(np.count_nonzero(spectrum < 0)),
                covariance_relative_max=float(np.max(np.abs(difference)) / scale),
                covariance_relative_l2=float(np.linalg.norm(difference) /
                                             max(np.linalg.norm(correlation), tiny)),
                correlation_tail_relative=float(abs(correlation[-1]) / scale))


def stable_dt(problem: HOPSProblem, candidate: float,
              depth: int) -> tuple[float, list[dict]]:
    history = []
    for _ in range(32):
        step = problem.snap_dt(candidate)
        factor = problem.rk4_damping_amplification(depth, step)
        history.append(dict(dt=step, maximum_bare_pole_amplification=factor))
        if factor <= 1 + 1e-10:
            return step, history
        candidate = step / 2
    raise RuntimeError(f'could not find a stable RK4 step for hierarchy depth {depth}')


_PROBE_PROBLEM: HOPSProblem | None = None


def _initialize_probe_worker(problem: HOPSProblem) -> None:
    global _PROBE_PROBLEM
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                 'NUMEXPR_NUM_THREADS'):
        os.environ[name] = '1'
    _PROBE_PROBLEM = problem


def _run_probe_task(index: int, seed: int, spec: dict) -> tuple[int, np.ndarray, dict]:
    if _PROBE_PROBLEM is None:
        raise RuntimeError('probe worker was not initialized')
    _, psi, diagnostics = _PROBE_PROBLEM.run(
        spec['depth'], spec['dt'], seed, spec['tau'], spec['tlen'],
        spec['delta'], spec['delta_s'], spec['adaptive_update_step'],
        spec['adaptive_f_discard'], collect_diagnostics=True)
    diagnostics['worker_peak_rss_mib'] = (
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    return index, psi, diagnostics


class ProbeCache:
    """Validated, restartable cache with bounded parallel pilot execution."""

    def __init__(self, path: Path, problem: HOPSProblem, seed: int, count: int,
                 tolerance: float, max_workers: int):
        self.path, self.problem = path, problem
        self.tolerance = tolerance
        self.max_workers = max(1, int(max_workers))
        self.quality: dict[tuple[float, float], dict] = {}
        self.seeds = np.random.default_rng(seed).integers(
            0, 2**32 - 1, count, dtype=np.uint32)
        self.path.mkdir(parents=True, exist_ok=True)

    def _manifest(self, spec: dict) -> dict:
        return dict(schema=2, spec=spec,
                    seeds=[int(value) for value in self.seeds],
                    dimension=int(self.problem.dimension),
                    mesohops_version=self.problem.mesohops_version,
                    generalized_coupling=bool(self.problem.generalized_coupling))

    def _prepare_folder(self, label: str, spec: dict) -> Path:
        folder = self.path / label
        manifest_file = folder / 'manifest.json'
        expected = self._manifest(spec)
        if manifest_file.exists():
            try:
                saved = json.loads(manifest_file.read_text())
            except (OSError, json.JSONDecodeError):
                saved = None
            if saved != expected:
                # A depth can require a different stable dt in a later pair.
                # Keep both settings instead of deleting and recomputing one.
                digest = hashlib.sha256(json.dumps(
                    expected, sort_keys=True).encode()).hexdigest()[:12]
                folder = self.path / f'{label}__{digest}'
                manifest_file = folder / 'manifest.json'
        folder.mkdir(parents=True, exist_ok=True)
        if not manifest_file.exists():
            write_json(manifest_file, expected)
        return folder

    @staticmethod
    def _paths(folder: Path, index: int) -> tuple[Path, Path]:
        return folder / f'{index:04d}.npy', folder / f'{index:04d}.json'

    def _valid(self, folder: Path, index: int, spec: dict) -> bool:
        wave, diagnostic = self._paths(folder, index)
        if not wave.exists() or not diagnostic.exists():
            return False
        try:
            cached = np.load(wave, mmap_mode='r')
            expected = (self.problem.grid(spec['dt'])[0] + 1,
                        self.problem.dimension)
            json.loads(diagnostic.read_text())
            return bool(cached.shape == expected and np.all(np.isfinite(cached)))
        except (OSError, ValueError, json.JSONDecodeError):
            return False

    def _check_noise(self, spec: dict) -> None:
        key = (spec['tau'], spec['tlen'])
        if key not in self.quality:
            measured = noise_quality(self.problem.modes, *key,
                                     self.problem.controls.max_noise_points)
            self.quality[key] = measured
            if max(measured['covariance_relative_max'],
                   measured['covariance_relative_l2']) > self.tolerance:
                raise RuntimeError(
                    f'FFT covariance error exceeds {self.tolerance}: {measured}')

    def _store(self, folder: Path, label: str, index: int,
               psi: np.ndarray, diagnostics: dict) -> None:
        wave, diagnostic = self._paths(folder, index)
        temporary = wave.with_name(f'.{wave.name}.{os.getpid()}.tmp.npy')
        try:
            np.save(temporary, psi)
            os.replace(temporary, wave)
        finally:
            temporary.unlink(missing_ok=True)
        write_json(diagnostic, diagnostics)
        print(f'probe {label}: seed {index + 1}/{len(self.seeds)} complete',
              flush=True)

    def ensure_many(self, requests: list[tuple[str, dict]], count: int) -> None:
        jobs = []
        folders = {}
        for label, spec in requests:
            self._check_noise(spec)
            folder = self._prepare_folder(label, spec)
            folders[label] = folder
            for index in range(count):
                if not self._valid(folder, index, spec):
                    wave, diagnostic = self._paths(folder, index)
                    wave.unlink(missing_ok=True)
                    diagnostic.unlink(missing_ok=True)
                    jobs.append((label, index, int(self.seeds[index]), spec))
        if not jobs:
            return
        estimated = max((self.problem.grid(spec['dt'])[0] + 1)
                        * self.problem.dimension * 16 for _, _, _, spec in jobs)
        if shutil.disk_usage(self.path).free < 2 * estimated * len(jobs):
            raise RuntimeError('insufficient free disk space for pilot cache')
        if self.max_workers == 1:
            _initialize_probe_worker(self.problem)
            for label, index, seed, spec in jobs:
                _, psi, diagnostics = _run_probe_task(index, seed, spec)
                self._store(folders[label], label, index, psi, diagnostics)
            return
        context = mp.get_context('spawn')
        with ProcessPoolExecutor(max_workers=self.max_workers, mp_context=context,
                                 initializer=_initialize_probe_worker,
                                 initargs=(self.problem,)) as executor:
            futures = {
                executor.submit(_run_probe_task, index, seed, spec): (label, index)
                for label, index, seed, spec in jobs
            }
            for future in as_completed(futures):
                label, index = futures[future]
                _, psi, diagnostics = future.result()
                self._store(folders[label], label, index, psi, diagnostics)

    def curve(self, label: str, index: int, spec: dict) -> np.ndarray:
        folder = self._prepare_folder(label, spec)
        return np.load(self._paths(folder, index)[0], mmap_mode='r')

    def diagnostics(self, label: str, count: int, spec: dict) -> dict:
        self.ensure_many([(label, spec)], count)
        folder = self._prepare_folder(label, spec)
        values = [json.loads(self._paths(folder, index)[1].read_text())
                  for index in range(count)]
        return aggregate_diagnostics(values)

    def compare_count(self, old: str, new: str, a: dict, b: dict,
                      tolerance: float, count: int,
                      metric: str = 'density_elements') -> dict:
        self.ensure_many([(old, a), (new, b)], count)
        total = second = None
        for index in range(count):
            left = self.curve(old, index, a)
            right = self.curve(new, index, b)
            if left.shape[0] != right.shape[0]:
                if right.shape[0] == 2 * (left.shape[0] - 1) + 1:
                    right = right[::2]
                elif left.shape[0] == 2 * (right.shape[0] - 1) + 1:
                    left = left[::2]
                else:
                    raise RuntimeError('probe grids are not nested')
            diff = psi_to_rho(np.asarray(left)) - psi_to_rho(np.asarray(right))
            if total is None:
                total = np.zeros_like(diff)
                second = np.zeros_like(diff.real)
            total += diff
            second += np.abs(diff) ** 2
        mean = total / count
        max_trace_distance = float(
            trace_distance_curve(mean, np.zeros_like(mean)).max())
        variance = np.maximum((second - np.abs(total) ** 2 / count) /
                              max(count - 1, 1), 0.0)
        if metric == 'density_elements':
            observed = float(np.max(np.abs(mean)))
            uncertainty = float(2 * np.sqrt(np.max(variance) / count))
        elif metric == 'trace_distance':
            observed = max_trace_distance
            uncertainty = float(np.sqrt(mean.shape[-1]) * np.sqrt(np.max(np.sum(
                variance, axis=(-2, -1))) / count))
        else:
            raise ValueError(f'unsupported comparison metric {metric}')
        return dict(comparison_metric=metric,
                    metric_observed=observed,
                    max_density_element_difference=float(np.max(np.abs(mean))),
                    max_trace_distance=max_trace_distance,
                    paired_2se_bound=uncertainty,
                    upper_diagnostic=observed + uncertainty,
                    tolerance=tolerance, pilot_trajectories=count,
                    passed=observed + uncertainty <= tolerance)

    def compare_progressive(self, old: str, new: str, a: dict, b: dict,
                            tolerance: float, schedule: list[int],
                            metric: str = 'density_elements',
                            screen_factor: float | None = None) -> dict:
        history = []
        for count in schedule:
            result = self.compare_count(
                old, new, a, b, tolerance, count, metric)
            history.append(result)
            print(f'paired {old} vs {new}, N={count}: {result}', flush=True)
            if result['passed']:
                break
            if (count == schedule[0] and screen_factor is not None
                    and result['metric_observed'] > screen_factor * tolerance):
                result['screened_out'] = True
                print(f'paired {old} vs {new}: screened after N={count}',
                      flush=True)
                break
        return dict(**history[-1], progressive_checks=history)


def aggregate_diagnostics(values: list[dict]) -> dict:
    if not values:
        raise ValueError('no diagnostics to aggregate')
    peaks = [v['worker_peak_rss_mib'] for v in values
             if v.get('worker_peak_rss_mib') is not None]
    return dict(
        trajectories=len(values),
        max_active_states=max(v['max_active_states'] for v in values),
        mean_active_states=float(np.mean([v['mean_active_states'] for v in values])),
        max_active_state_fraction=max(v['max_active_state_fraction'] for v in values),
        mean_active_state_fraction=float(np.mean(
            [v['mean_active_state_fraction'] for v in values])),
        max_active_auxiliaries=max(v['max_active_auxiliaries'] for v in values),
        mean_active_auxiliaries=float(np.mean(
            [v['mean_active_auxiliaries'] for v in values])),
        max_occupied_hierarchy_depth=max(
            v['max_occupied_hierarchy_depth'] for v in values),
        hierarchy_boundary_hit=any(v['hierarchy_boundary_hit'] for v in values),
        max_worker_peak_rss_mib=max(peaks) if peaks else None,
        mesohops_version=values[0]['mesohops_version'],
        generalized_offdiagonal_coupling=values[0][
            'generalized_offdiagonal_coupling'])


def converge(path: Path, physical: dict, t_end: float, cfg: dict,
             budget: int, phase: str = 'all') -> dict:
    stage_file = path / 'stages.json'
    state = json.loads(stage_file.read_text()) if stage_file.exists() else {}
    if phase == 'ensemble' and 'frozen_parameters' not in state:
        raise RuntimeError(
            'stage 7 requested before stages 1-6 froze numerical parameters')
    bath_was_missing = 'bath' not in state
    inputs = HOPSInputs(physical['coupling_alpha'], physical['omega_c'],
                        physical['omega0'], physical['temperature'],
                        physical['system_d'], physical['spectral_s'], t_end)
    model = inputs.as_physical_model()
    controls = NumericalControls(
        bath_rel_l2_tol=cfg['bath_l2_tolerance'],
        bath_rel_max_tol=cfg['bath_max_tolerance'],
        bath_nr_max=cfg['bath_max_nr'],
        walltime_seconds=cfg['max_trial_seconds'])
    if 'bath' not in state:
        print('stage 1/7: fitting bath C(t)', flush=True)
        modes, bath, _ = fit_bath(model, controls)
        state['bath'] = dict(report=bath,
                             modes=[[g.real, g.imag, w.real, w.imag]
                                    for g, w in modes])
        write_json(stage_file, state)
    previous_setup = state.get('numerical_setup', {})
    bath_tolerance_changed = (not bath_was_missing and (
        previous_setup.get('bath_l2_tolerance') != cfg['bath_l2_tolerance']
        or previous_setup.get('bath_max_tolerance')
        != cfg['bath_max_tolerance']))
    if bath_tolerance_changed:
        print('stage 1/7: refitting bath C(t) for updated tolerance',
              flush=True)
        modes, bath_report, _ = fit_bath(model, controls)
        state['bath'] = dict(
            report=bath_report,
            modes=[[g.real, g.imag, w.real, w.imag] for g, w in modes])
        write_json(stage_file, state)
    modes = [(complex(*item[:2]), complex(*item[2:]))
             for item in state['bath']['modes']]
    qsystem = construct_system(physical['system_d'], physical['omega0'])
    system = SystemDefinition(np.asarray(qsystem['H_sys'].full(), complex),
                              np.asarray(qsystem['System_coupling'].full(), complex),
                              _initial_state_ket(physical['system_d']))
    problem = HOPSProblem(model, controls, modes,
                          Deadline(cfg['max_trial_seconds']), system)
    if not problem.generalized_coupling or problem.basis_transformed:
        raise RuntimeError('benchmark requires MesoHOPS >=1.6 generalized coupling')

    # A correlation expansion can meet its pointwise fit tolerance while not
    # being positive semidefinite under MesoHOPS' FFT circulant embedding.
    # Select the first even expansion order satisfying both requirements on
    # every hierarchy-stability grid that this campaign may use.  Circulant
    # clipping is not monotonic in TAU, so checking only the finest grid can
    # miss a failure on the coarser starting hierarchy.
    while True:
        preflight_tlen = t_end + 2 * problem.snap_dt(cfg['dt'])
        grid_checks = []
        for preflight_depth in hierarchy_depth_schedule(cfg):
            preflight_dt, _ = stable_dt(
                problem, cfg['dt'], preflight_depth)
            preflight_tau = cfg['noise_tau_factor'] * preflight_dt
            preflight_quality = noise_quality(
                modes, preflight_tau, preflight_tlen,
                controls.max_noise_points)
            error = max(preflight_quality['covariance_relative_max'],
                        preflight_quality['covariance_relative_l2'])
            grid_checks.append(dict(
                hierarchy_depth=preflight_depth, dt=preflight_dt,
                noise_tau=preflight_tau, covariance=preflight_quality,
                error=error,
                passed=error <= cfg['noise_covariance_tolerance']))
        worst_check = max(grid_checks, key=lambda item: item['error'])
        preflight_error = worst_check['error']
        if preflight_error <= cfg['noise_covariance_tolerance']:
            state['bath']['report']['noise_preflight'] = dict(
                noise_tlen=preflight_tlen,
                tolerance=cfg['noise_covariance_tolerance'],
                grid_checks=grid_checks,
                maximum_error=preflight_error,
                worst_hierarchy_depth=worst_check['hierarchy_depth'],
                passed=True)
            state['bath']['report']['selection_basis'] = (
                'correlation_error_and_fft_covariance')
            write_json(stage_file, state)
            break
        current_order = int(state['bath']['report']['Nr'])
        next_order = current_order + 2
        if next_order > cfg['bath_max_nr']:
            raise RuntimeError(
                'bath expansion met correlation-fit tolerance but no order '
                f'up to Nr={cfg["bath_max_nr"]} met FFT covariance tolerance '
                f'{cfg["noise_covariance_tolerance"]}; last quality '
                f'{worst_check}')
        print(
            f'bath Nr={current_order} fails FFT covariance tolerance '
            f'({preflight_error:.3e}>{cfg["noise_covariance_tolerance"]:.3e}); '
            f'trying Nr={next_order}', flush=True)
        retry_controls = replace(controls, bath_fixed_nr=next_order)
        modes, bath_report, _ = fit_bath(model, retry_controls)
        state = dict(bath=dict(
            report=bath_report,
            modes=[[g.real, g.imag, w.real, w.imag] for g, w in modes]))
        write_json(stage_file, state)
        shutil.rmtree(path / 'probe_cache', ignore_errors=True)
        problem = HOPSProblem(model, controls, modes,
                              Deadline(cfg['max_trial_seconds']), system)

    numerical_setup = dict(
        workflow_schema=7, mesohops_version=problem.mesohops_version,
        bath_selection='error_against_exact_correlation',
        propagation_basis='original_sparse_basis', requested_dt=cfg['dt'],
        adaptive_delta=cfg['adaptive_delta'],
        adaptive_update_step=cfg['adaptive_update_step'],
        adaptive_f_discard=cfg['adaptive_f_discard'],
        bath_l2_tolerance=cfg['bath_l2_tolerance'],
        bath_max_tolerance=cfg['bath_max_tolerance'],
        noise_covariance_tolerance=cfg['noise_covariance_tolerance'],
        hierarchy_selection_policy=cfg['production_depth_policy'],
        hierarchy_start=cfg['hierarchy_start'],
        integration_step_selection_policy='validated_coarse',
        benchmark_t_end=min(t_end, cfg['benchmark_t_end']),
        adaptive_saturation_fraction=cfg['adaptive_saturation_fraction'],
        hierarchy_tolerance=cfg['hierarchy_tolerance'],
        fallback_tolerance=cfg['fallback_tolerance'],
        pilot_seed_schedule=cfg['pilot_seed_schedule'],
        pilot_workers=cfg['pilot_workers'])
    if state.get('numerical_setup') != numerical_setup:
        bath = state['bath']
        old_ensemble = path / 'ensemble'
        if old_ensemble.exists():
            index = 1
            archive = path / 'ensemble_legacy_workflow_1'
            while archive.exists():
                index += 1
                archive = path / f'ensemble_legacy_workflow_{index}'
            os.replace(old_ensemble, archive)
            print(f'archived incompatible ensemble as {archive.name}', flush=True)
        state = dict(bath=bath, numerical_setup=numerical_setup)
        shutil.rmtree(path / 'probe_cache', ignore_errors=True)
        write_json(stage_file, state)
        modes = [(complex(*item[:2]), complex(*item[2:]))
                 for item in bath['modes']]
        problem = HOPSProblem(model, controls, modes,
                              Deadline(cfg['max_trial_seconds']), system)

    schedule = cfg['pilot_seed_schedule']
    pilot_seed = cfg['seed'] + int(path.name) + 10_000_000
    cache = ProbeCache(path / 'probe_cache' / 'full', problem, pilot_seed, schedule[-1],
                       cfg['noise_covariance_tolerance'], cfg['pilot_workers'])
    benchmark_delta = cfg['adaptive_delta']
    adaptive_options = dict(
        adaptive_update_step=cfg['adaptive_update_step'],
        adaptive_f_discard=cfg['adaptive_f_discard'])
    tlen = t_end + 2 * problem.snap_dt(cfg['dt'])

    if 'adaptive_benchmark' not in state:
        print('stage 2/7: one fixed-noise adaptive benchmark', flush=True)
        benchmark_end = min(t_end, cfg['benchmark_t_end'])
        benchmark_model = HOPSInputs(
            physical['coupling_alpha'], physical['omega_c'], physical['omega0'],
            physical['temperature'], physical['system_d'], physical['spectral_s'],
            benchmark_end).as_physical_model()
        benchmark_problem = HOPSProblem(
            benchmark_model, controls, modes, Deadline(cfg['max_trial_seconds']), system)
        benchmark_cache = ProbeCache(
            path / 'probe_cache' / 'short_adaptive', benchmark_problem, pilot_seed,
            cfg['benchmark_seeds'], cfg['noise_covariance_tolerance'],
            cfg['pilot_workers'])
        depth = cfg['hierarchy_start']
        dt, stability = stable_dt(benchmark_problem, cfg['dt'], depth)
        # The state propagation is deliberately short, but the FFT_FILTER
        # circulant embedding still needs the full noise record so that C(t)
        # is negligible at its periodic boundary.  Truncating TLEN to the
        # benchmark interval causes covariance-eigenvalue clipping.
        benchmark_tlen = tlen
        spec = settings(depth, dt, cfg['noise_tau_factor'] * dt,
                        benchmark_tlen, benchmark_delta, benchmark_delta,
                        **adaptive_options)
        label = f'benchmark_K{depth}'
        diagnostics = benchmark_cache.diagnostics(
            label, cfg['benchmark_seeds'], spec)
        full_auxiliaries = math.comb(len(modes) + depth, depth)
        hierarchy_fraction = diagnostics['max_active_auxiliaries'] / full_auxiliaries
        state_saturated = (
            diagnostics['mean_active_state_fraction']
            >= cfg['adaptive_saturation_fraction'])
        hierarchy_saturated = (
            hierarchy_fraction >= cfg['adaptive_saturation_fraction'])
        selected_delta_a: float | None = benchmark_delta
        selected_delta_s = benchmark_delta
        fallback = dict(attempted=False, accepted=False)
        if state_saturated:
            # A full system-state basis makes state adaptivity pure overhead.
            # A full shallow hierarchy, however, means that K must be raised;
            # it is not a reason to allocate the full static high-K hierarchy.
            fallback_delta_a = benchmark_delta
            fallback_delta_s = 0.0 if state_saturated else benchmark_delta
            fallback_spec = settings(
                depth, dt, cfg['noise_tau_factor'] * dt, benchmark_tlen,
                fallback_delta_a, fallback_delta_s, **adaptive_options)
            fallback_result = benchmark_cache.compare_count(
                label, f'benchmark_fallback_K{depth}', spec, fallback_spec,
                cfg['fallback_tolerance'], cfg['benchmark_seeds'],
                cfg['comparison_metric'])
            fallback_diagnostics = benchmark_cache.diagnostics(
                f'benchmark_fallback_K{depth}', cfg['benchmark_seeds'],
                fallback_spec)
            fallback = dict(
                attempted=True, accepted=fallback_result['passed'],
                reason='system-state basis saturation',
                proposed_delta_a=fallback_delta_a,
                proposed_delta_s=fallback_delta_s,
                comparison=fallback_result,
                diagnostics=fallback_diagnostics)
            print(f'adaptive fallback validation: {fallback}', flush=True)
            if fallback_result['passed']:
                selected_delta_a = fallback_delta_a
                selected_delta_s = fallback_delta_s
        print(f'adaptive benchmark K={depth}: {diagnostics}', flush=True)
        state['adaptive_benchmark'] = dict(
            reference_delta_a=benchmark_delta,
            reference_delta_s=benchmark_delta,
            selected_delta_a=selected_delta_a,
            selected_delta_s=selected_delta_s,
            selected_start_depth=depth,
            t_end=benchmark_end, seeds=cfg['benchmark_seeds'],
            rk4_stability=stability, diagnostics=diagnostics,
            full_auxiliaries=full_auxiliaries,
            maximum_active_auxiliary_fraction=hierarchy_fraction,
            state_basis_saturated=state_saturated,
            hierarchy_basis_saturated=hierarchy_saturated,
            fallback=fallback)
        write_json(stage_file, state)

    delta_a = state['adaptive_benchmark']['selected_delta_a']
    delta_s = state['adaptive_benchmark']['selected_delta_s']
    if 'hierarchy' not in state:
        print('stages 3-4/7: active-basis diagnostics and paired K validation',
              flush=True)
        progress = state.get('hierarchy_progress', {})
        start_depth = state['adaptive_benchmark']['selected_start_depth']
        lower = int(progress.get('lower', start_depth))
        depth_schedule = hierarchy_depth_schedule(cfg)
        if lower not in depth_schedule:
            raise RuntimeError(
                f'saved hierarchy depth K{lower} is outside the current schedule')
        checks = list(progress.get('checks', []))
        if checks and any(
                item.get('comparison_metric') != cfg['comparison_metric']
                or item.get('tolerance') != cfg['hierarchy_tolerance']
                for item in checks):
            state['legacy_hierarchy_checks'] = checks
            # Re-evaluate only the last two pairs under the new metric. This
            # reuses K8/K10/K12 caches without repeating the obviously coarse
            # K6 screen from the earlier trace-distance campaign.
            lower_index = depth_schedule.index(lower)
            start_index = depth_schedule.index(start_depth)
            lower = depth_schedule[max(start_index, lower_index - 2)]
            checks = []
            state['hierarchy_progress'] = dict(lower=lower, checks=checks)
            write_json(stage_file, state)
        while depth_schedule.index(lower) + 1 < len(depth_schedule):
            higher = depth_schedule[depth_schedule.index(lower) + 1]
            dt, stability = stable_dt(problem, cfg['dt'], higher)
            tau = cfg['noise_tau_factor'] * dt
            low_spec = settings(lower, dt, tau, tlen, delta_a, delta_s,
                                **adaptive_options)
            high_spec = settings(higher, dt, tau, tlen, delta_a, delta_s,
                                 **adaptive_options)
            result = cache.compare_progressive(
                f'hierarchy_K{lower}', f'hierarchy_K{higher}', low_spec, high_spec,
                cfg['hierarchy_tolerance'], schedule,
                cfg['comparison_metric'], cfg['hierarchy_screen_factor'])
            diagnostics = cache.diagnostics(
                f'hierarchy_K{higher}', result['pilot_trajectories'], high_spec)
            accepted = result['passed']
            checks.append(dict(lower=lower, higher=higher, dt=dt,
                               rk4_stability=stability,
                               active_basis=diagnostics, accepted=accepted,
                               **result))
            state['hierarchy_progress'] = dict(lower=higher, checks=checks)
            write_json(stage_file, state)
            if accepted:
                if cfg['production_depth_policy'] == 'validated_lower':
                    production_depth = lower
                    production_diagnostics = cache.diagnostics(
                        f'hierarchy_K{lower}', result['pilot_trajectories'],
                        low_spec)
                else:
                    production_depth = higher
                    production_diagnostics = diagnostics
                state['hierarchy'] = dict(
                    depth=production_depth, reference_depth=higher,
                    dt=dt, checks=checks, validation=checks[-1],
                    active_basis=production_diagnostics,
                    production_depth_policy=cfg['production_depth_policy'])
                state.pop('hierarchy_progress', None)
                write_json(stage_file, state)
                break
            lower = higher
        if 'hierarchy' not in state:
            raise RuntimeError(
                'successive-K hierarchy comparison did not converge through '
                f'K{cfg["hierarchy_limit"]}')

    depth = state['hierarchy']['depth']
    if 'basis_strategy' not in state:
        adaptive_diagnostics = state['hierarchy']['active_basis']
        full_auxiliaries = math.comb(len(modes) + depth, depth)
        mean_fraction = (adaptive_diagnostics['mean_active_auxiliaries'] /
                         full_auxiliaries)
        maximum_fraction = (adaptive_diagnostics['max_active_auxiliaries'] /
                            full_auxiliaries)
        static_feasible = full_auxiliaries <= controls.max_auxiliaries
        saturated = bool(
            delta_a is not None
            and max(mean_fraction, maximum_fraction)
            >= cfg['adaptive_saturation_fraction'])
        comparison = None
        static_diagnostics = None
        selected_static = False
        selected_label = f'hierarchy_K{depth}'
        if saturated and static_feasible:
            dt = state['hierarchy']['dt']
            tau = cfg['noise_tau_factor'] * dt
            adaptive_spec = settings(
                depth, dt, tau, tlen, delta_a, delta_s,
                **adaptive_options)
            static_spec = settings(
                depth, dt, tau, tlen, None, 0.0,
                **adaptive_options)
            static_label = f'static_K{depth}'
            comparison = cache.compare_count(
                f'hierarchy_K{depth}', static_label,
                adaptive_spec, static_spec, cfg['hierarchy_tolerance'], 1,
                cfg['comparison_metric'])
            static_diagnostics = cache.diagnostics(
                static_label, 1, static_spec)
            selected_static = bool(comparison['passed'])
            if selected_static:
                delta_a = None
                delta_s = 0.0
                selected_label = static_label
            print('adaptive/static saturation validation: '
                  f'{comparison}', flush=True)
        state['basis_strategy'] = dict(
            saturation_threshold=cfg['adaptive_saturation_fraction'],
            full_auxiliaries=full_auxiliaries,
            mean_active_auxiliary_fraction=mean_fraction,
            maximum_active_auxiliary_fraction=maximum_fraction,
            saturation_detected=saturated,
            static_feasible=static_feasible,
            comparison=comparison,
            adaptive_diagnostics=adaptive_diagnostics,
            static_diagnostics=static_diagnostics,
            selected='static' if selected_static else 'adaptive',
            selected_label=selected_label,
            selected_delta_a=delta_a,
            selected_delta_s=delta_s)
        write_json(stage_file, state)
    else:
        strategy = state['basis_strategy']
        delta_a = strategy['selected_delta_a']
        delta_s = strategy['selected_delta_s']

    if 'grid' not in state:
        print('stage 5/7: integration-step and noise-step pilots', flush=True)
        coarse = state['hierarchy']['dt']
        fixed_tau = cfg['noise_tau_factor'] * coarse
        dt_checks = []
        # The accepted high-K hierarchy trajectories have exactly this coarse
        # grid, noise grid and seed list. Reuse them as the first dt setting.
        coarse_label = state['basis_strategy']['selected_label']
        selected_dt = None
        selected_label = None
        for index in range(cfg['max_grid_refinements']):
            coarse_steps = problem.grid(coarse)[0]
            fine = problem.model.t_end / (2 * coarse_steps)
            if problem.grid(fine)[0] + 1 > controls.max_time_points:
                raise RuntimeError('integration refinement exceeds time-point limit')
            fine_label = f'dt_{index}_fine'
            result = cache.compare_progressive(
                coarse_label, fine_label,
                settings(depth, coarse, fixed_tau, tlen, delta_a, delta_s,
                         **adaptive_options),
                settings(depth, fine, fixed_tau, tlen, delta_a, delta_s,
                         **adaptive_options),
                cfg['dt_tolerance'], schedule, cfg['comparison_metric'],
                cfg['hierarchy_screen_factor'])
            dt_checks.append(dict(coarse=coarse, fine=fine, **result))
            if result['passed']:
                # Agreement with the refined result certifies the coarser
                # value; the fine trajectory is the convergence reference.
                selected_dt = coarse
                selected_label = coarse_label
                break
            coarse = fine
            coarse_label = fine_label
        if not dt_checks[-1]['passed']:
            raise RuntimeError('integration step did not converge')
        selected_spec = settings(
            depth, selected_dt, fixed_tau, tlen, delta_a, delta_s,
            **adaptive_options)
        resource_diagnostics = cache.diagnostics(
            selected_label, result['pilot_trajectories'], selected_spec)
        coarse_tau = fixed_tau
        tau_checks = []
        selected_tau = None
        fastest_rate = max(abs(w) for _, w in modes)
        # Same integer seeds on different FFT lengths do not define paired
        # stochastic paths. Validate the noise grid itself instead: it must
        # resolve the fastest bath pole, contain every RK4 midpoint, and meet
        # the measured covariance-clipping tolerance.
        for index in range(cfg['max_noise_refinements'] + 1):
            quality = noise_quality(
                modes, coarse_tau, tlen, controls.max_noise_points)
            midpoint_ratio = (selected_dt / 2) / coarse_tau
            midpoint_aligned = bool(np.isclose(
                midpoint_ratio, round(midpoint_ratio), rtol=0, atol=1e-8)
                and midpoint_ratio >= 1)
            bath_resolution = float(fastest_rate * coarse_tau)
            passed = bool(
                midpoint_aligned
                and bath_resolution <= cfg['noise_resolution_limit']
                and max(quality['covariance_relative_max'],
                        quality['covariance_relative_l2'])
                <= cfg['noise_covariance_tolerance'])
            tau_checks.append(dict(
                noise_tau=coarse_tau,
                rk4_midpoint_ratio=midpoint_ratio,
                rk4_midpoint_aligned=midpoint_aligned,
                fastest_bath_dimensionless_step=bath_resolution,
                resolution_limit=cfg['noise_resolution_limit'],
                covariance_tolerance=cfg['noise_covariance_tolerance'],
                covariance=quality, passed=passed))
            print(f'noise-grid validation: {tau_checks[-1]}', flush=True)
            if passed:
                selected_tau = coarse_tau
                break
            coarse_tau /= 2
        if selected_tau is None:
            raise RuntimeError('noise grid did not meet covariance and resolution limits')
        state['grid'] = dict(dt=selected_dt, noise_tau=selected_tau,
                             noise_tlen=tlen, dt_checks=dt_checks,
                             noise_checks=tau_checks,
                             resource_diagnostics=resource_diagnostics,
                             noise_validation='covariance_resolution_and_rk4_alignment')
        write_json(stage_file, state)

    grid = state['grid']
    quality = noise_quality(modes, grid['noise_tau'], grid['noise_tlen'],
                            controls.max_noise_points)
    if max(quality['covariance_relative_max'],
           quality['covariance_relative_l2']) > cfg['noise_covariance_tolerance']:
        raise RuntimeError('final FFT covariance error exceeds noise tolerance')
    state['noise_quality'] = quality
    state['frozen_parameters'] = dict(
        hierarchy_depth=depth, dt=grid['dt'], noise_tau=grid['noise_tau'],
        noise_tlen=grid['noise_tlen'], delta_a=delta_a, delta_s=delta_s,
        adaptive_update_step=cfg['adaptive_update_step'],
        adaptive_f_discard=cfg['adaptive_f_discard'],
        worker_policy='all_available_cores_subject_to_memory')
    write_json(stage_file, state)
    print(f'stage 6/7: froze numerical parameters {state["frozen_parameters"]}',
          flush=True)
    shutil.rmtree(path / 'probe_cache', ignore_errors=True)

    if phase == 'prepare':
        return dict(prepared=True, frozen_parameters=state['frozen_parameters'])

    # Size the final pool from memory that is still resident.  ru_maxrss is a
    # historical high-water mark and retains the earlier K+2 reference peak
    # after that hierarchy has been released, unnecessarily suppressing the
    # production worker count.
    parent_rss_mib, _ = process_tree_memory(os.getpid())
    measured_worker_mib = grid.get('resource_diagnostics', {}).get(
        'max_worker_peak_rss_mib')
    if measured_worker_mib is not None:
        safe_worker_mib = measured_worker_mib * cfg['memory_safety_factor']
    else:
        safe_worker_mib = parent_rss_mib * 1.5
    usable_mib = max(
        0, 0.9 * budget - parent_rss_mib - cfg['worker_overhead_mib'])
    memory_workers = int(usable_mib // max(safe_worker_mib, 1))
    if memory_workers < 1:
        raise RuntimeError(
            f'no trajectory worker fits safely: budget={budget} MiB, '
            f'parent_rss={parent_rss_mib:.1f} MiB, '
            f'measured_worker_peak={measured_worker_mib} MiB')
    available_cores = len(os.sched_getaffinity(0))
    workers = min(cfg['max_workers'], available_cores, memory_workers)
    print(f'stage 7/7: final ensemble with {workers} parallel worker(s)',
          flush=True)
    _, _, report = run_hops_ensemble(
        omega0=physical['omega0'], alpha=physical['coupling_alpha'],
        omega_c=physical['omega_c'], temperature=physical['temperature'],
        spectral_s=physical['spectral_s'], system_d=physical['system_d'],
        seed=cfg['seed'] + int(path.name), t_end=t_end,
        target_2se=cfg['target_2se'],
        minimum_trajectories=cfg['minimum_trajectories'],
        batch_size=cfg['batch_size'],
        variance_pilot_trajectories=cfg['variance_pilot_trajectories'],
        checkpoint_interval=cfg['checkpoint_interval'],
        maximum_trajectories=cfg['maximum_trajectories'],
        max_workers=workers, dt=grid['dt'], hierarchy_depth=depth,
        bath_l2_tolerance=cfg['bath_l2_tolerance'],
        bath_max_tolerance=cfg['bath_max_tolerance'],
        bath_max_nr=cfg['bath_max_nr'], output_dir=path / 'ensemble', resume=True,
        noise_tau=grid['noise_tau'], noise_tlen=grid['noise_tlen'],
        delta_a=delta_a, delta_s=delta_s,
        adaptive_update_step=cfg['adaptive_update_step'],
        adaptive_f_discard=cfg['adaptive_f_discard'],
        prefit=(modes, state['bath']['report']),
        output_stride=cfg['output_stride'], raise_on_unconverged=False)
    report['deterministic_convergence_checked'] = True
    report['numerically_converged'] = bool(
        report['statistically_converged'] and report['physicality']['passed']
        and quality['covariance_relative_max']
        <= cfg['noise_covariance_tolerance'])
    report['convergence_stages'] = {key: value for key, value in state.items()
                                    if key != 'bath'}
    report['convergence_stages']['bath'] = state['bath']['report']
    report['sample_id'] = int(path.name)
    report['memory_budget_mib'] = budget
    write_json(path / 'ensemble' / 'report.json', report)
    return report


def main() -> None:
    request = json.loads(Path(sys.argv[1]).read_text())
    path = Path(request['path'])
    try:
        phase = request.get('phase', 'all')
        report = converge(path, request['physical'], request['t_end'],
                          request['config'], request['budget_mib'], phase)
        if phase == 'prepare':
            outcome = 'prepared'
        else:
            outcome = ('converged' if report['numerically_converged'] else
                       'nonphysical' if not report['physicality']['passed']
                       else 'unconverged')
        result = dict(outcome=outcome, report=report)
    except Exception as error:
        import traceback
        traceback.print_exc()
        result = dict(outcome='failed', reason=f'{type(error).__name__}: {error}')
    write_json(path / 'worker_result.json', result)


if __name__ == '__main__':
    main()
