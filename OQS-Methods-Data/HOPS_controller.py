"""Serial HOPS sample runner with a supervised, memory-bounded Python worker."""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from HOPS_resources import memory_mib, process_tree_memory

HERE = Path(__file__).resolve().parent


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    os.replace(temporary, path)


def publish_trajectory(source: Path, destination: Path, sample_id: int,
                       physical: dict, t_end: float, report: dict) -> None:
    """Atomically publish the common, pickle-free ML trajectory schema."""
    import numpy as np

    physical_parameters = dict(
        alpha=physical['coupling_alpha'], d=physical['system_d'],
        omega0=physical['omega0'], omega_c=physical['omega_c'],
        T=physical['temperature'], s=physical['spectral_s'],
        t_max=t_end)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(
        f'.{destination.stem}.{os.getpid()}.tmp.npz')
    try:
        with np.load(source, allow_pickle=False) as data:
            times = np.asarray(data['times'], dtype=np.float64)
            rho = np.asarray(data['rho'], dtype=np.complex128)
        np.savez_compressed(
            temporary,
            id=np.asarray(sample_id, dtype=np.int64),
            method=np.asarray('HOPS', dtype=np.str_),
            times=times,
            rho=rho,
            physical_parameters=np.asarray(json.dumps(
                physical_parameters, sort_keys=True)),
            convergence_parameters=np.asarray(json.dumps(
                report, sort_keys=True)),
            runtime=np.asarray(report['runtime_seconds'], dtype=np.float64))
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def rows_from_csv(path: Path) -> list[dict]:
    with path.open(newline='', encoding='utf-8') as stream:
        rows = [row for row in csv.DictReader(stream)
                if row.get('Type', '').strip().upper() == 'HOPS']
    ids = [row['sample_id'] for row in rows]
    if not ids or len(set(ids)) != len(ids) or any(not x.isdecimal() or int(x) < 1 for x in ids):
        raise ValueError('samples need unique, positive HOPS sample_id values')
    return rows


def physical_parameters(row: dict, omega0: float) -> dict:
    alpha, s, memory, beta = (float(row[x]) for x in
                               ('coupling_alpha', 'spectral_s', 'Memory', 'beta'))
    dimension = int(row['system_d'])
    if (not all(math.isfinite(x) and x > 0 for x in (omega0, alpha, s, memory))
            or dimension < 2 or math.isnan(beta) or beta <= 0):
        raise ValueError(f'invalid physical parameters for sample {row["sample_id"]}')
    t_max = float(row['t_max'])
    if not math.isfinite(t_max) or t_max <= 0:
        raise ValueError('t_max must be finite and positive')
    return dict(omega0=omega0, coupling_alpha=alpha, spectral_s=s,
                system_d=dimension, omega_c=omega0/memory,
                temperature=0.0 if math.isinf(beta) else omega0/beta, t_max=t_max)


def end_time(p: dict, cfg: dict) -> float:
    return p['t_max']


def read_config(path: Path) -> dict:
    cfg = json.loads(path.read_text())
    positive = ('omega0', 'dt', 'bath_l2_tolerance', 'bath_max_tolerance',
                'noise_tau_factor', 'adaptive_delta', 'hierarchy_tolerance',
                'dt_tolerance', 'target_2se', 'noise_covariance_tolerance',
                'max_trial_seconds', 'memory_poll_seconds', 'benchmark_t_end',
                'adaptive_saturation_fraction', 'fallback_tolerance')
    positive += ('noise_resolution_limit', 'memory_safety_factor',
                 'adaptive_f_discard')
    for name in positive:
        if not math.isfinite(float(cfg[name])) or cfg[name] <= 0:
            raise ValueError(f'{name} must be finite and positive')
    integer = ('hierarchy_start', 'hierarchy_step', 'hierarchy_fine_start',
               'hierarchy_limit', 'bath_max_nr',
               'benchmark_seeds', 'pilot_workers',
               'adaptive_update_step',
               'max_grid_refinements', 'max_noise_refinements',
               'minimum_trajectories', 'batch_size', 'maximum_trajectories',
               'variance_pilot_trajectories', 'checkpoint_interval',
               'max_workers', 'output_stride', 'worker_memory_mib', 'system_reserve_mib')
    for name in integer:
        if isinstance(cfg[name], bool) or not isinstance(cfg[name], int) or cfg[name] < 1:
            raise ValueError(f'{name} must be a positive integer')
    schedule = cfg['pilot_seed_schedule']
    if (cfg['hierarchy_limit'] <= cfg['hierarchy_start']
            or not cfg['hierarchy_start'] <= cfg['hierarchy_fine_start'] < cfg['hierarchy_limit']
            or (cfg['hierarchy_fine_start'] - cfg['hierarchy_start']) % cfg['hierarchy_step']
            or cfg['benchmark_seeds'] != 1
            or not isinstance(schedule, list) or not schedule
            or schedule != [1]
            or cfg['bath_max_nr'] < 4 or cfg['batch_size'] < 2
            or cfg['minimum_trajectories'] < 2
            or cfg['maximum_trajectories'] < cfg['minimum_trajectories']):
        raise ValueError('invalid convergence limits')
    if (not isinstance(cfg['seed'], int) or cfg['seed'] < 0
            or not isinstance(cfg['worker_overhead_mib'], int)
            or cfg['worker_overhead_mib'] < 0):
        raise ValueError('seed and worker_overhead_mib must be non-negative integers')
    if cfg['adaptive_saturation_fraction'] > 1:
        raise ValueError('adaptive_saturation_fraction must not exceed one')
    if cfg.get('comparison_metric') not in ('density_elements', 'trace_distance'):
        raise ValueError('comparison_metric must be density_elements or trace_distance')
    if cfg.get('production_depth_policy') not in ('validated_lower', 'refined_higher'):
        raise ValueError('production_depth_policy must be validated_lower or refined_higher')
    if (not math.isfinite(float(cfg.get('hierarchy_screen_factor', 0)))
            or cfg['hierarchy_screen_factor'] <= 1):
        raise ValueError('hierarchy_screen_factor must be finite and greater than one')
    if any(isinstance(value, bool) or not isinstance(value, int) or value < 1
           for value in schedule):
        raise ValueError('pilot_seed_schedule must contain positive integers')
    if cfg['adaptive_f_discard'] >= 1:
        raise ValueError('adaptive_f_discard must be less than one')
    return cfg


def available_budget(cfg: dict) -> tuple[int, int]:
    _, available = memory_mib()
    budget = min(cfg['worker_memory_mib'], available - cfg['system_reserve_mib'])
    return int(budget), available


def terminate(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=3)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=5)
    except ProcessLookupError:
        pass


def supervise(path: Path, request: dict, cfg: dict, profile: str | None = None) -> dict:
    write_json(path / 'request.json', request)
    (path / 'worker_result.json').unlink(missing_ok=True)
    started = time.monotonic()
    peak = 0.0
    reason = None
    stdout_path = path / 'stdout.log'
    with stdout_path.open('a') as out, (path / 'stderr.log').open('a') as err:
        relayed_position = out.tell()

        def relay_progress() -> None:
            nonlocal relayed_position
            with stdout_path.open('r', encoding='utf-8', errors='replace') as stream:
                stream.seek(relayed_position)
                update = stream.read()
                relayed_position = stream.tell()
            if update:
                print(update, end='', flush=True)

        command = [sys.executable]
        if profile == 'cpu':
            command += ['-m', 'cProfile', '-o',
                        str(path / f'profile_{len(list(path.glob("profile_*.prof")))+1}.prof')]
        elif profile == 'memory':
            command += ['-m', 'memray', 'run', '-o',
                        str(path / f'memray_{len(list(path.glob("memray_*.bin")))+1}.bin')]
        command += [str(HERE / 'HOPS_worker.py'), str(path / 'request.json')]
        process = subprocess.Popen(command,
                                   stdout=out, stderr=err, start_new_session=True)
        try:
            while process.poll() is None:
                rss, _ = process_tree_memory(process.pid)
                peak = max(peak, rss)
                _, available = memory_mib()
                if rss > request['budget_mib'] or available < cfg['system_reserve_mib']:
                    reason = 'memory_limit'
                    break
                if time.monotonic() - started > cfg['max_trial_seconds']:
                    reason = 'time_limit'
                    break
                relay_progress()
                time.sleep(cfg['memory_poll_seconds'])
        finally:
            if process.poll() is None:
                terminate(process)
            relay_progress()
        result_file = path / 'worker_result.json'
        if reason:
            result = dict(outcome='stopped', reason=reason)
        elif result_file.exists():
            result = json.loads(result_file.read_text())
        else:
            result = dict(outcome='failed', reason=f'worker_exit_{process.returncode}')
    result['peak_rss_mib'] = peak
    result['wall_seconds'] = time.monotonic() - started
    return result


def run_sample(root: Path, row: dict, cfg: dict, signature: str,
               profile: str | None = None, phase: str = 'all') -> dict:
    sample_id = row['sample_id']
    path = root / sample_id
    path.mkdir(parents=True, exist_ok=True)
    state_file = path / 'state.json'
    physical = physical_parameters(row, cfg['omega0'])
    if state_file.exists():
        state = json.loads(state_file.read_text())
        if state['signature'] != signature:
            request_file = path / 'request.json'
            saved = json.loads(request_file.read_text()) if request_file.exists() else {}
            old_cfg = saved.get('config', {})
            changed = {key for key in set(old_cfg) | set(cfg)
                       if old_cfg.get(key) != cfg.get(key)}
            safe_keys = {'hierarchy_start', 'hierarchy_step',
                         'hierarchy_fine_start', 'hierarchy_limit',
                         'hierarchy_tolerance',
                         'comparison_metric', 'hierarchy_screen_factor',
                         'bath_l2_tolerance', 'bath_max_tolerance',
                         'adaptive_saturation_fraction',
                         'noise_resolution_limit', 'noise_tolerance',
                         'noise_covariance_tolerance',
                         'batch_size', 'production_depth_policy', 'target_2se',
                         'minimum_trajectories', 'maximum_trajectories',
                         'variance_pilot_trajectories', 'checkpoint_interval',
                         'max_workers',
                         'memory_safety_factor', 'benchmark_seeds',
                         'pilot_seed_schedule', 'pilot_workers',
                         'adaptive_update_step', 'adaptive_f_discard'}
            safe_limit_extension = (
                changed <= safe_keys
                and cfg['hierarchy_limit'] >= old_cfg.get(
                    'hierarchy_limit', cfg['hierarchy_limit'])
                and cfg['bath_l2_tolerance'] >= old_cfg.get(
                    'bath_l2_tolerance', cfg['bath_l2_tolerance'])
                and cfg['bath_max_tolerance'] >= old_cfg.get(
                    'bath_max_tolerance', cfg['bath_max_tolerance']))
            if (saved.get('physical') != physical
                    or (old_cfg != cfg and not safe_limit_extension)
                    or saved.get('t_end') != end_time(physical, cfg)):
                raise RuntimeError(f'sample {sample_id} uses different settings; choose a new data root')
            # The campaign CSV changed, but this sample's scientific inputs did not.
            state['signature'] = signature
            scientific_keys = {
                'bath_l2_tolerance', 'bath_max_tolerance',
                'hierarchy_start', 'hierarchy_step', 'hierarchy_fine_start',
                'hierarchy_limit', 'hierarchy_tolerance',
                'adaptive_saturation_fraction'}
            if changed & scientific_keys:
                state['status'] = 'ready'
                state['reason'] = 'numerical settings changed; recomputation required'
            write_json(state_file, state)
        if state['status'] == 'converged':
            return state
        if phase == 'prepare' and state['status'] == 'prepared':
            return state
    else:
        state = dict(sample_id=int(sample_id), signature=signature, status='ready', attempts=[])
    budget, available = available_budget(cfg)
    if budget < 256:
        state.update(status='memory_limited', reason='less than 256 MiB available after reserve')
        write_json(state_file, state)
        return state
    request = dict(path=str(path), physical=physical, t_end=end_time(physical, cfg),
                   config=cfg, budget_mib=budget, phase=phase)
    state.update(status='running', memory_budget_mib=budget, available_mib=available)
    write_json(state_file, state)
    print(f'sample {sample_id}: starting with {budget} MiB worker budget', flush=True)
    result = supervise(path, request, cfg, profile)
    state['attempts'].append({key: result[key] for key in ('outcome', 'reason', 'peak_rss_mib',
                                                          'wall_seconds') if key in result})
    state['status'] = result['outcome']
    state['reason'] = result.get('reason', result['outcome'])
    if result['outcome'] == 'converged':
        (root.parent / 'trajectories').mkdir(exist_ok=True)
        shutil.copy2(path / 'ensemble' / 'report.json', path / f'{sample_id}.json')
        publish_trajectory(
            path / 'ensemble' / 'rho_result.npz',
            root.parent / 'trajectories' / f'{sample_id}.npz',
            int(sample_id), physical, end_time(physical, cfg), result['report'])
    write_json(state_file, state)
    print(f'sample {sample_id}: {state["status"]} ({state["reason"]})', flush=True)
    return state


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=HERE / 'HOPS_config.json')
    parser.add_argument('--samples', type=Path, default=HERE / 'oqs_parameter_dataset.csv')
    parser.add_argument('--data-root', type=Path,
                        default=HERE / 'data' / 'reports')
    parser.add_argument('--sample-id')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--status', action='store_true')
    phases = parser.add_mutually_exclusive_group()
    phases.add_argument('--prepare-only', action='store_true',
                        help='run stages 1-6 and stop after freezing parameters')
    phases.add_argument('--ensemble-only', action='store_true',
                        help='run stage 7 from previously frozen parameters')
    profiling = parser.add_mutually_exclusive_group()
    profiling.add_argument('--profile-memory', action='store_true',
                           help='record worker allocations with optional memray')
    profiling.add_argument('--profile-cpu', action='store_true',
                           help='record worker CPU time for SnakeViz')
    args = parser.parse_args()
    cfg = read_config(args.config)
    rows = rows_from_csv(args.samples)
    signature = hashlib.sha256(json.dumps(dict(rows=rows, config=cfg), sort_keys=True).encode()).hexdigest()
    if args.sample_id:
        rows = [row for row in rows if row['sample_id'] == args.sample_id]
        if not rows:
            raise ValueError(f'no HOPS sample {args.sample_id}')
    root = args.data_root.resolve()
    if args.status:
        for row in rows:
            file = root / row['sample_id'] / 'state.json'
            state = json.loads(file.read_text()) if file.exists() else dict(status='ready')
            print(f'{row["sample_id"]}: {state["status"]} {state.get("reason", "")}')
        return 0
    if args.dry_run:
        for row in rows:
            p = physical_parameters(row, cfg['omega0'])
            horizon = end_time(p, cfg)
            steps = math.ceil(horizon / cfg['dt'])
            initial_tau = (horizon / steps) * cfg['noise_tau_factor']
            noise_points = math.ceil((horizon + 2 * horizon / steps) / initial_tau) + 1
            feasible = steps + 1 <= 250_000 and noise_points <= 500_000
            print(f'{row["sample_id"]}: d={p["system_d"]} t_end={horizon:.6g} '
                  f'initial_time_points={steps+1} initial_noise_points={noise_points} '
                  f'initial_preflight={"ok" if feasible else "exceeds limit"}')
        return 0
    root.mkdir(parents=True, exist_ok=True)
    profile = 'memory' if args.profile_memory else 'cpu' if args.profile_cpu else None
    phase = ('prepare' if args.prepare_only else
             'ensemble' if args.ensemble_only else 'all')
    campaign_lock = (root / '.runner.lock').open('a')
    sample_lock = None
    try:
        try:
            mode = fcntl.LOCK_SH if args.sample_id else fcntl.LOCK_EX
            fcntl.flock(campaign_lock, mode | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(
                'an incompatible HOPS campaign runner is active') from error
        if args.sample_id:
            sample_lock = (root / f'.sample_{rows[0]["sample_id"]}.lock').open('a')
            try:
                fcntl.flock(sample_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError(
                    f'another HOPS runner is active for sample '
                    f'{rows[0]["sample_id"]}') from error
        states = [run_sample(root, row, cfg, signature, profile, phase)
                  for row in rows]
    finally:
        if sample_lock is not None:
            sample_lock.close()
        campaign_lock.close()
    accepted = ({'prepared', 'converged'} if phase == 'prepare'
                else {'converged'})
    return 0 if all(state['status'] in accepted for state in states) else 2


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (ValueError, RuntimeError, OSError) as error:
        print(f'HOPS runner: {error}', file=sys.stderr)
        raise SystemExit(1)
