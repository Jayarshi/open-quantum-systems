"""Persistent uniTEMPO convergence controller; Bash owns admission and cores."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
import csv
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from UniTEMPO_resources import process_tree_memory
from UniTEMPO_storage import fingerprint, read_json, write_json, write_npz, utc_timestamp
import UniTEMPO_search as search

HERE = Path(__file__).resolve().parent
TERMINAL_STATUSES = {
    'validated', 'memory_limited', 'method_limited', 'convergence_limited'}
POLICY_KEYS = {'epsrel_floor', 'max_steps', 'max_trials_per_sample', 'max_sample_seconds',
               'max_trial_seconds', 'max_retries_per_sample', 'retry_policy_version',
               'system_reserve_mib', 'worker_overhead_mib',
               'minimum_worker_mib', 'memory_poll_seconds', 'resource_wait_seconds'}


def read_config(path):
    cfg = read_json(path)
    expected = set(read_json(HERE/'UniTEMPO_config.json'))
    if set(cfg) != expected:
        raise ValueError(f'Configuration keys differ: {set(cfg)^expected}')
    for name, value in cfg.items():
        if name == 't_end' and value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f'{name} must be positive and finite')
    for name in ('initial_steps', 'max_steps', 'max_trials_per_sample',
                 'max_retries_per_sample', 'retry_policy_version',
                 'worker_overhead_mib', 'minimum_worker_mib'):
        if int(cfg[name]) != cfg[name]:
            raise ValueError(f'{name} must be an integer')
        cfg[name] = int(cfg[name])
    if cfg['initial_steps'] < 2 or cfg['max_steps'] < cfg['initial_steps']:
        raise ValueError('Invalid timestep bounds')
    if not 0 < cfg['initial_memory_fraction'] <= 1 or not 0 < cfg['initial_epsrel'] < 1:
        raise ValueError('Invalid initial memory fraction or precision')
    if cfg['system_reserve_mib'] < 256:
        raise ValueError('system_reserve_mib must be at least 256')
    if not 0 < cfg['trace_distance_tolerance'] < 1:
        raise ValueError('Require 0 < trace_distance_tolerance < 1')
    if cfg['equilibrium_tolerance_percent'] >= 100:
        raise ValueError('Equilibrium tolerance must be below 100 percent')
    return cfg


def contract(samples, cfg):
    versions = {p: importlib.metadata.version(p) for p in ('numpy', 'scipy', 'oqupy', 'tensornetwork')}
    # Scheduler/reporting edits must not invalidate completed scientific work.
    scientific_sources = ('UniTEMPO_core.py', 'UniTEMPO_correlations.py', 'UniTEMPO_search.py', 'UniTEMPO_worker.py',
                          'UniTEMPO_trial.jl')
    sources = {name: hashlib.sha256((HERE/name).read_bytes()).hexdigest()
               for name in scientific_sources}
    return {'samples': samples, 'science': {k: v for k, v in cfg.items() if k not in POLICY_KEYS},
            'sources': sources, 'versions': versions}


def compatible_operational_change(saved, current):
    """Accept reporting/resource-policy edits when scientific inputs are identical."""
    saved_science = {k: v for k, v in saved.get('science', {}).items()
                     if k not in POLICY_KEYS}
    current_science = {k: v for k, v in current.get('science', {}).items()
                       if k not in POLICY_KEYS}
    if (saved.get('samples') != current.get('samples') or
            saved_science != current_science or
            saved.get('versions') != current.get('versions')):
        return False
    old_sources = saved.get('sources', {})
    # Search scheduling and retry policy are deliberately resumable state
    # machine logic; changing them must not discard completed trajectories.
    scientific = {'UniTEMPO_core.py', 'UniTEMPO_correlations.py', 'UniTEMPO_worker.py',
                  'UniTEMPO_trial.jl'}
    return all(old_sources.get(name) == current.get('sources', {}).get(name)
               for name in scientific)


def contract_mismatch_details(saved, current):
    """Explain only incompatibilities that make scientific reuse unsafe."""
    details = []
    if saved.get('samples') != current.get('samples'):
        details.append('oqs_parameter_dataset.csv rows differ')
    saved_science = {k: v for k, v in saved.get('science', {}).items()
                     if k not in POLICY_KEYS}
    current_science = {k: v for k, v in current.get('science', {}).items()
                       if k not in POLICY_KEYS}
    if saved_science != current_science:
        changed = sorted(set(saved_science) | set(current_science))
        changed = [k for k in changed if saved_science.get(k) != current_science.get(k)]
        details.append('scientific configuration differs: '+', '.join(changed))
    if saved.get('versions') != current.get('versions'):
        old, new = saved.get('versions', {}), current.get('versions', {})
        changed = sorted(k for k in set(old) | set(new) if old.get(k) != new.get(k))
        details.append('dependency versions differ: '+', '.join(changed))
    old_sources, new_sources = saved.get('sources', {}), current.get('sources', {})
    scientific = ('UniTEMPO_core.py', 'UniTEMPO_correlations.py', 'UniTEMPO_worker.py',
                  'UniTEMPO_trial.jl')
    changed = [name for name in scientific if old_sources.get(name) != new_sources.get(name)]
    if changed:
        details.append('scientific source differs: '+', '.join(changed))
    return details or ['unknown contract difference']


@contextmanager
def sample_lock(root, sample_id):
    folder = root/'locks'
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/f'{sample_id}.lock').open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def state_path(root, sample_id):
    return root/'states'/f'{sample_id}.json'


def compare_files(first, second, root=Path('.')):
    import numpy as np
    from UniTEMPO_core import compare_trajectories
    with np.load(root/first, allow_pickle=False) as a, np.load(root/second, allow_pickle=False) as b:
        return compare_trajectories(a['times'], a['rho'], b['times'], b['rho'])


def verified_result(trial, state, root):
    import numpy as np
    from UniTEMPO_core import check_trajectory
    with np.load(root/trial['candidate_path'], allow_pickle=False) as data:
        check_trajectory(data['times'], data['rho'],
                         trial.get('physical', state['physical'])['d'],
                         trial.get('t_end', state['t_end']), trial['theta']['n_steps'])
    return trial


def publish(root, state, cfg):
    """Publish only a trajectory that passed the configured comparisons."""
    if state['status'] == 'validated':
        import numpy as np
        from UniTEMPO_core import parameters
        anchor = state['anchor']
        verified_result({'candidate_path': anchor['path'], 'theta': anchor['theta'],
                         'physical': state['physical'], 't_end': state['t_end']}, state, root)
        output = root.parent/'trajectories'/f"{state['sample_id']}.npz"
        # Publishing before state is safe: rerunning repeats only this atomic copy.
        if not output.exists():
            with np.load(root/anchor['path'], allow_pickle=False) as data:
                comparison = next(c for c in reversed(state['comparison_history']) if 'error' in c)
                convergence = dict(parameters(anchor['theta'], state['t_end']),
                                   converged=True, iterations=sum('error' in c for c in state['comparison_history']),
                                   error=comparison['error'], tolerance=comparison['threshold'],
                                   initial_t_end=state['original_t_end'], checks=state['checks'])
                write_npz(output, times=data['times'], rho=data['rho'],
                          id=int(state['sample_id']), method='UniTEMPO',
                          physical_parameters=json.dumps(dict(
                              alpha=state['physical']['alpha'], d=state['physical']['d'],
                              omega0=state['physical']['omega0'], omega_c=state['physical']['omega_c'],
                              T=state['physical']['temperature'], s=state['physical']['s'],
                              t_max=state['t_end']), sort_keys=True),
                          convergence_parameters=json.dumps(convergence, sort_keys=True),
                          runtime=state['wall_seconds'])
    write_json(state_path(root, state['sample_id']), state)
    public_report(root, state, cfg)
    write_summary(root)


def public_report(root, state, cfg):
    from UniTEMPO_core import parameters
    status = state['status']
    label = {'validated': 'converged', 'memory_limited': 'memory_issue',
             'method_limited': 'method_limit',
             'convergence_limited': 'convergence_limit',
             'budget_limited': 'budget_issue',
             'needs_review': 'needs_review'}.get(status, status)
    chosen = state['anchor']['theta'] if status == 'validated' else state['candidate']
    p = parameters(chosen, state['t_end'] if status == 'validated' else state['trial_t_end'])
    comparison = next((c for c in reversed(state['comparison_history']) if 'error' in c), None)
    report = {'id': int(state['sample_id']), 'status': label,
              'retryable': status in {'ready', 'running', 'interrupted'},
              'reason': state['reason'], 'attempts': len(state['history']),
              'dt': p['dt'], 'tcut': p['tcut'], 'epsrel': p['epsrel'],
              't_end': state['t_end'], 'initial_t_end': state['original_t_end'],
              'distance': None if comparison is None else float(f"{comparison['error']:.6g}"),
              'tolerance': None if comparison is None else comparison['threshold'],
              'peak_memory_mib': round(max((t['peak_rss_mib'] for t in state['history']), default=0), 1),
              'output': f"trajectories/{state['sample_id']}.npz" if status == 'validated' else None}
    write_json(root.parent/'reports'/str(state['sample_id'])/f"{state['sample_id']}.json", report, sort_keys=False)


def accept_result(root, state, result, cfg, ceiling):
    if any(t['number'] == result['number'] for t in state['history']):
        return
    if result['outcome'] == 'computed':
        result = verified_result(result, state, root)
    state['history'].append(result)
    state['wall_seconds'] += result['wall_seconds']
    state.pop('active_trial', None)
    search.consume(state, result, cfg, ceiling, lambda a, b: compare_files(a, b, root))
    search.enforce_budget(state, cfg)
    publish(root, state, cfg)


def recover(root, state, cfg, ceiling):
    if state['status'] != 'running':
        return
    folder = root/state['active_trial']
    request = read_json(folder/'request.json')
    if (folder/'result.json').exists():
        result = read_json(folder/'result.json')
    else:
        result = (read_json(folder/'worker_result.json') if (folder/'worker_result.json').exists()
                  else {'outcome': 'interrupted', 'reason': 'controller_interrupted', 'wall_seconds': 0.})
        result = complete_record(result, request, folder)
        write_json(folder/'result.json', result)
    accept_result(root, state, result, cfg, ceiling)


def settle(root, state, cfg, ceiling):
    """Reuse exact computed tuples; never repeat a known failure unchanged."""
    seen = set()
    for _ in range(100):
        search.enforce_budget(state, cfg)
        if state['status'] != 'ready':
            break
        token = (state['phase'], search.key(state['candidate']), state['trial_d'],
                 state['trial_t_end'], state['requested_mib'],
                 state['seed_alternatives'],
                 state.get('deadline_retries', 0),
                 search.key(state['anchor']['theta']) if state['anchor'] else '')
        if token in seen:
            search.terminal_memory_failure(state, 'search_cycle_detected')
            break
        seen.add(token)
        matches = [t for t in state['history'] if t['theta'] == state['candidate']
                   and t.get('physical', state['physical']) == search.trial_physical(state)
                   and t.get('t_end', state['t_end']) == state['trial_t_end']]
        cached = next((t for t in matches if t['outcome'] == 'computed'), None)
        if cached:
            search.consume(state, verified_result(cached, state, root), cfg, ceiling,
                           lambda a, b: compare_files(a, b, root))
            continue
        grant = min(ceiling, state['requested_mib'])
        failure = next((t for t in reversed(matches) if (t['outcome'] in {'memory', 'allocation_error'}
                        or t.get('allocation_suspected'))
                        and t['budget_mib'] >= grant), None)
        if failure:
            search.consume(state, failure, cfg, ceiling, lambda a, b: compare_files(a, b, root))
            continue
        required_deadline = search.trial_deadline(state, cfg)
        repeated = next((t for t in reversed(matches)
                         if t['outcome'] not in {'interrupted', 'computed', 'memory', 'allocation_error'}
                         and t['budget_mib'] >= grant
                         and ((t['outcome'] == 'timeout'
                               and t['deadline_seconds'] >= required_deadline)
                              or (t['outcome'] != 'timeout'
                                  and t['deadline_seconds'] >= cfg['max_trial_seconds']))), None)
        if repeated:
            # A cached failure is evidence for scheduling, never a substitute
            # for a new attempt. Replaying it used to consume the transition
            # loop without running the solver again.
            if search.retry_exhausted(state, cfg):
                search.terminal_memory_failure(state, 'retry_budget_exhausted')
            break
        break
    else:
        search.terminal_memory_failure(state, 'cache_transition_limit')
    publish(root, state, cfg)


def classify_saved_uniform_cutoff(root, state):
    """Upgrade legacy generic Julia failures from their retained stderr."""
    if state.get('status') == 'validated':
        return
    for trial in reversed(state.get('history', [])):
        if (trial.get('outcome') != 'numerical_error'
                or trial.get('reason') not in {
                    'JuliaProcessError', 'uniform_memory_cutoff_not_found'}):
            continue
        stderr = (root / 'trials' / str(state['sample_id'])
                  / f"{int(trial['number']):05d}" / 'stderr.log')
        if (trial.get('reason') == 'uniform_memory_cutoff_not_found'
                or (stderr.exists() and
                    'Could not find a memory cutoff within the maximum limit'
                    in stderr.read_text(errors='replace'))):
            trial['reason'] = 'uniform_memory_cutoff_not_found'
            trial['message'] = (
                'UniformTEMPO auto_nc could not find a bath-memory cutoff '
                'within n_c=100000')
            state.update(status='method_limited',
                         reason='uniform_memory_cutoff_not_found')
            return


def prepare(args, cfg):
    from UniTEMPO_core import physical_parameters, end_time, parameters, guessed_parameters
    with args.samples.open(newline='') as stream:
        rows = [row for row in csv.DictReader(stream) if row['Type'] == 'UniTEMPO']
    ids = [row['sample_id'] for row in rows]
    if not rows or len(set(ids)) != len(ids) or any(not s.isdecimal() or int(s) < 1 for s in ids):
        raise ValueError('Require nonempty, unique positive integer sample IDs')
    identity = contract(rows, cfg)
    signature = fingerprint(identity)
    manifest = args.data_root/'manifest.json'
    if manifest.exists() and read_json(manifest)['contract'] != signature:
        saved_manifest = read_json(manifest)
        if compatible_operational_change(saved_manifest.get('identity', {}), identity):
            for path in (args.data_root/'states').glob('*.json'):
                state = read_json(path)
                state['contract'] = signature
                write_json(path, state)
            write_json(manifest, {'contract': signature, 'identity': identity, 'policy': cfg,
                                  'updated': utc_timestamp()})
            print('Updated resource/reporting policy; existing scientific trials retained.', flush=True)
        else:
            states = list((args.data_root/'states').glob('*.json'))
            pristine = (all(not (s := read_json(path))['history'] and s['status'] == 'ready'
                            and not s.get('active_trial') for path in states)
                        and not any((args.data_root/'trials').rglob('*'))
                        and not any((args.data_root.parent/'trajectories').glob('*.npz')))
            if not pristine:
                details = '; '.join(contract_mismatch_details(
                    saved_manifest.get('identity', {}), identity))
                raise ValueError('Saved campaign cannot be resumed safely: '+details+
                                 '. Restore the exact saved scientific files, or use a NEW '
                                 '--data-root to keep the old results separate.')
            for name in ('states', 'locks', 'trials'):
                shutil.rmtree(args.data_root/name, ignore_errors=True)
            (args.data_root.parent/'reports'/'UniTEMPO_summary.txt').unlink(missing_ok=True)
            manifest.unlink()
            print('Replaced unrun campaign with current samples.', flush=True)
    write_json(manifest, {'contract': signature, 'identity': identity, 'policy': cfg,
                          'updated': utc_timestamp()})
    for row in rows:
        sample_id = row['sample_id']
        with sample_lock(args.data_root, sample_id):
            path = state_path(args.data_root, sample_id)
            if path.exists():
                state = read_json(path)
                if state['contract'] != signature:
                    raise ValueError(f'Incompatible state for {sample_id}')
                recover(args.data_root, state, cfg, args.ceiling)
                classify_saved_uniform_cutoff(args.data_root, state)
            else:
                p = physical_parameters(row, cfg['omega0'])
                tend = end_time(p, cfg)
                parameters(search.theta(cfg['initial_steps'], 1, cfg['initial_epsrel']), tend)
                guess, info = guessed_parameters(p, tend, cfg['guess_tolerance'])
                state = search.new_state(sample_id, p, tend, cfg, signature, guess, info)
            previous_ceiling = state.get('memory_ceiling_mib')
            search.resume_policy(state, cfg, args.ceiling, previous_ceiling)
            state['memory_ceiling_mib'] = args.ceiling
            settle(args.data_root, state, cfg, args.ceiling)
    print(f'Prepared {len(rows)} samples; existing trials retained.')


def terminate_tree(process):
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=2)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=5)
    except ProcessLookupError:
        process.wait()


def supervise(command, folder, budget_mib, deadline, poll):
    """Bound a solver's RSS/time; preserve structured errors even if exit hangs."""
    stopped = []
    def stop(signum, frame):
        stopped.append(signum)
    old_handlers = {sig: signal.signal(sig, stop) for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGUSR1)}
    process = None
    started, peak, virtual_peak, result, published_at = time.monotonic(), 0., 0., None, None
    try:
        with (folder/'stdout.log').open('w') as out, (folder/'stderr.log').open('w') as err:
            process = subprocess.Popen(command, stdout=out, stderr=err, start_new_session=True)
            while True:
                now = time.monotonic()
                rss, virtual = process_tree_memory(process.pid)
                peak, virtual_peak = max(peak, rss), max(virtual_peak, virtual)
                published = folder/'worker_result.json'
                if published.exists() and result is None:
                    result = read_json(published)
                    published_at = now
                if stopped:
                    result = {'outcome': 'interrupted', 'reason': 'node_memory_pressure' if stopped[0] == signal.SIGUSR1 else 'user_or_scheduler_signal'}
                    break
                if result is not None and now-published_at >= 1:
                    # Exception-reporting progress threads must not burn hours.
                    break
                if rss > budget_mib:
                    result = {'outcome': 'memory', 'reason': 'measured_rss_exceeded_reservation'}
                    break
                if now-started >= deadline:
                    result = {'outcome': 'timeout', 'reason': 'trial_deadline'}
                    break
                if process.poll() is not None:
                    if result is None and published.exists():
                        result = read_json(published)
                    if result is None:
                        result = {'outcome': 'numerical_error', 'reason': f'worker_exit_{process.returncode}'}
                    break
                time.sleep(poll)
            terminate_tree(process)
            result['returncode'] = process.returncode
            result['wall_seconds'] = time.monotonic()-started
            result['peak_rss_mib'] = max(peak, result.get('peak_rss_mib', 0.))
            result['peak_virtual_mib'] = virtual_peak
            if result['outcome'] == 'numerical_error':
                # LAPACK init_gesdd may be allocation trouble. It is not an OOM verdict.
                tail = '\n'.join((folder/name).read_text(errors='replace')[-4000:]
                                 for name in ('stderr.log', 'stdout.log'))
                tail += result.get('message', '')
                result['allocation_suspected'] = 'init_gesdd' in tail
            return result
    finally:
        if process is not None:
            terminate_tree(process)
        for sig, handler in old_handlers.items():
            signal.signal(sig, handler)


def complete_record(result, request, folder):
    return dict(result, number=request['number'], theta=request['theta'],
                physical=request['physical'], t_end=request['t_end'],
                phase=request['phase'], budget_mib=request['budget_mib'],
                deadline_seconds=request['deadline_seconds'],
                peak_rss_mib=result.get('peak_rss_mib', 0.),
                wall_seconds=result.get('wall_seconds', 0.),
                reason=result.get('reason', result['outcome']),
                candidate_path=str((folder/'candidate.npz').relative_to(folder.parents[2])),
                computational_parameters=request['computational_parameters'],
                hostname=request['hostname'], contract=request['contract'],
                selection_reason=request.get('selection_reason'),
                affinity=request['affinity'], finished=utc_timestamp())


def run_one(args, cfg):
    from UniTEMPO_core import parameters
    root = args.data_root
    with sample_lock(root, args.sample_id):
        state = read_json(state_path(root, args.sample_id))
        state['memory_ceiling_mib'] = args.ceiling
        if state['status'] != 'ready':
            raise RuntimeError('Sample is not ready')
        # A selected terminal sample receives one fresh serial rescue attempt;
        # its old parallel trial/time counters must not prevent admission.
        if state.get('serial_retry', {}).get('status') != 'running':
            search.enforce_budget(state, cfg)
        if state['status'] != 'ready':
            publish(root, state, cfg)
            return
        # An interruption between mkdir/request publication/state publication
        # may leave an unused directory. Keep it and never overwrite a trial.
        existing = [int(p.name) for p in (root/'trials'/args.sample_id).glob('*') if p.name.isdecimal()]
        number = max(existing + [t['number'] for t in state['history']] + [0])+1
        folder = root/'trials'/args.sample_id/f'{number:05d}'
        folder.mkdir(parents=True, exist_ok=False)
        deadline = search.trial_deadline(state, cfg)
        request = dict(number=number, theta=state['candidate'], physical=search.trial_physical(state),
                       t_end=state['trial_t_end'],
                       phase=state['phase'], budget_mib=min(args.budget, args.ceiling),
                       deadline_seconds=deadline, parent_pid=os.getpid(),
                       computational_parameters=parameters(state['candidate'], state['trial_t_end']),
                       contract=state['contract'], hostname=os.uname().nodename,
                       selection_reason=state['reason'],
                       affinity=sorted(os.sched_getaffinity(0)), started=utc_timestamp())
        write_json(folder/'request.json', request)
        state.update(status='running', active_trial=str(folder.relative_to(root)), last_scheduled=time.time())
        write_json(state_path(root, args.sample_id), state)
        public_report(root, state, cfg)
        write_summary(root)
        result = supervise([sys.executable, str(HERE/'UniTEMPO_worker.py'), str(folder/'request.json')],
                           folder, request['budget_mib'], deadline, cfg['memory_poll_seconds'])
        worker_error = (folder/'stderr.log').read_text(errors='replace')
        if ('Could not find a memory cutoff within the maximum limit' in worker_error
                and result.get('outcome') == 'numerical_error'):
            result['reason'] = 'uniform_memory_cutoff_not_found'
            result['message'] = (
                'UniformTEMPO auto_nc could not find a bath-memory cutoff '
                'within n_c=100000')
        if worker_error:
            with (root.parent/'logs'/f'{args.sample_id}.err').open('a') as stream:
                stream.write(f'trial {number}:\n{worker_error}\n')
        record = complete_record(result, request, folder)
        write_json(folder/'result.json', record)
        accept_result(root, state, record, cfg, args.ceiling)
        print(f"id={args.sample_id} trial={number} {record['outcome']} "
              f"peak={record['peak_rss_mib']:.0f}MiB -> {state['status']} ({state['reason']})", flush=True)


def all_states(root):
    return [read_json(p) for p in sorted((root/'states').glob('*.json'), key=lambda p: int(p.stem))]


def serial_retry_reason(state):
    """Return why a terminal sample deserves the one-worker rescue pass."""
    if state.get('status') != 'memory_limited' or state.get('serial_retry'):
        return None
    history = state.get('history', [])
    if not history:
        return None
    timed_out = any(t.get('outcome') == 'timeout' for t in history)
    needed_memory = any(
        t.get('outcome') in {'memory', 'allocation_error'} or
        t.get('allocation_suspected')
        for t in history
    )
    if timed_out and needed_memory:
        return 'timeout_and_extra_ceiling'
    if timed_out:
        return 'timeout'
    if needed_memory:
        return 'extra_ceiling'
    return None


def serial_candidates(root):
    """Return serial candidates, or None until the parallel sweep is complete."""
    states = all_states(root)
    if (not states or
            any(s['status'] not in TERMINAL_STATUSES for s in states) or
            any(not s.get('history') for s in states)):
        return None
    return [(s['sample_id'], serial_retry_reason(s))
            for s in states if serial_retry_reason(s)]


def prepare_serial_retry(root, sample_id, cfg, ceiling):
    """Reopen one terminal hard sample for exactly one serial rescue attempt."""
    with sample_lock(root, sample_id):
        state = read_json(state_path(root, sample_id))
        reason = serial_retry_reason(state)
        if not reason:
            raise RuntimeError(f'Sample {sample_id} is not eligible for serial retry')
        state['serial_retry'] = {'status': 'running', 'reason': reason,
                                 'started': utc_timestamp()}
        # The ordinary finite-retry budget belongs to the parallel sweep. The
        # serial pass gets one fresh controller run; finalization below makes
        # any unresolved result terminal instead of allowing another retry.
        state['retry_failures'] = 0
        state['retry_failure_trials'] = []
        state['requested_mib'] = ceiling
        state.update(status='ready', reason=f'serial_retry_after_{reason}')
        publish(root, state, cfg)


def finalize_serial_retry(root, sample_id, cfg, ceiling):
    """Publish success or make an unsuccessful serial rescue permanently terminal."""
    with sample_lock(root, sample_id):
        state = read_json(state_path(root, sample_id))
        marker = state.get('serial_retry')
        if not marker or marker.get('status') != 'running':
            raise RuntimeError(f'Sample {sample_id} has no active serial retry')
        if state['status'] == 'running':
            recover(root, state, cfg, ceiling)
        if state['status'] == 'validated':
            marker.update(status='validated', finished=utc_timestamp())
        else:
            search.terminal_memory_failure(state, 'serial_retry_failed')
            marker.update(status='failed', finished=utc_timestamp())
        publish(root, state, cfg)


def write_summary(root):
    lock_path = root/'summary.lock'
    with lock_path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        states = all_states(root)
        counts = Counter(s['status'] for s in states)
        converged = counts['validated']
        memory = counts['memory_limited']
        method_limited = counts['method_limited']
        convergence_limited = counts['convergence_limited']
        pending = (len(states)-converged-memory-method_limited
                   - convergence_limited)
        resource_path = root/'resource_status.json'
        resource = read_json(resource_path) if resource_path.exists() else None
        lines = []
        if resource:
            lines.append('RAM: total={total_mib} MiB; occupied={occupied_mib} MiB; '
                         'available={available_mib} MiB; safety_reserve={reserve_mib} MiB; '
                         'TEMPO_usable={usable_mib} MiB; '
                         'worker_ceiling={ceiling_mib} MiB'.format(**resource))
        lines.append('ID   STATUS             TRIES   RESULT / REASON')
        labels = {'validated': 'converged', 'memory_limited': 'memory_issue',
                  'method_limited': 'method_limit',
                  'convergence_limited': 'convergence_limit',
                  'budget_limited': 'budget_issue',
                  'needs_review': 'needs_review'}
        for state in states:
            label = labels.get(state['status'], state['status'])
            result = (f"trajectories/{state['sample_id']}.npz"
                      if state['status'] == 'validated' else state['reason'])
            if state['status'] == 'ready' and resource:
                needed = state['requested_mib']
                grant = min(needed, resource['ceiling_mib'])
                result += (f"; next grant {grant} MiB "
                           f"(requested {needed}, session ceiling {resource['ceiling_mib']})")
            lines.append(f"{state['sample_id']:>2}   {label:<18} {len(state['history']):>3}   {result}")
        lines.append(f"Converged: {converged}/{len(states)}; "
                     f"Memory_issue: {memory}/{len(states)}; "
                     f"Method_limit: {method_limited}/{len(states)}; "
                     f"Convergence_limit: {convergence_limited}/{len(states)}; "
                     f"Pending: {pending}/{len(states)}")
        output = '\n'.join(lines)+'\n'
        target = root.parent/'reports'/'UniTEMPO_summary.txt'
        temporary = target.with_name(f'.summary.{os.getpid()}.tmp')
        try:
            temporary.write_text(output)
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
        return states, output


def record_resources(root, args):
    resource = {'total_mib': args.total_mib, 'available_mib': args.available_mib,
                'occupied_mib': max(0, args.total_mib-args.available_mib),
                'reserve_mib': args.reserve_mib, 'usable_mib': args.usable_mib,
                'ceiling_mib': args.ceiling, 'updated': utc_timestamp()}
    write_json(root/'resource_status.json', resource, sort_keys=False)
    if (root/'states').exists():
        write_summary(root)


def summary(root, samples, cfg):
    manifest = root/'manifest.json'
    if not manifest.exists():
        print('No campaign prepared. Run ./run_UniTEMPO.sh --dry-run or ./run_UniTEMPO.sh.')
        return 1
    with samples.open(newline='') as stream:
        rows = [row for row in csv.DictReader(stream) if row['Type'] == 'UniTEMPO']
    saved = read_json(manifest)
    if saved['contract'] != fingerprint(contract(rows, cfg)):
        old_ids = [row['sample_id'] for row in saved['identity']['samples']]
        new_ids = [row['sample_id'] for row in rows]
        difference = (f'Saved campaign has IDs {", ".join(old_ids)}; '
                      f'current oqs_parameter_dataset.csv has IDs {", ".join(new_ids)}.'
                      if old_ids != new_ids else 'Saved campaign settings or code differ from the current setup.')
        print(difference+' Run ./run_UniTEMPO.sh to reset an unrun campaign, '
              'or choose a new --data-root if trials exist.')
        return 1
    states, output = write_summary(root)
    print(output, end='')
    return 0 if states and all(s['status'] in TERMINAL_STATUSES for s in states) else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'queue', 'run-one', 'summary', 'settings',
                                           'record-resources', 'serial-candidates',
                                           'serial-prepare', 'serial-finalize'])
    parser.add_argument('--config', type=Path, default=HERE/'UniTEMPO_config.json')
    parser.add_argument('--samples', type=Path, default=HERE/'oqs_parameter_dataset.csv')
    parser.add_argument('--data-root', type=Path, default=HERE/'data')
    parser.add_argument('--ceiling', type=int, default=1)
    parser.add_argument('--budget', type=int, default=1)
    parser.add_argument('--sample-id')
    parser.add_argument('--total-mib', type=int, default=0)
    parser.add_argument('--available-mib', type=int, default=0)
    parser.add_argument('--reserve-mib', type=int, default=0)
    parser.add_argument('--usable-mib', type=int, default=0)
    args = parser.parse_args()
    args.data_root = args.data_root.resolve()/'.work_UniTEMPO'
    cfg = read_config(args.config)
    if args.action == 'settings':
        print(cfg['system_reserve_mib'], cfg['worker_overhead_mib'], cfg['resource_wait_seconds'], sep='\t')
    elif args.action == 'record-resources':
        record_resources(args.data_root, args)
    elif args.action == 'prepare':
        prepare(args, cfg)
    elif args.action == 'summary':
        return summary(args.data_root, args.samples, cfg)
    elif args.action == 'serial-candidates':
        candidates = serial_candidates(args.data_root)
        if candidates is None:
            print('Serial pass not started: parallel sweep is incomplete.', file=sys.stderr)
            return 2
        for sample_id, reason in candidates:
            print(sample_id, reason, sep='\t')
    elif args.action == 'serial-prepare':
        if not args.sample_id:
            raise ValueError('--sample-id is required for serial-prepare')
        prepare_serial_retry(args.data_root, args.sample_id, cfg, args.ceiling)
    elif args.action == 'serial-finalize':
        if not args.sample_id:
            raise ValueError('--sample-id is required for serial-finalize')
        finalize_serial_retry(args.data_root, args.sample_id, cfg, args.ceiling)
    elif args.action == 'queue':
        # Finish affordable, already-progressing samples before occupying every
        # slot with large initial guesses. No sample is dropped from the queue.
        for state in sorted(all_states(args.data_root), key=lambda s: (s['anchor'] is None,
                                s['requested_mib'], s['physical']['d'], s['last_scheduled'], int(s['sample_id']))):
            if state['status'] == 'running':
                continue
            if state['status'] == 'ready':
                try:
                    with sample_lock(args.data_root, state['sample_id']):
                        # Reload after locking: a worker may have published since
                        # all_states() took its snapshot.
                        state = read_json(state_path(args.data_root, state['sample_id']))
                        if state['status'] == 'ready':
                            # A resumed failed attempt must get the largest
                            # currently usable grant, not the stale/fair-share
                            # reservation from the old run.
                            search.resume_policy(state, cfg, args.ceiling,
                                                 state.get('memory_ceiling_mib'))
                            settle(args.data_root, state, cfg, args.ceiling)
                except BlockingIOError:
                    continue
                if state['status'] == 'ready':
                    print(state['sample_id'], min(args.ceiling, state['requested_mib']), sep='\t')
    else:
        run_one(args, cfg)
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (ValueError, RuntimeError, OSError, importlib.metadata.PackageNotFoundError) as error:
        print(f'TEMPO controller: {error}', file=sys.stderr)
        raise SystemExit(1)
