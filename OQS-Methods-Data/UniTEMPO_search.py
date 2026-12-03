"""Choose one TEMPO trial at a time; the launcher owns CPU and RAM admission."""
from __future__ import annotations

import math

from UniTEMPO_storage import fingerprint

PHASES = ('precision', 'joint')


def theta(n, k, eps):
    n = int(n)
    return {'n_steps': n, 'memory_steps': min(n, max(1, int(k))),
            'epsrel': float(f'{eps:.12g}')}


def key(parameters):
    return fingerprint(parameters)[:20]


def absolute_theta(end, dt, tcut, eps):
    n = max(2, math.ceil(end/dt))
    return theta(n, math.ceil(min(end, tcut)/(end/n)), eps)


def initial_memory_mib(d, config, seed=None):
    # UniformTEMPO memory is controlled by the compressed uniform PT-MPO bond
    # dimension, not by a finite k=tcut/dt tensor chain. Preserve the original
    # d^4 prior while deliberately removing the legacy sqrt(k) multiplier.
    prior = 2.3*d**4
    return max(config['minimum_worker_mib'], int(math.ceil(prior/256)*256))


def new_state(sample_id, physical, tend, config, contract, guessed=None, guess_info=None):
    n = config['initial_steps']
    seed = guessed or theta(n, math.ceil(n*config['initial_memory_fraction']),
                            config['initial_epsrel'])
    return {'schema': 3, 'sample_id': sample_id, 'physical': physical,
            'original_t_end': tend, 't_end': tend, 'contract': contract,
            'status': 'ready', 'reason': 'guessed_parameters', 'route': 'guess',
            'phase': 'guess', 'candidate': seed, 'seed': seed,
            'trial_d': physical['d'], 'trial_t_end': tend,
            'anchor': None, 'stage_anchor': None, 'checks': {},
            'guess_results': [], 'calibrated': {}, 'history': [],
            'comparison_history': [], 'wall_seconds': 0.,
            'requested_mib': initial_memory_mib(physical['d'], config, seed),
            'memory_relaxations': 0, 'seed_alternatives': 0,
            'svd_routes': 0, 'deadline_retries': 0, 'last_scheduled': 0.,
            'retry_policy_version': config['retry_policy_version'],
            'retry_failures': 0, 'retry_failure_trials': [],
            'guess': guess_info}


def trial_physical(state):
    return dict(state['physical'], d=state['trial_d'])


def parameters_at(state, candidate=None):
    p = candidate or state['candidate']
    end = state['trial_t_end']
    return end/p['n_steps'], end*p['memory_steps']/p['n_steps'], p['epsrel']


def trial_deadline(state, config):
    """Give every real attempt the configured full trial window."""
    if state.get('serial_retry', {}).get('status') == 'running':
        return config['max_trial_seconds']
    remaining = max(0., config['max_sample_seconds']-state['wall_seconds'])
    return min(config['max_trial_seconds'], remaining)


def retry_count(state):
    """Count failures under the current retry policy only."""
    if 'retry_failures' in state:
        return int(state['retry_failures'])
    return 0


def note_failure(state, trial):
    if trial.get('outcome') == 'computed':
        return
    number = trial.get('number')
    seen = state.setdefault('retry_failure_trials', [])
    if number not in seen:
        seen.append(number)
        state['retry_failures'] = int(state.get('retry_failures', 0)) + 1


def retry_exhausted(state, config):
    return retry_count(state) >= config['max_retries_per_sample']


def terminal_memory_failure(state, reason):
    """Collapse every unresolved terminal path to the requested final label."""
    state.update(status='memory_limited', reason=f'memory_issue_after_{reason}')


def set_candidate(state, candidate, reason, config):
    state.update(candidate=candidate, status='ready', reason=reason)
    # The uniform PT-MPO is independent of the requested evolution horizon;
    # long t_end/dt is a linear evolution/output cost, not an ADT allocation.
    # Keep n_steps in state/reports but do not reject it at the OQuPy ceiling.
    if candidate['epsrel'] < config['epsrel_floor']:
        state.update(status='convergence_limited',
                     reason='precision_floor_reached_without_convergence')


def stage(state, candidate, phase, reason, config, d=None, tend=None):
    if d is not None:
        state['trial_d'] = d
    if tend is not None:
        state['trial_t_end'] = tend
    state['phase'] = phase
    state['requested_mib'] = initial_memory_mib(state['trial_d'], config, candidate)
    set_candidate(state, candidate, reason, config)


def soften(seed):
    return theta(seed['n_steps'], max(1, math.ceil(seed['memory_steps']/2)),
                 min(.1, seed['epsrel']*10))


def individual(state, seed, config, reason):
    state['route'] = 'individual'
    state['seed'] = seed
    state['guess_results'] = []
    state['anchor'] = None
    state['stage_anchor'] = None
    state['checks'] = {}
    state['calibrated'] = {}
    dt = state['t_end']/seed['n_steps']
    tcut = state['t_end']*seed['memory_steps']/seed['n_steps']
    stage(state, absolute_theta(state['t_end'], dt, tcut, seed['epsrel']),
          'bath_seed', reason, config, 2, state['t_end'])


def short_seed(state, config):
    short = min(state['t_end']/20, .2/state['physical']['omega0'])
    seed = state['seed']
    dt = state['t_end']/seed['n_steps']
    p = absolute_theta(short, dt, state['calibrated']['tcut'], seed['epsrel'])
    state['stage_anchor'] = None
    stage(state, p, 'short_seed', 'original_system_short_dt', config,
          state['physical']['d'], short)


def full_seed(state, config):
    p = state['calibrated']
    candidate = absolute_theta(state['t_end'], p['dt'], p['tcut'],
                               state['seed']['epsrel'])
    state['stage_anchor'] = None
    state['anchor'] = None
    state['checks'] = {}
    stage(state, candidate, 'full_seed', 'original_system_full_horizon',
          config, state['physical']['d'], state['t_end'])


def record_comparison(state, phase, earlier, later, error, threshold):
    check = {'phase': phase, 'anchor_trial': earlier['number'],
             'probe_trial': later['number'], 'error': error,
             'threshold': threshold, 'passed': error <= threshold}
    state['comparison_history'].append(check)
    return check


def restart_after_svd(state, trial, config):
    terminal_memory_failure(state, 'svd_at_dataset_t_max')


def memory_failure(state, trial, config, ceiling_mib):
    if retry_exhausted(state, config):
        terminal_memory_failure(state, 'retry_budget_exhausted')
        return
    elif trial['budget_mib'] < ceiling_mib:
        state['requested_mib'] = ceiling_mib
        state.update(status='ready', reason='larger_memory_reservation')
        return
    state['memory_evidence'] = {'theta': trial['theta'], 'phase': state['phase'],
                                'budget_mib': trial['budget_mib'],
                                'peak_rss_mib': trial['peak_rss_mib']}
    if state['memory_relaxations'] < 2:
        state['memory_relaxations'] += 1
        state['seed_alternatives'] = state['memory_relaxations']
        individual(state, soften(state['seed']), config,
                   'cheaper_parameters_after_memory')
        state['requested_mib'] = ceiling_mib
    else:
        terminal_memory_failure(state, 'memory_ceiling_reached')


def consume(state, trial, config, ceiling_mib, compare):
    """Advance using the immutable trial result and full-trajectory comparisons."""
    outcome = trial['outcome']
    note_failure(state, trial)
    if trial.get('reason') == 'uniform_memory_cutoff_not_found':
        # UniformTEMPO has proved that this algebraically decaying bath cannot
        # meet the requested compression tolerance within its n_c=100000
        # search domain. Repeating the identical Julia call cannot change it.
        state.update(status='method_limited',
                     reason='uniform_memory_cutoff_not_found')
        return
    if outcome == 'interrupted':
        if retry_exhausted(state, config):
            terminal_memory_failure(state, 'retry_budget_exhausted')
        else:
            state.update(status='interrupted', reason=trial.get('reason', 'interrupted'))
        return
    if outcome == 'memory':
        memory_failure(state, trial, config, ceiling_mib)
        return
    if outcome == 'allocation_error' or trial.get('allocation_suspected'):
        if retry_exhausted(state, config):
            terminal_memory_failure(state, 'retry_budget_exhausted')
        elif trial['budget_mib'] < ceiling_mib:
            state['requested_mib'] = ceiling_mib
            state.update(status='ready', reason='larger_allocation_reservation')
        else:
            memory_failure(state, trial, config, ceiling_mib)
        return
    if outcome == 'timeout':
        if retry_exhausted(state, config):
            terminal_memory_failure(state, 'retry_budget_exhausted')
        else:
            # A timeout is retryable, but it must not remain a low-memory
            # reservation after the first expensive attempt.
            state['requested_mib'] = ceiling_mib
            if state['phase'] == 'guess':
                individual(state, soften(state['seed']), config,
                           'cheaper_parameters_after_guess_timeout')
                state['requested_mib'] = ceiling_mib
            elif state['wall_seconds'] < config['max_sample_seconds']:
                state['deadline_retries'] = state.get('deadline_retries', 0) + 1
                state.update(status='ready', reason='retry_after_trial_deadline')
            else:
                terminal_memory_failure(state, 'sample_time_budget')
        return
    if outcome != 'computed':
        if retry_exhausted(state, config):
            terminal_memory_failure(state, 'retry_budget_exhausted')
        elif trial.get('reason') in {'IndexError', 'LinAlgError'}:
            restart_after_svd(state, trial, config)
            if state['status'] == 'ready':
                state['requested_mib'] = ceiling_mib
        else:
            state['requested_mib'] = ceiling_mib
            state.update(status='ready', reason=f"retry_after_{trial.get('reason', 'numerical_error')}")
        return

    # Completed light trials earn smaller future reservations; an OOM earns a
    # larger grant for the *same* tuple before numerical parameters change.
    state['requested_mib'] = max(config['minimum_worker_mib'],
                                 math.ceil(trial['peak_rss_mib']*1.5))
    phase = state['phase']
    tol = config['trace_distance_tolerance']
    if phase == 'guess':
        results = state['guess_results']
        results.append(trial)
        if len(results) > 1:
            previous = results[-2]
            error = compare(previous['candidate_path'], trial['candidate_path'])
            name = f'guess_joint_{len(results)-1}'
            check = record_comparison(state, name, previous, trial, error, tol)
            if check['passed']:
                state['anchor'] = {'theta': trial['theta'], 'path': trial['candidate_path'],
                                   'trial': trial['number']}
                state['checks'] = {name: check}
                state.update(status='validated', reason='guessed_trajectories_converged')
                return
        if len(results) <= 3:
            old = trial['theta']
            set_candidate(state, theta(2*old['n_steps'], 3*old['memory_steps'],
                                       old['epsrel']/10),
                          f'guessed_refinement_{len(results)}', config)
            if state['status'] == 'budget_limited':
                individual(state, state['seed'], config,
                           'individual_search_after_guess_budget')
        else:
            individual(state, state['seed'], config,
                       'individual_search_after_guess_comparisons')
        return
    if phase == 'bath_seed':
        state['stage_anchor'] = trial
        old = trial['theta']
        if old['memory_steps'] == old['n_steps']:
            state['calibrated']['tcut'] = state['t_end']
            short_seed(state, config)
        else:
            set_candidate(state, theta(old['n_steps'], math.ceil(1.5*old['memory_steps']),
                                       old['epsrel']), 'verify_bath_cutoff', config)
            state['phase'] = 'bath_check'
        return
    if phase == 'bath_check':
        earlier = state['stage_anchor']
        error = compare(earlier['candidate_path'], trial['candidate_path'])
        record_comparison(state, 'bath_cutoff', earlier, trial, error, tol/3)
        old = trial['theta']
        if error <= tol/3 or old['memory_steps'] == old['n_steps']:
            state['calibrated']['tcut'] = state['t_end']*old['memory_steps']/old['n_steps']
            short_seed(state, config)
        else:
            state['stage_anchor'] = trial
            set_candidate(state, theta(old['n_steps'], math.ceil(1.5*old['memory_steps']),
                                       old['epsrel']), 'extend_bath_cutoff', config)
        return
    if phase == 'short_seed':
        state['stage_anchor'] = trial
        old = trial['theta']
        set_candidate(state, theta(2*old['n_steps'], 2*old['memory_steps'],
                                   old['epsrel']), 'verify_short_dt', config)
        state['phase'] = 'short_check'
        return
    if phase == 'short_check':
        earlier = state['stage_anchor']
        error = compare(earlier['candidate_path'], trial['candidate_path'])
        record_comparison(state, 'short_dt', earlier, trial, error, tol/3)
        if error <= tol/3:
            state['calibrated']['dt'] = state['trial_t_end']/trial['theta']['n_steps']
            full_seed(state, config)
        else:
            state['stage_anchor'] = trial
            old = trial['theta']
            set_candidate(state, theta(2*old['n_steps'], 2*old['memory_steps'],
                                       old['epsrel']), 'refine_short_dt', config)
        return
    if phase == 'full_seed':
        state['anchor'] = {'theta': trial['theta'], 'path': trial['candidate_path'],
                           'trial': trial['number']}
        state['phase'] = 'precision'
        old = trial['theta']
        set_candidate(state, theta(old['n_steps'], old['memory_steps'],
                                   old['epsrel']/10), 'verify_precision', config)
        return

    anchor = state['anchor']
    previous = next(t for t in reversed(state['history']) if t['number'] == anchor['trial'])
    error = compare(anchor['path'], trial['candidate_path'])
    threshold = tol if phase == 'joint' else tol/3
    check = record_comparison(state, phase, previous, trial, error, threshold)
    state['anchor'] = {'theta': trial['theta'], 'path': trial['candidate_path'],
                       'trial': trial['number']}
    old = trial['theta']
    if phase == 'precision':
        if check['passed']:
            state['checks'] = {'precision': check}
            state['phase'] = 'joint'
            set_candidate(state, theta(2*old['n_steps'], 3*old['memory_steps'],
                                       old['epsrel']/10), 'verify_joint', config)
        else:
            state['checks'] = {}
            set_candidate(state, theta(old['n_steps'], old['memory_steps'],
                                       old['epsrel']/10), 'refine_precision', config)
    elif phase == 'joint':
        if check['passed']:
            state['checks']['joint'] = check
            state.update(status='validated', reason='individual_trajectories_converged')
        else:
            state['checks'] = {}
            state['phase'] = 'precision'
            set_candidate(state, theta(old['n_steps'], old['memory_steps'],
                                       old['epsrel']/10), 'refine_after_joint', config)
    else:
        raise RuntimeError(f'Unknown search phase: {phase}')


def enforce_budget(state, config):
    if state['status'] != 'ready':
        return
    if retry_exhausted(state, config):
        terminal_memory_failure(state, 'retry_budget_exhausted')
    elif len(state['history']) >= config['max_trials_per_sample']:
        terminal_memory_failure(state, 'trial_count_budget')
    elif state['wall_seconds'] >= config['max_sample_seconds']:
        terminal_memory_failure(state, 'sample_time_budget')


def resume_policy(state, config, ceiling_mib, previous_ceiling=None):
    # States written before the finite-retry policy must not have their old
    # timeout/budget history counted against the new retry allowance. Reopen
    # them once and start a fresh retry epoch.
    if state.get('retry_policy_version') != config['retry_policy_version']:
        previous_reason = state.get('reason')
        state['retry_policy_version'] = config['retry_policy_version']
        state['retry_failures'] = 0
        state['retry_failure_trials'] = []
        if state['status'] != 'validated':
            if previous_reason == 'uniform_memory_cutoff_not_found':
                state.update(status='method_limited',
                             reason='uniform_memory_cutoff_not_found')
            elif previous_reason == 'memory_issue_after_precision_guardrail':
                state.update(
                    status='convergence_limited',
                    reason='precision_floor_reached_without_convergence')
            else:
                state.update(status='ready', reason='migrated_retry_policy')
        previous_ceiling = None
    if state['status'] == 'interrupted':
        if retry_exhausted(state, config):
            terminal_memory_failure(state, 'retry_budget_exhausted')
        else:
            state.update(status='ready', reason='resume_interrupted_trial')
    elif state['status'] == 'memory_limited':
        if (previous_ceiling is not None and ceiling_mib > previous_ceiling and
                state.get('retry_policy_version') == config['retry_policy_version']):
            state['retry_failures'] = 0
            state['retry_failure_trials'] = []
            state['requested_mib'] = ceiling_mib
            state.update(status='ready', reason='larger_hardware_available')
        else:
            return
    elif state['status'] == 'method_limited':
        return
    elif state['status'] == 'convergence_limited':
        return
    elif state['status'] == 'budget_limited':
        if retry_exhausted(state, config):
            terminal_memory_failure(state, 'retry_budget_exhausted')
        else:
            state.update(status='ready', reason='resume_saved_budget')
    elif state['status'] == 'needs_review' and state['reason'] == 'cache_transition_limit':
        # Versions before this repair replayed one cached timeout 100 times and
        # inflated deadline_retries without running the solver. Reconstruct the
        # counter only from real timeout trials for the current candidate.
        matching = [t for t in state['history']
                    if t.get('outcome') == 'timeout'
                    and t.get('theta') == state['candidate']
                    and t.get('phase') == state['phase']
                    and t.get('t_end') == state['trial_t_end']]
        state['deadline_retries'] = len(matching)
        if retry_exhausted(state, config):
            terminal_memory_failure(state, 'retry_budget_exhausted')
        else:
            state.update(status='ready', reason='recovered_cached_timeout')
    elif state['status'] == 'needs_review':
        terminal_memory_failure(state, 'saved_unresolved_failure')
    if (state['status'] == 'ready' and state.get('history') and
            state['history'][-1].get('outcome') != 'computed'):
        state['requested_mib'] = ceiling_mib
    enforce_budget(state, config)
