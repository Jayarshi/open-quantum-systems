"""Execute one immutable trial request. Parent owns scheduling and retries."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import resource
import subprocess
import time
import traceback

import numpy as np

from UniTEMPO_storage import read_json, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('request', type=Path)
    args = parser.parse_args()
    request = read_json(args.request)
    # Linux parent-death notification prevents an orphan solver after a killed
    # controller. Check the parent again to close the setup race.
    import ctypes
    import signal
    if ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGTERM, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), 'Cannot establish parent-death signal')
    if os.getppid() != request['parent_pid']:
        return 1
    result_path = args.request.with_name('worker_result.json')
    started = time.monotonic()
    try:
        # Julia reserves substantial virtual address space independently of
        # resident use, so RLIMIT_AS would create false allocation failures.
        # The unchanged parent supervisor enforces the real process-tree RSS.
        from UniTEMPO_core import check_trajectory, julia_trial_command
        output = args.request.with_name('candidate.npz')

        def child_parent_death_signal():
            # The Julia child must die if this Python worker disappears.
            if ctypes.CDLL(None, use_errno=True).prctl(
                    1, signal.SIGTERM, 0, 0, 0) != 0:
                os._exit(127)

        subprocess.run(julia_trial_command(
            request['physical'], request['theta'], request['t_end'], output),
            check=True, preexec_fn=child_parent_death_signal)
        with np.load(output, allow_pickle=False) as data:
            check_trajectory(data['times'], data['rho'], request['physical']['d'],
                             request['t_end'], request['theta']['n_steps'])
        result = {'outcome': 'computed'}
    except subprocess.CalledProcessError as error:
        result = {'outcome': 'numerical_error', 'reason': 'JuliaProcessError',
                  'message': f'UniformTEMPO.jl exited with status {error.returncode}'}
    except MemoryError:
        result = {'outcome': 'allocation_error', 'reason': 'allocation_or_address_limit',
                  'message': 'MemoryError before a measured RSS limit was reached'}
    except OSError as error:
        result = {'outcome': 'allocation_error' if error.errno == 12 else 'numerical_error',
                  'reason': type(error).__name__, 'message': str(error)}
    except Exception as error:
        traceback.print_exc()
        result = {'outcome': 'numerical_error', 'reason': type(error).__name__,
                  'message': str(error)[-2000:]}
    result['wall_seconds'] = time.monotonic()-started
    own = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    children = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    result['peak_rss_mib'] = max(own, children)/1024
    write_json(result_path, result)
    return 0 if result['outcome'] == 'computed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
