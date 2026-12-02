"""Execute one immutable trial request. Parent owns scheduling and retries."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import resource
import time
import traceback

from PT_TEMPO_storage import read_json, write_json, write_npz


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
        # RSS is supervised by the parent. AS has explicit mapping headroom and
        # bounds a sudden allocation between RSS polls. Never call an AS failure
        # proof of physical RAM exhaustion.
        mapped = int(Path('/proc/self/statm').read_text().split()[0])*os.sysconf('SC_PAGE_SIZE')
        address_limit = max(mapped+int(request['budget_mib']*1024**2*4),
                            int(request['budget_mib']*1024**2*6))
        _, hard = resource.getrlimit(resource.RLIMIT_AS)
        if hard != resource.RLIM_INFINITY:
            address_limit = min(address_limit, hard)
        resource.setrlimit(resource.RLIMIT_AS, (address_limit, hard))
        from PT_TEMPO_core import compute_trial
        times, rho = compute_trial(request['physical'], request['theta'], request['t_end'])
        # A single filesystem writer publishes the numerical candidate atomically.
        write_npz(args.request.with_name('candidate.npz'), times=times, rho=rho)
        result = {'outcome': 'computed'}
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
    result['peak_rss_mib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    write_json(result_path, result)
    return 0 if result['outcome'] == 'computed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
