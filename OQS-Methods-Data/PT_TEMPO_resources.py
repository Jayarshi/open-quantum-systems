"""Linux affinity, physical-core and cgroup-aware resource inspection (stdlib)."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

MIB = 1024**2


def read_text(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return ""


def cgroup_directories():
    groups = {}
    for line in read_text('/proc/self/cgroup').splitlines():
        _, controllers, location = line.split(':', 2)
        for name in controllers.split(','):
            groups[name] = location
    result = []
    for line in read_text('/proc/self/mountinfo').splitlines():
        before, sep, after = line.partition(' - ')
        if not sep:
            continue
        fields, mount = before.split(), after.split()
        if mount[0] not in {'cgroup', 'cgroup2'}:
            continue
        names = [''] if mount[0] == 'cgroup2' else mount[2].split(',')
        for name in names:
            if name not in groups:
                continue
            location, mount_root = groups[name], fields[3]
            base = Path(fields[4])
            if mount_root != '/' and (location == mount_root or location.startswith(mount_root+'/')):
                relative = location[len(mount_root):]
            else:
                relative = location
            # cgroup namespaces can expose only the root of this mount.
            leaf = base / relative.lstrip('/')
            if not leaf.is_dir():
                leaf = base
            if '..' in leaf.parts:
                leaf = base
            for folder in [leaf, *leaf.parents]:
                if folder == base or base in folder.parents:
                    result.append(folder)
                if folder == base:
                    break
    return list(dict.fromkeys(result))


def apply_cgroup_limits(total, available, cpu_count, directories):
    for folder in directories:
        for limit_name, usage_name in [('memory.max', 'memory.current'),
                                       ('memory.limit_in_bytes', 'memory.usage_in_bytes')]:
            limit, usage = read_text(folder/limit_name), read_text(folder/usage_name)
            if limit.isdigit() and 0 < int(limit) < 2**60:
                total = min(total, int(limit))
                if usage.isdigit():
                    available = min(available, max(0, int(limit)-int(usage)))
        quota = read_text(folder/'cpu.max').split()
        if len(quota) == 2 and quota[0].isdigit() and int(quota[1]) > 0:
            cpu_count = min(cpu_count, max(1, int(quota[0])//int(quota[1])))
        q, period = read_text(folder/'cpu.cfs_quota_us'), read_text(folder/'cpu.cfs_period_us')
        if q.isdigit() and period.isdigit() and int(q) > 0 and int(period) > 0:
            cpu_count = min(cpu_count, max(1, int(q)//int(period)))
    return total, min(total, available), cpu_count


def unique_cores(affinity, topology=Path('/sys/devices/system/cpu')):
    selected, seen = [], set()
    for cpu in sorted(affinity):
        root = topology/f'cpu{cpu}'/'topology'
        package, core = read_text(root/'physical_package_id'), read_text(root/'core_id')
        identity = (package, core) if package and core else ('cpu', str(cpu))
        if identity not in seen:
            selected.append(cpu)
            seen.add(identity)
    return selected


def snapshot(reserve_mib=4096):
    if reserve_mib < 256:
        raise ValueError('system reserve must be at least 256 MiB')
    mem = {}
    for line in read_text('/proc/meminfo').splitlines():
        name, _, value = line.partition(':')
        if name in {'MemTotal', 'MemAvailable'}:
            mem[name] = int(value.split()[0])*1024
    total, available = mem['MemTotal'], mem['MemAvailable']
    affinity = sorted(os.sched_getaffinity(0))
    cpus = unique_cores(affinity)
    total, available, count = apply_cgroup_limits(total, available, len(cpus), cgroup_directories())
    # Optional user ceilings can only reduce detected resources.
    if os.environ.get('TEMPO_MEMORY_LIMIT_GIB'):
        cap = float(os.environ['TEMPO_MEMORY_LIMIT_GIB'])
        if not math.isfinite(cap) or cap <= 0:
            raise ValueError('TEMPO_MEMORY_LIMIT_GIB must be positive')
        total = min(total, int(cap*1024**3))
    if os.environ.get('TEMPO_CPU_LIMIT'):
        cap = int(os.environ['TEMPO_CPU_LIMIT'])
        if cap < 1:
            raise ValueError('TEMPO_CPU_LIMIT must be positive')
        count = min(count, cap)
    total_mib, available_mib = total//MIB, min(total, available)//MIB
    reserve = min(int(reserve_mib), total_mib)
    return {'total_mib': total_mib, 'available_mib': available_mib,
            'reserve_mib': reserve, 'pool_mib': max(0, total_mib-reserve),
            'free_mib': max(0, available_mib-reserve), 'cpus': cpus[:count],
            'affinity': affinity, 'hostname': os.uname().nodename}


def process_tree_memory(pid):
    """Conservative sum of resident memory; shared mappings may be overcounted."""
    total, virtual, pending, seen = 0, 0, [pid], set()
    while pending:
        current = pending.pop()
        if current in seen:
            continue
        seen.add(current)
        for line in read_text(f'/proc/{current}/status').splitlines():
            if line.startswith('VmRSS:'):
                total += int(line.split()[1])
            if line.startswith('VmSize:'):
                virtual += int(line.split()[1])
        # Threads may spawn children too; /task/<pid>/children alone can miss them.
        for task in Path(f'/proc/{current}/task').glob('*/children'):
            pending.extend(int(x) for x in read_text(task).split())
    return total/1024, virtual/1024


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--shell', action='store_true')
    parser.add_argument('--reserve-mib', type=int, default=4096)
    parser.add_argument('--pids', type=int, nargs='*', default=[])
    args = parser.parse_args()
    value = snapshot(args.reserve_mib)
    value['owned_rss_mib'] = math.ceil(sum(process_tree_memory(pid)[0] for pid in args.pids))
    if args.shell:
        print(value['total_mib'], value['available_mib'], value['reserve_mib'],
              value['pool_mib'], value['free_mib'], len(value['cpus']),
              ','.join(map(str, value['cpus'])), value['owned_rss_mib'], sep='\t')
    else:
        print(json.dumps(value, indent=2))
