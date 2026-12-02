"""Linux memory readings for the supervised HOPS sample process."""
from __future__ import annotations

from pathlib import Path


def memory_mib() -> tuple[int, int]:
    values = {}
    for line in Path('/proc/meminfo').read_text().splitlines():
        key, value = line.split(':', 1)
        values[key] = int(value.split()[0]) // 1024
    total, available = values['MemTotal'], values['MemAvailable']
    # Containers may have a smaller cgroup cap than /proc/meminfo reports.
    cgroup = Path('/sys/fs/cgroup')
    limit_file, used_file = cgroup / 'memory.max', cgroup / 'memory.current'
    if limit_file.exists() and limit_file.read_text().strip() != 'max':
        limit = int(limit_file.read_text()) // 2**20
        used = int(used_file.read_text()) // 2**20
        total, available = min(total, limit), min(available, max(0, limit-used))
    return total, available


def process_tree_memory(pid: int) -> tuple[float, float]:
    processes = {pid}
    # Read /proc each poll so spawned trajectory workers are included.
    for _ in range(8):
        added = set()
        for directory in Path('/proc').iterdir():
            if not directory.name.isdecimal():
                continue
            try:
                line = (directory / 'stat').read_text()
                parent = int(line.rsplit(')', 1)[1].split()[1])
                if parent in processes:
                    added.add(int(directory.name))
            except (OSError, ValueError, IndexError):
                continue
        if added <= processes:
            break
        processes |= added
    rss = vms = 0
    for member in processes:
        try:
            values = (Path('/proc') / str(member) / 'statm').read_text().split()
            vms += int(values[0]) * 4096
            rss += int(values[1]) * 4096
        except (OSError, ValueError, IndexError):
            pass
    return rss / 2**20, vms / 2**20
