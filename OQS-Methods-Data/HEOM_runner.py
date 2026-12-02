#!/usr/bin/env python3
"""Run one HEOM sample with structured restart/resume reporting.

This module reuses the numerical implementation in HEOM_core.py unchanged.
It adds immediate atomic status reports and an atomic per-sample lock.
"""

from __future__ import annotations

import argparse
import csv
import errno
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from math import ceil
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from qutip.solver.integrator.integrator import IntegratorException

from HEOM_core import (
    DEFAULT_CSV_FILE,
    DEFAULT_DATA_ROOT,
    MAX_DEPTH_LIMIT,
    HEOM_run,
    apply_process_memory_limit,
    estimate_sample_memory_gib,
    save_trajectory,
)

REPORT_INTERVAL_SECONDS = float(
    os.environ.get("HEOM_REPORT_INTERVAL_SECONDS", "60")
)
LOCK_STALE_SECONDS = float(os.environ.get("HEOM_LOCK_STALE_SECONDS", "900"))
LOCKED_EXIT_CODE = 75
MAX_RETRY_ATTEMPTS = int(os.environ.get("HEOM_MAX_ATTEMPTS", "6"))
if MAX_RETRY_ATTEMPTS < 1:
    raise ValueError("HEOM_MAX_ATTEMPTS must be positive")
INTEGRATOR_PROFILES: tuple[dict[str, Any], ...] = (
    # The first two profiles preserve the original fast path, while relaxing
    # the tolerances after an ``Excess accuracy requested`` failure.  That
    # error is not fixed by repeatedly submitting the same nsteps value.
    {"method": "adams", "nsteps": 2500, "rtol": 1.0e-6, "atol": 1.0e-8},
    {"method": "adams", "nsteps": 10000, "rtol": 1.0e-5, "atol": 1.0e-7},
    {"method": "bdf", "nsteps": 25000, "rtol": 1.0e-5, "atol": 1.0e-7},
    {"method": "bdf", "nsteps": 50000, "rtol": 1.0e-4, "atol": 1.0e-6},
    {"method": "bdf", "nsteps": 100000, "rtol": 1.0e-4, "atol": 1.0e-6},
    {"method": "bdf", "nsteps": 200000, "rtol": 1.0e-3, "atol": 1.0e-5},
)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _scheduler_job_id() -> str:
    for variable in ("PBS_JOBID", "SLURM_JOB_ID", "LSB_JOBID", "JOB_ID"):
        value = os.environ.get(variable, "").strip()
        if value:
            return value
    return ""


def _process_start_id(pid: int) -> str:
    """Return Linux process start ticks, which protects against PID reuse."""
    try:
        stat = Path(f"/proc/{int(pid)}/stat").read_text(encoding="utf-8")
        fields_after_name = stat[stat.rfind(")") + 2 :].split()
        return fields_after_name[19]
    except (OSError, IndexError, ValueError):
        return ""


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def _write_json_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.stem}.{os.getpid()}.{uuid.uuid4().hex}.tmp.json")
    try:
        temporary.write_text(
            json.dumps(data, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _parse_utc(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _scheduler_job_active(job_id: str) -> bool | None:
    if not job_id:
        return None
    current_job = _scheduler_job_id()
    if current_job and job_id == current_job:
        return True
    qstat = shutil.which("qstat")
    if qstat is not None:
        try:
            result = subprocess.run(
                [qstat, job_id],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
                timeout=10,
            )
            return result.returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            return None
    squeue = shutil.which("squeue")
    if squeue is not None:
        try:
            result = subprocess.run(
                [squeue, "-h", "-j", job_id],
                capture_output=True,
                text=True,
                check=False,
                timeout=10,
            )
            return result.returncode == 0 and bool(result.stdout.strip())
        except (OSError, subprocess.TimeoutExpired):
            return None
    return None


def _owner_is_active(owner: dict[str, Any] | None) -> bool:
    if not owner:
        return True

    owner_hostname = str(owner.get("hostname", ""))
    owner_pid = owner.get("pid")
    owner_start_id = str(owner.get("process_start_id", ""))
    if owner_hostname == socket.gethostname() and owner_start_id:
        try:
            owner_pid = int(owner_pid)
        except (TypeError, ValueError):
            return False
        current_start_id = _process_start_id(owner_pid)
        return bool(current_start_id) and current_start_id == owner_start_id

    job_active = _scheduler_job_active(str(owner.get("job_id", "")))
    if job_active is not None:
        return job_active

    updated_at = _parse_utc(owner.get("updated_at_utc"))
    if updated_at is None:
        return True
    age = (_utc_now() - updated_at).total_seconds()
    return age <= LOCK_STALE_SECONDS


class SampleAlreadyLocked(RuntimeError):
    """Raised when another live process already owns a sample."""


class SampleLock:
    """Atomic per-sample directory lock with stale-owner recovery."""

    def __init__(self, sample_id: int, data_root: Path) -> None:
        self.sample_id = int(sample_id)
        self.lock_dir = data_root / "reports" / str(self.sample_id) / "locks" / f"{self.sample_id}.lock"
        self.owner_path = self.lock_dir / "owner.json"
        self.token = uuid.uuid4().hex
        self.acquired = False
        self.owner = {
            "sample_id": self.sample_id,
            "hostname": socket.gethostname(),
            "pid": os.getpid(),
            "process_start_id": _process_start_id(os.getpid()),
            "job_id": _scheduler_job_id(),
            "token": self.token,
            "created_at_utc": _utc_now().isoformat(timespec="seconds"),
            "updated_at_utc": _utc_now().isoformat(timespec="seconds"),
        }

    def acquire(self) -> None:
        self.lock_dir.parent.mkdir(parents=True, exist_ok=True)
        for _ in range(3):
            try:
                self.lock_dir.mkdir()
            except FileExistsError:
                existing_owner = _read_json(self.owner_path)
                if existing_owner is None:
                    try:
                        lock_age = time.time() - self.lock_dir.stat().st_mtime
                    except OSError:
                        lock_age = 0.0
                    owner_active = lock_age <= LOCK_STALE_SECONDS
                else:
                    owner_active = _owner_is_active(existing_owner)
                if owner_active:
                    raise SampleAlreadyLocked(
                        f"sample {self.sample_id} is owned by another live process"
                    )
                self._remove_stale(existing_owner)
                continue
            self.acquired = True
            _write_json_atomic(self.owner_path, self.owner)
            return
        raise SampleAlreadyLocked(f"could not claim sample {self.sample_id}")

    def _remove_stale(self, observed_owner: dict[str, Any] | None) -> None:
        current_owner = _read_json(self.owner_path)
        observed_token = (observed_owner or {}).get("token")
        current_token = (current_owner or {}).get("token")
        if observed_token and current_token != observed_token:
            return
        try:
            self.owner_path.unlink(missing_ok=True)
            self.lock_dir.rmdir()
        except OSError:
            return

    def refresh(self, updated_at_utc: str) -> None:
        if not self.acquired:
            return
        self.owner["updated_at_utc"] = updated_at_utc
        current_owner = _read_json(self.owner_path)
        if current_owner and current_owner.get("token") != self.token:
            raise RuntimeError(f"sample {self.sample_id} lock ownership changed")
        _write_json_atomic(self.owner_path, self.owner)

    def release(self) -> None:
        if not self.acquired:
            return
        current_owner = _read_json(self.owner_path)
        if current_owner and current_owner.get("token") == self.token:
            self.owner_path.unlink(missing_ok=True)
            try:
                self.lock_dir.rmdir()
            except OSError:
                pass
        self.acquired = False

    def __enter__(self) -> "SampleLock":
        self.acquire()
        return self

    def __exit__(self, _type: Any, _value: Any, _traceback: Any) -> None:
        self.release()


class StructuredRunReporter:
    """Write an immediate status and refresh it throughout one attempt."""

    def __init__(self, sample_id: int, report_path: Path, lock: SampleLock) -> None:
        if REPORT_INTERVAL_SECONDS <= 0:
            raise ValueError("HEOM_REPORT_INTERVAL_SECONDS must be positive")
        previous = _read_json(report_path) or {}
        try:
            previous_attempt = max(
                1 if previous else 0, int(previous.get("attempt", 0))
            )
        except (TypeError, ValueError):
            previous_attempt = 1 if previous else 0
        self.sample_id = int(sample_id)
        self.report_path = report_path
        self.lock = lock
        self.attempt = previous_attempt + 1
        self.hostname = socket.gethostname()
        self.pid = os.getpid()
        self.process_start_id = _process_start_id(self.pid)
        self.started_at = _utc_now()
        self.started_monotonic = time.monotonic()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._write_lock = threading.Lock()

    def elapsed_seconds(self) -> float:
        return max(0.0, time.monotonic() - self.started_monotonic)

    def start(self) -> None:
        self.write("running", True, "running for 0.00 seconds")
        self._thread = threading.Thread(
            target=self._heartbeat_loop,
            name=f"heom-status-{self.sample_id}",
            daemon=True,
        )
        self._thread.start()

    def _heartbeat_loop(self) -> None:
        while not self._stop_event.wait(REPORT_INTERVAL_SECONDS):
            elapsed = self.elapsed_seconds()
            self.write(
                "running",
                True,
                f"running for {elapsed:.2f} seconds",
            )

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join()

    def write(
        self,
        state: str,
        retryable: bool,
        remarks: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        updated_at = _utc_now().isoformat(timespec="seconds")
        report: dict[str, Any] = {
            "sample_id": self.sample_id,
            "state": state,
            "retryable": bool(retryable),
            "attempt": self.attempt,
            "hostname": self.hostname,
            "pid": self.pid,
            "process_start_id": self.process_start_id,
            "started_at_utc": self.started_at.isoformat(timespec="seconds"),
            "remarks": remarks,
        }
        if metadata:
            report.update(metadata)
        with self._write_lock:
            _write_json_atomic(self.report_path, report)
            self.lock.refresh(updated_at)

    def record_success(self, solver_options: dict[str, Any] | None = None) -> None:
        self.stop()
        elapsed = self.elapsed_seconds()
        self.write(
            "success",
            False,
            f"elapsed time {elapsed:.2f} seconds",
            metadata={"solver_options": dict(solver_options or {})},
        )

    def record_signal(self, signal_name: str) -> None:
        self.stop()
        reason = "walltime_or_sigterm" if signal_name == "SIGTERM" else "interrupted"
        elapsed = self.elapsed_seconds()
        self.write(
            "failed",
            True,
            f"{reason}: failed after {elapsed:.2f} seconds due to {signal_name}",
        )

    def record_failure(
        self,
        exception: BaseException,
        solver_options: dict[str, Any] | None = None,
    ) -> None:
        self.stop()
        reason, retryable = classify_exception(exception, attempt=self.attempt)
        message = " ".join(str(exception).split())
        if len(message) > 500:
            message = message[:497] + "..."
        profile_note = ""
        if reason == "integrator_nsteps":
            profile = integrator_options_for_attempt(self.attempt)
            profile_note = (
                f"method={profile['method']}, nsteps={profile['nsteps']}, "
                f"rtol={profile['rtol']:.1e}, atol={profile['atol']:.1e}; "
            )
        elapsed = self.elapsed_seconds()
        self.write(
            "failed",
            retryable,
            f"{reason}: {profile_note}failed after {elapsed:.2f} seconds due to "
            f"{type(exception).__name__}: {message}",
            metadata={"solver_options": dict(solver_options or {})},
        )


def integrator_options_for_attempt(attempt: int) -> dict[str, Any]:
    """Return a distinct, progressively more permissive retry profile.

    The generated tail makes ``HEOM_MAX_ATTEMPTS`` extensible instead of
    silently repeating the final profile.  Increasing ``nsteps`` gives the
    integrator room for difficult intervals; relaxing ``rtol``/``atol`` avoids
    the ZVODE ``Excess accuracy requested`` failure when machine precision is
    the actual limitation.
    """
    if attempt < 1:
        raise ValueError("attempt must be positive")
    index = min(attempt - 1, len(INTEGRATOR_PROFILES) - 1)
    profile = dict(INTEGRATOR_PROFILES[index])
    if attempt > len(INTEGRATOR_PROFILES):
        extra = attempt - len(INTEGRATOR_PROFILES)
        profile["nsteps"] = min(1_000_000, int(profile["nsteps"] * 2**extra))
        profile["rtol"] = min(1.0e-2, float(profile["rtol"]) * 10**extra)
        profile["atol"] = min(1.0e-4, float(profile["atol"]) * 10**extra)
    return profile


def classify_exception(
    exception: BaseException,
    *,
    attempt: int,
) -> tuple[str, bool]:
    """Classify failures; retry only when the next attempt changes something."""
    if attempt < 1:
        raise ValueError("attempt must be positive")
    if isinstance(exception, MemoryError):
        return "memory", attempt < MAX_RETRY_ATTEMPTS
    if isinstance(exception, IntegratorException):
        return "integrator_nsteps", attempt < MAX_RETRY_ATTEMPTS
    if isinstance(exception, (TimeoutError, InterruptedError)):
        return "system_transient", attempt < MAX_RETRY_ATTEMPTS
    if isinstance(exception, FileNotFoundError):
        return "parameter_or_data", False
    if isinstance(exception, (FloatingPointError, np.linalg.LinAlgError)):
        return "numerical_failure", False
    if isinstance(exception, OSError):
        if exception.errno == errno.ENOMEM:
            return "memory", attempt < MAX_RETRY_ATTEMPTS
        if exception.errno in {errno.EAGAIN, errno.EINTR, errno.ETIMEDOUT}:
            return "system_transient", attempt < MAX_RETRY_ATTEMPTS
        return "system_error", False
    if isinstance(exception, (KeyError, TypeError, ValueError)):
        return "parameter_or_data", False

    message = str(exception).lower()
    deterministic_markers = (
        "max-depth convergence was not reached",
        "every approximation method failed",
        "is assigned to",
        "no row has sample_id",
        "missing required columns",
        "unexpected time grid",
        "unexpected trajectory shape",
        "non-finite",
    )
    if any(marker in message for marker in deterministic_markers):
        return "parameter_or_data", False
    return "unexpected_error", False


def validate_trajectory(path: Path, sample_id: int) -> None:
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"trajectory was not created: {path}")
    with np.load(path, allow_pickle=False) as archive:
        required = {"id", "times", "rho"}
        missing = required.difference(archive.files)
        if missing:
            raise RuntimeError(f"trajectory is missing arrays: {sorted(missing)}")
        if int(np.asarray(archive["id"]).item()) != int(sample_id):
            raise RuntimeError("trajectory sample ID does not match the requested ID")
        times = np.asarray(archive["times"])
        rho = np.asarray(archive["rho"])
        if times.ndim != 1 or rho.ndim != 3 or rho.shape[0] != times.size:
            raise RuntimeError("trajectory arrays have incompatible shapes")


def _master_reason(report: dict[str, Any]) -> tuple[str, str]:
    remarks = str(report.get("remarks", report.get("status", ""))).strip()
    reason = str(report.get("reason", "")).strip().lower()
    if not reason:
        reason = remarks.partition(":")[0].strip().lower().replace(" ", "_")
    known = {
        "memory", "walltime_or_sigterm", "interrupted", "parameter_or_data",
        "transient_error", "integrator_nsteps", "system_transient",
        "system_error", "numerical_failure", "unexpected_error",
    }
    if reason not in known:
        reason = "unclassified_failure"
    return reason, remarks or "No diagnostic message was recorded."


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(
        f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp"
    )
    try:
        temporary.write_text(text, encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def generate_master_report(
    *,
    csv_file: str | Path,
    data_root: str | Path,
    max_attempts: int,
) -> tuple[Path, Path]:
    """Summarize all HEOM outcomes across the complete design dataset."""
    if max_attempts < 1:
        raise ValueError("max_attempts must be positive")
    csv_file = Path(csv_file)
    data_root = Path(data_root)
    with csv_file.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        missing = {"sample_id", "Type"}.difference(reader.fieldnames or ())
        if missing:
            raise KeyError(f"CSV is missing required columns: {sorted(missing)}")
        sample_ids = sorted({
            int(row["sample_id"])
            for row in reader
            if str(row["Type"]).strip().upper() == "HEOM"
        })

    report_dir = data_root / "reports"
    trajectory_dir = data_root / "trajectories"
    groups: dict[str, list[dict[str, Any]]] = {
        "completed": [], "for_review": [], "sample_failure": [],
        "retry_pending": [], "active": [], "not_tried": [],
    }
    tried = 0
    for sample_id in sample_ids:
        report_path = report_dir / str(sample_id) / f"{sample_id}.json"
        report = _read_json(report_path)
        try:
            validate_trajectory(trajectory_dir / f"{sample_id}.npz", sample_id)
            trajectory_valid = True
        except (OSError, RuntimeError, ValueError, KeyError, TypeError):
            trajectory_valid = False
        if trajectory_valid:
            tried += 1
            groups["completed"].append({"sample_id": sample_id})
            continue
        if report is None:
            if report_path.exists():
                tried += 1
                groups["for_review"].append({
                    "sample_id": sample_id, "attempt": 0,
                    "reason": "invalid_report",
                    "details": "The per-sample JSON report is unreadable or malformed.",
                })
            else:
                groups["not_tried"].append({"sample_id": sample_id})
            continue

        tried += 1
        try:
            attempt = max(1, int(report.get("attempt", 1)))
        except (TypeError, ValueError):
            attempt = 1
        state = str(report.get("state", "unknown")).strip().lower()
        retryable = report.get("retryable") is True
        reason, details = _master_reason(report)
        item = {
            "sample_id": sample_id, "attempt": attempt,
            "reason": reason, "details": details,
        }
        if state == "running":
            groups["active"].append(item)
        elif state == "failed" and reason == "memory":
            groups["for_review"].append(item)
        elif state == "failed" and retryable and attempt < max_attempts:
            groups["retry_pending"].append(item)
        elif state == "failed" and retryable:
            item["reason"] = f"multiple_attempts_failed ({reason})"
            groups["for_review"].append(item)
        elif state == "failed":
            groups["sample_failure"].append(item)
        elif state == "success":
            item["reason"] = "success_without_valid_trajectory"
            groups["for_review"].append(item)
        else:
            item["reason"] = f"unknown_state ({state or 'empty'})"
            groups["for_review"].append(item)

    generated_at = _utc_now().isoformat(timespec="seconds")
    payload = {
        "generated_at_utc": generated_at,
        "total_samples": len(sample_ids), "tried_samples": tried,
        "completed_samples": len(groups["completed"]),
        "for_review_samples": len(groups["for_review"]),
        "sample_failures": len(groups["sample_failure"]),
        "retry_pending_samples": len(groups["retry_pending"]),
        "active_samples": len(groups["active"]),
        "not_tried_samples": len(groups["not_tried"]),
        **groups,
    }
    json_path = report_dir / "MASTER_REPORT.json"
    text_path = report_dir / "MASTER_REPORT.txt"
    _atomic_write_text(json_path, json.dumps(payload, indent=2, sort_keys=True) + "\n")

    lines = [
        "HEOM MASTER REPORT", f"Generated (UTC): {generated_at}",
        f"Completed: {len(groups['completed'])} out of {tried} tried "
        f"({len(sample_ids)} total HEOM samples)",
        f"For review: {len(groups['for_review'])}",
        f"Complete sample failures: {len(groups['sample_failure'])}",
        f"Retry pending: {len(groups['retry_pending'])}",
        f"Active: {len(groups['active'])}",
        f"Not tried: {len(groups['not_tried'])}",
    ]
    for heading, key in (
        ("FOR REVIEW", "for_review"),
        ("COMPLETE SAMPLE FAILURES", "sample_failure"),
        ("RETRY PENDING", "retry_pending"),
        ("ACTIVE", "active"),
        ("NOT TRIED", "not_tried"),
    ):
        lines.extend(["", heading])
        if not groups[key]:
            lines.append("None")
            continue
        for item in groups[key]:
            if key == "not_tried":
                lines.append(
                    f"sample_id={item['sample_id']}: no attempt report or trajectory"
                )
            else:
                lines.append(
                    f"sample_id={item['sample_id']}, attempt={item['attempt']}, "
                    f"reason={item['reason']}: {item['details']}"
                )
    _atomic_write_text(text_path, "\n".join(lines) + "\n")
    return text_path, json_path


def run_and_save(
    sample_id: int,
    *,
    csv_file: str | Path = DEFAULT_CSV_FILE,
    data_root: str | Path = DEFAULT_DATA_ROOT,
) -> Path:
    sample_id = int(sample_id)
    data_root = Path(data_root)
    report_path = data_root / "reports" / str(sample_id) / f"{sample_id}.json"
    trajectory_dir = data_root / "trajectories"

    with SampleLock(sample_id, data_root) as sample_lock:
        reporter = StructuredRunReporter(sample_id, report_path, sample_lock)
        reporter.start()
        solver_options = integrator_options_for_attempt(reporter.attempt)
        previous_signal_handlers: dict[int, Any] = {}

        def handle_cancellation(signum: int, _frame: Any) -> None:
            signal_name = signal.Signals(signum).name
            reporter.record_signal(signal_name)
            raise SystemExit(128 + signum)

        for signum in (signal.SIGINT, signal.SIGTERM):
            previous_signal_handlers[signum] = signal.getsignal(signum)
            signal.signal(signum, handle_cancellation)

        try:
            times, rho_s_t, details = HEOM_run(
                sample_id,
                csv_file=csv_file,
                solver_options=solver_options,
            )
            output_path = save_trajectory(
                sample_id, times, rho_s_t, details, trajectory_dir
            )
            validate_trajectory(output_path, sample_id)
        except Exception as exception:
            reporter.record_failure(exception, solver_options=solver_options)
            raise
        finally:
            for signum, previous_handler in previous_signal_handlers.items():
                signal.signal(signum, previous_handler)

        reporter.record_success(solver_options=solver_options)
        print(f"Saved trajectory: {output_path}", flush=True)
        return output_path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("sample_id", nargs="?", type=int, help="sample_id to run")
    action.add_argument(
        "--estimate-memory",
        metavar="SAMPLE_ID",
        type=int,
        help="fit the bath and print a memory estimate without solving",
    )
    action.add_argument(
        "--master-report",
        action="store_true",
        help="write the aggregate text and JSON reports, then exit",
    )
    parser.add_argument(
        "--csv-file",
        type=Path,
        default=Path(os.environ.get("DESIGN_FILE", DEFAULT_CSV_FILE)),
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(os.environ.get("DATA_ROOT", DEFAULT_DATA_ROOT)),
    )
    parser.add_argument(
        "--memory-depth",
        type=int,
        default=MAX_DEPTH_LIMIT,
    )
    parser.add_argument(
        "--memory-unit",
        choices=("gib", "mib"),
        default="gib",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    if args.memory_depth < 1:
        raise ValueError("--memory-depth must be positive")
    if args.master_report:
        text_path, json_path = generate_master_report(
            csv_file=args.csv_file,
            data_root=args.data_root,
            max_attempts=MAX_RETRY_ATTEMPTS,
        )
        print(f"Master reports: {text_path} and {json_path}")
        return
    if args.estimate_memory is not None:
        memory_gib, _ = estimate_sample_memory_gib(
            args.estimate_memory,
            csv_file=args.csv_file,
            max_depth=args.memory_depth,
        )
        print(ceil(memory_gib * 1024.0) if args.memory_unit == "mib" else f"{memory_gib:.6f}")
        return

    apply_process_memory_limit()
    try:
        run_and_save(
            args.sample_id,
            csv_file=args.csv_file,
            data_root=args.data_root,
        )
    except SampleAlreadyLocked as exception:
        print(str(exception), file=sys.stderr, flush=True)
        raise SystemExit(LOCKED_EXIT_CODE) from None
    except Exception as exception:
        print(
            f"HEOM sample {args.sample_id} failed: "
            f"{type(exception).__name__}: {exception}",
            file=sys.stderr,
            flush=True,
        )
        raise


if __name__ == "__main__":
    main()
