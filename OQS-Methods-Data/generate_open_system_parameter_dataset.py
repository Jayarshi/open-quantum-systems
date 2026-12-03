#!/usr/bin/env python3
"""Generate a stratified open-system parameter data set.

This is the script version of the design in ``mldata_stratified.ipynb``.
The method regimes are the five regimes in the current design table:

    GKSL, HEOM, PT-TEMPO, UniTEMPO, MesoHOPS

The first seven output columns retain the schema used by the older notebook.
Additional columns record the GKSL confidence and the bath-only workload
heuristic from ``bath_parameter_formula.guess_dt_tcut``.  The heuristic is
used as a *filter* for PT-TEMPO, where the requested estimates are
``t_end/dt < 100`` and ``tcut/dt < 40``.  It is deliberately not treated as a
convergence certificate.

Because the table does not specify a physical simulation end time, the
workload horizon is explicit: by default it is 10 times the larger of
``memory`` and ``beta/(2*pi)`` (and 10 times ``memory`` at zero temperature).
Use the two horizon-factor options to reproduce a different campaign budget.

Examples
--------
Generate a small smoke data set::

    python generate_open_system_parameter_dataset.py 20 \
        --output /tmp/open-system-smoke.csv

Generate the default data set (1000 retained rows per method)::

    python generate_open_system_parameter_dataset.py
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
from pathlib import Path
from typing import Callable

from bath_parameter_formula import guess_dt_tcut


METHOD_ORDER = ("GKSL", "HEOM", "PT-TEMPO", "UniTEMPO", "MesoHOPS")
DEFAULT_OUTPUT = Path(__file__).with_name("open_system_parameter_dataset.csv")

# This is the confidence cut used by the current design table.  It is kept as
# a command-line option because the old notebook used 0.70 in its example.
DEFAULT_GKSL_CONFIDENCE_MIN = 0.80
GKSL_EPSILON_CAP = 0.90

BASE_FIELDS = [
    "sample_id", "Type", "coupling_alpha", "spectral_s", "Memory", "beta",
    "system_d",
]
DERIVED_FIELDS = [
    "gksl_confidence", "guessed_dt", "guessed_tcut", "analysis_end",
    "t_end_over_dt", "tcut_over_dt", "heuristic_filter_pass",
]
OUTPUT_FIELDS = BASE_FIELDS + DERIVED_FIELDS


def log_uniform(rng: random.Random, low: float, high: float) -> float:
    if not (0.0 < low < high):
        raise ValueError("log-uniform bounds must satisfy 0 < low < high")
    return math.exp(rng.uniform(math.log(low), math.log(high)))


def linear_uniform(rng: random.Random, low: float, high: float) -> float:
    if not low < high:
        raise ValueError("linear-uniform bounds must satisfy low < high")
    return float(rng.uniform(low, high))


def integer_uniform(rng: random.Random, low: int, high: int) -> int:
    if high < low:
        raise ValueError("integer-uniform bounds must satisfy low <= high")
    return rng.randint(low, high)


def sample_beta(
    rng: random.Random,
    low: float,
    high: float,
    zero_temperature_fraction: float,
) -> float:
    if rng.random() < zero_temperature_fraction:
        return math.inf
    return log_uniform(rng, low, high)


def sample_gksl_s(rng: random.Random) -> float:
    """50% Ohmic, 25% sub-Ohmic, 25% super-Ohmic."""
    kind = rng.choices(("ohmic", "sub", "super"), weights=(0.50, 0.25, 0.25), k=1)[0]
    if kind == "ohmic":
        return 1.0
    if kind == "sub":
        return linear_uniform(rng, 0.20, 0.95)
    return linear_uniform(rng, 1.10, 3.00)


def sample_heom_s(rng: random.Random) -> float:
    """40% Ohmic, 40% super-Ohmic, 20% mildly sub-Ohmic."""
    kind = rng.choices(("ohmic", "super", "sub"), weights=(0.40, 0.40, 0.20), k=1)[0]
    if kind == "ohmic":
        return 1.0
    if kind == "super":
        return linear_uniform(rng, 1.10, 3.00)
    return linear_uniform(rng, 0.80, 0.95)


def sample_pt_tempo_s(rng: random.Random) -> float:
    """PT-TEMPO is mainly Ohmic, with a super-Ohmic stress branch."""
    if rng.random() < 0.70:
        return 1.0
    return linear_uniform(rng, 1.10, 3.00)


def sample_unit_tempo_s(rng: random.Random) -> float:
    """UniTEMPO is mainly sub-Ohmic, with Ohmic and super-Ohmic cases."""
    kind = rng.choices(("sub", "ohmic", "super"), weights=(0.60, 0.25, 0.15), k=1)[0]
    if kind == "sub":
        return linear_uniform(rng, 0.50, 0.95)
    if kind == "ohmic":
        return 1.0
    return linear_uniform(rng, 1.10, 3.00)


def sample_mesohops_s(rng: random.Random) -> float:
    """60% Ohmic, 25% super-Ohmic, 15% mildly sub-Ohmic."""
    kind = rng.choices(("ohmic", "super", "sub"), weights=(0.60, 0.25, 0.15), k=1)[0]
    if kind == "ohmic":
        return 1.0
    if kind == "super":
        return linear_uniform(rng, 1.10, 3.00)
    return linear_uniform(rng, 0.80, 0.95)


def gksl_epsilon_prefactor(alpha: float, memory: float, s: float) -> float:
    return float(
        2.0 * math.pi * alpha * memory ** (s - 1.0) * math.exp(-memory)
        * max(1.0, memory, abs(s - memory))
    )


def gksl_epsilon_max(alpha: float, memory: float, s: float, beta: float) -> float:
    prefactor = gksl_epsilon_prefactor(alpha, memory, s)
    coth = 1.0 if math.isinf(beta) else 1.0 / math.tanh(beta / 2.0)
    return prefactor * coth


def gksl_confidence(alpha: float, memory: float, s: float, beta: float) -> float:
    """Return the confidence metric used in ``mldata_stratified.ipynb``."""
    coth = 1.0 if math.isinf(beta) else 1.0 / math.tanh(beta / 2.0)
    g = (
        2.0 * math.pi * alpha * memory ** (s - 1.0) * math.exp(-memory) * coth
    )
    epsilons = (g, memory * g, abs(s - memory) * g)
    if any(epsilon >= 1.0 for epsilon in epsilons):
        return 0.0
    transformed = [epsilon / (1.0 - epsilon) for epsilon in epsilons]
    return math.exp(-sum(transformed) / len(transformed))


def minimum_gksl_beta(
    alpha: float, memory: float, s: float, epsilon_cap: float,
) -> float | None:
    """Smallest beta for which epsilon_max is strictly below the cap."""
    prefactor = gksl_epsilon_prefactor(alpha, memory, s)
    if prefactor >= epsilon_cap:
        return None
    return float(math.log((epsilon_cap + prefactor) / (epsilon_cap - prefactor)))


def heuristic_workload(
    beta: float, memory: float, s: float, alpha: float,
    *, finite_horizon_factor: float, zero_temperature_horizon_factor: float,
) -> tuple[float, float, float, float, float]:
    """Return dt, tcut, analysis end, and the two workload ratios.

    The explicit formula is trained on a narrower region than the complete
    method table, so this intentionally requests ``check_range=False``.  It
    remains a ranking/filtering heuristic for out-of-range rows.
    """
    dt, tcut = guess_dt_tcut(
        beta=beta, memory=memory, s=s, alpha=alpha, check_range=False,
    )
    if not (math.isfinite(dt) and math.isfinite(tcut) and dt > 0.0 and tcut > 0.0):
        raise ValueError("guess_dt_tcut returned a non-positive or non-finite value")
    thermal_time = memory if math.isinf(beta) else beta / (2.0 * math.pi)
    analysis_end = (
        zero_temperature_horizon_factor * memory
        if math.isinf(beta)
        else finite_horizon_factor * max(memory, thermal_time)
    )
    return (
        float(dt), float(tcut), float(analysis_end),
        float(analysis_end / dt), float(tcut / dt),
    )


def sample_gksl(rng: random.Random) -> dict[str, object] | None:
    alpha = log_uniform(rng, 1.0e-4, 1.0e-2)
    memory = log_uniform(rng, 0.001, 0.01)
    s = sample_gksl_s(rng)
    d_case = rng.choices(("d2", "d3", "large"), weights=(0.30, 0.20, 0.50), k=1)[0]
    d = 2 if d_case == "d2" else 3 if d_case == "d3" else integer_uniform(rng, 4, 50)

    required_beta = minimum_gksl_beta(alpha, memory, s, GKSL_EPSILON_CAP)
    if required_beta is None:
        return None
    if rng.random() < 0.10:
        beta = math.inf
    else:
        beta_min = max(0.02, required_beta) * (1.0 + 1.0e-12)
        if beta_min >= 50.0:
            return None
        beta = log_uniform(rng, beta_min, 50.0)

    if gksl_epsilon_max(alpha, memory, s, beta) >= GKSL_EPSILON_CAP:
        return None
    return {
        "Type": "GKSL", "coupling_alpha": alpha, "spectral_s": s,
        "Memory": memory, "beta": beta, "system_d": d,
    }


def sample_heom(rng: random.Random) -> dict[str, object] | None:
    alpha = log_uniform(rng, 0.005, 0.5)
    memory = log_uniform(rng, 0.01, 1.5)
    beta = log_uniform(rng, 0.05, 10.0)
    d_case = rng.choices(("d2", "d3", "large"), weights=(0.40, 0.30, 0.30), k=1)[0]
    d = 2 if d_case == "d2" else 3 if d_case == "d3" else integer_uniform(rng, 4, 10)

    # The table explicitly excludes the joint high-alpha/high-d corner.
    if alpha > 0.1 and d > 4:
        return None
    return {
        "Type": "HEOM", "coupling_alpha": alpha,
        "spectral_s": sample_heom_s(rng), "Memory": memory,
        "beta": beta, "system_d": d,
    }


def sample_pt_tempo(rng: random.Random) -> dict[str, object] | None:
    alpha = log_uniform(rng, 0.05, 0.5)
    memory = log_uniform(rng, 0.01, 5.0)
    beta = sample_beta(rng, 1.0, 50.0, 0.20)
    # Exclude simultaneously large coupling, memory, and inverse temperature.
    if 0.2 <= alpha <= 0.5 and 1.0 <= memory <= 5.0 and beta > 20.0:
        return None
    return {
        "Type": "PT-TEMPO", "coupling_alpha": alpha,
        "spectral_s": sample_pt_tempo_s(rng), "Memory": memory,
        "beta": beta, "system_d": integer_uniform(rng, 4, 8),
    }


def sample_unit_tempo(rng: random.Random) -> dict[str, object] | None:
    alpha = log_uniform(rng, 0.1, 1.0)
    memory = log_uniform(rng, 0.01, 5.0)
    beta = sample_beta(rng, 1.0, 50.0, 0.30)
    high_regimes = sum((alpha > 0.2, memory > 2.0, beta > 20.0))
    if high_regimes > 1:
        return None
    return {
        "Type": "UniTEMPO", "coupling_alpha": alpha,
        "spectral_s": sample_unit_tempo_s(rng), "Memory": memory,
        "beta": beta, "system_d": integer_uniform(rng, 2, 4),
    }


def sample_mesohops(rng: random.Random) -> dict[str, object]:
    return {
        "Type": "MesoHOPS",
        "coupling_alpha": log_uniform(rng, 0.05, 0.2),
        "spectral_s": sample_mesohops_s(rng),
        "Memory": log_uniform(rng, 0.01, 1.0),
        "beta": log_uniform(rng, 0.2, 10.0),
        "system_d": integer_uniform(rng, 10, 50),
    }


SAMPLERS: dict[str, Callable[[random.Random], dict[str, object] | None]] = {
    "GKSL": sample_gksl,
    "HEOM": sample_heom,
    "PT-TEMPO": sample_pt_tempo,
    "UniTEMPO": sample_unit_tempo,
    "MesoHOPS": sample_mesohops,
}


def decorate_row(
    row: dict[str, object], confidence_min: float, *,
    finite_horizon_factor: float, zero_temperature_horizon_factor: float,
) -> dict[str, object] | None:
    alpha = float(row["coupling_alpha"])
    memory = float(row["Memory"])
    s = float(row["spectral_s"])
    beta = float(row["beta"])
    confidence = gksl_confidence(alpha, memory, s, beta) if row["Type"] == "GKSL" else math.nan

    if row["Type"] == "GKSL" and confidence <= confidence_min:
        return None

    dt, tcut, analysis_end, end_over_dt, cut_over_dt = heuristic_workload(
        beta, memory, s, alpha,
        finite_horizon_factor=finite_horizon_factor,
        zero_temperature_horizon_factor=zero_temperature_horizon_factor,
    )
    heuristic_pass = (
        (row["Type"] != "PT-TEMPO"
         or (end_over_dt < 100.0 and cut_over_dt < 40.0))
        and (row["Type"] != "MesoHOPS" or analysis_end < 500.0)
    )
    if not heuristic_pass:
        return None

    return {
        **row,
        "gksl_confidence": confidence,
        "guessed_dt": dt,
        "guessed_tcut": tcut,
        "analysis_end": analysis_end,
        "t_end_over_dt": end_over_dt,
        "tcut_over_dt": cut_over_dt,
        "heuristic_filter_pass": 1,
    }


def generate_rows(
    *, count_per_method: int, seed: int, confidence_min: float,
    max_attempts_per_row: int, finite_horizon_factor: float,
    zero_temperature_horizon_factor: float,
) -> tuple[list[dict[str, object]], dict[str, int]]:
    if count_per_method < 1:
        raise ValueError("count_per_method must be positive")
    if not 0.0 <= confidence_min <= 1.0:
        raise ValueError("confidence_min must be in [0, 1]")
    if max_attempts_per_row < 1:
        raise ValueError("max_attempts_per_row must be positive")
    if finite_horizon_factor <= 0 or zero_temperature_horizon_factor <= 0:
        raise ValueError("horizon factors must be positive")

    rng = random.Random(seed)
    rows: list[dict[str, object]] = []
    attempts: dict[str, int] = {}
    for method in METHOD_ORDER:
        retained = 0
        total_attempts = 0
        while retained < count_per_method:
            total_attempts += 1
            if total_attempts > count_per_method * max_attempts_per_row:
                raise RuntimeError(
                    f"could not retain {count_per_method} {method} rows after "
                    f"{total_attempts - 1} attempts"
                )
            candidate = SAMPLERS[method](rng)
            if candidate is None:
                continue
            try:
                decorated = decorate_row(
                    candidate, confidence_min,
                    finite_horizon_factor=finite_horizon_factor,
                    zero_temperature_horizon_factor=zero_temperature_horizon_factor,
                )
            except (ArithmeticError, ValueError, OverflowError):
                decorated = None
            if decorated is None:
                continue
            rows.append(decorated)
            retained += 1
        attempts[method] = total_attempts

    # Keep method blocks in the table's order. Within a method, increasing
    # estimated end-time work makes the output deterministic and easy to scan.
    rows.sort(key=lambda row: (
        METHOD_ORDER.index(str(row["Type"])),
        float(row["t_end_over_dt"]),
        float(row["tcut_over_dt"]),
    ))
    for sample_id, row in enumerate(rows, 1):
        row["sample_id"] = sample_id
    return rows, attempts


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=OUTPUT_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def retained_statistics(rows: list[dict[str, object]]) -> dict[str, dict[str, object]]:
    """Summarize distributions after all conditional filters are applied."""
    result: dict[str, dict[str, object]] = {}
    for method in METHOD_ORDER:
        method_rows = [row for row in rows if row["Type"] == method]
        spectral_counts = {"ohmic": 0, "sub_ohmic": 0, "super_ohmic": 0}
        for row in method_rows:
            s = float(row["spectral_s"])
            category = "ohmic" if s == 1.0 else "sub_ohmic" if s < 1.0 else "super_ohmic"
            spectral_counts[category] += 1
        zero_temperature_count = sum(
            math.isinf(float(row["beta"])) for row in method_rows
        )
        result[method] = {
            "count": len(method_rows),
            "zero_temperature_count": zero_temperature_count,
            "zero_temperature_fraction": zero_temperature_count / len(method_rows),
            "spectral_counts": spectral_counts,
        }
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "count", nargs="?", type=int,
        help="retained rows per method (default: 1000)",
    )
    parser.add_argument(
        "--count-per-method", dest="count_option", type=int,
        help="named alias for the positional count",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--gksl-confidence-min", type=float,
        default=DEFAULT_GKSL_CONFIDENCE_MIN,
        help="retain GKSL rows only when confidence is strictly above this value",
    )
    parser.add_argument(
        "--max-attempts-per-row", type=int, default=1000,
        help="resampling budget for each retained row and method",
    )
    parser.add_argument(
        "--finite-horizon-factor", type=float, default=10.0,
        help="workload horizon in units of max(memory, beta/(2*pi)); default 10",
    )
    parser.add_argument(
        "--zero-temperature-horizon-factor", type=float, default=10.0,
        help="workload horizon in units of memory for beta=inf; default 10",
    )
    args = parser.parse_args()
    if args.count is not None and args.count_option is not None:
        parser.error("give the count either positionally or with --count-per-method, not both")
    args.count_per_method = (
        args.count_option if args.count_option is not None
        else args.count if args.count is not None
        else 1000
    )
    if args.count_per_method < 1:
        parser.error("count must be positive")
    if not 0.0 <= args.gksl_confidence_min <= 1.0:
        parser.error("--gksl-confidence-min must be in [0, 1]")
    if args.max_attempts_per_row < 1:
        parser.error("--max-attempts-per-row must be positive")
    if args.finite_horizon_factor <= 0 or args.zero_temperature_horizon_factor <= 0:
        parser.error("horizon factors must be positive")
    return args


def main() -> int:
    args = parse_args()
    rows, attempts = generate_rows(
        count_per_method=args.count_per_method,
        seed=args.seed,
        confidence_min=args.gksl_confidence_min,
        max_attempts_per_row=args.max_attempts_per_row,
        finite_horizon_factor=args.finite_horizon_factor,
        zero_temperature_horizon_factor=args.zero_temperature_horizon_factor,
    )
    output = args.output.resolve()
    write_csv(output, rows)
    statistics = retained_statistics(rows)
    metadata = {
        "schema_version": 1,
        "methods": list(METHOD_ORDER),
        "rows_per_method": args.count_per_method,
        "total_rows": len(rows),
        "seed": args.seed,
        "gksl_confidence_min_strict": args.gksl_confidence_min,
        "gksl_epsilon_cap": GKSL_EPSILON_CAP,
        "pt_tempo_filter": "t_end/dt < 100 and tcut/dt < 40",
        "mesohops_filter": "analysis_end < 500",
        "finite_horizon_factor": args.finite_horizon_factor,
        "zero_temperature_horizon_factor": args.zero_temperature_horizon_factor,
        "heuristic": "bath_parameter_formula.guess_dt_tcut(..., check_range=False)",
        "sampling_attempts": attempts,
        "retained_statistics": statistics,
        "known_design_conflict": (
            "PT-TEMPO beta=inf candidates cannot satisfy tcut/dt < 40 with "
            "the current guess_dt_tcut zero-temperature branch"
        ),
    }
    metadata_path = output.with_suffix(output.suffix + ".metadata.json")
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(rows)} rows to {output}")
    print(f"metadata written to {metadata_path}")
    for method in METHOD_ORDER:
        zero_count = statistics[method]["zero_temperature_count"]
        print(
            f"  {method}: {args.count_per_method} retained "
            f"({attempts[method]} attempts; {zero_count} zero-temperature)"
        )
    if statistics["PT-TEMPO"]["zero_temperature_count"] == 0:
        print(
            "WARNING: PT-TEMPO retained no zero-temperature rows: the current "
            "zero-temperature workload heuristic cannot meet tcut/dt < 40."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
