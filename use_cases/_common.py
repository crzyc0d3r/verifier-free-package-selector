"""Shared strict input validation and defensive normalization helpers for practical use cases."""

from __future__ import annotations

import argparse
import math
from typing import Any, Mapping, Sequence


def clean_metric_float(value: float, digits: int = 6) -> float:
    """Round normal magnitudes for readability while preserving precision on tiny positive floats."""
    if value == 0.0 or abs(value) >= 1e-4:
        return round(value, digits)
    return float(value)


def build_use_case_arg_parser(
    prog: str,
    description: str,
    *,
    default_seed: int = 20261216,
) -> argparse.ArgumentParser:
    """Create a standard strict argparse parser for individual use-case CLI entrypoints."""
    parser = argparse.ArgumentParser(prog=prog, description=description)
    parser.add_argument("--json", action="store_true", help="Emit structured JSON output")
    parser.add_argument(
        "--seed",
        type=int,
        default=default_seed,
        help=f"Deterministic PRNG seed (default: {default_seed})",
    )
    return parser


def merge_config_and_kwargs(
    config: Mapping[str, Any] | None,
    allowed_keys: frozenset[str],
    explicit_kwargs: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate config keys, reject Mapping + explicit kwarg conflicts, and return a fresh copy."""
    merged: dict[str, Any] = {}
    if config is not None:
        if not isinstance(config, Mapping):
            raise TypeError(f"config must be a mapping or None, got {type(config).__name__}")
        unknown = set(config.keys()) - allowed_keys
        if unknown:
            bad = ", ".join(sorted(repr(k) for k in unknown))
            raise ValueError(f"Unknown configuration key(s): {bad}")
        for key, value in config.items():
            merged[key] = value

    for key, explicit_val in explicit_kwargs.items():
        if explicit_val is not None:
            if key in merged:
                raise ValueError(
                    f"Conflicting {key!r} provided in both config mapping and explicit keyword argument"
                )
            merged[key] = explicit_val

    return merged


def require_int(
    value: Any,
    name: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    """Validate a strict integer (rejecting bool) within optional inclusive bounds."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}")
    if max_value is not None and value > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {value}")
    return value


def require_float(
    value: Any,
    name: str,
    *,
    min_exclusive: float | None = None,
    min_inclusive: float | None = None,
    max_exclusive: float | None = None,
    max_inclusive: float | None = None,
) -> float:
    """Validate a finite numeric value (rejecting bool, NaN, and Inf) within bounds."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite int or float, got {type(value).__name__}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if min_exclusive is not None and not (fval > min_exclusive):
        raise ValueError(f"{name} must be > {min_exclusive}, got {value!r}")
    if min_inclusive is not None and not (fval >= min_inclusive):
        raise ValueError(f"{name} must be >= {min_inclusive}, got {value!r}")
    if max_exclusive is not None and not (fval < max_exclusive):
        raise ValueError(f"{name} must be < {max_exclusive}, got {value!r}")
    if max_inclusive is not None and not (fval <= max_inclusive):
        raise ValueError(f"{name} must be <= {max_inclusive}, got {value!r}")
    return fval


def require_bool(value: Any, name: str) -> bool:
    """Validate a strict boolean."""
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")
    return value


def require_unique_str_tuple(
    values: Any,
    name: str,
    *,
    min_len: int = 1,
) -> tuple[str, ...]:
    """Validate and copy an ordered sequence of unique non-empty strings into an immutable tuple."""
    if isinstance(values, (str, bytes, bytearray, set, frozenset)) or not isinstance(
        values, Sequence
    ):
        raise TypeError(
            f"{name} must be an ordered sequence of strings (not set/str/bytes), "
            f"got {type(values).__name__}"
        )
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in values:
        if not isinstance(item, str):
            raise TypeError(f"{name} entries must be strings, got {type(item).__name__}")
        stripped = item.strip()
        if not stripped:
            raise ValueError(f"{name} entries must be non-empty strings, got {item!r}")
        if stripped in seen:
            raise ValueError(f"Duplicate identifier {stripped!r} in {name}")
        seen.add(stripped)
        cleaned.append(stripped)
    if len(cleaned) < min_len:
        raise ValueError(f"{name} must contain at least {min_len} unique entries, got {len(cleaned)}")
    return tuple(cleaned)


def require_unique_pos_int_tuple(
    values: Any,
    name: str,
    *,
    min_len: int = 1,
) -> tuple[int, ...]:
    """Validate and copy an ordered sequence of unique positive strict integers into an immutable tuple."""
    if isinstance(values, (str, bytes, bytearray, set, frozenset)) or not isinstance(
        values, Sequence
    ):
        raise TypeError(
            f"{name} must be an ordered sequence of integers (not set/str/bytes), "
            f"got {type(values).__name__}"
        )
    cleaned: list[int] = []
    seen: set[int] = set()
    for item in values:
        ival = require_int(item, f"{name} entry", min_value=1)
        if ival in seen:
            raise ValueError(f"Duplicate integer {ival} in {name}")
        seen.add(ival)
        cleaned.append(ival)
    if len(cleaned) < min_len:
        raise ValueError(f"{name} must contain at least {min_len} unique integers, got {len(cleaned)}")
    return tuple(cleaned)
