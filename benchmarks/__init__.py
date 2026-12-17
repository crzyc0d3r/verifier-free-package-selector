"""Offline performance and quality benchmarks for verifier-free-package-selector use cases."""

from __future__ import annotations

import importlib
from typing import Any

__all__ = [
    "DEFAULT_RUNS",
    "DEFAULT_RUNS_BY_SLUG",
    "DEFAULT_SEED",
    "DEFAULT_WARMUP",
    "benchmark_single_use_case",
    "run_benchmarks",
]

_LAZY_EXPORTS: dict[str, str] = {
    "DEFAULT_RUNS": "benchmarks.bench_use_cases",
    "DEFAULT_RUNS_BY_SLUG": "benchmarks.bench_use_cases",
    "DEFAULT_SEED": "benchmarks.bench_use_cases",
    "DEFAULT_WARMUP": "benchmarks.bench_use_cases",
    "benchmark_single_use_case": "benchmarks.bench_use_cases",
    "run_benchmarks": "benchmarks.bench_use_cases",
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        mod = importlib.import_module(_LAZY_EXPORTS[name])
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
