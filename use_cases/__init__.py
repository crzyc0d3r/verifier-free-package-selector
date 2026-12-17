"""Practical real-world use cases for verifier-free-package-selector."""

from __future__ import annotations

import importlib
from typing import Any

from ._common import require_int

__all__ = [
    "USE_CASE_SPECS",
    "run_all_use_cases",
    "run_clinical_triage_release_gate",
    "run_fintech_cluster_power_and_budget_planner",
    "run_secops_multi_candidate_triage",
]

USE_CASE_SPECS: tuple[tuple[str, str], ...] = (
    ("clinical_triage_release_gate", "run_clinical_triage_release_gate"),
    ("secops_multi_candidate_triage", "run_secops_multi_candidate_triage"),
    (
        "fintech_cluster_power_and_budget_planner",
        "run_fintech_cluster_power_and_budget_planner",
    ),
)

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "run_clinical_triage_release_gate": (
        "use_cases.clinical_triage_release_gate",
        "run_clinical_triage_release_gate",
    ),
    "run_secops_multi_candidate_triage": (
        "use_cases.secops_multi_candidate_triage",
        "run_secops_multi_candidate_triage",
    ),
    "run_fintech_cluster_power_and_budget_planner": (
        "use_cases.fintech_cluster_power_and_budget_planner",
        "run_fintech_cluster_power_and_budget_planner",
    ),
}


def run_all_use_cases(*, seed: int = 20261216) -> dict[str, Any]:
    """Execute all practical use cases deterministically and return structured results."""
    eff_seed = require_int(seed, "seed")
    entries: list[dict[str, Any]] = []
    for mod_name, fn_name in USE_CASE_SPECS:
        mod = importlib.import_module(f"use_cases.{mod_name}")
        runner = getattr(mod, fn_name)
        entries.append(runner(seed=eff_seed))
    return {"use_cases": entries}


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        mod_path, attr_name = _LAZY_EXPORTS[name]
        mod = importlib.import_module(mod_path)
        return getattr(mod, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
