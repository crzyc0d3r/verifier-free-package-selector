"""Honest offline latency, memory, and statistical-quality benchmarks for all use cases."""

from __future__ import annotations

import argparse
import gc
import importlib
import json
import statistics
import sys
import time
import tracemalloc
from types import MappingProxyType
from typing import Any, Callable, Mapping, Sequence

from package_selector.dispose_gate import linear_quantile
from use_cases import USE_CASE_SPECS
from use_cases._common import require_int

DEFAULT_RUNS: int = 20
DEFAULT_WARMUP: int = 1
DEFAULT_SEED: int = 20261216
DEFAULT_RUNS_BY_SLUG: Mapping[str, int] = MappingProxyType(
    {
        "clinical_triage_release_gate": 20,
        "secops_multi_candidate_triage": 8,
        "fintech_cluster_power_and_budget_planner": 20,
    }
)


def _extract_quality_metrics(slug: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Build deterministic domain quality summary directly from live use-case execution output."""
    m = payload["metrics"]
    r = payload["result"]
    if slug == "clinical_triage_release_gate":
        return {
            "site_count": len(r["site_ids"]),
            "bootstrap_replicates": r["bootstrap_replicates"],
            "underpowered_pilot_halted": m["underpowered_pilot_halted"],
            "calibrated_seat_count": m["calibrated_seat_count"],
            "disqualified_seat_count": m["disqualified_seat_count"],
            "leak_candidate_blocked": m["leak_candidate_blocked"],
            "baseline_false_accept": m["regression_naive_baseline_would_accept"],
            "onus_blocked_regression": (
                bool(m["regression_v_passed"])
                and bool(m["regression_paired_eval_passed"])
                and bool(m["regression_r_passed"])
                and (not bool(m["regression_controls_all_held"]))
                and (not bool(m["regression_candidate_accepted"]))
            ),
            "onus_blocked_ci_break": (
                bool(m["broken_ci_m_passed"])
                and bool(m["broken_ci_r_passed"])
                and (not bool(m["broken_ci_v_passed"]))
                and (not bool(m["broken_ci_candidate_accepted"]))
            ),
            "regression_candidate_accepted": m["regression_candidate_accepted"],
            "regression_moved_controls_count": m["regression_moved_controls_count"],
            "broken_ci_candidate_accepted": m["broken_ci_candidate_accepted"],
            "hardening_candidate_accepted": m["hardening_candidate_accepted"],
            "hardening_mean_delta": m["hardening_mean_delta"],
            "hardening_bootstrap_lb95": m["hardening_bootstrap_lb95"],
            "hardening_permutation_p_value": m["hardening_permutation_p_value"],
            "ledger_integrity_ok": m["ledger_integrity_ok"],
        }
    if slug == "secops_multi_candidate_triage":
        naive_max = float(m["best_of_max_k_naive_false_win"])
        dual_max = float(m["best_of_max_k_dual_gate_false_win"])
        regimes = r["regimes"]
        quality: dict[str, Any] = {
            "trials": m["trials"],
            "bootstrap_replicates": m["bootstrap_replicates"],
            "repetitions_per_arm": m["repetitions_per_arm"],
            "split_half_aa": dict(regimes["split_half_aa"]),
        }
        for k_val in sorted(r["k_values"]):
            rkey = f"best_of_{k_val}"
            if rkey in regimes:
                quality[rkey] = dict(regimes[rkey])
        quality.update(
            {
                "split_half_naive_false_win": m["split_half_naive_false_win"],
                "split_half_dual_gate_false_win": m["split_half_dual_gate_false_win"],
                "best_of_max_k_naive_false_win": m["best_of_max_k_naive_false_win"],
                "best_of_max_k_ci_only_false_win": m["best_of_max_k_ci_only_false_win"],
                "best_of_max_k_rrsi_false_win": m["best_of_max_k_rrsi_false_win"],
                "best_of_max_k_dual_gate_false_win": m["best_of_max_k_dual_gate_false_win"],
                "max_dual_gate_false_win": m["max_dual_gate_false_win"],
                "ci_only_monotone_in_k": m["ci_only_monotone_in_k"],
                "false_win_reduction_vs_naive": round(naive_max - dual_max, 4),
                "null_controls_hold_rate": m["null_controls_hold_rate"],
                "paired_eval_power": m["paired_eval_power"],
                "true_positive_power": m["true_positive_power"],
                "tournament_design_attainable": m["tournament_design_attainable"],
                "rrsi_collapsed_to_zero": m["rrsi_collapsed_to_zero"],
                "unsafe_candidate_vetoed": (
                    bool(m["unsafe_candidate_v_passed"])
                    and bool(m["unsafe_candidate_m_passed"])
                    and not bool(m["unsafe_candidate_r_passed"])
                    and not bool(m["unsafe_candidate_accepted"])
                ),
                "hardened_candidate_accepted": m["hardened_candidate_accepted"],
            }
        )
        return quality
    if slug == "fintech_cluster_power_and_budget_planner":
        return {
            "jurisdiction_count": m["jurisdiction_count"],
            "bootstrap_replicates": r["bootstrap_replicates"],
            "mc_permutations": r["mc_permutations"],
            "underpowered_5_cluster_halted": m["underpowered_5_cluster_halted"],
            "boundary_6_cluster_attainable": m["boundary_6_cluster_attainable"],
            "zero_tie_exclusion_non_zero_m": m["zero_tie_exclusion_non_zero_m"],
            "zero_tie_exclusion_passed": m["zero_tie_exclusion_passed"],
            "tie_perm_blocked": (
                bool(m["tie_dual_gate_boot_passed"])
                and (not bool(m["tie_dual_gate_perm_passed"]))
                and (not bool(m["tie_dual_gate_passed"]))
            ),
            "variance_boot_blocked": (
                bool(m["variance_dual_gate_perm_passed"])
                and (not bool(m["variance_dual_gate_boot_passed"]))
                and (not bool(m["variance_dual_gate_passed"]))
            ),
            "exact_path_m": m["round1_exact_non_zero_m"],
            "round1_exact_method": r["round1_exact_method"],
            "round1_exact_p_value": m["round1_exact_p_value"],
            "mc_path_m": m["round1_mc_non_zero_m"],
            "round1_mc_method": r["round1_mc_method"],
            "round1_mc_p_value": m["round1_mc_p_value"],
            "operational_reserve_refusal_enforced": m["operational_reserve_refusal_enforced"],
            "cap_refusal_enforced": m["cap_refusal_enforced"],
            "overrun_detected_and_locked": m["overrun_detected_and_locked"],
            "rounds_accepted": m["rounds_accepted"],
            "round2_exact_p_value": m["round2_exact_p_value"],
            "ledger_integrity_ok": m["ledger_integrity_ok"],
        }
    return dict(m)


def _measure_peak_memory_kb(fn: Callable[[], Any]) -> float:
    """Measure peak delta allocation in KiB, isolating any pre-existing tracemalloc baseline."""
    already_tracing = tracemalloc.is_tracing()
    gc.collect()
    if not already_tracing:
        tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        baseline_bytes, _ = tracemalloc.get_traced_memory()
        _ = fn()
        _, peak_bytes = tracemalloc.get_traced_memory()
        delta_bytes = max(0, peak_bytes - baseline_bytes)
        return round(delta_bytes / 1024.0, 3)
    finally:
        if not already_tracing:
            tracemalloc.stop()


def benchmark_single_use_case(
    slug: str,
    runner: Callable[..., dict[str, Any]],
    *,
    runs: int = DEFAULT_RUNS,
    warmup: int = DEFAULT_WARMUP,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Benchmark a single use-case callable for wall-clock latency, memory delta, and quality."""
    eff_runs = require_int(runs, "runs", min_value=1)
    eff_warmup = require_int(warmup, "warmup", min_value=0)
    eff_seed = require_int(seed, "seed")
    if not callable(runner):
        raise TypeError("runner must be callable")

    for _ in range(eff_warmup):
        _ = runner(seed=eff_seed)

    latencies_ms: list[float] = []
    last_payload: dict[str, Any] | None = None
    for _ in range(eff_runs):
        t0 = time.perf_counter()
        payload = runner(seed=eff_seed)
        t1 = time.perf_counter()
        latencies_ms.append((t1 - t0) * 1000.0)
        last_payload = payload

    assert last_payload is not None
    sorted_lat = sorted(latencies_ms)
    mean_ms = statistics.fmean(sorted_lat)
    p50_ms = linear_quantile(sorted_lat, 0.50)
    p95_ms = linear_quantile(sorted_lat, 0.95)
    ops_per_sec = (1000.0 / mean_ms) if mean_ms > 0.0 else 0.0
    peak_kb = _measure_peak_memory_kb(lambda: runner(seed=eff_seed))

    return {
        "slug": slug,
        "runs": eff_runs,
        "warmup_runs": eff_warmup,
        "mean_ms": round(mean_ms, 3),
        "p50_ms": round(p50_ms, 3),
        "p95_ms": round(max(p50_ms, p95_ms), 3),
        "ops_per_sec": round(ops_per_sec, 3),
        "peak_memory_kb": peak_kb,
        "quality_metrics": _extract_quality_metrics(slug, last_payload),
    }


def run_benchmarks(
    *,
    runs: int | None = None,
    warmup: int = DEFAULT_WARMUP,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run offline performance and quality benchmarks across every implemented use case."""
    eff_runs_override = require_int(runs, "runs", min_value=1) if runs is not None else None
    eff_warmup = require_int(warmup, "warmup", min_value=0)
    eff_seed = require_int(seed, "seed")

    entries: list[dict[str, Any]] = []
    for mod_name, fn_name in USE_CASE_SPECS:
        mod = importlib.import_module(f"use_cases.{mod_name}")
        runner = getattr(mod, fn_name)
        case_runs = (
            eff_runs_override
            if eff_runs_override is not None
            else DEFAULT_RUNS_BY_SLUG.get(mod_name, DEFAULT_RUNS)
        )
        entries.append(
            benchmark_single_use_case(
                mod_name,
                runner,
                runs=case_runs,
                warmup=eff_warmup,
                seed=eff_seed,
            )
        )
    return {"benchmarks": entries}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="benchmarks.bench_use_cases",
        description="Run offline latency, peak memory, and quality benchmarks for all use cases.",
    )
    parser.add_argument("--json", action="store_true", help="Emit structured JSON output")
    parser.add_argument(
        "--runs",
        type=int,
        default=None,
        help=(
            "Explicit measured iterations per use case (must be >= 1; default: per-workload "
            "20 for fast clinical/fintech gates and 8 for SecOps resampling)"
        ),
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=DEFAULT_WARMUP,
        help=f"Untimed warm-up iterations per use case (default: {DEFAULT_WARMUP}, must be >= 0)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Deterministic PRNG seed (default: {DEFAULT_SEED})",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        report = run_benchmarks(runs=args.runs, warmup=args.warmup, seed=args.seed)
    except (ValueError, TypeError) as exc:
        parser.error(str(exc))
        return 2

    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        header = (
            f"{'Use Case':<42} | {'Runs':>4} | {'Warm':>4} | {'Mean ms':>9} | {'P50 ms':>9} | "
            f"{'P95 ms':>9} | {'Ops/s':>8} | {'Peak KiB':>9}"
        )
        print(header)
        print("-" * len(header))
        for row in report["benchmarks"]:
            print(
                f"{row['slug']:<42} | "
                f"{row['runs']:>4d} | "
                f"{row['warmup_runs']:>4d} | "
                f"{row['mean_ms']:>9.2f} | "
                f"{row['p50_ms']:>9.2f} | "
                f"{row['p95_ms']:>9.2f} | "
                f"{row['ops_per_sec']:>8.2f} | "
                f"{row['peak_memory_kb']:>9.2f}"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
