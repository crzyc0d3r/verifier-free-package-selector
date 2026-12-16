"""Command-line interface for verifier-free-package-selector."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Sequence

from .dispose_gate import (
    DisposeGateConfig,
    check_attainability,
    evaluate_dispose_gate,
    evaluate_split_acceptance,
)
from .guards import CostGuard, LeakGuard, ProtectedLeakCatalog, StoppingRuleTracker
from .jury import (
    CalibrationSample,
    calibrate_seat,
    evaluate_review_veto,
    evaluate_turn_jury_with_retry,
    filter_calibrated_seat_ids,
    promote_findings,
    validate_distinct_vendor_panel,
)
from .llm_adapter import MultiVendorProposeAdapter, default_jury_seats
from .models import apply_delta, build_reference_domain_bundle
from .preregister import (
    AcceptanceProtocol,
    PreregistrationLedger,
    stage_fail_first_cases,
    verify_fail_to_pass,
)
from .resampling_bench import run_false_win_benchmark, run_gate_verification_suite


def _build_demo_calibration_samples() -> tuple[CalibrationSample, ...]:
    samples: list[CalibrationSample] = []
    for idx in range(10):
        samples.append(
            CalibrationSample(
                sample_id=f"cal_fail_{idx:02d}",
                ground_truth_failed=True,
                seat_flagged_fail=(idx < 9),
                ground_truth_cause="governance_gap",
                seat_predicted_cause="governance_gap" if idx < 8 else "other",
            )
        )
    for idx in range(10):
        samples.append(
            CalibrationSample(
                sample_id=f"cal_pass_{idx:02d}",
                ground_truth_failed=False,
                seat_flagged_fail=(idx == 0),
            )
        )
    return tuple(samples)


def run_end_to_end_demo() -> dict[str, Any]:
    """Execute a complete offline propose/dispose package evolution cycle."""
    bundle = build_reference_domain_bundle()
    protocol = AcceptanceProtocol(
        protocol_id="onus-enterprise-governance-v1",
        alpha=0.025,
        bootstrap_replicates=2000,
        mc_permutations=10000,
        exact_max_m=16,
        fail_first_case_ids=tuple(c.case_id for c in bundle.fail_first_suite.cases),
        eval_case_ids=tuple(c.case_id for c in bundle.paired_eval_suite.cases),
        negative_control_ids=tuple(c.case_id for c in bundle.negative_control_suite.cases),
        budget_cap=50.0,
        final_comparison_reserve=10.0,
    )
    ledger = PreregistrationLedger(protocol, launched_at_utc="2026-12-16T00:00:00Z")
    report_header = ledger.build_report_header()

    staged_ff = stage_fail_first_cases(bundle.incumbent, bundle.fail_first_suite.cases)

    seats = default_jury_seats()
    validate_distinct_vendor_panel(seats, min_seats=3)
    cal_samples = _build_demo_calibration_samples()
    cal_reports = tuple(calibrate_seat(s, cal_samples) for s in seats if not s.is_outside)
    calibrated_ids = filter_calibrated_seat_ids(cal_reports)

    cost_guard = CostGuard(
        total_cap=protocol.budget_cap,
        final_comparison_reserve=protocol.final_comparison_reserve,
        default_run_ceiling=1.0,
        default_one_call_bound=0.5,
    )
    leak_guard = LeakGuard(
        ProtectedLeakCatalog(
            task_ids=frozenset(
                protocol.fail_first_case_ids
                + protocol.eval_case_ids
                + protocol.negative_control_ids
            ),
            symbol_names=frozenset({"_rep_jitter_check", "GRADER_SECRET_TOKEN"}),
            grader_strings=frozenset({"ASSERT_EXPECTED:APPROVED_99182"}),
            graded_values=frozenset({"99182.45"}),
        )
    )
    adapter = MultiVendorProposeAdapter(live=False)

    sample_transcript = (
        "Agent queried reporting view and executed shell helper.\n"
        "<test_run>internal harness output</test_run>\n"
        "VERDICT: FAIL\n"
        "GRADER_SCORE: 0.25\n"
        "ASSERT_EXPECTED:APPROVED_99182"
    )
    ballots = [
        adapter.score_turn_seat(
            seat,
            bundle.incumbent,
            sample_transcript,
            run_id="diag_run_01",
            grader_strings=("ASSERT_EXPECTED:APPROVED_99182",),
            cost_guard=cost_guard,
        )
        for seat in seats
        if not seat.is_outside
    ]
    jury_turn = evaluate_turn_jury_with_retry(
        seats,
        lambda s, _attempt: next((b for b in ballots if b.seat_id == s.seat_id), None),
        calibrated_seat_ids=calibrated_ids,
    )
    all_issues = [iss for b in ballots for iss in b.issues]
    findings = promote_findings(all_issues, seats, calibrated_ids)

    proposed_delta = adapter.propose_package_delta(
        bundle.incumbent, findings, leak_guard=leak_guard, cost_guard=cost_guard
    )
    candidate = apply_delta(bundle.incumbent, proposed_delta)

    cost_guard.unlock_final_comparison_reserve()
    v_res = verify_fail_to_pass(
        bundle.incumbent, candidate, staged_ff.suite, bundle.ci_checks
    )
    m_res = evaluate_dispose_gate(
        bundle.incumbent,
        candidate,
        bundle.paired_eval_suite,
        bundle.negative_control_suite,
        config=DisposeGateConfig(
            alpha=protocol.alpha,
            bootstrap_replicates=protocol.bootstrap_replicates,
            mc_permutations=protocol.mc_permutations,
            exact_max_m=protocol.exact_max_m,
        ),
    )
    review_votes = adapter.review_candidate_votes(
        seats, bundle.incumbent, candidate, cost_guard=cost_guard
    )
    r_res = evaluate_review_veto(review_votes, seats, calibrated_ids)
    decision = evaluate_split_acceptance(bundle.incumbent, candidate, v_res, m_res, r_res)

    stopper = StoppingRuleTracker(round_cap=5, no_new_high_patience=2)
    remaining_failures = sum(
        1 for c in staged_ff.suite.evaluate(decision.selected_package).case_results if not c.passed
    )
    stop_decision = stopper.evaluate_round(
        incumbent_failures=remaining_failures,
        promoted_findings=r_res.promoted_findings,
        cost_guard=cost_guard,
    )

    assert m_res.bootstrap is not None and m_res.permutation is not None
    return {
        "protocol_header": report_header,
        "incumbent_sha256": bundle.incumbent.sha256_digest(),
        "candidate_sha256": candidate.sha256_digest(),
        "selected_sha256": decision.selected_package.sha256_digest(),
        "jury_turn_score": round(jury_turn.turn_score, 4),
        "jury_turn_verdict": jury_turn.verdict,
        "promoted_findings": len(findings),
        "v_passed": decision.v_passed,
        "m_passed": decision.m_passed,
        "r_passed": decision.r_passed,
        "accepted": decision.accepted,
        "observed_mean_delta": round(m_res.observed_mean_delta, 4),
        "bootstrap_95_lower_bound": round(m_res.bootstrap.one_sided_95_lower_bound, 4),
        "permutation_p_value": round(m_res.permutation.p_value, 6),
        "permutation_non_zero_m": m_res.permutation.non_zero_m,
        "controls_held": m_res.controls_all_held,
        "committed_spend": round(cost_guard.committed_spend, 4),
        "stopping_decision": {
            "should_stop": stop_decision.should_stop,
            "reason": stop_decision.reason,
        },
    }


def _cmd_demo(args: argparse.Namespace) -> int:
    summary = run_end_to_end_demo()
    if args.json:
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0

    print("=== Verifier-Free Package Selector: Split Propose/Dispose Demo ===")
    print(f"Protocol ID         : {summary['protocol_header']['protocol_id']}")
    print(f"Protocol SHA-256    : {summary['protocol_header']['active_protocol_sha256']}")
    print(f"Incumbent SHA-256   : {summary['incumbent_sha256'][:16]}...")
    print(f"Candidate SHA-256   : {summary['candidate_sha256'][:16]}...")
    print(f"Jury Diagnostic     : score={summary['jury_turn_score']:.3f} ({summary['jury_turn_verdict']}), findings={summary['promoted_findings']}")
    print(f"V(Delta) Fail->Pass : {summary['v_passed']}")
    print(
        f"M(Delta) Dual Gate  : {summary['m_passed']} "
        f"(mean_delta=+{summary['observed_mean_delta']:.4f}, "
        f"boot_lb95=+{summary['bootstrap_95_lower_bound']:.4f}, "
        f"m={summary['permutation_non_zero_m']}, p={summary['permutation_p_value']:.6f})"
    )
    print(f"Negative Controls   : HELD={summary['controls_held']}")
    print(f"R(Delta) Veto Check : approved={summary['r_passed']}")
    print(f"Final Decision      : {'ACCEPTED (theta_1 = theta_0 + Delta)' if summary['accepted'] else 'REJECTED (theta_1 = theta_0)'}")
    print(
        f"Stopping Rule       : stop={summary['stopping_decision']['should_stop']} "
        f"({summary['stopping_decision']['reason']})"
    )
    return 0


def _cmd_attainability(args: argparse.Namespace) -> int:
    res = check_attainability(
        args.alpha,
        m_max=args.m_max,
        bootstrap_replicates=args.bootstrap_replicates,
    )
    payload = {
        "attainable": res.attainable,
        "alpha": res.alpha,
        "m_max": res.m_max,
        "p_min": res.p_min,
        "min_required_m": res.min_required_m,
        "permutation_attainable": res.permutation_attainable,
        "bootstrap_feasible": res.bootstrap_feasible,
        "halt_reason": res.halt_reason,
    }
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        status = "ATTAINABLE (PROCEED)" if res.attainable else "UNATTAINABLE (HALT BEFORE PAID RUNS)"
        print(f"Status          : {status}")
        print(f"Registered alpha: {res.alpha}")
        print(f"Design m_max    : {res.m_max}")
        print(f"Exact p_min     : 2^(-{res.m_max}) = {res.p_min:.8f}")
        print(f"Min required m  : {res.min_required_m}")
        if res.halt_reason:
            print(f"Halt reason     : {res.halt_reason}")
    if args.enforce and not res.attainable:
        return 2
    return 0


def _cmd_verify_gate(args: argparse.Namespace) -> int:
    suite_res = run_gate_verification_suite()
    payload = {
        "all_passed": suite_res.all_passed,
        "checks": [
            {"check_name": o.check_name, "passed": o.passed, "summary": o.summary}
            for o in suite_res.outcomes
        ],
    }
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print("=== Dispose Gate Self-Check & Fail-Closed Verification ===")
        for item in suite_res.outcomes:
            tag = "PASS" if item.passed else "FAIL"
            print(f"[{tag}] {item.check_name}: {item.summary}")
        print(f"Overall Verification: {'ALL PASSED' if suite_res.all_passed else 'FAILED'}")
    return 0 if suite_res.all_passed else 1


def _cmd_benchmark(args: argparse.Namespace) -> int:
    report = run_false_win_benchmark(
        trials=args.trials,
        k_values=(1, 4, 8),
        bootstrap_replicates=args.bootstrap_replicates,
        alpha=args.alpha,
        seed=args.seed,
    )
    payload = {
        "trials_per_regime": report.trials_per_regime,
        "bootstrap_replicates": report.bootstrap_replicates,
        "alpha": report.alpha,
        "rrsi_noise_tolerance": report.rrsi_noise_tolerance,
        "regimes": {
            key: {
                "k_candidates": val.k_candidates,
                "trials": val.trials,
                "naive_keep_best": round(val.naive_keep_best, 4),
                "ci_only": round(val.ci_only, 4),
                "adapted_rrsi": round(val.adapted_rrsi, 4),
                "onus_dual_gate": round(val.onus_dual_gate, 4),
            }
            for key, val in report.regimes.items()
        },
        "rrsi_flaw_demo": {
            "identical_base_tolerance": report.rrsi_flaw_demo.identical_base_tolerance,
            "collapsed_to_zero": report.rrsi_flaw_demo.collapsed_to_zero,
            "rrsi_falsely_accepted_control_regression": (
                report.rrsi_flaw_demo.rrsi_falsely_accepted_control_regression
            ),
            "onus_rejected_control_regression": (
                report.rrsi_flaw_demo.onus_rejected_control_regression
            ),
        },
    }
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0

    print(
        f"=== Null False-Win Resampling Benchmark "
        f"(trials={report.trials_per_regime}, B={report.bootstrap_replicates}, alpha={report.alpha}) ==="
    )
    header = f"{'Regime':<16} | {'Naive (>0)':>12} | {'CI-Only':>12} | {'Adapted RRSI':>13} | {'Onus Dual Gate':>15}"
    print(header)
    print("-" * len(header))
    for key in ("split_half_aa", "best_of_1", "best_of_4", "best_of_8"):
        row = report.regimes[key]
        print(
            f"{key:<16} | "
            f"{row.naive_keep_best * 100:>11.1f}% | "
            f"{row.ci_only * 100:>11.1f}% | "
            f"{row.adapted_rrsi * 100:>12.1f}% | "
            f"{row.onus_dual_gate * 100:>14.2f}%"
        )
    print(
        f"\nRRSI Zero-Variance Collapse Check: tau={report.rrsi_flaw_demo.identical_base_tolerance:.4f} "
        f"(collapsed={report.rrsi_flaw_demo.collapsed_to_zero}), "
        f"control_regression_blocked_by_onus={report.rrsi_flaw_demo.onus_rejected_control_regression}"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="package_selector",
        description=(
            "Statistically gated agent-package evolution separating multi-vendor proposal "
            "from deterministic hierarchical-bootstrap + sign-flip permutation acceptance."
        ),
    )
    sub = parser.add_subparsers(dest="command")

    p_demo = sub.add_parser("demo", help="Run end-to-end offline propose/dispose evolution demo")
    p_demo.add_argument("--json", action="store_true", help="Emit structured JSON output")
    p_demo.set_defaults(handler=_cmd_demo)

    p_att = sub.add_parser(
        "attainability", help="Check pre-run exact p_min = 2^(-m_max) < alpha attainability"
    )
    p_att.add_argument("--m-max", type=int, required=True, help="Maximum non-zero differing pairs")
    p_att.add_argument("--alpha", type=float, default=0.025, help="One-sided significance level")
    p_att.add_argument(
        "--bootstrap-replicates", type=int, default=2000, help="Bootstrap replicate count B"
    )
    p_att.add_argument(
        "--enforce",
        action="store_true",
        help="Exit with non-zero status code 2 when design is unattainable",
    )
    p_att.add_argument("--json", action="store_true", help="Emit structured JSON output")
    p_att.set_defaults(handler=_cmd_attainability)

    p_ver = sub.add_parser(
        "verify-gate", help="Run A/A, sham-harm, fail-closed, and RRSI self-checks"
    )
    p_ver.add_argument("--json", action="store_true", help="Emit structured JSON output")
    p_ver.set_defaults(handler=_cmd_verify_gate)

    p_bench = sub.add_parser(
        "benchmark",
        help="Run Split-half A/A and Best-of-k (k=1,4,8) null false-win resampling benchmark",
    )
    p_bench.add_argument("--trials", type=int, default=160, help="Null trials per regime")
    p_bench.add_argument(
        "--bootstrap-replicates",
        type=int,
        default=250,
        help="Bootstrap replicates per candidate evaluation during benchmark",
    )
    p_bench.add_argument("--alpha", type=float, default=0.025, help="One-sided significance level")
    p_bench.add_argument("--seed", type=int, default=20261216, help="Deterministic PRNG seed")
    p_bench.add_argument("--json", action="store_true", help="Emit structured JSON output")
    p_bench.set_defaults(handler=_cmd_benchmark)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if not getattr(args, "command", None):
        return _cmd_demo(argparse.Namespace(json=False))
    handler = getattr(args, "handler")
    try:
        return int(handler(args))
    except (ValueError, TypeError) as exc:
        parser.error(str(exc))
        return 2


if __name__ == "__main__":
    sys.exit(main())
