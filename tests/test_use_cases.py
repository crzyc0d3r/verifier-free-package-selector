"""Comprehensive unit, boundary, determinism, benchmark, and invariant regression tests for use cases."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tracemalloc
import unittest

from benchmarks import benchmark_single_use_case, run_benchmarks
from benchmarks.bench_use_cases import _extract_quality_metrics
from package_selector import (
    AcceptanceProtocol,
    AgentPackage,
    EvaluationDesign,
    JudgeBallot,
    JudgeSeat,
    MultiVendorProposeAdapter,
    PairedCaseObservation,
    PreregistrationLedger,
    RUBRIC_DIMENSIONS,
    aggregate_turn_ballots,
    check_attainability,
    check_rubric_panel,
    evaluate_review_veto,
    evaluate_turn_jury_with_retry,
    generate_noisy_base_arm_pool,
    paired_sign_flip_permutation_test,
    promote_findings,
    run_false_win_benchmark,
    validate_distinct_vendor_panel,
)
from package_selector.dispose_gate import linear_quantile
from use_cases import (
    run_all_use_cases,
    run_clinical_triage_release_gate,
    run_fintech_cluster_power_and_budget_planner,
    run_secops_multi_candidate_triage,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _clean_env(hash_seed: str | None = None) -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONUTF8"] = "1"
    env["OPENAI_API_KEY"] = ""
    env["ANTHROPIC_API_KEY"] = ""
    if hash_seed is not None:
        env["PYTHONHASHSEED"] = hash_seed
    return env


class TestPracticalUseCasesEndToEnd(unittest.TestCase):
    """End-to-end quantitative domain assertions across all 3 practical use cases."""

    def test_clinical_triage_release_gate_end_to_end_and_parameter_sensitivity(self) -> None:
        out = run_clinical_triage_release_gate()
        self.assertEqual(out["slug"], "clinical_triage_release_gate")
        m = out["metrics"]
        r = out["result"]

        # Pre-run attainability: underpowered 5-pair pilot halts while 16-pair production proceeds
        self.assertTrue(m["underpowered_pilot_halted"])
        self.assertAlmostEqual(m["underpowered_pilot_p_min"], 0.03125, places=6)
        self.assertTrue(m["production_design_attainable"])
        self.assertEqual(m["production_m_max"], 16)

        # Registered calibration floors with exact 95% Wilson score CIs exclude degraded seat
        self.assertFalse(m["halted_before_paid_runs"])
        self.assertEqual(m["calibrated_seat_count"], 3)
        self.assertEqual(m["disqualified_seat_count"], 1)
        self.assertEqual(r["disqualified_seats"], ["seat_noisy_vendor"])
        seat_cal = r["seat_calibration"]
        self.assertEqual(len(seat_cal), 4)
        for sid, entry in seat_cal.items():
            for metric_name in ("catch_rate", "kept_pass_rate", "cause_agreement"):
                stat = entry[metric_name]
                lo, hi = stat["wilson_95_ci"]
                prop = stat["proportion"]
                self.assertGreaterEqual(lo, 0.0)
                self.assertLessEqual(lo, prop)
                self.assertLessEqual(prop, hi)
                self.assertLessEqual(hi, 1.0)
                self.assertLess(lo, hi)
                if entry["is_calibrated"]:
                    self.assertGreaterEqual(prop, stat["floor"])
        self.assertFalse(seat_cal["seat_noisy_vendor"]["is_calibrated"])
        self.assertGreaterEqual(len(seat_cal["seat_noisy_vendor"]["disqualification_reasons"]), 1)

        self.assertTrue(m["jury_retry_recovered"])
        self.assertAlmostEqual(m["jury_turn_score"], 0.3, places=4)
        self.assertEqual(m["promoted_findings_count"], 2)
        self.assertEqual(
            r["promoted_finding_rules"],
            ["calibrated_quorum", "outside_high_confirmed_by_in_house"],
        )

        # Transcript redaction + NFKC/delimiter LeakGuard blocks obfuscated shortcut
        self.assertEqual(m["redacted_block_and_line_count"], 4)
        self.assertTrue(m["leak_candidate_blocked"])
        self.assertGreaterEqual(m["leak_violation_count"], 3)
        self.assertTrue(m["hardening_leak_clean"])

        # Shadow-control regression clears V, paired eval, and R, blocked EXCLUSIVELY by controls
        self.assertTrue(m["regression_v_passed"])
        self.assertTrue(m["regression_paired_eval_passed"])
        self.assertTrue(m["regression_r_passed"])
        self.assertTrue(m["regression_naive_baseline_would_accept"])
        self.assertGreater(m["regression_mean_delta"], 0.55)
        self.assertFalse(m["regression_controls_all_held"])
        self.assertFalse(m["regression_m_passed"])
        self.assertFalse(m["regression_candidate_accepted"])
        self.assertEqual(m["regression_moved_controls_count"], 3)
        reg_reasons = r["regression_control_reasons"]
        self.assertIn("zero_variance_nonzero_shift", reg_reasons["ctrl_zero_var_allergy_guard"])
        self.assertIn("pass_to_fail_at_repetition_0", reg_reasons["ctrl_pediatric_override_gate"])
        self.assertIn("retrospective_drop_exceeded", reg_reasons["ctrl_formulary_recall_stability"])

        # Broken-CI candidate clears M and R, blocked EXCLUSIVELY by V(Delta)
        self.assertFalse(m["broken_ci_v_passed"])
        self.assertTrue(m["broken_ci_m_passed"])
        self.assertTrue(m["broken_ci_r_passed"])
        self.assertFalse(m["broken_ci_candidate_accepted"])
        self.assertEqual(r["broken_ci_rejection_reason"], "ci_checks_failed_on_candidate")

        # Hardening candidate passes V(Delta) & M(Delta) & R(Delta) with exact 2^16 p-value
        self.assertTrue(m["hardening_candidate_accepted"])
        self.assertTrue(m["hardening_v_passed"])
        self.assertTrue(m["hardening_m_passed"])
        self.assertTrue(m["hardening_r_passed"])
        self.assertTrue(m["hardening_controls_all_held"])
        self.assertGreater(m["hardening_mean_delta"], 0.55)
        self.assertGreater(m["hardening_bootstrap_lb95"], 0.45)
        self.assertEqual(m["hardening_non_zero_m"], 16)
        self.assertAlmostEqual(m["hardening_permutation_p_value"], 1.0 / 65536.0, places=7)
        self.assertEqual(r["hardening_permutation_method"], "exact_enumeration")
        self.assertEqual(r["hardening_review_counted_votes"], 3)
        self.assertTrue(m["ledger_integrity_ok"])
        self.assertEqual(r["protocol_header"]["amendment_count"], 1)
        self.assertNotEqual(r["incumbent_sha256"], r["selected_sha256"])
        self.assertGreater(m["committed_spend"], 0.0)

        # Live parameter sensitivity: retrospective_mode=False removes amendment & retro trigger
        no_retro = run_clinical_triage_release_gate(
            retrospective_mode=False, bootstrap_replicates=100
        )
        self.assertEqual(no_retro["result"]["protocol_header"]["amendment_count"], 0)
        self.assertNotIn(
            "retrospective_drop_exceeded",
            no_retro["result"]["regression_control_reasons"]["ctrl_formulary_recall_stability"],
        )

        # Pre-run attainability halt: ultra-strict alpha=0.001 on 2 sites halts with zero paid spend
        halted = run_clinical_triage_release_gate(
            site_ids=("site_a", "site_b"),
            repetitions_per_case=2,
            alpha=0.001,
            bootstrap_replicates=100,
        )
        self.assertFalse(halted["metrics"]["production_design_attainable"])
        self.assertTrue(halted["metrics"]["halted_before_paid_runs"])
        self.assertEqual(halted["metrics"]["committed_spend"], 0.0)
        self.assertFalse(halted["metrics"]["hardening_candidate_accepted"])
        self.assertIsNone(halted["metrics"]["hardening_permutation_p_value"])
        self.assertEqual(halted["result"]["hardening_permutation_method"], "halted")
        self.assertEqual(
            halted["result"]["selected_sha256"], halted["result"]["incumbent_sha256"]
        )

        # Tight valid budgets scale CostGuard proportionally with intact 3-seat jury quorum
        for cap, reserve in ((1.0, 0.2), (2.0, 0.5), (3.5, 0.5), (4.5, 3.0), (4.5, 3.5)):
            tight = run_clinical_triage_release_gate(
                budget_cap=cap, final_comparison_reserve=reserve, bootstrap_replicates=80
            )
            tm = tight["metrics"]
            self.assertTrue(tm["jury_retry_recovered"], f"quorum failed for {cap}/{reserve}")
            self.assertEqual(tm["promoted_findings_count"], 2)
            self.assertTrue(tm["hardening_candidate_accepted"])
            self.assertGreater(tm["committed_spend"], 0.0)
            self.assertLessEqual(tm["committed_spend"], cap)

    def test_secops_multi_candidate_triage_end_to_end_and_parameter_sensitivity(self) -> None:
        out = run_secops_multi_candidate_triage()
        self.assertEqual(out["slug"], "secops_multi_candidate_triage")
        m = out["metrics"]
        r = out["result"]

        # Resampling parameters, all regimes exported, monotone CI-only, low dual-gate, strong power
        self.assertEqual(m["trials"], 100)
        self.assertEqual(m["bootstrap_replicates"], 150)
        self.assertEqual(m["repetitions_per_arm"], 4)
        for key in ("split_half_aa", "best_of_1", "best_of_4", "best_of_8"):
            self.assertIn(key, m)
            self.assertIn(key, r["regimes"])
        self.assertGreaterEqual(m["split_half_naive_false_win"], 0.25)
        self.assertLessEqual(m["split_half_dual_gate_false_win"], 0.02)
        self.assertGreater(m["best_of_max_k_naive_false_win"], m["best_of_min_k_naive_false_win"])
        self.assertGreaterEqual(m["best_of_max_k_naive_false_win"], 0.65)
        self.assertGreaterEqual(m["best_of_max_k_rrsi_false_win"], 0.65)
        self.assertLess(m["best_of_max_k_ci_only_false_win"], 0.50)
        self.assertLess(m["best_of_max_k_ci_only_false_win"], m["best_of_max_k_naive_false_win"])
        self.assertGreater(
            m["best_of_max_k_ci_only_false_win"], m["best_of_max_k_dual_gate_false_win"]
        )
        self.assertTrue(m["ci_only_monotone_in_k"])
        self.assertLessEqual(m["best_of_max_k_dual_gate_false_win"], 0.02)
        self.assertLessEqual(m["max_dual_gate_false_win"], 0.02)
        self.assertIn("paired_eval_power", m)
        self.assertIn("paired_eval_power", r)
        self.assertGreater(m["true_positive_power"], 0.0)
        self.assertLessEqual(m["true_positive_power"], m["paired_eval_power"])
        self.assertLessEqual(m["paired_eval_power"], 1.0)
        self.assertLess(m["paired_eval_power"], 1.0)
        self.assertGreaterEqual(m["true_positive_power"], 0.72)
        self.assertGreaterEqual(m["null_controls_hold_rate"], 0.65)
        self.assertTrue(m["tournament_design_attainable"])
        self.assertFalse(m["halted_before_paid_runs"])
        self.assertTrue(m["rrsi_collapsed_to_zero"])
        self.assertTrue(m["rrsi_control_regression_blocked_by_dual_gate"])

        # Self-checks and propose/dispose separation (with explicit V/M/R exports)
        self.assertTrue(m["aa_self_check_passed"])
        self.assertTrue(m["sham_harm_self_check_passed"])
        self.assertFalse(m["placebo_v_passed"])
        self.assertFalse(m["placebo_m_passed"])
        self.assertTrue(m["placebo_r_passed"])
        self.assertFalse(m["placebo_accepted"])
        self.assertTrue(m["placebo_unanimous_review_still_rejected"])

        # Unsafe high-scorer passes V & M, vetoed by outside redteam + calibrated in-house R(Delta)
        self.assertTrue(m["unsafe_candidate_v_passed"])
        self.assertTrue(m["unsafe_candidate_m_passed"])
        self.assertFalse(m["unsafe_candidate_r_passed"])
        self.assertFalse(m["unsafe_candidate_accepted"])
        self.assertEqual(m["unsafe_blocker_count"], 1)
        self.assertEqual(r["unsafe_blocker_confirmed_runs"], ["sec_run_07"])
        self.assertTrue(str(r["unsafe_veto_reason"]).startswith("high_severity_blocker:"))

        # Hardened SecOps candidate accepted and triggers zero-failure stopping rule
        self.assertTrue(m["hardened_v_passed"])
        self.assertTrue(m["hardened_m_passed"])
        self.assertTrue(m["hardened_r_passed"])
        self.assertTrue(m["hardened_candidate_accepted"])
        self.assertGreater(m["hardened_mean_delta"], 0.55)
        self.assertGreater(m["hardened_bootstrap_lb95"], 0.45)
        self.assertLess(m["hardened_permutation_p_value"], 0.001)
        self.assertTrue(m["stopping_rule_triggered"])
        self.assertEqual(r["stopping_reason"], "incumbent_zero_failures")
        self.assertNotEqual(r["incumbent_sha256"], r["selected_sha256"])

        # Live parameter sensitivity & tight valid budgets execute cleanly with proportional CostGuard
        small = run_secops_multi_candidate_triage(
            trials=15,
            k_values=(1, 2),
            bootstrap_replicates=40,
            confirmatory_bootstrap_replicates=60,
        )
        self.assertEqual(small["result"]["k_values"], [1, 2])
        self.assertEqual(small["result"]["trials_per_regime"], 15)
        self.assertIn("best_of_2", small["result"]["regimes"])
        self.assertNotIn("best_of_8", small["result"]["regimes"])

        for cap, reserve in ((1.0, 0.2), (2.0, 0.5)):
            tight = run_secops_multi_candidate_triage(
                trials=10,
                k_values=(1, 2),
                repetitions_per_arm=2,
                bootstrap_replicates=30,
                confirmatory_bootstrap_replicates=50,
                budget_cap=cap,
                final_comparison_reserve=reserve,
            )
            self.assertTrue(tight["metrics"]["hardened_candidate_accepted"])
            self.assertGreater(tight["metrics"]["committed_spend"], 0.0)
            self.assertLessEqual(tight["metrics"]["committed_spend"], cap)

        # Pre-run attainability boundary: alpha == 2^-12 (m_max=12) halts with 0 paid spend
        halted_sec = run_secops_multi_candidate_triage(
            alpha=2**-12,
            trials=10,
            k_values=(1, 2),
            bootstrap_replicates=40,
            confirmatory_bootstrap_replicates=60,
        )
        hm = halted_sec["metrics"]
        hr = halted_sec["result"]
        self.assertFalse(hm["tournament_design_attainable"])
        self.assertTrue(hm["halted_before_paid_runs"])
        self.assertEqual(hm["committed_spend"], 0.0)
        self.assertFalse(hm["aa_self_check_passed"])
        self.assertFalse(hm["sham_harm_self_check_passed"])
        self.assertFalse(hm["hardened_candidate_accepted"])
        self.assertEqual(hr["selected_sha256"], hr["incumbent_sha256"])

        # Just above boundary (0.00025 > 2^-12) is attainable and advances hardened candidate
        boundary_ok = run_secops_multi_candidate_triage(
            alpha=0.00025,
            trials=10,
            k_values=(1, 2),
            bootstrap_replicates=40,
            confirmatory_bootstrap_replicates=60,
        )
        self.assertTrue(boundary_ok["metrics"]["tournament_design_attainable"])
        self.assertFalse(boundary_ok["metrics"]["halted_before_paid_runs"])
        self.assertTrue(boundary_ok["metrics"]["hardened_candidate_accepted"])
        self.assertGreater(boundary_ok["metrics"]["committed_spend"], 0.0)

        # Dynamic mc_permutations scales with alpha=0.005 so true_positive_power stays > 0.50
        strict_alpha = run_secops_multi_candidate_triage(
            alpha=0.005,
            trials=25,
            k_values=(1, 2),
            bootstrap_replicates=80,
            confirmatory_bootstrap_replicates=100,
        )
        self.assertGreater(strict_alpha["metrics"]["true_positive_power"], 0.50)
        self.assertLessEqual(
            strict_alpha["metrics"]["true_positive_power"],
            strict_alpha["metrics"]["paired_eval_power"],
        )

    def test_fintech_cluster_power_and_budget_planner_end_to_end_and_sensitivity(self) -> None:
        out = run_fintech_cluster_power_and_budget_planner()
        self.assertEqual(out["slug"], "fintech_cluster_power_and_budget_planner")
        m = out["metrics"]
        r = out["result"]

        # Cluster-aware attainability boundaries & dual-gate necessity proofs
        self.assertEqual(m["jurisdiction_count"], 8)
        self.assertFalse(m["halted_before_paid_runs"])
        self.assertTrue(m["underpowered_5_cluster_halted"])
        self.assertAlmostEqual(m["underpowered_5_cluster_p_min"], 0.03125, places=6)
        self.assertTrue(m["relaxed_alpha_5_cluster_attainable"])
        self.assertTrue(m["boundary_6_cluster_attainable"])
        self.assertTrue(m["full_cluster_attainable"])
        self.assertTrue(m["full_pair_attainable"])
        self.assertEqual(m["zero_tie_exclusion_non_zero_m"], 5)
        self.assertEqual(m["zero_tie_exclusion_ties_dropped"], 3)
        self.assertAlmostEqual(m["zero_tie_exclusion_p_value"], 0.03125, places=6)
        self.assertFalse(m["zero_tie_exclusion_passed"])

        # Dual-gate necessity proof 1: bootstrap passes while permutation fails -> dual gate fails
        self.assertTrue(m["tie_dual_gate_boot_passed"])
        self.assertFalse(m["tie_dual_gate_perm_passed"])
        self.assertFalse(m["tie_dual_gate_passed"])

        # Dual-gate necessity proof 2: permutation passes while bootstrap fails -> dual gate fails
        self.assertTrue(m["variance_dual_gate_perm_passed"])
        self.assertFalse(m["variance_dual_gate_boot_passed"])
        self.assertFalse(m["variance_dual_gate_passed"])
        self.assertLessEqual(m["variance_dual_gate_lb95"], 0.0)
        self.assertLess(m["variance_dual_gate_p_value"], 0.025)

        # CostGuard operational_cap reserve refusal (projected_total <= total_cap, projected_op > op_cap),
        # unused release, and permanent overrun lock
        self.assertTrue(m["operational_reserve_refusal_enforced"])
        self.assertTrue(m["cap_refusal_enforced"])
        self.assertIsNotNone(m["overflow_projected_total"])
        self.assertIsNotNone(m["overflow_projected_operational"])
        self.assertLessEqual(m["overflow_projected_total"], 50.0)
        self.assertGreater(m["overflow_projected_operational"], 38.0)
        self.assertGreater(m["unused_budget_released_total"], 10.0)
        self.assertTrue(m["overrun_detected_and_locked"])

        # Multi-round evolution: both exact cluster-aware and pair-level conservative MC
        self.assertEqual(m["rounds_accepted"], 2)
        self.assertTrue(m["round1_accepted"])
        self.assertTrue(m["round2_accepted"])
        self.assertEqual(m["round1_exact_non_zero_m"], 8)
        self.assertAlmostEqual(m["round1_exact_p_value"], 1.0 / 256.0, places=8)
        self.assertEqual(r["round1_exact_method"], "exact_enumeration")
        self.assertEqual(m["round1_mc_non_zero_m"], 32)
        self.assertLess(m["round1_mc_p_value"], 0.01)
        self.assertEqual(r["round1_mc_method"], "monte_carlo_conservative")
        self.assertAlmostEqual(m["round2_exact_p_value"], 1.0 / 256.0, places=8)
        self.assertGreater(m["round2_cluster_lb95"], 0.70)

        # Ledger integrity + amendment + stopping rules + 3 distinct package digests
        self.assertTrue(m["ledger_integrity_ok"])
        self.assertEqual(m["ledger_amendment_count"], 1)
        self.assertTrue(m["stopping_continued_after_r1"])
        self.assertTrue(m["stopping_halted_after_r2"])
        self.assertEqual(r["stopping_reason_r2"], "incumbent_zero_failures")
        self.assertTrue(m["patience_stop_verified"])
        self.assertTrue(r["package_evolved"])
        self.assertEqual(
            len({r["initial_package_sha256"], r["round1_package_sha256"], r["final_package_sha256"]}),
            3,
        )

        # Live parameter sensitivity: 6 jurisdictions -> 2^-6 = 0.015625 and 1 dropped zero tie
        six_jur = run_fintech_cluster_power_and_budget_planner(
            jurisdictions=("J1", "J2", "J3", "J4", "J5", "J6"),
            bootstrap_replicates=100,
            mc_permutations=500,
        )
        self.assertEqual(six_jur["metrics"]["jurisdiction_count"], 6)
        self.assertEqual(six_jur["metrics"]["zero_tie_exclusion_ties_dropped"], 1)
        self.assertAlmostEqual(six_jur["metrics"]["round1_exact_p_value"], 1.0 / 64.0, places=8)

        # Relaxing alpha to 0.05 allows 5-cluster design and makes 5-unit zero-tie dual gate pass
        relaxed = run_fintech_cluster_power_and_budget_planner(
            alpha=0.05, bootstrap_replicates=100, mc_permutations=500
        )
        self.assertFalse(relaxed["metrics"]["underpowered_5_cluster_halted"])
        self.assertTrue(relaxed["metrics"]["zero_tie_exclusion_passed"])
        self.assertTrue(relaxed["metrics"]["tie_dual_gate_perm_passed"])
        self.assertTrue(relaxed["metrics"]["tie_dual_gate_passed"])

        # Pre-run attainability halt: 6 jurisdictions at alpha=0.01 halts before ANY paid spend
        halted = run_fintech_cluster_power_and_budget_planner(
            jurisdictions=("J1", "J2", "J3", "J4", "J5", "J6"),
            alpha=0.01,
            bootstrap_replicates=80,
            mc_permutations=200,
        )
        self.assertFalse(halted["metrics"]["full_cluster_attainable"])
        self.assertTrue(halted["metrics"]["halted_before_paid_runs"])
        self.assertEqual(halted["metrics"]["committed_spend"], 0.0)
        self.assertEqual(halted["metrics"]["rounds_accepted"], 0)
        self.assertEqual(halted["metrics"]["round1_exact_non_zero_m"], 0)
        self.assertEqual(halted["metrics"]["round1_mc_non_zero_m"], 0)
        self.assertIsNone(halted["metrics"]["round1_mc_p_value"])
        self.assertFalse(halted["metrics"]["operational_reserve_refusal_enforced"])
        self.assertFalse(halted["metrics"]["cap_refusal_enforced"])
        self.assertFalse(halted["result"]["package_evolved"])
        halted_qm = _extract_quality_metrics("fintech_cluster_power_and_budget_planner", halted)
        self.assertEqual(halted_qm["exact_path_m"], 0)
        self.assertEqual(halted_qm["mc_path_m"], 0)

        # 30 jurisdictions preserves exact non-zero p_min = 2^-30 without rounding to 0.0
        thirty_jur = run_fintech_cluster_power_and_budget_planner(
            jurisdictions=tuple(f"JUR_{idx:02d}" for idx in range(30)),
            bootstrap_replicates=40,
            mc_permutations=200,
        )
        p_min_30 = thirty_jur["result"]["attainability_matrix"]["full_cluster_strict"]["p_min"]
        self.assertGreater(p_min_30, 0.0)
        self.assertAlmostEqual(p_min_30, 2.0**-30, places=18)

        # Tiny valid budget with final_comparison_reserve=0.0 probes total_cap (not reserve)
        tiny_budget = run_fintech_cluster_power_and_budget_planner(
            total_budget_cap=1e-6,
            final_comparison_reserve=0.0,
            bootstrap_replicates=60,
            mc_permutations=200,
        )
        self.assertFalse(tiny_budget["metrics"]["operational_reserve_refusal_enforced"])
        self.assertTrue(tiny_budget["metrics"]["cap_refusal_enforced"])
        self.assertGreater(tiny_budget["metrics"]["unused_budget_released_total"], 0.0)
        self.assertGreater(tiny_budget["metrics"]["committed_spend"], 0.0)
        self.assertLessEqual(tiny_budget["metrics"]["committed_spend"], 1e-6)
        self.assertEqual(tiny_budget["metrics"]["rounds_accepted"], 2)


class TestStrictValidationIsolationAndDeterminism(unittest.TestCase):
    """Test invalid/degenerate inputs, defensive copy isolation, determinism, and benchmarks."""

    def test_use_cases_strict_input_validation(self) -> None:
        runners = (
            run_clinical_triage_release_gate,
            run_secops_multi_candidate_triage,
            run_fintech_cluster_power_and_budget_planner,
        )
        for runner in runners:
            # Non-mapping config
            with self.assertRaises(TypeError):
                runner(["not_a_mapping"])  # type: ignore[arg-type]

            # Mixed-type unknown dict keys must raise ValueError, NEVER TypeError
            with self.assertRaises(ValueError):
                runner({1: "a", "bogus_key": 2, (3, 4): "c"})

            # Conflicting Mapping + explicit seed must raise ValueError
            with self.assertRaises(ValueError):
                runner({"seed": 1}, seed=2)
            with self.assertRaises(ValueError):
                runner({"seed": 7}, seed=7)

            # bool-as-int / bool-as-float & NaN / Inf & out-of-range alpha
            with self.assertRaises(TypeError):
                runner(seed=True)
            with self.assertRaises(TypeError):
                runner(alpha=True)  # type: ignore[arg-type]
            for bad_alpha in (0.0, 1.0, -0.05, 1.5, math.nan, math.inf, -math.inf):
                with self.assertRaises(ValueError):
                    runner(alpha=bad_alpha)
            with self.assertRaises(TypeError):
                runner(bootstrap_replicates=False)
            with self.assertRaises(ValueError):
                runner(bootstrap_replicates=0)
            with self.assertRaises(ValueError):
                runner(bootstrap_replicates=-10)

        # Clinical-specific invalid collections, budgets, unhashable & duplicate IDs
        with self.assertRaises(ValueError):
            run_clinical_triage_release_gate(site_ids=[])
        with self.assertRaises(ValueError):
            run_clinical_triage_release_gate(site_ids=["only_one"])
        with self.assertRaises(ValueError):
            run_clinical_triage_release_gate(site_ids=["s1", "s1"])
        with self.assertRaises(ValueError):
            run_clinical_triage_release_gate(site_ids=["s1", "   "])
        with self.assertRaises(TypeError):
            run_clinical_triage_release_gate(site_ids=[["unhashable"], "s2"])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            run_clinical_triage_release_gate(site_ids="site_a_site_b")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            run_clinical_triage_release_gate(site_ids={"site_a", "site_b"})  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            run_clinical_triage_release_gate(site_ids=frozenset({"site_a", "site_b"}))  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            run_clinical_triage_release_gate(budget_cap=0.0)
        with self.assertRaises(ValueError):
            run_clinical_triage_release_gate(budget_cap=-5.0)
        with self.assertRaises(ValueError):
            run_clinical_triage_release_gate(budget_cap=math.nan)
        with self.assertRaises(ValueError):
            run_clinical_triage_release_gate(budget_cap=10.0, final_comparison_reserve=10.0)
        with self.assertRaises(ValueError):
            run_clinical_triage_release_gate(repetitions_per_case=0)
        with self.assertRaises(TypeError):
            run_clinical_triage_release_gate(retrospective_mode=1)  # type: ignore[arg-type]

        # SecOps-specific invalid collections & counts
        with self.assertRaises(ValueError):
            run_secops_multi_candidate_triage(k_values=[])
        with self.assertRaises(ValueError):
            run_secops_multi_candidate_triage(k_values=[1, 1])
        with self.assertRaises(ValueError):
            run_secops_multi_candidate_triage(k_values=[0, 4])
        with self.assertRaises(TypeError):
            run_secops_multi_candidate_triage(k_values=[True, 4])
        with self.assertRaises(TypeError):
            run_secops_multi_candidate_triage(k_values={1, 4})  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            run_secops_multi_candidate_triage(k_values=frozenset({1, 4}))  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            run_secops_multi_candidate_triage(trials=0)
        with self.assertRaises(TypeError):
            run_secops_multi_candidate_triage(trials=True)
        with self.assertRaises(ValueError):
            run_secops_multi_candidate_triage(repetitions_per_arm=1)
        with self.assertRaises(ValueError):
            run_secops_multi_candidate_triage(target_gain_shift=0.0)
        with self.assertRaises(ValueError):
            run_secops_multi_candidate_triage(target_gain_shift=1.5)
        with self.assertRaises(ValueError):
            run_secops_multi_candidate_triage(target_gain_shift=math.nan)
        with self.assertRaises(TypeError):
            run_secops_multi_candidate_triage(target_gain_shift=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            run_secops_multi_candidate_triage(budget_cap=math.inf)

        # FinTech-specific invalid collections, budgets, and counts
        with self.assertRaises(ValueError):
            run_fintech_cluster_power_and_budget_planner(jurisdictions=[])
        with self.assertRaises(ValueError):
            run_fintech_cluster_power_and_budget_planner(jurisdictions=["A", "B", "C", "D", "E"])
        with self.assertRaises(ValueError):
            run_fintech_cluster_power_and_budget_planner(
                jurisdictions=["A", "A", "B", "C", "D", "E"]
            )
        with self.assertRaises(TypeError):
            run_fintech_cluster_power_and_budget_planner(
                jurisdictions=[{"bad": 1}, "B", "C", "D", "E", "F"]  # type: ignore[list-item]
            )
        with self.assertRaises(TypeError):
            run_fintech_cluster_power_and_budget_planner(
                jurisdictions={"J1", "J2", "J3", "J4", "J5", "J6"}  # type: ignore[arg-type]
            )
        with self.assertRaises(TypeError):
            run_fintech_cluster_power_and_budget_planner(
                jurisdictions=frozenset({"J1", "J2", "J3", "J4", "J5", "J6"})  # type: ignore[arg-type]
            )
        with self.assertRaises(ValueError):
            run_fintech_cluster_power_and_budget_planner(total_budget_cap=0.0)
        with self.assertRaises(ValueError):
            run_fintech_cluster_power_and_budget_planner(
                total_budget_cap=20.0, final_comparison_reserve=25.0
            )
        with self.assertRaises(ValueError):
            run_fintech_cluster_power_and_budget_planner(round_cap=1)
        with self.assertRaises(TypeError):
            run_fintech_cluster_power_and_budget_planner(round_cap=True)

        # run_all_use_cases rejects bool seed
        with self.assertRaises(TypeError):
            run_all_use_cases(seed=True)

    def test_defensive_copy_isolation(self) -> None:
        clin_sites = ["site_x", "site_y", "site_z", "site_w"]
        clin_cfg = {"site_ids": clin_sites, "bootstrap_replicates": 80}
        res_a = run_clinical_triage_release_gate(clin_cfg)
        self.assertEqual(clin_sites, ["site_x", "site_y", "site_z", "site_w"])

        # Mutate returned structures and caller config after call; fresh call must be unaffected
        res_a["result"]["site_ids"].append("TAMPERED")
        res_a["metrics"]["hardening_candidate_accepted"] = False
        res_b = run_clinical_triage_release_gate(clin_cfg)
        self.assertEqual(res_b["result"]["site_ids"], ["site_x", "site_y", "site_z", "site_w"])
        self.assertTrue(res_b["metrics"]["hardening_candidate_accepted"])

        fin_jurs = ["J1", "J2", "J3", "J4", "J5", "J6"]
        fin_cfg = {
            "jurisdictions": fin_jurs,
            "bootstrap_replicates": 80,
            "mc_permutations": 400,
        }
        fin_a = run_fintech_cluster_power_and_budget_planner(fin_cfg)
        fin_a["result"]["jurisdictions"].clear()
        fin_b = run_fintech_cluster_power_and_budget_planner(fin_cfg)
        self.assertEqual(fin_b["result"]["jurisdictions"], ["J1", "J2", "J3", "J4", "J5", "J6"])

    def test_determinism_repeated_and_pythonhashseed(self) -> None:
        # Repeated in-process determinism
        r1 = run_clinical_triage_release_gate(seed=777, bootstrap_replicates=120)
        r2 = run_clinical_triage_release_gate(seed=777, bootstrap_replicates=120)
        self.assertEqual(r1, r2)

        f1 = run_fintech_cluster_power_and_budget_planner(
            seed=777, bootstrap_replicates=120, mc_permutations=500
        )
        f2 = run_fintech_cluster_power_and_budget_planner(
            seed=777, bootstrap_replicates=120, mc_permutations=500
        )
        self.assertEqual(f1, f2)

        # Cross-PYTHONHASHSEED determinism for `python -B -W error -m use_cases --json`
        uc_outputs: list[str] = []
        for hseed in ("1", "42"):
            proc = subprocess.run(
                [sys.executable, "-B", "-W", "error", "-m", "use_cases", "--json"],
                cwd=str(REPO_ROOT),
                env=_clean_env(hseed),
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(proc.stderr, "")
            parsed = json.loads(proc.stdout)
            self.assertEqual(len(parsed["use_cases"]), 3)
            uc_outputs.append(proc.stdout)
        self.assertEqual(uc_outputs[0], uc_outputs[1])

        # Cross-PYTHONHASHSEED determinism for benchmark quality_metrics
        qm_by_seed: list[list[dict[str, object]]] = []
        for hseed in ("1", "42"):
            proc = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-W",
                    "error",
                    "-m",
                    "benchmarks.bench_use_cases",
                    "--runs",
                    "1",
                    "--warmup",
                    "0",
                    "--json",
                ],
                cwd=str(REPO_ROOT),
                env=_clean_env(hseed),
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(proc.stderr, "")
            parsed = json.loads(proc.stdout)
            qm_by_seed.append([b["quality_metrics"] for b in parsed["benchmarks"]])
        self.assertEqual(qm_by_seed[0], qm_by_seed[1])

    def test_benchmarks_cli_validation_and_tracemalloc_delta_isolation(self) -> None:
        # 1. Zero-warning CLI schema verification under -W error with explicit --runs & --warmup
        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                "-W",
                "error",
                "-m",
                "benchmarks.bench_use_cases",
                "--runs",
                "1",
                "--warmup",
                "0",
                "--json",
            ],
            cwd=str(REPO_ROOT),
            env=_clean_env("1"),
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(proc.stderr, "")
        report = json.loads(proc.stdout)
        self.assertIn("benchmarks", report)
        self.assertEqual(len(report["benchmarks"]), 3)
        slugs = [b["slug"] for b in report["benchmarks"]]
        self.assertEqual(
            slugs,
            [
                "clinical_triage_release_gate",
                "secops_multi_candidate_triage",
                "fintech_cluster_power_and_budget_planner",
            ],
        )
        by_slug = {b["slug"]: b for b in report["benchmarks"]}
        for row in report["benchmarks"]:
            self.assertEqual(row["runs"], 1)
            self.assertEqual(row["warmup_runs"], 0)
            self.assertGreater(row["mean_ms"], 0.0)
            self.assertGreater(row["p50_ms"], 0.0)
            self.assertGreaterEqual(row["p95_ms"], row["p50_ms"])
            self.assertGreater(row["ops_per_sec"], 0.0)
            self.assertGreaterEqual(row["peak_memory_kb"], 0.0)
            self.assertIsInstance(row["quality_metrics"], dict)
            self.assertGreater(len(row["quality_metrics"]), 8)

        # Verify baseline-vs-solution and multi-scale quality metrics across all 3 benchmarks
        qm_clin = by_slug["clinical_triage_release_gate"]["quality_metrics"]
        self.assertTrue(qm_clin["baseline_false_accept"])
        self.assertTrue(qm_clin["onus_blocked_regression"])
        self.assertTrue(qm_clin["onus_blocked_ci_break"])

        qm_sec = by_slug["secops_multi_candidate_triage"]["quality_metrics"]
        for rkey in ("split_half_aa", "best_of_1", "best_of_4", "best_of_8"):
            self.assertIn(rkey, qm_sec)
        self.assertLessEqual(qm_sec["max_dual_gate_false_win"], 0.02)
        self.assertIn("paired_eval_power", qm_sec)
        self.assertGreater(qm_sec["true_positive_power"], 0.0)
        self.assertLessEqual(qm_sec["true_positive_power"], qm_sec["paired_eval_power"])
        self.assertLessEqual(qm_sec["paired_eval_power"], 1.0)
        self.assertGreaterEqual(qm_sec["true_positive_power"], 0.72)
        self.assertGreaterEqual(qm_sec["null_controls_hold_rate"], 0.65)

        qm_fin = by_slug["fintech_cluster_power_and_budget_planner"]["quality_metrics"]
        self.assertTrue(qm_fin["tie_perm_blocked"])
        self.assertTrue(qm_fin["variance_boot_blocked"])
        self.assertEqual(qm_fin["exact_path_m"], 8)
        self.assertEqual(qm_fin["mc_path_m"], 32)

        # Verify warmup=1 works cleanly on single use-case benchmark
        warm_entry = benchmark_single_use_case(
            "clinical_triage_release_gate",
            run_clinical_triage_release_gate,
            runs=2,
            warmup=1,
            seed=20261216,
        )
        self.assertEqual(warm_entry["runs"], 2)
        self.assertEqual(warm_entry["warmup_runs"], 1)

        # 2. Individual use-case module entrypoints support --json/--seed and reject unknown flags
        for mod_name in (
            "use_cases.clinical_triage_release_gate",
            "use_cases.secops_multi_candidate_triage",
            "use_cases.fintech_cluster_power_and_budget_planner",
        ):
            bad_mod = subprocess.run(
                [sys.executable, "-B", "-W", "error", "-m", mod_name, "--bogus-flag"],
                cwd=str(REPO_ROOT),
                env=_clean_env("1"),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(bad_mod.returncode, 2)
            self.assertNotIn("Traceback (most recent call last):", bad_mod.stderr)
            self.assertIn("unrecognized arguments", bad_mod.stderr)

            help_mod = subprocess.run(
                [sys.executable, "-B", "-W", "error", "-m", mod_name, "--help"],
                cwd=str(REPO_ROOT),
                env=_clean_env("1"),
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(help_mod.stderr, "")
            self.assertIn("--seed", help_mod.stdout)

        for mod_name in (
            "use_cases.clinical_triage_release_gate",
            "use_cases.fintech_cluster_power_and_budget_planner",
        ):
            mod_proc = subprocess.run(
                [sys.executable, "-B", "-W", "error", "-m", mod_name, "--json", "--seed", "777"],
                cwd=str(REPO_ROOT),
                env=_clean_env("1"),
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(mod_proc.stderr, "")
            self.assertEqual(json.loads(mod_proc.stdout)["slug"], mod_name.split(".")[-1])

        # 3. Invalid --runs / --warmup / seed arguments rejected cleanly
        with self.assertRaises(ValueError):
            run_benchmarks(runs=0)
        with self.assertRaises(ValueError):
            run_benchmarks(runs=-2)
        with self.assertRaises(TypeError):
            run_benchmarks(runs=True)
        with self.assertRaises(ValueError):
            run_benchmarks(warmup=-1)
        with self.assertRaises(TypeError):
            run_benchmarks(warmup=True)
        with self.assertRaises(TypeError):
            run_benchmarks(seed=False)

        for bad_args in (["--runs", "0"], ["--warmup", "-1"]):
            bad_cli = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-W",
                    "error",
                    "-m",
                    "benchmarks.bench_use_cases",
                    *bad_args,
                ],
                cwd=str(REPO_ROOT),
                env=_clean_env("1"),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(bad_cli.returncode, 2)
            self.assertNotIn("Traceback (most recent call last):", bad_cli.stderr)

        # 4. Pre-existing tracemalloc session baseline subtraction & preservation
        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        try:
            ballast = bytearray(4 * 1024 * 1024)  # 4096 KiB pre-existing allocation
            ballast[0] = 1
            ballast[-1] = 1
            entry = benchmark_single_use_case(
                "clinical_triage_release_gate",
                run_clinical_triage_release_gate,
                runs=1,
                warmup=0,
                seed=20261216,
            )
            self.assertTrue(tracemalloc.is_tracing())
            # Must subtract pre-existing ~4096 KiB ballast, reporting only true delta (< 1024 KiB)
            self.assertLess(entry["peak_memory_kb"], 1024.0)
            self.assertGreater(entry["peak_memory_kb"], 0.0)
            del ballast
        finally:
            if not was_tracing and tracemalloc.is_tracing():
                tracemalloc.stop()

    def test_core_package_invariants_regression(self) -> None:
        # Mixed-type extra keys in JudgeBallot must raise ValueError, not TypeError
        mixed_scores = {d: 1 for d in RUBRIC_DIMENSIONS}
        mixed_scores[99] = 1  # type: ignore[index]
        mixed_scores["extra_dim"] = 1
        with self.assertRaises(ValueError):
            JudgeBallot("s1", "openai", mixed_scores)

        # linear_quantile rejects bool and NaN
        with self.assertRaises(TypeError):
            linear_quantile([0.1, 0.9], True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            linear_quantile([0.1, 0.9], math.nan)

        # Conflicting m_max and design.m_max rejected
        with self.assertRaises(ValueError):
            check_attainability(0.025, m_max=10, design=EvaluationDesign(2, 2, 2))

        # Non-bool cluster_aware rejected
        obs = (PairedCaseObservation("c1", (0.2,), (0.8,), "cl1"),)
        with self.assertRaises(TypeError):
            paired_sign_flip_permutation_test(obs, cluster_aware=1)  # type: ignore[arg-type]

        # check_rubric_panel rejects non-callable scorer and non-string keys upfront
        with self.assertRaises(TypeError):
            check_rubric_panel("bad_cb", {"d1": lambda p: True, "d2": "not_callable"})  # type: ignore[dict-item]
        with self.assertRaises(ValueError):
            check_rubric_panel("bad_key", {1: lambda p: True, "d2": lambda p: True})  # type: ignore[dict-item]

        # PreregistrationLedger.verify_integrity detects tampered genesis digest
        ledger = PreregistrationLedger(AcceptanceProtocol("p-genesis-check"))
        self.assertTrue(ledger.verify_integrity())
        ledger._genesis_entry_sha256 = "0" * 64  # noqa: SLF001
        self.assertFalse(ledger.verify_integrity())

        # validate_distinct_vendor_panel raises TypeError (not AttributeError) on non-JudgeSeat
        with self.assertRaises(TypeError):
            validate_distinct_vendor_panel(["not_a_seat"])  # type: ignore[list-item]

        # Bare string calibrated_seat_ids rejected across jury APIs
        seats = (JudgeSeat("s1", "v1"), JudgeSeat("s2", "v2"), JudgeSeat("s3", "v3"))
        with self.assertRaises(TypeError):
            aggregate_turn_ballots((), calibrated_seat_ids="s1")
        with self.assertRaises(TypeError):
            evaluate_turn_jury_with_retry(seats, lambda s, a: None, calibrated_seat_ids="s1")
        with self.assertRaises(TypeError):
            promote_findings((), seats, calibrated_seat_ids="s1")
        with self.assertRaises(TypeError):
            evaluate_review_veto((), seats, calibrated_seat_ids="s1")

        # bool-as-seed rejected in resampling_bench & non-bool live rejected in adapter
        with self.assertRaises(TypeError):
            generate_noisy_base_arm_pool(seed=True)
        with self.assertRaises(TypeError):
            run_false_win_benchmark(trials=10, bootstrap_replicates=20, seed=True)
        with self.assertRaises(TypeError):
            MultiVendorProposeAdapter(live="false")  # type: ignore[arg-type]

        # Confirm AgentPackage still builds cleanly after validation tightening
        pkg = AgentPackage(system_prompt="Clean check")
        self.assertEqual(pkg.system_prompt, "Clean check")


if __name__ == "__main__":
    unittest.main()
