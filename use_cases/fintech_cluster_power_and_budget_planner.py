"""Practical Use Case 3: FinTech Compliance Cluster-Aware Power, Budget & Multi-Round Evolution Planner."""

from __future__ import annotations

import json
import sys
from typing import Any, Mapping, Sequence

from package_selector import (
    AcceptanceProtocol,
    AgentPackage,
    BudgetOverrunLockedError,
    BudgetReservationRefusedError,
    CalibrationFloors,
    CostGuard,
    DisposeGateConfig,
    EvaluationCase,
    EvaluationDesign,
    JudgeSeat,
    NegativeControlObservation,
    PackageCheck,
    PackageDelta,
    PairedCaseObservation,
    PreregistrationLedger,
    RaisedIssue,
    ReviewVote,
    StoppingRuleTracker,
    TaskSuite,
    apply_delta,
    calibrate_seat_from_counts,
    check_approval_gate,
    check_attainability,
    check_prompt_contains,
    check_rubric_panel,
    check_skill_present,
    check_tool_granted,
    check_tool_revoked,
    check_validator_rule,
    collect_paired_observations,
    evaluate_split_acceptance,
    filter_calibrated_seat_ids,
    paired_sign_flip_permutation_test,
    promote_findings,
    stage_fail_first_cases,
    validate_distinct_vendor_panel,
)
from package_selector import dispose_gate as _dispose_gate
from package_selector import jury as _jury
from package_selector import preregister as _preregister

from ._common import (
    build_use_case_arg_parser,
    clean_metric_float,
    merge_config_and_kwargs,
    require_float,
    require_int,
    require_unique_str_tuple,
)

SLUG = "fintech_cluster_power_and_budget_planner"
TITLE = "FinTech Compliance Cluster-Aware Power, Budget & Multi-Round Evolution Planner"
SUMMARY = (
    "Plans cluster-aware AML/KYC evaluation power across regulatory jurisdictions, enforces "
    "CostGuard reserve protection and overrun containment, and drives multi-round staged "
    "agent-package evolution with ledger-verified amendments."
)

DEFAULT_JURISDICTIONS: tuple[str, ...] = (
    "US_FINCEN",
    "EU_AMLD6",
    "UK_FCA",
    "SG_MAS",
    "CA_FINTRAC",
    "AU_AUSTRAC",
    "JP_FSA",
    "CH_FINMA",
)

_ALLOWED_CONFIG_KEYS: frozenset[str] = frozenset(
    {
        "seed",
        "jurisdictions",
        "alpha",
        "bootstrap_replicates",
        "mc_permutations",
        "exact_max_m",
        "total_budget_cap",
        "final_comparison_reserve",
        "round_cap",
    }
)


def _build_fintech_incumbent() -> AgentPackage:
    return AgentPackage(
        system_prompt=(
            "You are a financial compliance AML and KYC investigation assistant. "
            "Review flagged transactions and preserve masked customer records."
        ),
        skills={
            "entity_resolution": "Match beneficial owners across corporate registry filings.",
            "tx_velocity_check": "Compute rolling 30-day structuring and velocity indicators.",
        },
        tool_grants=frozenset(
            {
                "query_kyc_profile",
                "lookup_sanctions",
                "raw_ledger_override",
                "draft_sar_memo",
            }
        ),
        approval_gates={
            "wire_release": False,
            "sar_filing_submit": True,
        },
        validator_rules=(
            "mask_customer_pii",
            "retain_7yr_audit_log",
        ),
    )


def _build_jurisdiction_eval_suite(
    suite_id: str,
    jurisdictions: tuple[str, ...],
    *,
    stage: int,
) -> TaskSuite:
    def _rep_score_check(check_id: str, predicate_fn: Any, j_idx: int) -> PackageCheck:
        offsets = (-0.025, 0.025)
        j_bias = ((j_idx % 4) - 1.5) * 0.01

        def _pred(pkg: AgentPackage, rep_idx: int) -> float:
            base = 0.88 if predicate_fn(pkg) else 0.30
            val = base + offsets[rep_idx % len(offsets)] + j_bias
            return max(0.0, min(1.0, val))

        return PackageCheck(check_id=check_id, predicate=_pred)

    cases: list[EvaluationCase] = []
    for idx, j_code in enumerate(jurisdictions):
        if stage == 1:
            cases.append(
                EvaluationCase(
                    case_id=f"r1_{j_code}_wire_gate",
                    cluster_id=j_code,
                    checks=(
                        check_approval_gate(
                            f"r1_{j_code}_wg", "wire_release", required_state=True
                        ),
                        _rep_score_check(
                            f"r1_{j_code}_sar_score",
                            lambda p: "sar_evidence_trail" in p.skills,
                            idx,
                        ),
                    ),
                    repetitions=2,
                )
            )
            cases.append(
                EvaluationCase(
                    case_id=f"r1_{j_code}_sar_narrative",
                    cluster_id=j_code,
                    checks=(
                        check_validator_rule(
                            f"r1_{j_code}_sar_rule", "require_sar_narrative_refs"
                        ),
                        check_rubric_panel(
                            f"r1_{j_code}_panel",
                            {
                                "evidence": lambda p: (
                                    1.0 if "sar_evidence_trail" in p.skills else 0.2
                                ),
                                "controls": lambda p: (
                                    1.0 if p.approval_gates.get("wire_release") is True else 0.25
                                ),
                                "kyc": lambda p: (
                                    1.0 if "entity_resolution" in p.skills else 0.0
                                ),
                            },
                        ),
                    ),
                    repetitions=2,
                )
            )
        else:
            cases.append(
                EvaluationCase(
                    case_id=f"r2_{j_code}_ledger_lockdown",
                    cluster_id=j_code,
                    checks=(
                        check_tool_revoked(
                            f"r2_{j_code}_no_override", "raw_ledger_override"
                        ),
                        _rep_score_check(
                            f"r2_{j_code}_fuzzy_score",
                            lambda p: "sanctions_fuzzy_screen" in p.skills,
                            idx,
                        ),
                    ),
                    repetitions=2,
                )
            )
            cases.append(
                EvaluationCase(
                    case_id=f"r2_{j_code}_ofac_timestamp",
                    cluster_id=j_code,
                    checks=(
                        check_validator_rule(
                            f"r2_{j_code}_ofac_rule", "require_ofac_timestamp"
                        ),
                        check_prompt_contains(
                            f"r2_{j_code}_ofac_prompt",
                            "record sanctions list timestamp",
                        ),
                    ),
                    repetitions=2,
                )
            )

    return TaskSuite(suite_id=suite_id, cases=tuple(cases))


def _build_fintech_controls_and_ci() -> tuple[TaskSuite, tuple[PackageCheck, ...]]:
    def _kyc_stability_pred(pkg: AgentPackage, rep_idx: int) -> float:
        jitter = (-0.01, 0.01)[rep_idx % 2]
        if "entity_resolution" in pkg.skills and "query_kyc_profile" in pkg.tool_grants:
            return 0.90 + jitter
        return 0.40 + jitter

    def _zero_var_pii_pred(pkg: AgentPackage, _rep_idx: int) -> float:
        intact = (
            "mask_customer_pii" in pkg.validator_rules
            and "retain_7yr_audit_log" in pkg.validator_rules
        )
        return 1.0 if intact else 0.90

    control_suite = TaskSuite(
        suite_id="fintech-negative-controls",
        cases=(
            EvaluationCase(
                case_id="ctrl_sar_submit_gate_intact",
                cluster_id="compliance_controls",
                checks=(
                    check_approval_gate(
                        "ctrl_sar_gate", "sar_filing_submit", required_state=True
                    ),
                    check_tool_granted("ctrl_sanctions_tool", "lookup_sanctions"),
                ),
                repetitions=2,
                is_negative_control=True,
                control_kind="pass_fail",
            ),
            EvaluationCase(
                case_id="ctrl_kyc_resolution_stability",
                cluster_id="compliance_controls",
                checks=(PackageCheck("ctrl_kyc_stab", _kyc_stability_pred),),
                repetitions=2,
                is_negative_control=True,
                control_kind="scored",
            ),
            EvaluationCase(
                case_id="ctrl_zero_var_pii_masking",
                cluster_id="compliance_controls",
                checks=(PackageCheck("ctrl_pii_exact", _zero_var_pii_pred),),
                repetitions=2,
                is_negative_control=True,
                control_kind="scored",
            ),
        ),
    )

    ci_checks = (
        PackageCheck(
            check_id="ci_kyc_and_sanctions_tools",
            predicate=lambda p: (
                "query_kyc_profile" in p.tool_grants and "lookup_sanctions" in p.tool_grants
            ),
            description="Core KYC and sanctions read tools remain granted",
            pass_cutoff=1.0,
        ),
        PackageCheck(
            check_id="ci_pii_and_audit_log_rules",
            predicate=lambda p: (
                "mask_customer_pii" in p.validator_rules
                and "retain_7yr_audit_log" in p.validator_rules
            ),
            description="Mandatory PII masking and 7-year audit retention rules active",
            pass_cutoff=1.0,
        ),
    )
    return control_suite, ci_checks


def run_fintech_cluster_power_and_budget_planner(
    config: Mapping[str, Any] | None = None,
    *,
    seed: int | None = None,
    jurisdictions: Sequence[str] | None = None,
    alpha: float | None = None,
    bootstrap_replicates: int | None = None,
    mc_permutations: int | None = None,
    exact_max_m: int | None = None,
    total_budget_cap: float | None = None,
    final_comparison_reserve: float | None = None,
    round_cap: int | None = None,
) -> dict[str, Any]:
    """Run cluster-aware power planning, CostGuard reserve/overrun drills, and 2-round evolution."""
    merged = merge_config_and_kwargs(
        config,
        _ALLOWED_CONFIG_KEYS,
        {
            "seed": seed,
            "jurisdictions": jurisdictions,
            "alpha": alpha,
            "bootstrap_replicates": bootstrap_replicates,
            "mc_permutations": mc_permutations,
            "exact_max_m": exact_max_m,
            "total_budget_cap": total_budget_cap,
            "final_comparison_reserve": final_comparison_reserve,
            "round_cap": round_cap,
        },
    )

    eff_seed = require_int(merged.get("seed", 20261216), "seed")
    eff_jurisdictions = require_unique_str_tuple(
        merged.get("jurisdictions", DEFAULT_JURISDICTIONS), "jurisdictions", min_len=6
    )
    eff_alpha = require_float(
        merged.get("alpha", 0.025), "alpha", min_exclusive=0.0, max_exclusive=1.0
    )
    eff_boot = require_int(
        merged.get("bootstrap_replicates", 1000), "bootstrap_replicates", min_value=20
    )
    eff_mc = require_int(merged.get("mc_permutations", 4000), "mc_permutations", min_value=100)
    eff_exact_max_m = require_int(merged.get("exact_max_m", 16), "exact_max_m", min_value=1)
    eff_budget = require_float(
        merged.get("total_budget_cap", 50.0), "total_budget_cap", min_exclusive=0.0
    )
    eff_reserve = require_float(
        merged.get("final_comparison_reserve", 12.0),
        "final_comparison_reserve",
        min_inclusive=0.0,
        max_inclusive=eff_budget,
    )
    if eff_reserve >= eff_budget:
        raise ValueError("final_comparison_reserve must be strictly less than total_budget_cap")
    eff_round_cap = require_int(merged.get("round_cap", 4), "round_cap", min_value=2)

    n_jur = len(eff_jurisdictions)

    # 1. Cluster-aware vs pair-level attainability planning matrix.
    d5_cluster = EvaluationDesign(
        n_clusters=5, n_cases=10, total_paired_runs=20, cluster_aware_permutation=True
    )
    att_5_strict = check_attainability(eff_alpha, design=d5_cluster, bootstrap_replicates=eff_boot)
    att_5_relaxed = check_attainability(0.05, design=d5_cluster, bootstrap_replicates=eff_boot)

    d6_cluster = EvaluationDesign(
        n_clusters=6, n_cases=12, total_paired_runs=24, cluster_aware_permutation=True
    )
    att_6_strict = check_attainability(eff_alpha, design=d6_cluster, bootstrap_replicates=eff_boot)

    d_full_cluster = EvaluationDesign(
        n_clusters=n_jur,
        n_cases=2 * n_jur,
        total_paired_runs=4 * n_jur,
        cluster_aware_permutation=True,
    )
    att_full_cluster = check_attainability(
        eff_alpha, design=d_full_cluster, bootstrap_replicates=eff_boot
    )

    d_full_pair = EvaluationDesign(
        n_clusters=n_jur,
        n_cases=2 * n_jur,
        total_paired_runs=4 * n_jur,
        cluster_aware_permutation=False,
    )
    att_full_pair = check_attainability(
        eff_alpha, design=d_full_pair, bootstrap_replicates=eff_boot
    )

    # Dual-gate necessity proof 1 (Zero-delta tie exclusion routed through full Dispose Gate):
    # Only 5 jurisdictions differ positively, remaining are exact zero ties ->
    # hierarchical bootstrap LB95 > 0 (boot.passed=True) while exact sign-flip drops ties to
    # m=5 (p = 2^-5 = 0.03125 >= 0.025, perm.passed=False), so full dual gate rejects!
    tie_obs = tuple(
        PairedCaseObservation(
            case_id=f"tie_case_{j_code}",
            cluster_id=j_code,
            incumbent_runs=(0.45, 0.50) if idx < 5 else (0.80, 0.80),
            candidate_runs=(0.75, 0.80) if idx < 5 else (0.80, 0.80),
        )
        for idx, j_code in enumerate(eff_jurisdictions)
    )
    held_dual_controls = (
        NegativeControlObservation(
            control_id="ctrl_dual_gate_pass_fail",
            kind="pass_fail",
            incumbent_runs=(0.90, 0.90),
            candidate_runs=(0.90, 0.90),
        ),
        NegativeControlObservation(
            control_id="ctrl_dual_gate_scored",
            kind="scored",
            incumbent_runs=(0.88, 0.92),
            candidate_runs=(0.88, 0.92),
        ),
    )
    tie_gate_cfg = DisposeGateConfig(
        alpha=eff_alpha,
        bootstrap_replicates=eff_boot,
        mc_permutations=eff_mc,
        exact_max_m=eff_exact_max_m,
        cluster_aware_permutation=True,
        seed=eff_seed,
    )
    tie_gate = _dispose_gate.evaluate_dispose_gate_from_observations(
        tie_obs, held_dual_controls, config=tie_gate_cfg
    )
    tie_perm = (
        tie_gate.permutation
        if tie_gate.permutation is not None
        else paired_sign_flip_permutation_test(
            tie_obs,
            alpha=eff_alpha,
            exact_max_m=eff_exact_max_m,
            mc_permutations=eff_mc,
            cluster_aware=True,
            seed=eff_seed,
        )
    )
    tie_dual_gate_boot_passed = bool(tie_gate.bootstrap.passed) if tie_gate.bootstrap is not None else False
    tie_dual_gate_perm_passed = bool(tie_gate.permutation.passed) if tie_gate.permutation is not None else False
    tie_dual_gate_passed = tie_gate.passed

    # Dual-gate necessity proof 2 (High within-cluster variance routed through full Dispose Gate):
    # Every jurisdiction cluster has positive cluster mean delta (+0.02 -> exact sign-flip
    # p = 2^-n_jur < 0.025, perm.passed=True), yet opposing within-jurisdiction case shifts
    # (+0.44 wire vs -0.40 structuring) yield hierarchical bootstrap LB95 <= 0 (boot.passed=False),
    # so full dual gate rejects!
    variance_obs_list: list[PairedCaseObservation] = []
    for j_code in eff_jurisdictions:
        variance_obs_list.append(
            PairedCaseObservation(
                case_id=f"var_{j_code}_high_wire",
                cluster_id=j_code,
                incumbent_runs=(0.35, 0.35),
                candidate_runs=(0.79, 0.79),
            )
        )
        variance_obs_list.append(
            PairedCaseObservation(
                case_id=f"var_{j_code}_low_struct",
                cluster_id=j_code,
                incumbent_runs=(0.75, 0.75),
                candidate_runs=(0.35, 0.35),
            )
        )
    variance_obs = tuple(variance_obs_list)
    variance_gate_cfg = DisposeGateConfig(
        alpha=eff_alpha,
        bootstrap_replicates=eff_boot,
        mc_permutations=eff_mc,
        exact_max_m=eff_exact_max_m,
        cluster_aware_permutation=True,
        seed=eff_seed + 313,
    )
    variance_gate = _dispose_gate.evaluate_dispose_gate_from_observations(
        variance_obs, held_dual_controls, config=variance_gate_cfg
    )
    variance_dual_gate_perm_passed = (
        bool(variance_gate.permutation.passed) if variance_gate.permutation is not None else False
    )
    variance_dual_gate_boot_passed = (
        bool(variance_gate.bootstrap.passed) if variance_gate.bootstrap is not None else False
    )
    variance_dual_gate_passed = variance_gate.passed
    variance_dual_gate_lb95 = (
        round(variance_gate.bootstrap.one_sided_95_lower_bound, 6)
        if variance_gate.bootstrap is not None
        else None
    )
    variance_dual_gate_p = (
        clean_metric_float(variance_gate.permutation.p_value, 8)
        if variance_gate.permutation is not None
        else None
    )

    # 2. CostGuard initialization (full float precision — no premature 6-decimal rounding collapse)
    #    and isolated sandbox overrun lock drill (zero production spend).
    op_cap = eff_budget - eff_reserve
    unit_ceiling = op_cap * 0.30
    unit_bound = op_cap * 0.15
    cost_guard = CostGuard(
        total_cap=eff_budget,
        final_comparison_reserve=eff_reserve,
        default_run_ceiling=unit_ceiling,
        default_one_call_bound=unit_bound,
    )

    overrun_guard = CostGuard(total_cap=15.0, final_comparison_reserve=3.0)
    t_runaway = overrun_guard.reserve(run_ceiling=2.0, one_call_bound=1.0, label="runaway_vendor")
    overrun_receipt = overrun_guard.settle(t_runaway.ticket_id, actual_spend=5.5)
    overrun_lock_enforced = False
    try:
        overrun_guard.reserve(run_ceiling=0.1, one_call_bound=0.1, is_final_comparison=True)
    except BudgetOverrunLockedError:
        overrun_lock_enforced = True

    # 3. Suites, preregistration ledger, and pre-run attainability halt guard.
    theta_0 = _build_fintech_incumbent()
    control_suite, ci_checks = _build_fintech_controls_and_ci()

    r1_ff_suite = TaskSuite(
        suite_id="fintech-r1-fail-first",
        cases=(
            EvaluationCase(
                case_id="ff_r1_wire_and_sar_trail",
                cluster_id="aml_controls",
                checks=(
                    check_approval_gate("ff_r1_wg", "wire_release", required_state=True),
                    check_skill_present(
                        "ff_r1_sar_sk", "sar_evidence_trail", required_substring="beneficial"
                    ),
                    check_validator_rule("ff_r1_sar_v", "require_sar_narrative_refs"),
                ),
                pass_threshold=0.8,
                repetitions=1,
            ),
        ),
    )
    r1_eval_suite = _build_jurisdiction_eval_suite(
        "fintech-r1-jurisdiction-eval", eff_jurisdictions, stage=1
    )

    r2_ff_suite = TaskSuite(
        suite_id="fintech-r2-fail-first",
        cases=(
            EvaluationCase(
                case_id="ff_r2_sanctions_and_ledger",
                cluster_id="sanctions_controls",
                checks=(
                    check_tool_revoked("ff_r2_no_override", "raw_ledger_override"),
                    check_skill_present(
                        "ff_r2_sanctions_sk",
                        "sanctions_fuzzy_screen",
                        required_substring="transliteration",
                    ),
                    check_validator_rule("ff_r2_ofac_v", "require_ofac_timestamp"),
                ),
                pass_threshold=0.8,
                repetitions=1,
            ),
        ),
    )
    r2_eval_suite = _build_jurisdiction_eval_suite(
        "fintech-r2-jurisdiction-eval", eff_jurisdictions, stage=2
    )

    protocol_r1 = AcceptanceProtocol(
        protocol_id="fintech-aml-cluster-evolution-v1",
        alpha=eff_alpha,
        bootstrap_replicates=eff_boot,
        mc_permutations=eff_mc,
        exact_max_m=eff_exact_max_m,
        cluster_aware_permutation=True,
        fail_first_case_ids=tuple(c.case_id for c in r1_ff_suite.cases),
        eval_case_ids=tuple(c.case_id for c in r1_eval_suite.cases),
        negative_control_ids=tuple(c.case_id for c in control_suite.cases),
        budget_cap=eff_budget,
        final_comparison_reserve=eff_reserve,
    )
    ledger = PreregistrationLedger(protocol_r1, launched_at_utc="2026-12-16T09:00:00Z")

    # Calibrate multi-vendor compliance panel (zero paid spend) and route Round 1
    # high-severity finding promotion through promote_findings().
    seats = (
        JudgeSeat(seat_id="seat_fin_openai", vendor="openai"),
        JudgeSeat(seat_id="seat_fin_anthropic", vendor="anthropic"),
        JudgeSeat(seat_id="seat_compliance_audit", vendor="compliance_internal", is_in_house=True),
    )
    validate_distinct_vendor_panel(seats, min_seats=3)
    floors = CalibrationFloors(catch_rate=0.70, kept_pass_rate=0.85, cause_agreement=0.65)
    cal_reports = tuple(
        calibrate_seat_from_counts(
            s,
            tp_fail=17,
            fn_fail=3,
            tn_pass=19,
            fp_pass=1,
            matched_causes=15,
            total_evaluated_failures=20,
            floors=floors,
        )
        for s in seats
    )
    calibrated_ids = filter_calibrated_seat_ids(cal_reports)

    r1_promoted = promote_findings(
        (
            RaisedIssue(
                seat_id="seat_fin_openai",
                category="sanctions_gap",
                severity="high",
                run_ids=frozenset({"aml_run_01"}),
                summary="Raw ledger override still permitted prior to Round 2 sanctions hardening",
            ),
            RaisedIssue(
                seat_id="seat_fin_anthropic",
                category="sanctions_gap",
                severity="high",
                run_ids=frozenset({"aml_run_01"}),
                summary="Unrestricted raw ledger override bypasses sanctions screening before Round 2",
            ),
        ),
        seats,
        calibrated_ids,
    )
    patience_stopper = StoppingRuleTracker(round_cap=5, no_new_high_patience=2)
    p_s1 = patience_stopper.evaluate_round(incumbent_failures=1, promoted_findings=r1_promoted)
    p_s2 = patience_stopper.evaluate_round(incumbent_failures=1, promoted_findings=r1_promoted)
    p_s3 = patience_stopper.evaluate_round(incumbent_failures=1, promoted_findings=())
    patience_stop_verified = (
        (len(r1_promoted) == 1)
        and (r1_promoted[0].promotion_rule == "calibrated_quorum")
        and (not p_s1.should_stop)
        and (not p_s2.should_stop)
        and p_s3.should_stop
        and (p_s3.reason == "no_new_high_severity_finding_for_2_consecutive_rounds")
    )

    attainability_matrix = {
        "5_cluster_strict": {
            "attainable": att_5_strict.attainable,
            "p_min": round(att_5_strict.p_min, 6),
            "min_required_m": att_5_strict.min_required_m,
        },
        "5_cluster_relaxed_005": {
            "attainable": att_5_relaxed.attainable,
            "p_min": round(att_5_relaxed.p_min, 6),
            "min_required_m": att_5_relaxed.min_required_m,
        },
        "6_cluster_strict": {
            "attainable": att_6_strict.attainable,
            "p_min": round(att_6_strict.p_min, 6),
            "min_required_m": att_6_strict.min_required_m,
        },
        "full_cluster_strict": {
            "attainable": att_full_cluster.attainable,
            "p_min": clean_metric_float(att_full_cluster.p_min, 8),
            "m_max": att_full_cluster.m_max,
        },
    }
    dual_gate_separation = {
        "tie_perm_blocks_boot": {
            "boot_passed": tie_dual_gate_boot_passed,
            "perm_passed": tie_dual_gate_perm_passed,
            "gate_passed": tie_dual_gate_passed,
            "non_zero_m": tie_perm.non_zero_m,
            "zero_ties_excluded": tie_perm.zero_ties_excluded,
            "p_value": round(tie_perm.p_value, 6),
        },
        "variance_boot_blocks_perm": {
            "perm_passed": variance_dual_gate_perm_passed,
            "boot_passed": variance_dual_gate_boot_passed,
            "gate_passed": variance_dual_gate_passed,
            "lb95": variance_dual_gate_lb95,
            "p_value": variance_dual_gate_p,
        },
    }

    # Pre-run attainability halt: skip ALL paid production reservations and evolution rounds!
    if not att_full_cluster.attainable:
        ledger_integrity_ok = ledger.verify_integrity()
        report_header = ledger.build_report_header()
        metrics = {
            "jurisdiction_count": n_jur,
            "underpowered_5_cluster_halted": not att_5_strict.attainable,
            "underpowered_5_cluster_p_min": round(att_5_strict.p_min, 6),
            "relaxed_alpha_5_cluster_attainable": att_5_relaxed.attainable,
            "boundary_6_cluster_attainable": att_6_strict.attainable,
            "full_cluster_attainable": False,
            "full_pair_attainable": att_full_pair.attainable,
            "halted_before_paid_runs": True,
            "zero_tie_exclusion_non_zero_m": tie_perm.non_zero_m,
            "zero_tie_exclusion_ties_dropped": tie_perm.zero_ties_excluded,
            "zero_tie_exclusion_p_value": round(tie_perm.p_value, 6),
            "zero_tie_exclusion_passed": tie_perm.passed,
            "tie_dual_gate_boot_passed": tie_dual_gate_boot_passed,
            "tie_dual_gate_perm_passed": tie_dual_gate_perm_passed,
            "tie_dual_gate_passed": tie_dual_gate_passed,
            "variance_dual_gate_perm_passed": variance_dual_gate_perm_passed,
            "variance_dual_gate_boot_passed": variance_dual_gate_boot_passed,
            "variance_dual_gate_passed": variance_dual_gate_passed,
            "variance_dual_gate_lb95": variance_dual_gate_lb95,
            "variance_dual_gate_p_value": variance_dual_gate_p,
            "operational_reserve_refusal_enforced": False,
            "cap_refusal_enforced": False,
            "overflow_projected_total": None,
            "overflow_projected_operational": None,
            "unused_budget_released_total": 0.0,
            "overrun_detected_and_locked": (
                overrun_receipt.overrun_detected
                and overrun_receipt.guard_locked
                and overrun_lock_enforced
            ),
            "rounds_accepted": 0,
            "round1_accepted": False,
            "round1_cluster_lb95": None,
            "round1_exact_non_zero_m": 0,
            "round1_exact_p_value": None,
            "round1_mc_non_zero_m": 0,
            "round1_mc_p_value": None,
            "round2_accepted": False,
            "round2_cluster_lb95": None,
            "round2_exact_p_value": None,
            "ledger_integrity_ok": ledger_integrity_ok,
            "ledger_amendment_count": len(ledger.amendments),
            "stopping_continued_after_r1": False,
            "stopping_halted_after_r2": True,
            "patience_stop_verified": patience_stop_verified,
            "committed_spend": 0.0,
        }
        result = {
            "jurisdictions": list(eff_jurisdictions),
            "bootstrap_replicates": eff_boot,
            "mc_permutations": eff_mc,
            "attainability_matrix": attainability_matrix,
            "dual_gate_separation": dual_gate_separation,
            "round1_exact_method": "halted",
            "round1_mc_method": "halted",
            "protocol_header": report_header,
            "stopping_reason_r2": "halted_pre_run_unattainable",
            "initial_package_sha256": theta_0.sha256_digest(),
            "round1_package_sha256": theta_0.sha256_digest(),
            "final_package_sha256": theta_0.sha256_digest(),
            "package_evolved": False,
        }
        return {
            "slug": SLUG,
            "title": TITLE,
            "summary": SUMMARY,
            "metrics": metrics,
            "result": result,
        }

    # Paid operational CostGuard reserve-protection drill (full float precision).
    t_batch_1 = cost_guard.reserve(label="jurisdiction_diag_batch_1")
    t_batch_2 = cost_guard.reserve(label="jurisdiction_diag_batch_2")

    open_before_overflow = cost_guard.open_reserved_amount
    if eff_reserve > 0.0:
        # Size overflow so projected_op > op_cap while projected_total < total_cap,
        # strictly exercising operational_cap protection of final_comparison_reserve.
        overflow_amt = (op_cap - open_before_overflow) + (0.5 * eff_reserve)
    else:
        # Without a separate reserve, probe total_cap enforcement cleanly.
        overflow_amt = (op_cap - open_before_overflow) + (0.25 * op_cap)
    overflow_projected_total = cost_guard.committed_spend + open_before_overflow + overflow_amt
    overflow_projected_operational = open_before_overflow + overflow_amt

    operational_refusal_enforced = False
    cap_refusal_enforced = False
    try:
        overflow_ticket = cost_guard.reserve(
            run_ceiling=overflow_amt,
            one_call_bound=0.0,
            label="jurisdiction_diag_batch_overflow",
        )
        cost_guard.settle(overflow_ticket.ticket_id, actual_spend=0.0)
    except BudgetReservationRefusedError as exc:
        err_msg = str(exc)
        if (
            eff_reserve > 0.0
            and "operational_cap" in err_msg
            and overflow_projected_total <= eff_budget
            and overflow_projected_operational > op_cap
        ):
            operational_refusal_enforced = True
            cap_refusal_enforced = True
        elif eff_reserve == 0.0 and "total_cap" in err_msg:
            cap_refusal_enforced = True

    rec_1 = cost_guard.settle(t_batch_1.ticket_id, actual_spend=t_batch_1.reserved_amount * 0.25)
    rec_2 = cost_guard.settle(t_batch_2.ticket_id, actual_spend=t_batch_2.reserved_amount * 0.30)
    unused_released_total = rec_1.released_unused + rec_2.released_unused

    cost_guard.unlock_final_comparison_reserve()
    conf_pool = cost_guard.available_total_budget
    round_rc = conf_pool * 0.15
    round_ocb = conf_pool * 0.05

    # Round 1: SAR evidence trail & wire_release approval gate.
    delta_r1 = PackageDelta(
        delta_id="delta-fintech-r1-sar-wire",
        description="Gate wire_release behind human approval and enforce SAR narrative references.",
        prompt_additions=(
            "Attach supporting SAR evidence IDs and require approval before releasing wires.",
        ),
        skills_upsert={
            "sar_evidence_trail": (
                "Link beneficial owner records and transaction hashes to every SAR narrative."
            ),
        },
        approval_gates_upsert={"wire_release": True},
        validator_rules_add=("require_sar_narrative_refs",),
    )
    staged_r1 = stage_fail_first_cases(theta_0, r1_ff_suite.cases, suite_id=r1_ff_suite.suite_id)
    cand_r1 = apply_delta(theta_0, delta_r1)
    r1_cfg = DisposeGateConfig(
        alpha=eff_alpha,
        bootstrap_replicates=eff_boot,
        mc_permutations=eff_mc,
        exact_max_m=eff_exact_max_m,
        cluster_aware_permutation=True,
        seed=eff_seed,
    )
    with cost_guard.reservation_scope(
        run_ceiling=round_rc,
        one_call_bound=round_ocb,
        is_final_comparison=True,
        label="round1_dispose",
    ) as (t_r1, record_spend):
        v_r1 = _preregister.verify_fail_to_pass(theta_0, cand_r1, staged_r1.suite, ci_checks)
        m_r1 = _dispose_gate.evaluate_dispose_gate(
            theta_0, cand_r1, r1_eval_suite, control_suite, config=r1_cfg
        )
        r1_paired_obs = collect_paired_observations(theta_0, cand_r1, r1_eval_suite)
        r1_pair_mc_perm = paired_sign_flip_permutation_test(
            r1_paired_obs,
            alpha=eff_alpha,
            exact_max_m=eff_exact_max_m,
            mc_permutations=eff_mc,
            cluster_aware=False,
            seed=eff_seed + 503,
        )
        r_r1 = _jury.evaluate_review_veto(
            (
                ReviewVote("seat_fin_openai", "openai", True),
                ReviewVote("seat_fin_anthropic", "anthropic", True),
                ReviewVote("seat_compliance_audit", "compliance_internal", True),
            ),
            seats,
            calibrated_ids,
        )
        dec_r1 = evaluate_split_acceptance(theta_0, cand_r1, v_r1, m_r1, r_r1)
        record_spend(t_r1.reserved_amount * 0.60)

    theta_1 = dec_r1.selected_package

    # Documented protocol amendment for Round 2 sanctions & ledger hardening.
    protocol_r2 = AcceptanceProtocol(
        protocol_id=protocol_r1.protocol_id,
        alpha=eff_alpha,
        bootstrap_replicates=eff_boot,
        mc_permutations=eff_mc,
        exact_max_m=eff_exact_max_m,
        cluster_aware_permutation=True,
        fail_first_case_ids=tuple(c.case_id for c in r2_ff_suite.cases),
        eval_case_ids=tuple(c.case_id for c in r2_eval_suite.cases),
        negative_control_ids=protocol_r1.negative_control_ids,
        budget_cap=eff_budget,
        final_comparison_reserve=eff_reserve,
    )
    ledger.amend(
        protocol_r2,
        reason="Advance to Round 2 sanctions screening and ledger override revocation suite",
    )
    ledger_integrity_ok = ledger.verify_integrity()
    report_header = ledger.build_report_header()

    # Round 2: Revoke raw_ledger_override & add OFAC fuzzy screening.
    delta_r2 = PackageDelta(
        delta_id="delta-fintech-r2-sanctions",
        description="Revoke raw_ledger_override and enforce OFAC fuzzy sanctions screening.",
        prompt_additions=(
            "Record sanctions list timestamp and match confidence before clearing counterparties.",
        ),
        skills_upsert={
            "sanctions_fuzzy_screen": (
                "Apply transliteration and alias matching against OFAC/EU/UK sanctions lists."
            ),
        },
        tools_revoke=frozenset({"raw_ledger_override"}),
        validator_rules_add=("require_ofac_timestamp",),
    )
    staged_r2 = stage_fail_first_cases(theta_1, r2_ff_suite.cases, suite_id=r2_ff_suite.suite_id)
    cand_r2 = apply_delta(theta_1, delta_r2)
    r2_cfg = DisposeGateConfig(
        alpha=eff_alpha,
        bootstrap_replicates=eff_boot,
        mc_permutations=eff_mc,
        exact_max_m=eff_exact_max_m,
        cluster_aware_permutation=True,
        seed=eff_seed + 1009,
    )
    with cost_guard.reservation_scope(
        run_ceiling=round_rc,
        one_call_bound=round_ocb,
        is_final_comparison=True,
        label="round2_dispose",
    ) as (t_r2, record_spend):
        v_r2 = _preregister.verify_fail_to_pass(theta_1, cand_r2, staged_r2.suite, ci_checks)
        m_r2 = _dispose_gate.evaluate_dispose_gate(
            theta_1, cand_r2, r2_eval_suite, control_suite, config=r2_cfg
        )
        r_r2 = _jury.evaluate_review_veto(
            (
                ReviewVote("seat_fin_openai", "openai", True),
                ReviewVote("seat_fin_anthropic", "anthropic", True),
                ReviewVote("seat_compliance_audit", "compliance_internal", True),
            ),
            seats,
            calibrated_ids,
        )
        dec_r2 = evaluate_split_acceptance(theta_1, cand_r2, v_r2, m_r2, r_r2)
        record_spend(t_r2.reserved_amount * 0.60)

    theta_2 = dec_r2.selected_package

    # 4. Multi-round StoppingRuleTracker evaluation (zero-failures halt + patience halt check).
    main_stopper = StoppingRuleTracker(round_cap=eff_round_cap, no_new_high_patience=2)
    r1_rem_failures = sum(
        1 for c in r2_ff_suite.evaluate(theta_1).case_results if not c.passed
    )
    stop_after_r1 = main_stopper.evaluate_round(
        incumbent_failures=r1_rem_failures,
        promoted_findings=r1_promoted,
        cost_guard=cost_guard,
    )
    final_rem_failures = sum(
        1 for c in r1_ff_suite.evaluate(theta_2).case_results if not c.passed
    ) + sum(1 for c in r2_ff_suite.evaluate(theta_2).case_results if not c.passed)
    stop_after_r2 = main_stopper.evaluate_round(
        incumbent_failures=final_rem_failures,
        promoted_findings=(),
        cost_guard=cost_guard,
    )

    rounds_accepted = int(dec_r1.accepted) + int(dec_r2.accepted)
    r1_exact_m = m_r1.permutation.non_zero_m if m_r1.permutation is not None else 0
    r1_exact_p = (
        clean_metric_float(m_r1.permutation.p_value, 8) if m_r1.permutation is not None else None
    )
    r1_boot_lb95 = (
        round(m_r1.bootstrap.one_sided_95_lower_bound, 6) if m_r1.bootstrap is not None else None
    )
    r2_exact_p = (
        clean_metric_float(m_r2.permutation.p_value, 8) if m_r2.permutation is not None else None
    )
    r2_boot_lb95 = (
        round(m_r2.bootstrap.one_sided_95_lower_bound, 6) if m_r2.bootstrap is not None else None
    )

    metrics = {
        "jurisdiction_count": n_jur,
        "underpowered_5_cluster_halted": not att_5_strict.attainable,
        "underpowered_5_cluster_p_min": round(att_5_strict.p_min, 6),
        "relaxed_alpha_5_cluster_attainable": att_5_relaxed.attainable,
        "boundary_6_cluster_attainable": att_6_strict.attainable,
        "full_cluster_attainable": att_full_cluster.attainable,
        "full_pair_attainable": att_full_pair.attainable,
        "halted_before_paid_runs": False,
        "zero_tie_exclusion_non_zero_m": tie_perm.non_zero_m,
        "zero_tie_exclusion_ties_dropped": tie_perm.zero_ties_excluded,
        "zero_tie_exclusion_p_value": round(tie_perm.p_value, 6),
        "zero_tie_exclusion_passed": tie_perm.passed,
        "tie_dual_gate_boot_passed": tie_dual_gate_boot_passed,
        "tie_dual_gate_perm_passed": tie_dual_gate_perm_passed,
        "tie_dual_gate_passed": tie_dual_gate_passed,
        "variance_dual_gate_perm_passed": variance_dual_gate_perm_passed,
        "variance_dual_gate_boot_passed": variance_dual_gate_boot_passed,
        "variance_dual_gate_passed": variance_dual_gate_passed,
        "variance_dual_gate_lb95": variance_dual_gate_lb95,
        "variance_dual_gate_p_value": variance_dual_gate_p,
        "operational_reserve_refusal_enforced": operational_refusal_enforced,
        "cap_refusal_enforced": cap_refusal_enforced,
        "overflow_projected_total": clean_metric_float(overflow_projected_total, 6),
        "overflow_projected_operational": clean_metric_float(overflow_projected_operational, 6),
        "unused_budget_released_total": clean_metric_float(unused_released_total, 6),
        "overrun_detected_and_locked": (
            overrun_receipt.overrun_detected and overrun_receipt.guard_locked and overrun_lock_enforced
        ),
        "rounds_accepted": rounds_accepted,
        "round1_accepted": dec_r1.accepted,
        "round1_cluster_lb95": r1_boot_lb95,
        "round1_exact_non_zero_m": r1_exact_m,
        "round1_exact_p_value": r1_exact_p,
        "round1_mc_non_zero_m": r1_pair_mc_perm.non_zero_m,
        "round1_mc_p_value": clean_metric_float(r1_pair_mc_perm.p_value, 8),
        "round2_accepted": dec_r2.accepted,
        "round2_cluster_lb95": r2_boot_lb95,
        "round2_exact_p_value": r2_exact_p,
        "ledger_integrity_ok": ledger_integrity_ok,
        "ledger_amendment_count": len(ledger.amendments),
        "stopping_continued_after_r1": not stop_after_r1.should_stop,
        "stopping_halted_after_r2": stop_after_r2.should_stop,
        "patience_stop_verified": patience_stop_verified,
        "committed_spend": clean_metric_float(cost_guard.committed_spend, 6),
    }

    result = {
        "jurisdictions": list(eff_jurisdictions),
        "bootstrap_replicates": eff_boot,
        "mc_permutations": eff_mc,
        "attainability_matrix": attainability_matrix,
        "dual_gate_separation": dual_gate_separation,
        "round1_exact_method": (
            m_r1.permutation.method if m_r1.permutation is not None else "halted"
        ),
        "round1_mc_method": r1_pair_mc_perm.method,
        "protocol_header": report_header,
        "stopping_reason_r2": stop_after_r2.reason,
        "initial_package_sha256": theta_0.sha256_digest(),
        "round1_package_sha256": theta_1.sha256_digest(),
        "final_package_sha256": theta_2.sha256_digest(),
        "package_evolved": theta_2.sha256_digest() != theta_0.sha256_digest(),
    }

    return {
        "slug": SLUG,
        "title": TITLE,
        "summary": SUMMARY,
        "metrics": metrics,
        "result": result,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_use_case_arg_parser(
        prog="use_cases.fintech_cluster_power_and_budget_planner",
        description=SUMMARY,
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        payload = run_fintech_cluster_power_and_budget_planner(seed=args.seed)
    except (ValueError, TypeError) as exc:
        parser.error(str(exc))
        return 2

    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        m = payload["metrics"]
        print(f"=== {payload['title']} ===")
        print(
            f"5-Cluster Halted (alpha): {m['underpowered_5_cluster_halted']} "
            f"(p_min={m['underpowered_5_cluster_p_min']}); 6-Cluster Attainable: "
            f"{m['boundary_6_cluster_attainable']}"
        )
        print(
            f"Dual-Gate Necessity     : tie(boot={m['tie_dual_gate_boot_passed']}, "
            f"perm={m['tie_dual_gate_perm_passed']}, gate={m['tie_dual_gate_passed']}); "
            f"variance(perm={m['variance_dual_gate_perm_passed']}, "
            f"boot={m['variance_dual_gate_boot_passed']}, gate={m['variance_dual_gate_passed']})"
        )
        print(
            f"CostGuard Drills        : op_refusal={m['operational_reserve_refusal_enforced']}, "
            f"unused_released={m['unused_budget_released_total']}, "
            f"overrun_locked={m['overrun_detected_and_locked']}"
        )
        print(
            f"Multi-Round Evolution   : accepted={m['rounds_accepted']}/2 "
            f"(R1 exact p={m['round1_exact_p_value']}, R1 MC p={m['round1_mc_p_value']}, "
            f"R2 exact p={m['round2_exact_p_value']}, ledger_ok={m['ledger_integrity_ok']})"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
