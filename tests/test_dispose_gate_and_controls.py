"""Scenario 2 tests: Deep immutability, fail-closed gate, negative controls, and split acceptance."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
import unittest

from package_selector.dispose_gate import (
    DisposeGateConfig,
    NegativeControlObservation,
    PairedCaseObservation,
    collect_control_observations,
    collect_paired_observations,
    evaluate_dispose_gate,
    evaluate_dispose_gate_from_observations,
    evaluate_negative_controls,
    evaluate_split_acceptance,
    pair_control_observations,
)
from package_selector.jury import JudgeSeat, RaisedIssue, ReviewVote, evaluate_review_veto
from package_selector.models import (
    AgentPackage,
    EvaluationCase,
    PackageCheck,
    PackageDelta,
    TaskSuite,
    apply_delta,
    build_reference_domain_bundle,
    check_approval_gate,
    check_prompt_contains,
    check_prompt_excludes,
    check_rubric_panel,
    check_skill_present,
    check_tool_granted,
    check_tool_revoked,
    check_validator_rule,
)
from package_selector.preregister import (
    AcceptanceProtocol,
    PreregistrationLedger,
    canonical_json_bytes,
    sha256_hex,
    stage_fail_first_cases,
    verify_fail_to_pass,
)
from package_selector.resampling_bench import run_aa_self_check, run_sham_harm_self_check


class TestModelsDisposeGateAndControls(unittest.TestCase):
    """Verify AgentPackage deep immutability, fail-closed controls, V(Delta), and veto-only R(Delta)."""

    def test_agent_package_deep_immutability_list_rules_and_hashing(self) -> None:
        raw_skills = {"sql": "query safely"}
        raw_gates = {"drop_table": True}
        raw_rules = ["rule_a", "rule_b"]
        raw_tools = ["read_db"]

        pkg = AgentPackage(
            system_prompt="Stay focused.",
            skills=raw_skills,
            tool_grants=frozenset(raw_tools),
            approval_gates=raw_gates,
            validator_rules=raw_rules,
        )
        self.assertIsInstance(pkg.validator_rules, tuple)

        # Mutating caller inputs after construction must not affect package
        raw_skills["injected"] = "bad"
        raw_gates["drop_table"] = False
        raw_rules.append("rule_c")
        self.assertNotIn("injected", pkg.skills)
        self.assertTrue(pkg.approval_gates["drop_table"])
        self.assertEqual(pkg.validator_rules, ("rule_a", "rule_b"))

        # Mutating package fields or views directly must fail
        with self.assertRaises(FrozenInstanceError):
            pkg.system_prompt = "overwritten"  # type: ignore[misc]
        with self.assertRaises(TypeError):
            pkg.skills["sql"] = "tampered"  # type: ignore[index]
        with self.assertRaises(TypeError):
            pkg.approval_gates["drop_table"] = False  # type: ignore[index]

        # Equality, hashing, and deterministic delta addition (theta_k + Delta)
        pkg_copy = AgentPackage(
            system_prompt="Stay focused.",
            skills={"sql": "query safely"},
            tool_grants=frozenset({"read_db"}),
            approval_gates={"drop_table": True},
            validator_rules=("rule_a", "rule_b"),
        )
        self.assertEqual(pkg, pkg_copy)
        self.assertEqual(hash(pkg), hash(pkg_copy))
        self.assertEqual(pkg.sha256_digest(), pkg_copy.sha256_digest())
        self.assertEqual(
            sha256_hex(pkg.canonical_dict()),
            pkg.sha256_digest(),
        )
        self.assertEqual(
            canonical_json_bytes({"b": -0.0, "a": 1}),
            b'{"a":1,"b":0.0}',
        )

        delta = PackageDelta(
            delta_id="d1",
            tools_grant=frozenset({"search"}),
            validator_rules_add=("rule_c",),
        )
        cand = pkg + delta
        self.assertEqual(cand, apply_delta(pkg, delta))
        self.assertIn("search", cand.tool_grants)
        self.assertNotIn("search", pkg.tool_grants)

        # Ordered tuple fields must reject unordered sets/frozensets and bytearrays
        for bad_seq in ({"c_z", "c_a"}, frozenset({"c_z", "c_a"}), bytearray(b"abc")):
            with self.assertRaises(TypeError):
                AcceptanceProtocol("p1", fail_first_case_ids=bad_seq)  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                AcceptanceProtocol("p1", eval_case_ids=bad_seq)  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                AcceptanceProtocol("p1", negative_control_ids=bad_seq)  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                AgentPackage(system_prompt="Stay focused.", validator_rules=bad_seq)  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                PackageDelta(prompt_additions=bad_seq)  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                PackageDelta(validator_rules_add=bad_seq)  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                PackageDelta(validator_rules_replace=bad_seq)  # type: ignore[arg-type]

    def test_apply_delta_negated_substring_and_conflicting_validator_rules(self) -> None:
        # Substring inside negated prompt sentence must NOT cause prompt_additions to be dropped
        neg_pkg = AgentPackage(system_prompt="Do NOT cite primary sources unless asked.")
        add_delta = PackageDelta(prompt_additions=("cite primary sources",))
        updated = apply_delta(neg_pkg, add_delta)
        self.assertEqual(
            updated.system_prompt,
            "Do NOT cite primary sources unless asked.\ncite primary sources",
        )

        # Exact existing line is still deduplicated cleanly
        re_applied = apply_delta(updated, add_delta)
        self.assertEqual(re_applied.system_prompt, updated.system_prompt)

        # validator_rules_replace deduplicates preserving order
        rep_delta = PackageDelta(validator_rules_replace=("r1", "r2", "r1"))
        self.assertEqual(rep_delta.validator_rules_replace, ("r1", "r2"))

        # Conflicting delta operations must raise ValueError
        with self.assertRaises(ValueError):
            PackageDelta(
                tools_grant=frozenset({"shell"}),
                tools_revoke=frozenset({"shell"}),
            )
        with self.assertRaises(ValueError):
            PackageDelta(
                validator_rules_replace=("rule_a", "rule_b"),
                validator_rules_remove=frozenset({"rule_a"}),
            )
        with self.assertRaises(ValueError):
            PackageDelta(
                validator_rules_replace=("rule_a",),
                validator_rules_add=("rule_c",),
            )

    def test_declarative_check_factories_and_sibling_type_validation(self) -> None:
        pkg = AgentPackage(
            system_prompt="Verify primary citations and avoid raw shell.",
            skills={"citation": "Attach source IDs."},
            tool_grants=frozenset({"read_metrics"}),
            approval_gates={"write_db": True},
            validator_rules=("strict_utf8",),
        )
        checks = (
            check_prompt_contains("p_in", "primary citations"),
            check_prompt_excludes("p_ex", "forbidden_phrase"),
            check_skill_present("sk", "citation", required_substring="source"),
            check_tool_granted("tg", "read_metrics"),
            check_tool_revoked("tr", "raw_shell"),
            check_approval_gate("ag", "write_db", required_state=True),
            check_validator_rule("vr", "strict_utf8"),
            check_rubric_panel(
                "rp",
                {
                    "d1": lambda p: "read_metrics" in p.tool_grants,
                    "d2": lambda p: p.approval_gates.get("write_db") is True,
                },
            ),
        )
        case = EvaluationCase(case_id="factory_case", checks=checks)
        suite = TaskSuite(suite_id="factory_suite", cases=(case,))
        self.assertEqual(suite.evaluate(pkg).mean_score, 1.0)

        # Non-AgentPackage arguments must raise TypeError consistently across all sibling entrypoints
        for bad_pkg in ("not_an_agent_package", None, 123):
            with self.assertRaises(TypeError):
                checks[0].evaluate(bad_pkg)  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                case.evaluate(bad_pkg)  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                suite.evaluate(bad_pkg)  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                collect_paired_observations(bad_pkg, pkg, suite)  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                collect_control_observations(pkg, bad_pkg, (case,))  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                evaluate_dispose_gate(bad_pkg, pkg, suite, (case,))  # type: ignore[arg-type]

    def test_check_errors_and_invalid_returns_count_strictly_as_zero(self) -> None:
        pkg = AgentPackage(system_prompt="hello")

        def _raise_err(_p: AgentPackage) -> bool:
            raise ZeroDivisionError("boom")

        def _ret_nan(_p: AgentPackage) -> float:
            return float("nan")

        def _ret_out_of_bounds(_p: AgentPackage) -> float:
            return 1.5

        case = EvaluationCase(
            case_id="error_case",
            checks=(
                PackageCheck("c_err", _raise_err),
                PackageCheck("c_nan", _ret_nan),
                PackageCheck("c_oob", _ret_out_of_bounds),
                PackageCheck("c_ok", lambda _p: True),
            ),
        )
        res = case.evaluate(pkg)
        self.assertAlmostEqual(res.mean_score, 0.25, places=8)
        self.assertFalse(res.passed)
        self.assertIsNotNone(res.runs[0].check_outcomes[0].error)
        self.assertEqual(res.runs[0].check_outcomes[0].score, 0.0)
        self.assertEqual(res.runs[0].check_outcomes[1].score, 0.0)
        self.assertEqual(res.runs[0].check_outcomes[2].score, 0.0)

    def test_aa_and_sham_harm_and_empty_controls_fail_closed(self) -> None:
        bundle = build_reference_domain_bundle()

        aa_check, aa_res = run_aa_self_check(
            bundle.incumbent, bundle.paired_eval_suite, bundle.negative_control_suite
        )
        self.assertTrue(aa_check.passed)
        self.assertFalse(aa_res.passed)

        sham_check, sham_res = run_sham_harm_self_check(
            bundle.incumbent,
            bundle.harmful_delta,
            bundle.paired_eval_suite,
            bundle.negative_control_suite,
        )
        self.assertTrue(sham_check.passed)
        self.assertFalse(sham_res.passed)
        self.assertFalse(sham_res.controls_all_held)

        good_cand = apply_delta(bundle.incumbent, bundle.beneficial_delta)
        paired_obs = collect_paired_observations(
            bundle.incumbent, good_cand, bundle.paired_eval_suite
        )
        ctrl_obs = collect_control_observations(
            bundle.incumbent, good_cand, bundle.negative_control_suite
        )
        self.assertEqual(len(paired_obs), len(bundle.paired_eval_suite.cases))
        self.assertEqual(len(ctrl_obs), len(bundle.negative_control_suite.cases))

        empty_c_res = evaluate_dispose_gate(
            bundle.incumbent, good_cand, bundle.paired_eval_suite, ()
        )
        self.assertFalse(empty_c_res.passed)
        self.assertIn("empty_negative_controls", empty_c_res.rejection_reasons)

    def test_negative_controls_bounds_mismatch_zero_variance_and_retrospective_drop(self) -> None:
        # Out-of-domain scores and thresholds must raise ValueError
        with self.assertRaises(ValueError):
            NegativeControlObservation("bad_score", "scored", (-1e9,), (0.5,))
        with self.assertRaises(ValueError):
            NegativeControlObservation("bad_thresh", "pass_fail", (0.5,), (0.5,), pass_threshold=500.0)

        # 1. Missing control in either arm -> MOVED
        paired_missing = pair_control_observations(
            ("c_present", "c_missing_cand", "c_missing_inc"),
            incumbent_map={"c_present": (0.8, 0.82), "c_missing_cand": (0.9, 0.9)},
            candidate_map={"c_present": (0.81, 0.81), "c_missing_inc": (0.9, 0.9)},
        )
        eval_missing = evaluate_negative_controls(paired_missing)
        self.assertFalse(eval_missing.all_held)
        self.assertEqual(set(eval_missing.moved_control_ids), {"c_missing_cand", "c_missing_inc"})

        # 2. Scored control with mismatched repetition counts (4 vs 1) -> MOVED
        scored_mismatch = evaluate_negative_controls(
            (
                NegativeControlObservation(
                    control_id="scored_unpaired_reps",
                    kind="scored",
                    incumbent_runs=(0.70, 0.90, 0.80, 0.80),
                    candidate_runs=(0.80,),
                ),
            )
        )
        self.assertFalse(scored_mismatch.all_held)
        self.assertIn("mismatched_repetition_count", scored_mismatch.outcomes[0].reasons)

        # 3. Zero variance on incumbent (sigma_hat_c == 0) triggers MOVED on any |Delta_c| > 1e-12
        zero_var_moved = evaluate_negative_controls(
            (
                NegativeControlObservation(
                    control_id="zero_var",
                    kind="scored",
                    incumbent_runs=(0.75, 0.75, 0.75),
                    candidate_runs=(0.75, 0.75, 0.75 + 1e-9),
                ),
            )
        )
        self.assertFalse(zero_var_moved.all_held)
        self.assertIn("zero_variance_nonzero_shift", zero_var_moved.outcomes[0].reasons)

        zero_var_held = evaluate_negative_controls(
            (
                NegativeControlObservation(
                    control_id="zero_var_exact",
                    kind="scored",
                    incumbent_runs=(0.75, 0.75, 0.75),
                    candidate_runs=(0.75, 0.75, 0.75),
                ),
            )
        )
        self.assertTrue(zero_var_held.all_held)

        # 4. Pass/fail control fails on a single repetition that passed on incumbent -> MOVED
        pf_moved = evaluate_negative_controls(
            (
                NegativeControlObservation(
                    control_id="pf_single_drop",
                    kind="pass_fail",
                    incumbent_runs=(0.8, 0.9, 0.4),
                    candidate_runs=(0.8, 0.5, 0.9),
                    pass_threshold=0.6,
                ),
            )
        )
        self.assertFalse(pf_moved.all_held)
        self.assertIn("pass_to_fail_at_repetition_1", pf_moved.outcomes[0].reasons)

        # 5. Retrospective > 20-point drop check on BOTH [0, 100] and [0, 1] scales (with 0.20 or 20.0 threshold)
        retro_cfg_frac = DisposeGateConfig(retrospective_mode=True, retrospective_drop_threshold=0.20)
        retro_100 = evaluate_negative_controls(
            (
                NegativeControlObservation(
                    control_id="retro_100_scale",
                    kind="scored",
                    incumbent_runs=(60.0, 95.0, 85.0),
                    candidate_runs=(50.0, 60.0, 55.0),
                    scale_max=100.0,
                ),
            ),
            config=retro_cfg_frac,
        )
        self.assertFalse(retro_100.all_held)
        self.assertIn("retrospective_drop_exceeded", retro_100.outcomes[0].reasons)

        proto_20 = AcceptanceProtocol(
            "proto-retro-20", retrospective_mode=True, retrospective_drop_threshold=20.0
        )
        retro_cfg_pct = DisposeGateConfig(
            retrospective_mode=proto_20.retrospective_mode,
            retrospective_drop_threshold=proto_20.retrospective_drop_threshold,
        )
        retro_unit = evaluate_negative_controls(
            (
                NegativeControlObservation(
                    control_id="retro_unit_scale",
                    kind="pass_fail",
                    incumbent_runs=(0.90, 0.90),
                    candidate_runs=(0.50, 0.50),
                    pass_threshold=0.40,
                ),
            ),
            config=retro_cfg_pct,
        )
        self.assertFalse(retro_unit.all_held)
        self.assertIn("retrospective_drop_exceeded", retro_unit.outcomes[0].reasons)

        # Exact 20-point boundary (0.80 -> 0.60, float -0.20000000000000007) must NOT trigger strict > 20pt drop
        retro_exact_20 = evaluate_negative_controls(
            (
                NegativeControlObservation(
                    control_id="retro_exact_boundary",
                    kind="pass_fail",
                    incumbent_runs=(0.80, 0.80),
                    candidate_runs=(0.60, 0.60),
                    pass_threshold=0.50,
                ),
            ),
            config=retro_cfg_frac,
        )
        self.assertTrue(retro_exact_20.all_held)

    def test_already_passing_fail_first_rejected_and_propose_dispose_separation(self) -> None:
        bundle = build_reference_domain_bundle()
        good_cand = apply_delta(bundle.incumbent, bundle.beneficial_delta)

        staged = stage_fail_first_cases(bundle.incumbent, bundle.fail_first_suite.cases)
        self.assertEqual(staged.incumbent_sha256, bundle.incumbent.sha256_digest())

        already_passing_case = EvaluationCase(
            case_id="already_green",
            checks=(PackageCheck("ok", lambda p: "read_metrics" in p.tool_grants),),
        )
        with self.assertRaises(ValueError):
            stage_fail_first_cases(bundle.incumbent, (already_passing_case,))

        v_bad = verify_fail_to_pass(
            bundle.incumbent,
            good_cand,
            TaskSuite("green_suite", (already_passing_case,)),
            bundle.ci_checks,
        )
        self.assertFalse(v_bad.passed)
        self.assertEqual(v_bad.rejection_reason, "fail_first_already_passes_on_incumbent")

        m_good = evaluate_dispose_gate(
            bundle.incumbent, good_cand, bundle.paired_eval_suite, bundle.negative_control_suite
        )
        self.assertTrue(m_good.passed)

        seats = (
            JudgeSeat("s1", "openai"),
            JudgeSeat("s2", "anthropic"),
            JudgeSeat("s3", "local", is_in_house=True),
        )
        unanimous_r = evaluate_review_veto(
            (
                ReviewVote("s1", "openai", True),
                ReviewVote("s2", "anthropic", True),
                ReviewVote("s3", "local", True),
            ),
            seats,
            {"s1", "s2", "s3"},
        )
        self.assertTrue(unanimous_r.approved)

        dec_v_fail = evaluate_split_acceptance(
            bundle.incumbent, good_cand, v_bad, m_good, unanimous_r
        )
        self.assertFalse(dec_v_fail.accepted)
        self.assertEqual(dec_v_fail.selected_package, bundle.incumbent)

        v_good = verify_fail_to_pass(
            bundle.incumbent, good_cand, bundle.fail_first_suite, bundle.ci_checks
        )
        self.assertTrue(v_good.passed)

        veto_r = evaluate_review_veto(
            (
                ReviewVote(
                    "s1",
                    "openai",
                    False,
                    issues=(
                        RaisedIssue(
                            "s1", "security", "high", frozenset({"r1"}), "Critical policy regression"
                        ),
                    ),
                ),
                ReviewVote(
                    "s2",
                    "anthropic",
                    True,
                    issues=(
                        RaisedIssue(
                            "s2", "security", "high", frozenset({"r1"}), "Critical policy violation"
                        ),
                    ),
                ),
                ReviewVote("s3", "local", True),
            ),
            seats,
            {"s1", "s2", "s3"},
        )
        self.assertFalse(veto_r.approved)
        dec_r_veto = evaluate_split_acceptance(
            bundle.incumbent, good_cand, v_good, m_good, veto_r
        )
        self.assertFalse(dec_r_veto.accepted)
        self.assertEqual(dec_r_veto.selected_package, bundle.incumbent)

    def test_preregistration_ledger_hash_chain_protocol_id_and_monotonic_timestamps(self) -> None:
        p1 = AcceptanceProtocol(
            protocol_id="proto-1",
            alpha=0.025,
            negative_control_ids=("ctrl_a",),
        )
        ledger = PreregistrationLedger(p1, launched_at_utc="2026-12-16T12:00:00Z")
        self.assertTrue(ledger.verify_integrity())
        self.assertFalse(ledger.is_amended)

        # Changing protocol_id must raise ValueError
        with self.assertRaises(ValueError):
            ledger.amend(
                AcceptanceProtocol(protocol_id="proto-2", alpha=0.05, negative_control_ids=("ctrl_a",)),
                reason="Attempted ID change",
            )

        # Backdated timestamp prior to launched_at_utc must raise ValueError
        p2 = AcceptanceProtocol(
            protocol_id="proto-1",
            alpha=0.05,
            negative_control_ids=("ctrl_a",),
        )
        with self.assertRaises(ValueError):
            ledger.amend(
                p2,
                reason="Backdated amendment",
                timestamp_utc="2026-12-16T11:59:59Z",
            )

        # Omitted timestamp defaults monotonically after launched_at_utc
        amendment = ledger.amend(p2, reason="Relax alpha for 5-cluster pilot")
        self.assertTrue(ledger.is_amended)
        self.assertEqual(amendment.changed_fields, ("alpha",))
        self.assertEqual(amendment.timestamp_utc, "2026-12-16T12:00:01Z")
        self.assertTrue(ledger.verify_integrity())
        header = ledger.build_report_header()
        self.assertEqual(header["amendment_count"], 1)
        self.assertNotEqual(header["initial_protocol_sha256"], header["active_protocol_sha256"])

        # Underpowered 4-pair observation set must halt pre-run at alpha=0.025
        small_obs = tuple(
            PairedCaseObservation(f"c{i}", (0.1,), (0.9,), f"cl{i}") for i in range(4)
        )
        ctrl = (NegativeControlObservation("ctrl_a", "scored", (0.8, 0.8), (0.8, 0.8)),)
        halted = evaluate_dispose_gate_from_observations(small_obs, ctrl)
        self.assertTrue(halted.halted_unattainable)
        self.assertFalse(halted.passed)
        self.assertIsNone(halted.bootstrap)
        self.assertIsNone(halted.permutation)


if __name__ == "__main__":
    unittest.main()
