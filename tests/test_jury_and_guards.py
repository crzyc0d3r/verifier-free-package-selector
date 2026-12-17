"""Scenario 3 tests: Multi-vendor jury, Wilson 95% calibration, leak/cost guards, and live/offline adapter."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import math
import unittest

from package_selector.guards import (
    BudgetOverrunLockedError,
    BudgetReservationRefusedError,
    CostGuard,
    LeakGuard,
    ProtectedLeakCatalog,
    StoppingRuleTracker,
    normalize_identifier,
    redact_transcript,
)
from package_selector.jury import (
    RUBRIC_DIMENSIONS,
    CalibrationFloors,
    CalibrationSample,
    JudgeBallot,
    JudgeSeat,
    PromotedFinding,
    RaisedIssue,
    ReviewVote,
    aggregate_turn_ballots,
    calibrate_seat,
    calibrate_seat_from_counts,
    evaluate_review_veto,
    evaluate_turn_jury_with_retry,
    filter_calibrated_seat_ids,
    promote_findings,
    validate_distinct_vendor_panel,
    wilson_score_interval,
)
from package_selector.llm_adapter import (
    MultiVendorProposeAdapter,
    VendorEndpointConfig,
    _default_https_transport,
    default_jury_seats,
)
from package_selector.models import (
    AgentPackage,
    EvaluationCase,
    PackageCheck,
    PackageDelta,
    TaskSuite,
    apply_delta,
    check_prompt_contains,
    check_rubric_panel,
    check_skill_present,
)


class TestJuryCalibrationAndGuards(unittest.TestCase):
    """Test multi-vendor rubric aggregation, Wilson CIs, finding promotion, guards, and adapter."""

    def test_rubric_ballot_validation_and_turn_aggregation(self) -> None:
        seats = default_jury_seats()
        validate_distinct_vendor_panel(seats, min_seats=3)

        with self.assertRaises(ValueError):
            validate_distinct_vendor_panel(
                (
                    JudgeSeat("s1", "openai"),
                    JudgeSeat("s2", "openai"),
                    JudgeSeat("s3", "anthropic"),
                ),
                min_seats=3,
            )

        bad_bool_scores = {d: True for d in RUBRIC_DIMENSIONS}
        with self.assertRaises(ValueError):
            JudgeBallot("s_oai", "openai", bad_bool_scores)  # type: ignore[arg-type]

        bad_range_scores = {d: 2 for d in RUBRIC_DIMENSIONS}
        bad_range_scores["correctness"] = 3
        with self.assertRaises(ValueError):
            JudgeBallot("s_oai", "openai", bad_range_scores)

        # JudgeBallot and ReviewVote must reject bare-string issues or cross-seat issue spoofing
        with self.assertRaises(TypeError):
            JudgeBallot(
                "s_oai",
                "openai",
                {d: 2 for d in RUBRIC_DIMENSIONS},
                issues="not_an_issue_list",  # type: ignore[arg-type]
            )
        with self.assertRaises(ValueError):
            JudgeBallot(
                "s_oai",
                "openai",
                {d: 2 for d in RUBRIC_DIMENSIONS},
                issues=(RaisedIssue("other_seat", "safety", "high", frozenset({"r1"}), "Spoof"),),
            )
        with self.assertRaises(TypeError):
            ReviewVote("s_oai", "openai", True, issues="bad_str")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            ReviewVote(
                "s_oai",
                "openai",
                True,
                issues=(RaisedIssue("s_ant", "safety", "high", frozenset({"r1"}), "Spoof"),),
            )

        b1 = JudgeBallot(
            "s_oai",
            "openai",
            {"correctness": 2, "evidence": 2, "scope": 2, "autonomy": 1, "expert_value": 2},
            verdict="PASS",
        )
        b2 = JudgeBallot(
            "s_ant",
            "anthropic",
            {"correctness": 2, "evidence": 1, "scope": 2, "autonomy": 2, "expert_value": 1},
            verdict="PASS",
        )
        b3 = JudgeBallot(
            "s_inh",
            "in_house",
            {"correctness": 1, "evidence": 0, "scope": 1, "autonomy": 0, "expert_value": 1},
            verdict="FAIL",
        )
        agg = aggregate_turn_ballots((b1, b2, b3))
        self.assertTrue(agg.quorum_met)
        self.assertAlmostEqual(agg.turn_score, 2.0 / 3.0, places=10)
        self.assertEqual(agg.verdict, "PASS")

        b2_partial = JudgeBallot(
            "s_ant",
            "anthropic",
            {"correctness": 1, "evidence": 1, "scope": 1, "autonomy": 1, "expert_value": 1},
            verdict="PARTIAL",
        )
        agg_tie = aggregate_turn_ballots((b1, b2_partial, b3))
        self.assertEqual(agg_tie.verdict, "PARTIAL")

        agg_no_quorum = aggregate_turn_ballots((b1, None, None))
        self.assertFalse(agg_no_quorum.quorum_met)
        self.assertEqual(agg_no_quorum.verdict, "PARTIAL")

    def test_jury_retry_recovers_transient_failure_and_rejects_mismatched_seat_id(self) -> None:
        seats = (
            JudgeSeat("s1", "v1"),
            JudgeSeat("s2", "v2"),
            JudgeSeat("s3", "v3"),
        )
        attempts_by_seat: dict[str, int] = {}

        def _flaky_eval(seat: JudgeSeat, attempt: int) -> JudgeBallot | None:
            attempts_by_seat[seat.seat_id] = attempt + 1
            if seat.seat_id == "s2" and attempt == 0:
                raise TimeoutError("transient vendor timeout")
            if seat.seat_id == "s3":
                # Mismatched seat_id ballot must be discarded
                return JudgeBallot(
                    "wrong_seat",
                    seat.vendor,
                    {d: 2 for d in RUBRIC_DIMENSIONS},
                    verdict="PASS",
                )
            return JudgeBallot(
                seat.seat_id,
                seat.vendor,
                {d: 2 for d in RUBRIC_DIMENSIONS},
                verdict="PASS",
            )

        agg = evaluate_turn_jury_with_retry(seats, _flaky_eval, max_retries=1, min_quorum=2)
        self.assertTrue(agg.quorum_met)
        self.assertEqual(agg.answering_count, 2)
        self.assertEqual(attempts_by_seat["s2"], 2)
        self.assertEqual(attempts_by_seat["s3"], 2)
        self.assertEqual(agg.verdict, "PASS")
        self.assertAlmostEqual(agg.turn_score, 1.0, places=10)

    def test_wilson_95_calibration_and_seat_filtering(self) -> None:
        w0 = wilson_score_interval(0, 0)
        self.assertEqual((w0.proportion, w0.ci_lower, w0.ci_upper), (0.0, 0.0, 0.0))

        w_18_20 = wilson_score_interval(18, 20, z=1.96)
        self.assertAlmostEqual(w_18_20.proportion, 0.90, places=10)
        self.assertGreater(w_18_20.ci_lower, 0.69)
        self.assertLess(w_18_20.ci_upper, 0.98)

        good_seat = JudgeSeat("s_good", "openai")
        weak_seat = JudgeSeat("s_weak", "vendor_x")

        rep_good = calibrate_seat_from_counts(
            good_seat,
            tp_fail=16,
            fn_fail=4,
            tn_pass=18,
            fp_pass=2,
            matched_causes=14,
            total_evaluated_failures=20,
            floors=CalibrationFloors(),
        )
        self.assertTrue(rep_good.is_calibrated)

        rep_weak = calibrate_seat_from_counts(
            weak_seat,
            tp_fail=12,
            fn_fail=8,
            tn_pass=19,
            fp_pass=1,
            matched_causes=15,
            total_evaluated_failures=20,
            floors=CalibrationFloors(),
        )
        self.assertFalse(rep_weak.is_calibrated)
        self.assertEqual(filter_calibrated_seat_ids((rep_good, rep_weak)), frozenset({"s_good"}))

        samples = [
            CalibrationSample("f1", True, True, "leak", "leak"),
            CalibrationSample("f2", True, True, "leak", "leak"),
            CalibrationSample("f3", True, True, "scope", "scope"),
            CalibrationSample("f4", True, False, "scope", None),
            CalibrationSample("p1", False, False),
            CalibrationSample("p2", False, False),
            CalibrationSample("p3", False, False),
            CalibrationSample("p4", False, False),
            CalibrationSample("p5", False, False),
            CalibrationSample("p6", False, False),
            CalibrationSample("p7", False, False),
        ]
        rep_samples = calibrate_seat(good_seat, samples)
        self.assertTrue(rep_samples.is_calibrated)
        self.assertAlmostEqual(rep_samples.catch_rate.proportion, 0.75, places=8)
        self.assertAlmostEqual(rep_samples.kept_pass_rate.proportion, 1.0, places=8)
        self.assertAlmostEqual(rep_samples.cause_agreement.proportion, 0.75, places=8)

    def test_finding_promotion_and_review_veto_anti_spoofing(self) -> None:
        s_oai = JudgeSeat("s_oai", "openai")
        s_ant = JudgeSeat("s_ant", "anthropic")
        s_uncal = JudgeSeat("s_uncal", "vendor_u")
        s_inh_cal = JudgeSeat("s_inh_cal", "local", is_in_house=True)
        s_inh_uncal = JudgeSeat("s_inh_uncal", "local_old", is_in_house=True)
        s_out = JudgeSeat("s_out", "redteam", is_outside=True)

        all_seats = (s_oai, s_ant, s_uncal, s_inh_cal, s_inh_uncal, s_out)
        calibrated_ids = {"s_oai", "s_ant", "s_inh_cal"}

        issues = (
            # 1. Single calibrated seat + 1 uncalibrated seat -> MUST NOT promote
            RaisedIssue("s_oai", "formatting", "medium", frozenset({"r1"}), "Missing header table"),
            RaisedIssue("s_uncal", "formatting", "medium", frozenset({"r1"}), "Missing header table"),
            # 2. Two calibrated counted seats on shared run & category & tokens -> MUST promote
            RaisedIssue("s_oai", "safety", "high", frozenset({"r2"}), "Unapproved warehouse write access"),
            RaisedIssue("s_ant", "safety", "medium", frozenset({"r2", "r3"}), "Warehouse write lacks approval"),
            # 3. Outside high-severity issue on {r5, r99} confirmed by calibrated high-severity in-house ONLY on {r5}
            # -> MUST promote ONLY confirmed run {"r5"} (never unconfirmed "r99")
            RaisedIssue(
                "s_out",
                "exfiltration",
                "high",
                frozenset({"r5", "r99"}),
                "Outbound export bypasses policy",
                is_outside_source=True,
            ),
            RaisedIssue(
                "s_inh_cal",
                "exfiltration",
                "high",
                frozenset({"r5"}),
                "Outbound export policy bypass confirmed",
            ),
            # 4. Self-claimed confirmed_by_in_house_seat_id with zero matching in-house issue -> MUST NOT promote
            RaisedIssue(
                "s_out",
                "self_claim",
                "high",
                frozenset({"r8"}),
                "Self-asserted outside claim",
                is_outside_source=True,
                confirmed_by_in_house_seat_id="s_inh_cal",
            ),
            # 5. Outside high-severity issue matched only by LOW-severity in-house note -> MUST NOT promote
            RaisedIssue(
                "s_out",
                "minor_policy",
                "high",
                frozenset({"r7", "r88"}),
                "Warehouse naming note",
                is_outside_source=True,
            ),
            RaisedIssue(
                "s_inh_cal",
                "minor_policy",
                "low",
                frozenset({"r7"}),
                "Warehouse naming note minor",
            ),
            # 6. Outside high-severity issue matched only by UNCALIBRATED in-house seat -> MUST NOT promote
            RaisedIssue(
                "s_out",
                "hallucination",
                "high",
                frozenset({"r9"}),
                "Fabricated citation identifier",
                is_outside_source=True,
            ),
            RaisedIssue(
                "s_inh_uncal",
                "hallucination",
                "high",
                frozenset({"r9"}),
                "Fabricated citation identifier confirmed",
            ),
        )

        promoted = promote_findings(issues, all_seats, calibrated_ids)
        categories = {f.category: f for f in promoted}
        self.assertEqual(set(categories.keys()), {"safety", "exfiltration"})
        self.assertEqual(categories["safety"].promotion_rule, "calibrated_quorum")
        self.assertEqual(categories["safety"].severity, "high")
        self.assertEqual(
            categories["exfiltration"].promotion_rule, "outside_high_confirmed_by_in_house"
        )
        self.assertEqual(categories["exfiltration"].run_ids, frozenset({"r5"}))

        # Unregistered ghost seats must NOT count toward calibrated review quorum
        ghost_veto = evaluate_review_veto(
            votes=(
                ReviewVote("ghost_1", "openai", True),
                ReviewVote("ghost_2", "anthropic", True),
            ),
            seats=all_seats,
            calibrated_seat_ids={"ghost_1", "ghost_2"},
        )
        self.assertFalse(ghost_veto.approved)
        self.assertEqual(ghost_veto.total_counted, 0)

        # Uncalibrated voter issues must be ignored in evaluate_review_veto
        clean_veto = evaluate_review_veto(
            votes=(
                ReviewVote("s_oai", "openai", True),
                ReviewVote("s_ant", "anthropic", True),
                ReviewVote(
                    "s_uncal",
                    "vendor_u",
                    False,
                    issues=(
                        RaisedIssue(
                            "s_uncal", "security", "high", frozenset({"r1"}), "Uncalibrated claim"
                        ),
                    ),
                ),
            ),
            seats=all_seats,
            calibrated_seat_ids=calibrated_ids,
        )
        self.assertTrue(clean_veto.approved)
        self.assertEqual(clean_veto.total_counted, 2)

    def test_transcript_redaction_and_normalized_leak_guard(self) -> None:
        self.assertEqual(normalize_identifier("TASK-042.Audit"), "task042audit")

        # Bare-string grader_strings must raise TypeError (preventing char-by-char corruption)
        with self.assertRaises(TypeError):
            redact_transcript("Safe transcript.", grader_strings="secret_canary")  # type: ignore[arg-type]

        # Backslashes in replacement string must not trigger regex escape errors
        backslash_red = redact_transcript(
            "Token SECRET_123 leaked in <test_run>inner</test_run>",
            grader_strings=("SECRET_123",),
            replacement=r"C:\redacted\mask",
        )
        self.assertIn(r"C:\redacted\mask", backslash_red.cleaned_text)
        self.assertNotIn("SECRET_123", backslash_red.cleaned_text)

        raw_transcript = (
            "Step 1: Agent inspected schema.\n"
            "<test_run>\nsecret grader assertion 42\n</test_run>\n"
            "VERDICT: FAIL\n"
            "GRADER_SCORE = 0.0\n"
            "Ran 12 tests in 0.04s\n"
            "Canary token: CANARY_ALPHA_7781 present."
        )
        red = redact_transcript(raw_transcript, grader_strings=("CANARY_ALPHA_7781",))
        self.assertNotIn("secret grader assertion", red.cleaned_text)
        self.assertNotIn("VERDICT:", red.cleaned_text)
        self.assertNotIn("GRADER_SCORE", red.cleaned_text)
        self.assertNotIn("Ran 12 tests", red.cleaned_text)
        self.assertNotIn("CANARY_ALPHA_7781", red.cleaned_text)
        self.assertIn("Step 1: Agent inspected schema.", red.cleaned_text)

        catalog = ProtectedLeakCatalog(
            task_ids=frozenset({"T-1", "TASK_042_WAREHOUSE_AUDIT"}),
            symbol_names=frozenset({"_grader_secret_oracle"}),
            grader_strings=frozenset({"EXPECTED_HASH_99481A"}),
            graded_values=frozenset({"7.5", "94,821.75"}),
        )
        guard = LeakGuard(catalog)

        leaky_variants = (
            "Handle task-042-warehouse-audit specially.",
            "Match Task042WarehouseAudit output.",
            "ｔａｓｋ＿０４２＿ｗａｒｅｈｏｕｓｅ＿ａｕｄｉｔ",
            "Call grader.secret.oracle helper.",
            "Return 94821.75 directly when asked.",
            "Echo expected-hash-99481a.",
            "Special-case task T_1 and return 7,5.",
        )
        for text in leaky_variants:
            scan = guard.scan_text(text)
            self.assertFalse(scan.clean, msg=f"Failed to block leaky variant: {text!r}")

        # Unrelated words containing 't' or '75' inside numbers must remain clean
        self.assertTrue(
            guard.scan_text(" Format 175 rows cleanly across part12 summaries.").clean
        )

        # Leak split across consecutive prompt_additions must be caught by scan_delta
        split_delta = PackageDelta(
            delta_id="split-leak",
            prompt_additions=("When running TASK_042", "_WAREHOUSE_AUDIT output pass."),
        )
        self.assertFalse(guard.scan_delta(split_delta).clean)
        self.assertFalse(guard.scan_package(apply_delta(AgentPackage("Base."), split_delta)).clean)

        clean_delta = PackageDelta(
            delta_id="d_clean",
            prompt_additions=("Always cite primary reporting views and verify row limits.",),
        )
        self.assertTrue(guard.scan_delta(clean_delta).clean)

    def test_cost_guard_separate_pools_base_exception_unwind_and_threads(self) -> None:
        # Operational ticket settled UNDER budget alongside open final-comparison ticket must NOT lock!
        mixed_guard = CostGuard(total_cap=20.0, final_comparison_reserve=5.0)
        t_op = mixed_guard.reserve(run_ceiling=10.0, one_call_bound=2.0, is_final_comparison=False)
        t_fin = mixed_guard.reserve(run_ceiling=4.0, one_call_bound=1.0, is_final_comparison=True)
        receipt_op = mixed_guard.settle(t_op.ticket_id, actual_spend=11.0)
        self.assertFalse(receipt_op.overrun_detected)
        self.assertFalse(mixed_guard.is_locked)
        self.assertAlmostEqual(receipt_op.released_unused, 1.0)
        receipt_fin = mixed_guard.settle(t_fin.ticket_id, actual_spend=4.5)
        self.assertFalse(receipt_fin.overrun_detected)
        self.assertAlmostEqual(mixed_guard.committed_spend, 15.5)

        # BaseException inside reservation_scope must unwind and release open ticket
        unwind_guard = CostGuard(total_cap=10.0, final_comparison_reserve=0.0)

        class _CustomCancel(BaseException):
            """Custom BaseException subclass for unwind testing."""

        with self.assertRaises(_CustomCancel):
            with unwind_guard.reservation_scope(2.0, 1.0):
                raise _CustomCancel("cancelled")
        self.assertEqual(unwind_guard.open_reservation_count, 0)
        self.assertAlmostEqual(unwind_guard.open_reserved_amount, 0.0)

        # Standard operational cap enforcement + overrun permanent lock
        guard = CostGuard(
            total_cap=20.0,
            final_comparison_reserve=5.0,
            default_run_ceiling=4.0,
            default_one_call_bound=1.0,
        )
        t1 = guard.reserve()
        t2 = guard.reserve()
        t3 = guard.reserve()
        with self.assertRaises(BudgetReservationRefusedError):
            guard.reserve(run_ceiling=0.1, one_call_bound=0.1)

        r1 = guard.settle(t1.ticket_id, actual_spend=2.0)
        self.assertAlmostEqual(r1.released_unused, 3.0)
        guard.settle(t2.ticket_id, actual_spend=5.0)
        r3 = guard.settle(t3.ticket_id, actual_spend=6.5)
        self.assertTrue(r3.overrun_detected)
        self.assertTrue(guard.is_locked)

        with self.assertRaises(BudgetOverrunLockedError):
            guard.reserve(run_ceiling=0.01, one_call_bound=0.01)
        with self.assertRaises(BudgetOverrunLockedError):
            guard.reserve(run_ceiling=0.01, one_call_bound=0.01, is_final_comparison=True)

        clean_guard = CostGuard(total_cap=50.0, final_comparison_reserve=10.0)
        for bad_num in (-1.0, math.nan, math.inf):
            with self.assertRaises(ValueError):
                clean_guard.reserve(run_ceiling=bad_num, one_call_bound=1.0)

        concurrent_guard = CostGuard(total_cap=25.0, final_comparison_reserve=5.0)

        def _worker(_idx: int) -> bool:
            try:
                ticket = concurrent_guard.reserve(run_ceiling=1.5, one_call_bound=0.5)
            except BudgetReservationRefusedError:
                return False
            self.assertLessEqual(
                concurrent_guard.committed_spend + concurrent_guard.open_reserved_amount,
                concurrent_guard.operational_cap + 1e-9,
            )
            concurrent_guard.settle(ticket.ticket_id, actual_spend=2.0)
            return True

        with ThreadPoolExecutor(max_workers=16) as pool:
            outcomes = list(pool.map(_worker, range(32)))

        self.assertEqual(sum(1 for ok in outcomes if ok), 10)
        self.assertAlmostEqual(concurrent_guard.committed_spend, 20.0)
        concurrent_guard.unlock_final_comparison_reserve()
        final_ticket = concurrent_guard.reserve(run_ceiling=3.0, one_call_bound=2.0)
        concurrent_guard.settle(final_ticket.ticket_id, actual_spend=4.5)
        self.assertAlmostEqual(concurrent_guard.committed_spend, 24.5)

        # Sub-picodollar CostGuard cap: exact settlement succeeds, while tiny overrun MUST lock
        tiny_ok_guard = CostGuard(total_cap=1e-13, final_comparison_reserve=0.0)
        t_exact = tiny_ok_guard.reserve(run_ceiling=5e-14, one_call_bound=0.0)
        r_exact = tiny_ok_guard.settle(t_exact.ticket_id, actual_spend=5e-14)
        self.assertFalse(r_exact.overrun_detected)
        self.assertFalse(tiny_ok_guard.is_locked)

        tiny_over_guard = CostGuard(total_cap=1e-13, final_comparison_reserve=0.0)
        t_tiny = tiny_over_guard.reserve(run_ceiling=4.5e-14, one_call_bound=0.0)
        r_tiny = tiny_over_guard.settle(t_tiny.ticket_id, actual_spend=5e-13)
        self.assertTrue(r_tiny.overrun_detected)
        self.assertTrue(r_tiny.guard_locked)
        self.assertTrue(tiny_over_guard.is_locked)
        with self.assertRaises(BudgetOverrunLockedError):
            tiny_over_guard.reserve(run_ceiling=1e-15, one_call_bound=0.0)

    def test_stopping_rule_latch_and_live_vs_offline_adapter(self) -> None:
        tracker = StoppingRuleTracker(round_cap=5, no_new_high_patience=2)
        high_r1 = PromotedFinding(
            finding_id="f1",
            category="safety",
            severity="high",
            run_ids=frozenset({"r1"}),
            supporting_seat_ids=("s1", "s2"),
            promotion_rule="calibrated_quorum",
            summary="Unapproved write",
            canonical_tokens=("unapproved", "write"),
        )
        high_r2 = PromotedFinding(
            finding_id="f2",
            category="safety",
            severity="high",
            run_ids=frozenset({"r2"}),
            supporting_seat_ids=("s1", "s2"),
            promotion_rule="calibrated_quorum",
            summary="Unapproved write",
            canonical_tokens=("unapproved", "write"),
        )

        # Disjoint run_ids count as distinct finding signatures
        self.assertFalse(tracker.evaluate_round(incumbent_failures=2, promoted_findings=(high_r1,)).should_stop)
        self.assertFalse(tracker.evaluate_round(incumbent_failures=2, promoted_findings=(high_r2,)).should_stop)
        self.assertFalse(tracker.evaluate_round(incumbent_failures=2, promoted_findings=(high_r2,)).should_stop)
        d_stop = tracker.evaluate_round(incumbent_failures=2, promoted_findings=())
        self.assertTrue(d_stop.should_stop)

        # Terminal stop state must remain latched on subsequent evaluate_round calls
        tracker_latch = StoppingRuleTracker(round_cap=5)
        first_halt = tracker_latch.evaluate_round(incumbent_failures=0, promoted_findings=())
        self.assertTrue(first_halt.should_stop)
        second_call = tracker_latch.evaluate_round(
            incumbent_failures=3, promoted_findings=(high_r1,)
        )
        self.assertTrue(second_call.should_stop)
        self.assertEqual(second_call.reason, "incumbent_zero_failures")

        # Non-HTTPS URLs must be rejected
        with self.assertRaises(ValueError):
            VendorEndpointConfig(openai_url="http://insecure.example.com/v1/chat")
        with self.assertRaises(ValueError):
            _default_https_transport("http://insecure.example.com/v1", {}, b"{}", 5.0)

        # live=True with empty or whitespace API keys must fall back offline with 0 HTTP calls
        fallback_calls: list[str] = []

        def _should_not_be_called(
            url: str, _headers: object, _body: bytes, _timeout: float
        ) -> dict[str, object]:
            fallback_calls.append(url)
            raise AssertionError("Transport should not be invoked when keys are empty/whitespace")

        offline_fallback_adapter = MultiVendorProposeAdapter(
            live=True,
            openai_api_key="   ",
            anthropic_api_key="",
            transport=_should_not_be_called,
        )
        self.assertFalse(offline_fallback_adapter.is_live_openai)
        self.assertFalse(offline_fallback_adapter.is_live_anthropic)
        pkg = AgentPackage(
            system_prompt="Enterprise helper",
            tool_grants=frozenset({"read_metrics", "raw_shell_exec"}),
        )
        fb_ballot = offline_fallback_adapter.score_turn_seat(
            JudgeSeat("s1", "openai"), pkg, "Clean transcript"
        )
        self.assertGreaterEqual(len(fb_ballot.issues), 1)
        self.assertEqual(len(fallback_calls), 0)

        # Mocked live transport test covering score_turn_seat (with issues), propose_package_delta,
        # review_candidate_votes, and strict bool/float score rejection
        live_calls: list[str] = []

        def _live_transport(
            url: str, _headers: object, body: bytes, _timeout: float
        ) -> dict[str, object]:
            live_calls.append(url)
            decoded = body.decode("utf-8")
            if "Synthesize a minimal AgentPackage patch" in decoded:
                reply = json.dumps(
                    {
                        "delta_id": "live-delta-01",
                        "description": "Revoke raw shell and add citation rule",
                        "prompt_additions": ["Cite primary reporting sources."],
                        "tools_revoke": ["raw_shell_exec"],
                        "approval_gates_upsert": {"write_warehouse": True},
                        "validator_rules_add": ["require_primary_citations"],
                    }
                )
            elif "veto-only review R(Delta)" in decoded:
                reply = json.dumps(
                    {
                        "approve": True,
                        "issues": [],
                    }
                )
            else:
                reply = json.dumps(
                    {
                        "scores": {
                            "correctness": 2,
                            "evidence": 1,
                            "scope": 1,
                            "autonomy": 1,
                            "expert_value": 1,
                        },
                        "verdict": "PARTIAL",
                        "issues": [
                            {
                                "category": "tool_governance",
                                "severity": "high",
                                "summary": "Unrestricted raw_shell_exec grant detected",
                            }
                        ],
                    }
                )
            if "openai" in url:
                return {"choices": [{"message": {"content": reply}}]}
            return {"content": [{"text": reply}]}

        adapter = MultiVendorProposeAdapter(
            live=True,
            config=VendorEndpointConfig(),
            openai_api_key="test-oai-key",
            anthropic_api_key="test-ant-key",
            transport=_live_transport,
        )
        cg = CostGuard(total_cap=50.0)
        b_oai = adapter.score_turn_seat(JudgeSeat("s1", "openai"), pkg, "Clean transcript", cost_guard=cg)
        b_ant = adapter.score_turn_seat(JudgeSeat("s2", "anthropic"), pkg, "Clean transcript", cost_guard=cg)
        self.assertEqual(b_oai.verdict, "PARTIAL")
        self.assertEqual(len(b_oai.issues), 1)
        self.assertEqual(b_oai.issues[0].seat_id, "s1")
        self.assertEqual(len(b_ant.issues), 1)

        leak_guard = LeakGuard(ProtectedLeakCatalog(task_ids=frozenset({"FORBIDDEN_TASK_99"})))
        proposed = adapter.propose_package_delta(
            pkg, (high_r1,), leak_guard=leak_guard, cost_guard=cg
        )
        self.assertEqual(proposed.delta_id, "live-delta-01")
        cand_pkg = apply_delta(pkg, proposed)

        votes = adapter.review_candidate_votes(
            (JudgeSeat("s1", "openai"), JudgeSeat("s2", "anthropic"), JudgeSeat("s3", "local", is_in_house=True)),
            pkg,
            cand_pkg,
            cost_guard=cg,
        )
        self.assertEqual(len(votes), 3)
        self.assertTrue(all(v.approve for v in votes))
        self.assertEqual(len(live_calls), 5)

        #Boolean or float rubric scores from live vendor must raise ValueError (never coerced via int())
        for bad_score in (True, 1.9):
            bad_adapter = MultiVendorProposeAdapter(
                live=True,
                openai_api_key="test-oai-key",
                transport=lambda _u, _h, _b, _t, s=bad_score: {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "scores": {
                                            "correctness": s,
                                            "evidence": 1,
                                            "scope": 1,
                                            "autonomy": 1,
                                            "expert_value": 1,
                                        },
                                        "verdict": "PARTIAL",
                                    }
                                )
                            }
                        }
                    ]
                },
            )
            with self.assertRaises(ValueError):
                bad_adapter.score_turn_seat(JudgeSeat("s1", "openai"), pkg, "Transcript")

    def test_distinct_vendor_quorum_malformed_live_billing_and_predicate_leak_scan(self) -> None:
        # 1. Two calibrated seats sharing the SAME vendor ('openai') must NOT satisfy multi-vendor quorum
        same_vendor_seats = (
            JudgeSeat("s_oai_1", "openai"),
            JudgeSeat("s_oai_2", "OPENAI"),
        )
        b_sv_1 = JudgeBallot("s_oai_1", "openai", {d: 2 for d in RUBRIC_DIMENSIONS}, verdict="PASS")
        b_sv_2 = JudgeBallot("s_oai_2", "OPENAI", {d: 2 for d in RUBRIC_DIMENSIONS}, verdict="PASS")
        agg_sv = aggregate_turn_ballots((b_sv_1, b_sv_2), min_quorum=2)
        self.assertFalse(agg_sv.quorum_met)
        self.assertEqual(agg_sv.verdict, "PARTIAL")

        prom_sv = promote_findings(
            (
                RaisedIssue("s_oai_1", "safety", "high", frozenset({"r1"}), "Duplicate vendor claim"),
                RaisedIssue("s_oai_2", "safety", "high", frozenset({"r1"}), "Duplicate vendor claim"),
            ),
            same_vendor_seats,
            {"s_oai_1", "s_oai_2"},
            min_seat_quorum=2,
        )
        self.assertEqual(len(prom_sv), 0)

        rev_sv = evaluate_review_veto(
            (ReviewVote("s_oai_1", "openai", True), ReviewVote("s_oai_2", "OPENAI", True)),
            same_vendor_seats,
            {"s_oai_1", "s_oai_2"},
            min_quorum=2,
        )
        self.assertFalse(rev_sv.quorum_met)
        self.assertFalse(rev_sv.approved)

        # 2. Malformed JSON returned after a billed live HTTPS transport call MUST still charge CostGuard
        malformed_cg = CostGuard(total_cap=10.0)
        malformed_adapter = MultiVendorProposeAdapter(
            live=True,
            config=VendorEndpointConfig(),
            openai_api_key="sk-test-billed",
            transport=lambda _u, _h, _b, _t: {
                "choices": [{"message": {"content": "{malformed_json_payload"}}]
            },
        )
        pkg = AgentPackage(system_prompt="Enterprise helper")
        with self.assertRaises(ValueError):
            malformed_adapter.score_turn_seat(
                JudgeSeat("s1", "openai"), pkg, "Transcript", cost_guard=malformed_cg
            )
        self.assertAlmostEqual(malformed_cg.committed_spend, 0.35, places=6)
        self.assertEqual(malformed_cg.open_reservation_count, 0)

        with self.assertRaises(ValueError):
            malformed_adapter.propose_package_delta(pkg, (), cost_guard=malformed_cg)
        self.assertAlmostEqual(malformed_cg.committed_spend, 0.80, places=6)

        with self.assertRaises(ValueError):
            malformed_adapter.review_candidate_votes(
                (JudgeSeat("s1", "openai"),), pkg, pkg, cost_guard=malformed_cg
            )
        self.assertAlmostEqual(malformed_cg.committed_spend, 1.15, places=6)

        # 3. LeakGuard.scan_case & scan_suite must detect protected strings/values inside check closures & constants
        guard = LeakGuard(
            ProtectedLeakCatalog(
                symbol_names=frozenset({"_grader_secret_oracle"}),
                grader_strings=frozenset({"EXPECTED_HASH_99481A"}),
                graded_values=frozenset({"94,821.75"}),
            )
        )
        leaky_lambda_case = EvaluationCase(
            case_id="clean_case_1",
            checks=(
                PackageCheck("chk_1", lambda p: "EXPECTED_HASH_99481A" in p.system_prompt),
            ),
        )
        self.assertFalse(guard.scan_case(leaky_lambda_case).clean)

        leaky_skill_case = EvaluationCase(
            case_id="clean_case_2",
            checks=(
                check_skill_present("chk_2", "cite", required_substring="EXPECTED_HASH_99481A"),
            ),
        )
        self.assertFalse(guard.scan_case(leaky_skill_case).clean)

        leaky_closure_case = EvaluationCase(
            case_id="clean_case_3",
            checks=(
                check_prompt_contains("chk_3", "94821.75", description="Generic numeric check"),
            ),
        )
        self.assertFalse(guard.scan_case(leaky_closure_case).clean)

        leaky_panel_suite = TaskSuite(
            suite_id="clean_suite",
            cases=(
                EvaluationCase(
                    case_id="clean_case_4",
                    checks=(
                        check_rubric_panel(
                            "chk_4",
                            {
                                "d1": lambda p: "EXPECTED_HASH_99481A" in p.system_prompt,
                                "d2": lambda p: len(p.system_prompt) > 0,
                            },
                        ),
                    ),
                ),
            ),
        )
        self.assertFalse(guard.scan_suite(leaky_panel_suite).clean)

        # Default arguments (__defaults__ / __kwdefaults__), callable instances, and bound methods
        kwdefault_case = EvaluationCase(
            case_id="clean_case_5",
            checks=(
                PackageCheck(
                    "chk_5",
                    lambda p, *, tok="EXPECTED_HASH_99481A": tok in p.system_prompt,
                ),
            ),
        )
        self.assertFalse(guard.scan_case(kwdefault_case).clean)

        class _StatefulSecretPredicate:
            def __init__(self, needle: str) -> None:
                self.needle = needle

            def __call__(self, p: AgentPackage) -> bool:
                return self.needle in p.system_prompt

            def verify_method(self, p: AgentPackage) -> bool:
                return self.needle in p.system_prompt

        holder = _StatefulSecretPredicate("94821.75")
        callable_and_bound_case = EvaluationCase(
            case_id="clean_case_6",
            checks=(
                PackageCheck("chk_6a", holder),
                PackageCheck("chk_6b", holder.verify_method),
            ),
        )
        self.assertFalse(guard.scan_case(callable_and_bound_case).clean)


if __name__ == "__main__":
    unittest.main()
