"""Scenario 4 & CLI determinism tests: False-win resampling benchmark, RRSI collapse, and PYTHONHASHSEED."""

from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import unittest

from package_selector.cli import build_parser, main, run_end_to_end_demo
from package_selector.dispose_gate import DisposeGateConfig
from package_selector.models import TaskSuite, build_reference_domain_bundle
from package_selector.resampling_bench import (
    compute_adapted_rrsi_tolerance,
    demonstrate_rrsi_flaws,
    generate_noisy_base_arm_pool,
    run_false_win_benchmark,
    run_gate_verification_suite,
    run_sham_harm_self_check,
)


class TestResamplingBenchAndCLI(unittest.TestCase):
    """Verify Best-of-k & Split-half false-win benchmark, RRSI collapse, and CLI determinism."""

    def test_gate_verification_self_check_suite(self) -> None:
        suite = run_gate_verification_suite()
        self.assertTrue(suite.all_passed)
        self.assertGreaterEqual(len(suite.outcomes), 8)
        for item in suite.outcomes:
            self.assertTrue(item.passed, msg=f"Self-check failed: {item.check_name}: {item.summary}")

    def test_sham_harm_self_check_never_passes_vacuously_when_unattainable(self) -> None:
        bundle = build_reference_domain_bundle()
        # Construct an underpowered m_max = 5 suite (2^-5 = 0.03125 >= 0.025)
        small_cases = tuple(
            type(c)(
                case_id=c.case_id,
                cluster_id=c.cluster_id,
                checks=c.checks,
                pass_threshold=c.pass_threshold,
                repetitions=1,
            )
            for c in bundle.paired_eval_suite.cases[:5]
        )
        underpowered_suite = TaskSuite(suite_id="underpowered-m5", cases=small_cases)
        cfg = DisposeGateConfig(alpha=0.025, bootstrap_replicates=100, seed=42)

        for label, delta in (
            ("harmful", bundle.harmful_delta),
            ("beneficial", bundle.beneficial_delta),
        ):
            outcome, res = run_sham_harm_self_check(
                bundle.incumbent,
                delta,
                underpowered_suite,
                bundle.negative_control_suite,
                config=cfg,
            )
            self.assertTrue(res.halted_unattainable, msg=f"Expected halt for {label} delta")
            self.assertFalse(
                outcome.passed,
                msg=f"run_sham_harm_self_check must not vacuously pass on unattainable suite ({label})",
            )
            self.assertEqual(len(res.controls.outcomes), 0)

        # Also verify generator k_values is materialized and never silently dropped
        gen_report = run_false_win_benchmark(
            trials=10,
            k_values=(k for k in (1, 2)),
            repetitions_per_arm=2,
            bootstrap_replicates=20,
            seed=99,
        )
        self.assertIn("best_of_1", gen_report.regimes)
        self.assertIn("best_of_2", gen_report.regimes)

    def test_rrsi_zero_tolerance_collapse_control_blindness_and_input_validation(self) -> None:
        identical_runs = {f"c_{i}": (0.8, 0.8, 0.8, 0.8) for i in range(5)}
        tol = compute_adapted_rrsi_tolerance(identical_runs, n_splits=2000, seed=55)
        self.assertEqual(tol.tolerance, 0.0)
        self.assertTrue(tol.collapsed_to_zero)

        # Reject NaN, Inf, and booleans in RRSI inputs
        with self.assertRaises(ValueError):
            compute_adapted_rrsi_tolerance({"c1": (math.nan, 0.5, 0.5, 0.5)}, n_splits=20)
        with self.assertRaises(ValueError):
            compute_adapted_rrsi_tolerance({"c1": (math.inf, 0.5, 0.5, 0.5)}, n_splits=20)
        with self.assertRaises(TypeError):
            compute_adapted_rrsi_tolerance({"c1": (True, False, True, False)}, n_splits=20)  # type: ignore[dict-item]

        flaw = demonstrate_rrsi_flaws()
        self.assertTrue(flaw.collapsed_to_zero)
        self.assertTrue(flaw.rrsi_falsely_accepted_tiny_noise)
        self.assertTrue(flaw.onus_rejected_tiny_noise)
        self.assertTrue(flaw.rrsi_falsely_accepted_control_regression)
        self.assertTrue(flaw.onus_rejected_control_regression)

    def test_default_best_of_k_and_split_half_false_win_benchmark(self) -> None:
        # Exercise public run_false_win_benchmark() with its own default parameters!
        report = run_false_win_benchmark()
        sh = report.regimes["split_half_aa"]
        k1 = report.regimes["best_of_1"]
        k4 = report.regimes["best_of_4"]
        k8 = report.regimes["best_of_8"]

        self.assertGreater(sh.naive_keep_best, 0.25)
        self.assertGreater(k1.naive_keep_best, 0.25)
        self.assertGreater(k4.naive_keep_best, k1.naive_keep_best)
        self.assertGreater(k8.naive_keep_best, 0.70)
        self.assertGreater(k8.adapted_rrsi, 0.70)

        self.assertGreater(k8.ci_only, k1.ci_only)
        self.assertGreater(k8.ci_only, 0.06)

        for regime_name, row in report.regimes.items():
            self.assertLess(
                row.onus_dual_gate,
                0.01,
                msg=f"Expected < 1% false-win rate for onus_dual_gate in {regime_name}, got {row.onus_dual_gate}",
            )

        # Verify dynamic pool sizing for large repetitions_per_arm and clean error on undersized pool
        large_rep_report = run_false_win_benchmark(
            trials=10, repetitions_per_arm=25, bootstrap_replicates=20
        )
        self.assertEqual(large_rep_report.repetitions_per_arm, 25)

        small_pool = generate_noisy_base_arm_pool(pool_repetitions=8, seed=9)
        with self.assertRaises(ValueError):
            run_false_win_benchmark(
                trials=10, repetitions_per_arm=10, bootstrap_replicates=20, pool=small_pool
            )

    def test_cli_subcommands_json_output_and_invalid_flag_exit_codes(self) -> None:
        parser = build_parser()
        self.assertEqual(parser.prog, "package_selector")
        demo_direct = run_end_to_end_demo()
        self.assertTrue(demo_direct["accepted"])

        # 1. demo --json
        buf_demo = io.StringIO()
        with redirect_stdout(buf_demo):
            rc_demo = main(["demo", "--json"])
        self.assertEqual(rc_demo, 0)
        parsed_demo = json.loads(buf_demo.getvalue())
        self.assertTrue(parsed_demo["accepted"])
        self.assertTrue(parsed_demo["v_passed"])
        self.assertTrue(parsed_demo["m_passed"])
        self.assertTrue(parsed_demo["r_passed"])

        # 2. attainability --m-max 5 --alpha 0.025 --enforce --json
        buf_att5 = io.StringIO()
        with redirect_stdout(buf_att5):
            rc_att5 = main(
                ["attainability", "--m-max", "5", "--alpha", "0.025", "--enforce", "--json"]
            )
        self.assertEqual(rc_att5, 2)
        parsed_att5 = json.loads(buf_att5.getvalue())
        self.assertFalse(parsed_att5["attainable"])
        self.assertAlmostEqual(parsed_att5["p_min"], 0.03125, places=8)

        # 3. verify-gate --json
        buf_ver = io.StringIO()
        with redirect_stdout(buf_ver):
            rc_ver = main(["verify-gate", "--json"])
        self.assertEqual(rc_ver, 0)
        parsed_ver = json.loads(buf_ver.getvalue())
        self.assertTrue(parsed_ver["all_passed"])

        # 4. benchmark --trials 40 --bootstrap-replicates 80 --json
        buf_bench = io.StringIO()
        with redirect_stdout(buf_bench):
            rc_bench = main(
                ["benchmark", "--trials", "40", "--bootstrap-replicates", "80", "--json"]
            )
        self.assertEqual(rc_bench, 0)
        parsed_bench = json.loads(buf_bench.getvalue())
        self.assertIn("best_of_8", parsed_bench["regimes"])

        # 5. Out-of-range or NaN numeric flags must exit cleanly with status 2 and zero traceback
        repo_root = Path(__file__).resolve().parent.parent
        invalid_cli_cases = (
            ["attainability", "--m-max", "-1"],
            ["attainability", "--m-max", "6", "--alpha", "1.5"],
            ["attainability", "--m-max", "6", "--alpha", "nan"],
            ["attainability", "--m-max", "6", "--bootstrap-replicates", "0"],
            ["benchmark", "--trials", "2"],
            ["benchmark", "--bootstrap-replicates", "5"],
        )
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONUTF8"] = "1"
        for bad_args in invalid_cli_cases:
            proc = subprocess.run(
                [sys.executable, "-B", "-m", "package_selector", *bad_args],
                cwd=str(repo_root),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 2, msg=f"Expected exit code 2 for {bad_args}")
            self.assertNotIn("Traceback (most recent call last):", proc.stderr)

    def test_pythonhashseed_determinism_across_subprocesses(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        outputs: list[str] = []
        for hash_seed in ("1", "424242"):
            env = dict(os.environ)
            env["PYTHONHASHSEED"] = hash_seed
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            env["PYTHONUTF8"] = "1"
            env["OPENAI_API_KEY"] = ""
            env["ANTHROPIC_API_KEY"] = ""
            proc = subprocess.run(
                [sys.executable, "-B", "-m", "package_selector", "demo", "--json"],
                cwd=str(repo_root),
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            outputs.append(proc.stdout)
        self.assertEqual(outputs[0], outputs[1])


if __name__ == "__main__":
    unittest.main()
