"""Scenario 1 tests: Attainability invariant, hierarchical bootstrap, and exact/MC sign-flip permutation."""

from __future__ import annotations

from fractions import Fraction
import itertools
import math
import unittest

from package_selector.dispose_gate import (
    DisposeGateConfig,
    EvaluationDesign,
    PairedCaseObservation,
    check_attainability,
    hierarchical_bootstrap_ci,
    linear_quantile,
    paired_sign_flip_permutation_test,
)


def _exact_rational_sign_flip_oracle(deltas: list[Fraction]) -> tuple[int, float]:
    non_zero = [d for d in deltas if d != Fraction(0)]
    m = len(non_zero)
    if m == 0:
        return 0, 1.0
    t_obs = sum(non_zero, Fraction(0))
    exceed = 0
    for signs in itertools.product((-1, 1), repeat=m):
        t_perm = sum((Fraction(s) * d for s, d in zip(signs, non_zero)), Fraction(0))
        if t_perm >= t_obs:
            exceed += 1
    return m, exceed / (1 << m)


class TestAttainabilityAndPermutation(unittest.TestCase):
    """Test general p_min = 2^(-m_max) < alpha attainability and sign-flip permutation boundaries."""

    def test_attainability_m5_m6_alpha_boundaries(self) -> None:
        # m_max = 5 gives 2^-5 = 0.03125 >= 0.025 -> must halt at alpha = 0.025
        res_m5_strict = check_attainability(0.025, m_max=5)
        self.assertFalse(res_m5_strict.attainable)
        self.assertFalse(res_m5_strict.permutation_attainable)
        self.assertAlmostEqual(res_m5_strict.p_min, 0.03125, places=10)
        self.assertEqual(res_m5_strict.min_required_m, 6)
        self.assertIsNotNone(res_m5_strict.halt_reason)

        # m_max = 5 gives 0.03125 < 0.05 -> must pass at alpha = 0.05
        res_m5_relaxed = check_attainability(0.05, m_max=5)
        self.assertTrue(res_m5_relaxed.attainable)
        self.assertTrue(res_m5_relaxed.permutation_attainable)
        self.assertTrue(res_m5_relaxed.bootstrap_feasible)
        self.assertAlmostEqual(res_m5_relaxed.p_min, 0.03125, places=10)
        self.assertEqual(res_m5_relaxed.min_required_m, 5)
        self.assertIsNone(res_m5_relaxed.halt_reason)

        # m_max = 6 gives 2^-6 = 0.015625 < 0.025 -> must pass at alpha = 0.025
        res_m6_strict = check_attainability(0.025, m_max=6)
        self.assertTrue(res_m6_strict.attainable)
        self.assertAlmostEqual(res_m6_strict.p_min, 0.015625, places=10)
        self.assertEqual(res_m6_strict.min_required_m, 6)

    def test_attainability_arbitrary_alpha_and_cluster_design(self) -> None:
        # Exact power-of-two alpha = 2^-5 = 0.03125 requires strict p_min < alpha -> m_max >= 6
        res_exact_pow2 = check_attainability(0.03125, m_max=5)
        self.assertFalse(res_exact_pow2.attainable)
        self.assertEqual(res_exact_pow2.min_required_m, 6)

        # alpha = 0.001 requires 2^-10 = 0.0009765625 < 0.001 (m_max >= 10)
        self.assertFalse(check_attainability(0.001, m_max=9).attainable)
        self.assertTrue(check_attainability(0.001, m_max=10).attainable)

        # Pair-level vs cluster-aware design with 4 clusters, 8 cases, 16 paired runs
        pair_design = EvaluationDesign(
            n_clusters=4, n_cases=8, total_paired_runs=16, cluster_aware_permutation=False
        )
        cluster_design = EvaluationDesign(
            n_clusters=4, n_cases=8, total_paired_runs=16, cluster_aware_permutation=True
        )
        self.assertTrue(check_attainability(0.025, design=pair_design).attainable)
        self.assertFalse(check_attainability(0.025, design=cluster_design).attainable)
        self.assertEqual(cluster_design.m_max, 4)

    def test_design_hierarchy_invariants_and_single_case_bootstrap_infeasibility(self) -> None:
        # Empty (0, 0, 0) design constructs cleanly and evaluates unattainable & bootstrap infeasible
        empty_design = EvaluationDesign(0, 0, 0, cluster_aware_permutation=False)
        att_empty = check_attainability(0.05, design=empty_design)
        self.assertFalse(att_empty.attainable)
        self.assertFalse(att_empty.bootstrap_feasible)
        self.assertEqual(att_empty.p_min, 1.0)

        # Impossible hierarchies (n_clusters > n_cases, partial zeros, runs < cases) must fail
        for bad_triple in ((6, 0, 0), (6, 1, 1), (0, 2, 2), (3, 2, 6), (2, 4, 3)):
            with self.assertRaises(ValueError):
                EvaluationDesign(*bad_triple)

        # 1-cluster, 1-case design with 6 repetitions lacks multi-case hierarchy -> bootstrap_feasible=False
        single_case_design = EvaluationDesign(
            n_clusters=1, n_cases=1, total_paired_runs=6, cluster_aware_permutation=False
        )
        att_one_case = check_attainability(0.025, design=single_case_design)
        self.assertFalse(att_one_case.bootstrap_feasible)
        self.assertFalse(att_one_case.attainable)

        # 1-cluster, 6-case design is bootstrap-feasible for pair-level but infeasible for cluster_aware
        one_cluster_six_cases = EvaluationDesign(
            n_clusters=1, n_cases=6, total_paired_runs=6, cluster_aware_permutation=False
        )
        self.assertTrue(check_attainability(0.025, design=one_cluster_six_cases).attainable)
        one_cluster_aware = EvaluationDesign(
            n_clusters=1, n_cases=6, total_paired_runs=6, cluster_aware_permutation=True
        )
        self.assertFalse(check_attainability(0.025, design=one_cluster_aware).bootstrap_feasible)

    def test_attainability_degenerate_and_invalid_inputs(self) -> None:
        res_m0 = check_attainability(0.05, m_max=0)
        self.assertFalse(res_m0.attainable)
        self.assertEqual(res_m0.p_min, 1.0)

        res_low_boot = check_attainability(0.05, m_max=6, bootstrap_replicates=10)
        self.assertFalse(res_low_boot.attainable)
        self.assertFalse(res_low_boot.bootstrap_feasible)

        for bad_alpha in (0.0, 1.0, -0.1, 1.5, math.nan, math.inf):
            with self.assertRaises(ValueError):
                check_attainability(bad_alpha, m_max=6)
        with self.assertRaises(TypeError):
            check_attainability(True, m_max=6)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            check_attainability(0.025, m_max=-1)
        with self.assertRaises(ValueError):
            check_attainability(0.025)

    def test_exact_permutation_zero_tie_exclusion_and_m16_boundary(self) -> None:
        # 10 cases total, 5 are exact zero-delta ties, 5 are +0.2 -> effective m = 5 -> p = 0.03125
        obs_with_ties: list[PairedCaseObservation] = []
        for idx in range(5):
            obs_with_ties.append(
                PairedCaseObservation(
                    case_id=f"pos_{idx}",
                    cluster_id=f"c_{idx}",
                    incumbent_runs=(0.4,),
                    candidate_runs=(0.6,),
                )
            )
        for idx in range(5):
            obs_with_ties.append(
                PairedCaseObservation(
                    case_id=f"tie_{idx}",
                    cluster_id=f"c_tie_{idx}",
                    incumbent_runs=(0.7,),
                    candidate_runs=(0.7,),
                )
            )
        perm_5 = paired_sign_flip_permutation_test(obs_with_ties, alpha=0.025)
        self.assertEqual(perm_5.total_units, 10)
        self.assertEqual(perm_5.non_zero_m, 5)
        self.assertEqual(perm_5.zero_ties_excluded, 5)
        self.assertEqual(perm_5.method, "exact_enumeration")
        self.assertEqual(perm_5.enumerated_or_sampled, 32)
        self.assertAlmostEqual(perm_5.p_value, 0.03125, places=12)
        self.assertFalse(perm_5.passed)

        # m = 16 exact enumeration boundary: 16 positive pairs -> 1 / 65536
        obs_16 = [
            PairedCaseObservation(
                case_id=f"case_{idx:02d}",
                cluster_id=f"cl_{idx % 4}",
                incumbent_runs=(0.2, 0.3),
                candidate_runs=(0.7, 0.8),
            )
            for idx in range(8)
        ]
        perm_16 = paired_sign_flip_permutation_test(obs_16, alpha=0.025, exact_max_m=16)
        self.assertEqual(perm_16.non_zero_m, 16)
        self.assertEqual(perm_16.method, "exact_enumeration")
        self.assertEqual(perm_16.enumerated_or_sampled, 65536)
        self.assertAlmostEqual(perm_16.p_value, 1.0 / 65536.0, places=12)
        self.assertTrue(perm_16.passed)

    def test_small_nonzero_deltas_and_reordered_cluster_ties_match_rational_oracle(self) -> None:
        # 6 strictly positive pairs of +1e-14 must match exact rational oracle p = 1/64 = 0.015625
        small_obs = [
            PairedCaseObservation(f"sm_{idx}", (0.5,), (0.5 + 1e-14,), f"cl_{idx}")
            for idx in range(6)
        ]
        small_fracs = [
            Fraction(o.candidate_runs[0]) - Fraction(o.incumbent_runs[0]) for o in small_obs
        ]
        orc_m, orc_p = _exact_rational_sign_flip_oracle(small_fracs)
        perm_small = paired_sign_flip_permutation_test(small_obs, alpha=0.025)
        self.assertEqual(perm_small.non_zero_m, orc_m)
        self.assertAlmostEqual(perm_small.p_value, orc_p, places=12)
        self.assertEqual(perm_small.exceed_or_equal_count, 1)
        self.assertTrue(perm_small.passed)

        # 17 strictly positive pairs of +1e-15 in MC branch must achieve conservative p ~ 1/2001 < 0.025
        mc_small_obs = [
            PairedCaseObservation(f"mc_sm_{idx}", (0.5,), (0.5 + 1e-15,), f"cl_{idx}")
            for idx in range(17)
        ]
        perm_mc_small = paired_sign_flip_permutation_test(
            mc_small_obs, alpha=0.025, exact_max_m=16, mc_permutations=2000, seed=42
        )
        self.assertEqual(perm_mc_small.non_zero_m, 17)
        self.assertLess(perm_mc_small.p_value, 0.005)
        self.assertTrue(perm_mc_small.passed)

        # Reordered identical run multisets (0.3, 0.2, 0.1) vs (0.1, 0.2, 0.3) in cluster_aware mode
        # must cancel exactly to zero delta ties without IEEE-754 addition-order artifacts
        reordered_ties = [
            PairedCaseObservation(f"tie_{idx}", (0.3, 0.2, 0.1), (0.1, 0.2, 0.3), f"cl_{idx}")
            for idx in range(6)
        ]
        perm_cl_ties = paired_sign_flip_permutation_test(reordered_ties, cluster_aware=True)
        self.assertEqual(perm_cl_ties.non_zero_m, 0)
        self.assertEqual(perm_cl_ties.zero_ties_excluded, 6)
        self.assertEqual(perm_cl_ties.p_value, 1.0)
        self.assertFalse(perm_cl_ties.passed)

        # Mixed-magnitude strictly positive deltas (+1.0 alongside +1e-13/+1e-16 pairs):
        # exact integer sign-flip must never let large pairs mask small positive pairs
        mixed_exact_obs = [
            PairedCaseObservation("big_0", (0.0,), (1.0,), "cl_0"),
            *[
                PairedCaseObservation(f"tiny_{idx}", (0.5,), (0.5 + 1e-13,), f"cl_{idx}")
                for idx in range(1, 6)
            ],
        ]
        mixed_fracs = [
            Fraction(o.candidate_runs[0]) - Fraction(o.incumbent_runs[0]) for o in mixed_exact_obs
        ]
        orc_mix_m, orc_mix_p = _exact_rational_sign_flip_oracle(mixed_fracs)
        perm_mixed = paired_sign_flip_permutation_test(mixed_exact_obs, alpha=0.025)
        self.assertEqual(perm_mixed.non_zero_m, orc_mix_m)
        self.assertEqual(perm_mixed.exceed_or_equal_count, 1)
        self.assertAlmostEqual(perm_mixed.p_value, orc_mix_p, places=12)
        self.assertTrue(perm_mixed.passed)

        # Mixed-magnitude Monte Carlo (+1.0 alongside sixteen +1e-14 pairs -> m=17 > 16)
        mixed_mc_obs = [
            PairedCaseObservation("big_0", (0.0,), (1.0,), "cl_0"),
            *[
                PairedCaseObservation(f"tiny_mc_{idx}", (0.5,), (0.5 + 1e-14,), f"cl_{idx}")
                for idx in range(1, 17)
            ],
        ]
        perm_mixed_mc = paired_sign_flip_permutation_test(
            mixed_mc_obs, alpha=0.025, exact_max_m=16, mc_permutations=2000, seed=42
        )
        self.assertEqual(perm_mixed_mc.non_zero_m, 17)
        self.assertLess(perm_mixed_mc.p_value, 0.005)
        self.assertTrue(perm_mixed_mc.passed)

    def test_monte_carlo_permutation_m17_conservative_estimator(self) -> None:
        obs_17 = [
            PairedCaseObservation(
                case_id=f"case_{idx:02d}",
                cluster_id=f"cl_{idx % 4}",
                incumbent_runs=(0.2,),
                candidate_runs=(0.9,),
            )
            for idx in range(17)
        ]
        perm_17_a = paired_sign_flip_permutation_test(
            obs_17, alpha=0.025, exact_max_m=16, mc_permutations=5000, seed=777
        )
        perm_17_b = paired_sign_flip_permutation_test(
            obs_17, alpha=0.025, exact_max_m=16, mc_permutations=5000, seed=777
        )
        self.assertEqual(perm_17_a.non_zero_m, 17)
        self.assertEqual(perm_17_a.method, "monte_carlo_conservative")
        self.assertEqual(perm_17_a.p_value, perm_17_b.p_value)
        self.assertGreaterEqual(perm_17_a.p_value, 1.0 / 5001.0)
        self.assertTrue(perm_17_a.passed)

    def test_all_zero_ties_and_float_tie_symmetry(self) -> None:
        obs_ties = [
            PairedCaseObservation(
                case_id=f"same_{i}",
                cluster_id="c1",
                incumbent_runs=(0.5, 0.5),
                candidate_runs=(0.5, 0.5),
            )
            for i in range(4)
        ]
        perm_zero = paired_sign_flip_permutation_test(obs_ties)
        self.assertEqual(perm_zero.non_zero_m, 0)
        self.assertEqual(perm_zero.p_value, 1.0)
        self.assertFalse(perm_zero.passed)

        obs_float = [
            PairedCaseObservation("f1", (0.2,), (0.1,), "c1"),
            PairedCaseObservation("f2", (0.4,), (0.2,), "c2"),
            PairedCaseObservation("f3", (0.1,), (0.4,), "c3"),
        ]
        perm_float = paired_sign_flip_permutation_test(obs_float)
        self.assertEqual(perm_float.exceed_or_equal_count, 5)
        self.assertAlmostEqual(perm_float.p_value, 5.0 / 8.0, places=12)

    def test_hierarchical_bootstrap_determinism_and_bounds(self) -> None:
        obs_pos = [
            PairedCaseObservation(
                case_id=f"c_{g}_{i}",
                cluster_id=f"cluster_{g}",
                incumbent_runs=(0.30, 0.35, 0.32),
                candidate_runs=(0.75, 0.80, 0.78),
            )
            for g in range(4)
            for i in range(2)
        ]
        b1 = hierarchical_bootstrap_ci(obs_pos, replicates=2000, seed=42)
        b2 = hierarchical_bootstrap_ci(obs_pos, replicates=2000, seed=42)
        self.assertEqual(b1, b2)
        self.assertEqual(b1.replicates, 2000)
        self.assertTrue(b1.passed)
        self.assertGreater(b1.one_sided_95_lower_bound, 0.35)
        self.assertLessEqual(b1.two_sided_95_ci[0], b1.one_sided_95_lower_bound)
        self.assertGreaterEqual(b1.two_sided_95_ci[1], b1.observed_cluster_mean_delta)

    def test_validation_rejects_nan_inf_out_of_domain_and_duplicate_cases(self) -> None:
        with self.assertRaises(ValueError):
            PairedCaseObservation("bad_nan", (math.nan,), (0.5,))
        with self.assertRaises(ValueError):
            PairedCaseObservation("bad_inf", (0.5,), (math.inf,))
        with self.assertRaises(ValueError):
            PairedCaseObservation("bad_neg", (-0.01,), (0.5,))
        with self.assertRaises(ValueError):
            PairedCaseObservation("bad_big", (0.5,), (1e9,))
        with self.assertRaises(TypeError):
            PairedCaseObservation("bad_bool", (True,), (0.5,))  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            PairedCaseObservation("mismatched_reps", (0.5, 0.6), (0.5,))
        with self.assertRaises(ValueError):
            DisposeGateConfig(bootstrap_replicates=5)
        with self.assertRaises(ValueError):
            linear_quantile([], 0.5)

        dup = PairedCaseObservation("dup_id", (0.2,), (0.8,))
        with self.assertRaises(ValueError):
            hierarchical_bootstrap_ci((dup, dup))


if __name__ == "__main__":
    unittest.main()
