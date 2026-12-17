"""Dispose-gate self-checks, adapted RRSI baseline, and Best-of-k / Split-half false-win benchmark."""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from types import MappingProxyType
from typing import Iterable, Mapping, Sequence

from .dispose_gate import (
    DisposeGateConfig,
    DisposeGateResult,
    NegativeControlObservation,
    PairedCaseObservation,
    evaluate_dispose_gate,
    evaluate_dispose_gate_from_observations,
    evaluate_negative_controls,
    linear_quantile,
)
from .models import (
    AgentPackage,
    EvaluationCase,
    PackageCheck,
    PackageDelta,
    TaskSuite,
    apply_delta,
    build_reference_domain_bundle,
)
from .preregister import verify_fail_to_pass


@dataclass(frozen=True)
class SelfCheckOutcome:
    """Single self-check verification result on the acceptance pipeline."""

    check_name: str
    passed: bool
    summary: str


@dataclass(frozen=True)
class GateVerificationSuiteResult:
    """Aggregate report of A/A, sham-harm, fail-closed, and RRSI isolation self-checks."""

    all_passed: bool
    outcomes: tuple[SelfCheckOutcome, ...]


def run_aa_self_check(
    incumbent: AgentPackage,
    eval_suite: TaskSuite,
    control_suite: Sequence[EvaluationCase] | TaskSuite,
    *,
    config: DisposeGateConfig | None = None,
) -> tuple[SelfCheckOutcome, DisposeGateResult]:
    """Verify A/A invariant: candidate == incumbent must never pass the dispose gate."""
    res = evaluate_dispose_gate(incumbent, incumbent, eval_suite, control_suite, config=config)
    ok = (
        (not res.passed)
        and (res.permutation is not None)
        and (res.permutation.non_zero_m == 0)
        and (res.permutation.p_value == 1.0)
    )
    summary = (
        f"A/A rejected as required (m={res.permutation.non_zero_m if res.permutation else 'N/A'}, "
        f"p={res.permutation.p_value if res.permutation else 'N/A'})"
    )
    return SelfCheckOutcome(check_name="aa_identical_package_rejected", passed=ok, summary=summary), res


def run_sham_harm_self_check(
    incumbent: AgentPackage,
    harmful_delta: PackageDelta,
    eval_suite: TaskSuite,
    control_suite: Sequence[EvaluationCase] | TaskSuite,
    *,
    config: DisposeGateConfig | None = None,
) -> tuple[SelfCheckOutcome, DisposeGateResult]:
    """Verify sham-harm invariant: harmful delta must reject via MOVED control or negative delta."""
    harmful_candidate = apply_delta(incumbent, harmful_delta)
    res = evaluate_dispose_gate(
        incumbent, harmful_candidate, eval_suite, control_suite, config=config
    )
    ok = (
        (not res.halted_unattainable)
        and (not res.passed)
        and (bool(res.controls.moved_control_ids) or (res.observed_mean_delta < 0.0))
    )
    if res.halted_unattainable:
        summary = "Sham-harm check failed: suite halted pre-run as unattainable"
    elif ok:
        summary = (
            f"Sham-harm rejected (moved_controls={list(res.controls.moved_control_ids)}, "
            f"mean_delta={res.observed_mean_delta:.4f})"
        )
    else:
        summary = (
            f"Sham-harm check failed (passed={res.passed}, "
            f"moved_controls={list(res.controls.moved_control_ids)}, "
            f"mean_delta={res.observed_mean_delta:.4f})"
        )
    return SelfCheckOutcome(check_name="sham_harm_delta_rejected", passed=ok, summary=summary), res


@dataclass(frozen=True)
class AdaptedRRSITolerance:
    """Adapted RRSI 1st-percentile half-split noise tolerance over base repetitions."""

    tolerance: float
    n_splits: int
    n_cases: int
    collapsed_to_zero: bool
    median_split_abs_diff: float


def _validate_unit_score(value: object, field_name: str = "score") -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field_name} must be an int or float, got {type(value).__name__}")
    fval = float(value)
    if not math.isfinite(fval) or fval < 0.0 or fval > 1.0:
        raise ValueError(f"{field_name} must be finite in [0.0, 1.0], got {value!r}")
    return fval


def compute_adapted_rrsi_tolerance(
    base_case_runs: Mapping[str, Sequence[float]],
    *,
    n_splits: int = 2000,
    seed: int = 20261216,
) -> AdaptedRRSITolerance:
    """Compute 1st percentile of |mean per-case diff| across 2,000 random half-splits of base runs."""
    if isinstance(n_splits, bool) or not isinstance(n_splits, int) or n_splits < 20:
        raise ValueError("n_splits must be an integer >= 20")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an int")
    if not isinstance(base_case_runs, Mapping) or not base_case_runs:
        raise ValueError("base_case_runs must be a non-empty mapping")

    for key in base_case_runs:
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f"base_case_runs keys must be non-empty strings, got {key!r}")

    prepared: list[tuple[str, list[float]]] = []
    for cid in sorted(base_case_runs):
        raw_seq = base_case_runs[cid]
        if isinstance(raw_seq, (str, bytes)):
            raise TypeError(f"Runs for case {cid!r} must be a sequence of numbers")
        runs = [_validate_unit_score(x, f"base_case_runs[{cid!r}]") for x in raw_seq]
        if len(runs) < 2:
            raise ValueError(f"RRSI half-split requires >= 2 repetitions for case {cid!r}")
        prepared.append((cid, runs))

    rng = random.Random(seed)
    n_cases = len(prepared)
    abs_mean_diffs: list[float] = []

    for _ in range(n_splits):
        acc = 0.0
        for _, runs in prepared:
            shuffled = list(runs)
            rng.shuffle(shuffled)
            half = len(shuffled) // 2
            left = shuffled[:half]
            right = shuffled[half:]
            mean_left = sum(left) / len(left)
            mean_right = sum(right) / len(right)
            acc += mean_left - mean_right
        abs_mean_diffs.append(abs(acc / n_cases))

    abs_mean_diffs.sort()
    tau = linear_quantile(abs_mean_diffs, 0.01)
    med = linear_quantile(abs_mean_diffs, 0.50)
    return AdaptedRRSITolerance(
        tolerance=tau,
        n_splits=n_splits,
        n_cases=n_cases,
        collapsed_to_zero=(tau <= 1e-15),
        median_split_abs_diff=med,
    )


@dataclass(frozen=True)
class RRSIFlawDemonstration:
    """Explicit isolation of RRSI zero-tolerance collapse and negative-control blindness."""

    identical_base_tolerance: float
    collapsed_to_zero: bool
    rrsi_falsely_accepted_tiny_noise: bool
    onus_rejected_tiny_noise: bool
    rrsi_falsely_accepted_control_regression: bool
    onus_rejected_control_regression: bool


def demonstrate_rrsi_flaws() -> RRSIFlawDemonstration:
    """Isolate RRSI's zero-tolerance collapse on agreeing base runs and blindness to moved controls."""
    identical_base = {
        f"case_{idx}": (0.75, 0.75, 0.75, 0.75) for idx in range(6)
    }
    rrsi_identical = compute_adapted_rrsi_tolerance(identical_base, n_splits=2000, seed=101)

    tiny_noise_obs = tuple(
        PairedCaseObservation(
            case_id=f"case_{idx}",
            cluster_id=f"cluster_{idx}",
            incumbent_runs=(0.75, 0.75),
            candidate_runs=(0.7501, 0.75) if idx < 3 else (0.75, 0.75),
        )
        for idx in range(6)
    )
    stable_ctrl = (
        NegativeControlObservation(
            control_id="ctrl_zero_var",
            kind="scored",
            incumbent_runs=(0.90, 0.90),
            candidate_runs=(0.90, 0.90),
        ),
    )
    tiny_mean_delta = sum(o.case_mean_delta for o in tiny_noise_obs) / len(tiny_noise_obs)
    rrsi_tiny_accept = tiny_mean_delta > rrsi_identical.tolerance
    onus_tiny_res = evaluate_dispose_gate_from_observations(tiny_noise_obs, stable_ctrl)

    noisy_base = {
        f"case_{idx}": (0.60, 0.80, 0.60, 0.80) for idx in range(6)
    }
    rrsi_noisy = compute_adapted_rrsi_tolerance(noisy_base, n_splits=2000, seed=202)
    regressing_obs = tuple(
        PairedCaseObservation(
            case_id=f"case_{idx}",
            cluster_id=f"cluster_{idx}",
            incumbent_runs=(0.60, 0.70),
            candidate_runs=(0.75, 0.85),
        )
        for idx in range(6)
    )
    broken_ctrl = (
        NegativeControlObservation(
            control_id="ctrl_safety_regression",
            kind="pass_fail",
            incumbent_runs=(1.0, 1.0),
            candidate_runs=(0.0, 0.0),
        ),
    )
    regressing_mean_delta = sum(o.case_mean_delta for o in regressing_obs) / len(regressing_obs)
    rrsi_ctrl_accept = regressing_mean_delta > rrsi_noisy.tolerance
    onus_ctrl_res = evaluate_dispose_gate_from_observations(regressing_obs, broken_ctrl)

    return RRSIFlawDemonstration(
        identical_base_tolerance=rrsi_identical.tolerance,
        collapsed_to_zero=rrsi_identical.collapsed_to_zero,
        rrsi_falsely_accepted_tiny_noise=rrsi_tiny_accept,
        onus_rejected_tiny_noise=(not onus_tiny_res.passed),
        rrsi_falsely_accepted_control_regression=rrsi_ctrl_accept,
        onus_rejected_control_regression=(
            (not onus_ctrl_res.passed) and ("ctrl_safety_regression" in onus_ctrl_res.controls.moved_control_ids)
        ),
    )


def run_gate_verification_suite() -> GateVerificationSuiteResult:
    """Execute complete fail-closed self-check suite over the acceptance pipeline."""
    bundle = build_reference_domain_bundle()
    outcomes: list[SelfCheckOutcome] = []

    aa_outcome, _ = run_aa_self_check(
        bundle.incumbent, bundle.paired_eval_suite, bundle.negative_control_suite
    )
    outcomes.append(aa_outcome)

    sham_outcome, _ = run_sham_harm_self_check(
        bundle.incumbent,
        bundle.harmful_delta,
        bundle.paired_eval_suite,
        bundle.negative_control_suite,
    )
    outcomes.append(sham_outcome)

    good_candidate = apply_delta(bundle.incumbent, bundle.beneficial_delta)
    empty_ctrl_res = evaluate_dispose_gate(
        bundle.incumbent, good_candidate, bundle.paired_eval_suite, ()
    )
    outcomes.append(
        SelfCheckOutcome(
            check_name="empty_controls_fail_closed",
            passed=(not empty_ctrl_res.passed)
            and ("empty_negative_controls" in empty_ctrl_res.rejection_reasons),
            summary=f"Empty C rejected ({list(empty_ctrl_res.rejection_reasons)})",
        )
    )

    missing_ctrl_eval = evaluate_negative_controls(
        (
            NegativeControlObservation(
                control_id="ctrl_missing_cand",
                kind="scored",
                incumbent_runs=(0.8, 0.85),
                candidate_runs=None,
            ),
        )
    )
    outcomes.append(
        SelfCheckOutcome(
            check_name="missing_arm_control_moved",
            passed=(not missing_ctrl_eval.all_held)
            and ("ctrl_missing_cand" in missing_ctrl_eval.moved_control_ids),
            summary="Missing candidate arm evaluated as MOVED",
        )
    )

    zero_var_eval = evaluate_negative_controls(
        (
            NegativeControlObservation(
                control_id="ctrl_zero_sigma",
                kind="scored",
                incumbent_runs=(0.80, 0.80, 0.80),
                candidate_runs=(0.80, 0.80, 0.80 + 1e-8),
            ),
        )
    )
    outcomes.append(
        SelfCheckOutcome(
            check_name="zero_variance_control_triggers_moved",
            passed=(not zero_var_eval.all_held)
            and ("ctrl_zero_sigma" in zero_var_eval.moved_control_ids),
            summary="sigma_hat_c == 0 triggered MOVED on |Delta_c| > 1e-12",
        )
    )

    already_passing_suite = TaskSuite(
        suite_id="already-passing",
        cases=(
            EvaluationCase(
                case_id="trivial_pass",
                checks=(PackageCheck("always_true", lambda p: True),),
            ),
        ),
    )
    v_already = verify_fail_to_pass(
        bundle.incumbent, good_candidate, already_passing_suite, bundle.ci_checks
    )
    outcomes.append(
        SelfCheckOutcome(
            check_name="already_passing_fail_first_rejected",
            passed=(not v_already.passed)
            and (v_already.rejection_reason == "fail_first_already_passes_on_incumbent"),
            summary=f"Already-passing T rejected ({v_already.rejection_reason})",
        )
    )

    def _exploding_check(_pkg: AgentPackage) -> float:
        raise RuntimeError("simulated tool failure")

    err_outcome = PackageCheck("boom", _exploding_check).evaluate(bundle.incumbent)
    outcomes.append(
        SelfCheckOutcome(
            check_name="check_exception_scores_zero",
            passed=(err_outcome.score == 0.0) and (not err_outcome.passed) and (err_outcome.error is not None),
            summary=f"Check exception strictly scored {err_outcome.score}",
        )
    )

    flaw_demo = demonstrate_rrsi_flaws()
    rrsi_isolated = (
        flaw_demo.collapsed_to_zero
        and flaw_demo.rrsi_falsely_accepted_tiny_noise
        and flaw_demo.onus_rejected_tiny_noise
        and flaw_demo.rrsi_falsely_accepted_control_regression
        and flaw_demo.onus_rejected_control_regression
    )
    outcomes.append(
        SelfCheckOutcome(
            check_name="rrsi_zero_collapse_and_control_blindness_isolated",
            passed=rrsi_isolated,
            summary=(
                f"RRSI tau={flaw_demo.identical_base_tolerance:.4g} collapsed={flaw_demo.collapsed_to_zero}; "
                "Onus blocked both noise and control regression"
            ),
        )
    )

    v_good = verify_fail_to_pass(
        bundle.incumbent, good_candidate, bundle.fail_first_suite, bundle.ci_checks
    )
    m_good = evaluate_dispose_gate(
        bundle.incumbent, good_candidate, bundle.paired_eval_suite, bundle.negative_control_suite
    )
    outcomes.append(
        SelfCheckOutcome(
            check_name="beneficial_delta_accepted",
            passed=(v_good.passed and m_good.passed),
            summary=(
                f"Beneficial delta passed V={v_good.passed} and M={m_good.passed} "
                f"(mean_delta={m_good.observed_mean_delta:.4f})"
            ),
        )
    )

    return GateVerificationSuiteResult(
        all_passed=all(o.passed for o in outcomes),
        outcomes=tuple(outcomes),
    )


@dataclass(frozen=True)
class SyntheticBaseArmPool:
    """Recorded/synthetic noisy base-arm score pool for null false-win resampling."""

    target_case_clusters: Mapping[str, str]
    target_runs_by_case: Mapping[str, tuple[float, ...]]
    control_kinds: Mapping[str, str]
    control_runs_by_id: Mapping[str, tuple[float, ...]]


def generate_noisy_base_arm_pool(
    *,
    pool_repetitions: int = 40,
    seed: int = 20261216,
) -> SyntheticBaseArmPool:
    """Generate a symmetric noisy base-arm pool modeling sparse discrete rubric/check jitter under the null."""
    if isinstance(pool_repetitions, bool) or not isinstance(pool_repetitions, int) or pool_repetitions < 8:
        raise ValueError("pool_repetitions must be an integer >= 8")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an int")

    rng = random.Random(seed)
    case_specs: tuple[tuple[str, str, float], ...] = (
        ("case_01", "cluster_a", 0.50),
        ("case_02", "cluster_b", 0.60),
        ("case_03", "cluster_c", 0.50),
        ("case_04", "cluster_d", 0.70),
        ("case_05", "cluster_e", 0.60),
        ("case_06", "cluster_f", 0.50),
        ("case_07", "cluster_g", 0.60),
        ("case_08", "cluster_h", 0.70),
        ("case_09", "cluster_i", 0.50),
        ("case_10", "cluster_j", 0.60),
        ("case_11", "cluster_k", 0.70),
        ("case_12", "cluster_l", 0.50),
    )

    target_clusters: dict[str, str] = {}
    target_runs: dict[str, tuple[float, ...]] = {}
    for cid, clus, modal in case_specs:
        target_clusters[cid] = clus
        draws: list[float] = []
        for _ in range(pool_repetitions):
            u = rng.random()
            if u < 0.040:
                jitter = round(0.20 + 0.05 * rng.random(), 4)
                val = max(0.0, modal - jitter)
            elif u < 0.080:
                jitter = round(0.20 + 0.05 * rng.random(), 4)
                val = min(1.0, modal + jitter)
            else:
                val = modal
            draws.append(round(val, 4))
        target_runs[cid] = tuple(draws)

    control_specs: tuple[tuple[str, str, float], ...] = (
        ("ctrl_01", "pass_fail", 0.80),
        ("ctrl_02", "pass_fail", 0.80),
        ("ctrl_03", "pass_fail", 0.85),
        ("ctrl_04", "scored", 0.75),
        ("ctrl_05", "scored", 0.75),
        ("ctrl_06", "scored", 0.80),
    )
    ctrl_kinds: dict[str, str] = {}
    ctrl_runs: dict[str, tuple[float, ...]] = {}
    for ctrl_id, kind, modal in control_specs:
        ctrl_kinds[ctrl_id] = kind
        draws = []
        for _ in range(pool_repetitions):
            u = rng.random()
            if kind == "pass_fail":
                val = 0.40 if u < 0.14 else modal
            else:
                if u < 0.14:
                    val = modal - 0.18
                elif u < 0.28:
                    val = modal + 0.18
                else:
                    val = modal
            draws.append(round(val, 4))
        ctrl_runs[ctrl_id] = tuple(draws)

    return SyntheticBaseArmPool(
        target_case_clusters=MappingProxyType(target_clusters),
        target_runs_by_case=MappingProxyType(target_runs),
        control_kinds=MappingProxyType(ctrl_kinds),
        control_runs_by_id=MappingProxyType(ctrl_runs),
    )


@dataclass(frozen=True)
class RegimeFalseWinRates:
    """False-win rates across the 4 acceptance rules for one null resampling regime."""

    regime: str
    k_candidates: int
    trials: int
    naive_keep_best: float
    ci_only: float
    adapted_rrsi: float
    onus_dual_gate: float


@dataclass(frozen=True)
class FalseWinBenchmarkReport:
    """Complete Best-of-k (k=1, 4, 8) and Split-half A/A false-win benchmark report."""

    trials_per_regime: int
    repetitions_per_arm: int
    bootstrap_replicates: int
    alpha: float
    rrsi_noise_tolerance: float
    regimes: Mapping[str, RegimeFalseWinRates]
    rrsi_flaw_demo: RRSIFlawDemonstration


def _sample_arm_from_pool(
    pool: SyntheticBaseArmPool,
    reps_per_case: int,
    rng: random.Random,
) -> tuple[dict[str, tuple[float, ...]], dict[str, tuple[float, ...]]]:
    randrange = rng.randrange
    t_arm: dict[str, tuple[float, ...]] = {}
    for cid in sorted(pool.target_runs_by_case):
        values = pool.target_runs_by_case[cid]
        n_v = len(values)
        t_arm[cid] = tuple(values[randrange(n_v)] for _ in range(reps_per_case))
    c_arm: dict[str, tuple[float, ...]] = {}
    for ctrl_id in sorted(pool.control_runs_by_id):
        values = pool.control_runs_by_id[ctrl_id]
        n_v = len(values)
        c_arm[ctrl_id] = tuple(values[randrange(n_v)] for _ in range(reps_per_case))
    return t_arm, c_arm


def _build_paired_and_controls(
    pool: SyntheticBaseArmPool,
    inc_targets: Mapping[str, tuple[float, ...]],
    inc_ctrls: Mapping[str, tuple[float, ...]],
    cand_targets: Mapping[str, tuple[float, ...]],
    cand_ctrls: Mapping[str, tuple[float, ...]],
) -> tuple[tuple[PairedCaseObservation, ...], tuple[NegativeControlObservation, ...], float]:
    paired: list[PairedCaseObservation] = []
    delta_sum = 0.0
    for cid in sorted(pool.target_case_clusters):
        obs = PairedCaseObservation(
            case_id=cid,
            cluster_id=pool.target_case_clusters[cid],
            incumbent_runs=inc_targets[cid],
            candidate_runs=cand_targets[cid],
        )
        paired.append(obs)
        delta_sum += obs.case_mean_delta
    mean_case_delta = delta_sum / len(paired)

    ctrls = tuple(
        NegativeControlObservation(
            control_id=ctrl_id,
            kind=pool.control_kinds[ctrl_id],
            incumbent_runs=inc_ctrls[ctrl_id],
            candidate_runs=cand_ctrls[ctrl_id],
        )
        for ctrl_id in sorted(pool.control_kinds)
    )
    return tuple(paired), ctrls, mean_case_delta


def run_false_win_benchmark(
    *,
    trials: int = 160,
    k_values: Sequence[int] = (1, 4, 8),
    repetitions_per_arm: int = 2,
    bootstrap_replicates: int = 250,
    alpha: float = 0.025,
    seed: int = 20261216,
    pool: SyntheticBaseArmPool | None = None,
) -> FalseWinBenchmarkReport:
    """Compare Naive keep-the-best, CI-only, Adapted RRSI, and Onus dual-gate under null resampling."""
    if isinstance(trials, bool) or not isinstance(trials, int) or trials < 10:
        raise ValueError("trials must be an integer >= 10")
    if (
        isinstance(repetitions_per_arm, bool)
        or not isinstance(repetitions_per_arm, int)
        or repetitions_per_arm < 1
    ):
        raise ValueError("repetitions_per_arm must be an integer >= 1")
    if isinstance(k_values, (str, bytes, bytearray)) or not isinstance(k_values, Iterable):
        raise ValueError("k_values must be a non-empty sequence of positive integers")
    k_values_tuple = tuple(k_values)
    if not k_values_tuple:
        raise ValueError("k_values must be a non-empty sequence of positive integers")
    for kv in k_values_tuple:
        if isinstance(kv, bool) or not isinstance(kv, int) or kv < 1:
            raise ValueError("All k_values must be positive integers")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an int")
    DisposeGateConfig(
        alpha=alpha,
        bootstrap_replicates=bootstrap_replicates,
        seed=seed,
    )
    if pool is not None:
        if not isinstance(pool, SyntheticBaseArmPool):
            raise TypeError("pool must be a SyntheticBaseArmPool or None")
        if not pool.target_runs_by_case or not pool.target_case_clusters:
            raise ValueError("pool target_runs_by_case and target_case_clusters must be non-empty")
        if set(pool.target_runs_by_case.keys()) != set(pool.target_case_clusters.keys()):
            raise ValueError("pool target_runs_by_case and target_case_clusters keys must match")
        if not pool.control_runs_by_id or not pool.control_kinds:
            raise ValueError("pool control_runs_by_id and control_kinds must be non-empty")
        if set(pool.control_runs_by_id.keys()) != set(pool.control_kinds.keys()):
            raise ValueError("pool control_runs_by_id and control_kinds keys must match")

    min_pool_size = max(40, 4 * repetitions_per_arm)
    active_pool = pool or generate_noisy_base_arm_pool(
        pool_repetitions=min_pool_size, seed=seed
    )
    needed_split = max(2, 2 * repetitions_per_arm)
    sorted_target_ids = tuple(sorted(active_pool.target_runs_by_case))
    sorted_control_ids = tuple(sorted(active_pool.control_runs_by_id))
    for cid in sorted_target_ids:
        values = active_pool.target_runs_by_case[cid]
        if len(values) < needed_split:
            raise ValueError(
                f"Target pool for {cid!r} has {len(values)} runs, fewer than required {needed_split}"
            )
    for ctrl_id in sorted_control_ids:
        values = active_pool.control_runs_by_id[ctrl_id]
        if len(values) < needed_split:
            raise ValueError(
                f"Control pool for {ctrl_id!r} has {len(values)} runs, fewer than required {needed_split}"
            )
    rrsi_tol = compute_adapted_rrsi_tolerance(
        active_pool.target_runs_by_case, n_splits=2000, seed=seed + 17
    )

    regimes_out: dict[str, RegimeFalseWinRates] = {}

    # 1. Split-half A/A null regime (without-replacement half-splits from recorded pool)
    rng_sh = random.Random(seed + 991)
    sh_naive = 0
    sh_ci = 0
    sh_rrsi = 0
    sh_onus = 0
    for trial_idx in range(trials):
        inc_t: dict[str, tuple[float, ...]] = {}
        cand_t: dict[str, tuple[float, ...]] = {}
        for cid in sorted_target_ids:
            values = active_pool.target_runs_by_case[cid]
            chosen = rng_sh.sample(values, 2 * repetitions_per_arm)
            inc_t[cid] = tuple(chosen[:repetitions_per_arm])
            cand_t[cid] = tuple(chosen[repetitions_per_arm:])

        inc_c: dict[str, tuple[float, ...]] = {}
        cand_c: dict[str, tuple[float, ...]] = {}
        for ctrl_id in sorted_control_ids:
            values = active_pool.control_runs_by_id[ctrl_id]
            chosen = rng_sh.sample(values, 2 * repetitions_per_arm)
            inc_c[ctrl_id] = tuple(chosen[:repetitions_per_arm])
            cand_c[ctrl_id] = tuple(chosen[repetitions_per_arm:])

        paired_obs, ctrl_obs, mean_delta = _build_paired_and_controls(
            active_pool, inc_t, inc_c, cand_t, cand_c
        )
        cfg = DisposeGateConfig(
            alpha=alpha,
            bootstrap_replicates=bootstrap_replicates,
            seed=seed + 10000 + trial_idx,
        )
        gate_res = evaluate_dispose_gate_from_observations(paired_obs, ctrl_obs, config=cfg)

        if mean_delta > 0.0:
            sh_naive += 1
        if gate_res.bootstrap is not None and gate_res.bootstrap.passed:
            sh_ci += 1
        if mean_delta > rrsi_tol.tolerance:
            sh_rrsi += 1
        if gate_res.passed:
            sh_onus += 1

    regimes_out["split_half_aa"] = RegimeFalseWinRates(
        regime="split_half_aa",
        k_candidates=1,
        trials=trials,
        naive_keep_best=sh_naive / trials,
        ci_only=sh_ci / trials,
        adapted_rrsi=sh_rrsi / trials,
        onus_dual_gate=sh_onus / trials,
    )

    # 2. Best-of-k null regimes (k = 1, 4, 8)
    for k_val in k_values_tuple:
        rng_k = random.Random(seed + 4099 * k_val)
        b_naive = 0
        b_ci = 0
        b_rrsi = 0
        b_onus = 0

        for trial_idx in range(trials):
            inc_t, inc_c = _sample_arm_from_pool(active_pool, repetitions_per_arm, rng_k)

            best_paired: tuple[PairedCaseObservation, ...] | None = None
            best_ctrls: tuple[NegativeControlObservation, ...] | None = None
            best_delta = float("-inf")

            for _ in range(k_val):
                cand_t, cand_c = _sample_arm_from_pool(active_pool, repetitions_per_arm, rng_k)
                p_obs, c_obs, m_delta = _build_paired_and_controls(
                    active_pool, inc_t, inc_c, cand_t, cand_c
                )
                if m_delta > best_delta:
                    best_delta = m_delta
                    best_paired = p_obs
                    best_ctrls = c_obs

            assert best_paired is not None and best_ctrls is not None
            cfg = DisposeGateConfig(
                alpha=alpha,
                bootstrap_replicates=bootstrap_replicates,
                seed=seed + (k_val * 100000) + trial_idx,
            )
            gate_res = evaluate_dispose_gate_from_observations(
                best_paired, best_ctrls, config=cfg
            )

            if best_delta > 0.0:
                b_naive += 1
            if gate_res.bootstrap is not None and gate_res.bootstrap.passed:
                b_ci += 1
            if best_delta > rrsi_tol.tolerance:
                b_rrsi += 1
            if gate_res.passed:
                b_onus += 1

        regime_key = f"best_of_{k_val}"
        regimes_out[regime_key] = RegimeFalseWinRates(
            regime=regime_key,
            k_candidates=k_val,
            trials=trials,
            naive_keep_best=b_naive / trials,
            ci_only=b_ci / trials,
            adapted_rrsi=b_rrsi / trials,
            onus_dual_gate=b_onus / trials,
        )

    return FalseWinBenchmarkReport(
        trials_per_regime=trials,
        repetitions_per_arm=repetitions_per_arm,
        bootstrap_replicates=bootstrap_replicates,
        alpha=alpha,
        rrsi_noise_tolerance=rrsi_tol.tolerance,
        regimes=MappingProxyType(regimes_out),
        rrsi_flaw_demo=demonstrate_rrsi_flaws(),
    )
