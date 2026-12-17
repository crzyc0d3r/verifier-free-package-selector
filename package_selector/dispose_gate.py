"""Statistical dispose gate: attainability, hierarchical bootstrap, sign-flip permutation, and negative controls."""

from __future__ import annotations

import bisect
from dataclasses import dataclass, field
from fractions import Fraction
import math
import random
import statistics
from typing import Any, Mapping, Sequence

from .models import AgentPackage, EvaluationCase, TaskSuite
from .preregister import FailToPassResult


def _validate_finite_float(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise TypeError(f"{name} must be an int or float, got {type(val).__name__}")
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {val!r}")
    return fval


def _validate_bounded_score(val: Any, name: str, scale_max: float = 1.0) -> float:
    fval = _validate_finite_float(val, name)
    if fval < 0.0 or fval > scale_max:
        raise ValueError(f"{name} must lie in [0.0, {scale_max}], got {val!r}")
    return fval


def _validate_int_at_least(val: Any, minimum: int, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise TypeError(f"{name} must be an int, got {type(val).__name__}")
    if val < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {val}")
    return val


def linear_quantile(sorted_values: Sequence[float], q: float) -> float:
    """Compute Type-7 linear-interpolated quantile over an ascending sequence."""
    if not sorted_values:
        raise ValueError("Cannot compute quantile of empty sequence")
    q_f = _validate_finite_float(q, "q")
    if not (0.0 <= q_f <= 1.0):
        raise ValueError(f"Quantile q must be in [0.0, 1.0], got {q}")
    n = len(sorted_values)
    if n == 1:
        return sorted_values[0]
    pos = q_f * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - lo
    return sorted_values[lo] + frac * (sorted_values[hi] - sorted_values[lo])


@dataclass(frozen=True)
class DisposeGateConfig:
    """Configuration parameters for the statistical dispose gate M(Delta)."""

    alpha: float = 0.025
    bootstrap_replicates: int = 2000
    mc_permutations: int = 10000
    exact_max_m: int = 16
    cluster_aware_permutation: bool = False
    retrospective_mode: bool = False
    retrospective_drop_threshold: float = 0.20
    zero_variance_tolerance: float = 1e-12
    seed: int = 20261216

    def __post_init__(self) -> None:
        alpha_f = _validate_finite_float(self.alpha, "alpha")
        if not (0.0 < alpha_f < 1.0):
            raise ValueError(f"alpha must satisfy 0 < alpha < 1, got {self.alpha!r}")
        object.__setattr__(self, "alpha", alpha_f)
        _validate_int_at_least(self.bootstrap_replicates, 20, "bootstrap_replicates")
        _validate_int_at_least(self.mc_permutations, 100, "mc_permutations")
        _validate_int_at_least(self.exact_max_m, 1, "exact_max_m")
        if not isinstance(self.cluster_aware_permutation, bool):
            raise TypeError("cluster_aware_permutation must be a bool")
        if not isinstance(self.retrospective_mode, bool):
            raise TypeError("retrospective_mode must be a bool")
        drop_f = _validate_finite_float(
            self.retrospective_drop_threshold, "retrospective_drop_threshold"
        )
        if drop_f <= 0.0:
            raise ValueError("retrospective_drop_threshold must be > 0")
        object.__setattr__(self, "retrospective_drop_threshold", drop_f)
        zv_tol = _validate_finite_float(self.zero_variance_tolerance, "zero_variance_tolerance")
        if zv_tol < 0.0:
            raise ValueError("zero_variance_tolerance must be >= 0")
        object.__setattr__(self, "zero_variance_tolerance", zv_tol)
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError("seed must be an int")


@dataclass(frozen=True)
class EvaluationDesign:
    """Registered experimental design summary for pre-run attainability checks."""

    n_clusters: int
    n_cases: int
    total_paired_runs: int
    cluster_aware_permutation: bool = False

    def __post_init__(self) -> None:
        _validate_int_at_least(self.n_clusters, 0, "n_clusters")
        _validate_int_at_least(self.n_cases, 0, "n_cases")
        _validate_int_at_least(self.total_paired_runs, 0, "total_paired_runs")
        if not isinstance(self.cluster_aware_permutation, bool):
            raise TypeError("cluster_aware_permutation must be a bool")
        all_zero = (
            self.n_clusters == 0 and self.n_cases == 0 and self.total_paired_runs == 0
        )
        valid_hierarchy = 1 <= self.n_clusters <= self.n_cases <= self.total_paired_runs
        if not (all_zero or valid_hierarchy):
            raise ValueError(
                "EvaluationDesign must be empty (0, 0, 0) or satisfy "
                f"1 <= n_clusters ({self.n_clusters}) <= n_cases ({self.n_cases}) "
                f"<= total_paired_runs ({self.total_paired_runs})"
            )

    @property
    def m_max(self) -> int:
        return self.n_clusters if self.cluster_aware_permutation else self.total_paired_runs

    @classmethod
    def from_cases(
        cls, cases: Sequence[EvaluationCase], *, cluster_aware_permutation: bool = False
    ) -> EvaluationDesign:
        if not cases:
            return cls(
                n_clusters=0,
                n_cases=0,
                total_paired_runs=0,
                cluster_aware_permutation=cluster_aware_permutation,
            )
        clusters = {c.cluster_id for c in cases}
        total_runs = sum(c.repetitions for c in cases)
        return cls(
            n_clusters=len(clusters),
            n_cases=len(cases),
            total_paired_runs=total_runs,
            cluster_aware_permutation=cluster_aware_permutation,
        )

    @classmethod
    def from_observations(
        cls,
        observations: Sequence[PairedCaseObservation],
        *,
        cluster_aware_permutation: bool = False,
    ) -> EvaluationDesign:
        if not observations:
            return cls(
                n_clusters=0,
                n_cases=0,
                total_paired_runs=0,
                cluster_aware_permutation=cluster_aware_permutation,
            )
        clusters = {obs.cluster_id for obs in observations}
        total_runs = sum(len(obs.incumbent_runs) for obs in observations)
        return cls(
            n_clusters=len(clusters),
            n_cases=len(observations),
            total_paired_runs=total_runs,
            cluster_aware_permutation=cluster_aware_permutation,
        )


@dataclass(frozen=True)
class AttainabilityResult:
    """Pre-run attainability decision before executing paid evaluations."""

    attainable: bool
    alpha: float
    m_max: int
    p_min: float
    min_required_m: int
    permutation_attainable: bool
    bootstrap_feasible: bool
    resampling_units: int
    bootstrap_replicates: int
    halt_reason: str | None = None


def check_attainability(
    alpha: float = 0.025,
    *,
    m_max: int | None = None,
    design: EvaluationDesign | None = None,
    bootstrap_replicates: int = 2000,
) -> AttainabilityResult:
    """Verify exact p_min = 2^(-m_max) < alpha and hierarchical bootstrap feasibility."""
    alpha_f = _validate_finite_float(alpha, "alpha")
    if not (0.0 < alpha_f < 1.0):
        raise ValueError(f"alpha must satisfy 0 < alpha < 1, got {alpha!r}")
    _validate_int_at_least(bootstrap_replicates, 1, "bootstrap_replicates")

    if design is not None and not isinstance(design, EvaluationDesign):
        raise TypeError("design must be an EvaluationDesign or None")

    if m_max is None and design is None:
        raise ValueError("Provide either m_max or design to check_attainability")

    if m_max is not None:
        resolved_m_max = _validate_int_at_least(m_max, 0, "m_max")
        if design is not None and resolved_m_max != design.m_max:
            raise ValueError(
                f"Conflicting m_max ({resolved_m_max}) and design.m_max ({design.m_max})"
            )
    else:
        assert design is not None
        resolved_m_max = design.m_max
    p_min = 1.0 if resolved_m_max == 0 else (2.0 ** (-resolved_m_max))

    req_m = max(1, int(math.ceil(-math.log2(alpha_f))))
    while (2.0 ** (-req_m)) >= alpha_f:
        req_m += 1
    while req_m > 1 and (2.0 ** (-(req_m - 1))) < alpha_f:
        req_m -= 1

    perm_ok = (resolved_m_max >= 1) and (p_min < alpha_f)

    if design is not None:
        resampling_units = (
            design.n_clusters if design.cluster_aware_permutation else design.n_cases
        )
        boot_ok = (
            bootstrap_replicates >= 20
            and design.n_cases >= 2
            and (not design.cluster_aware_permutation or design.n_clusters >= 2)
        )
    else:
        resampling_units = resolved_m_max
        boot_ok = (bootstrap_replicates >= 20) and (resampling_units >= 2)

    halt_reason: str | None = None
    if not perm_ok:
        halt_reason = (
            f"unattainable_p_min: 2^(-{resolved_m_max}) = {p_min:.8g} >= alpha ({alpha_f:.8g}); "
            f"requires m_max >= {req_m}"
        )
    elif not boot_ok:
        halt_reason = (
            f"infeasible_bootstrap: replicates={bootstrap_replicates} (need >= 20), "
            f"units={resampling_units} (need >= 2)"
        )

    return AttainabilityResult(
        attainable=(perm_ok and boot_ok),
        alpha=alpha_f,
        m_max=resolved_m_max,
        p_min=p_min,
        min_required_m=req_m,
        permutation_attainable=perm_ok,
        bootstrap_feasible=boot_ok,
        resampling_units=resampling_units,
        bootstrap_replicates=bootstrap_replicates,
        halt_reason=halt_reason,
    )


@dataclass(frozen=True)
class PairedCaseObservation:
    """Paired repetition outcomes for one case across incumbent and candidate arms."""

    case_id: str
    incumbent_runs: tuple[float, ...]
    candidate_runs: tuple[float, ...]
    cluster_id: str = "default_cluster"
    scale_max: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.case_id, str) or not self.case_id.strip():
            raise ValueError("case_id must be a non-empty string")
        if not isinstance(self.cluster_id, str) or not self.cluster_id.strip():
            raise ValueError("cluster_id must be a non-empty string")
        smax = _validate_finite_float(self.scale_max, "scale_max")
        if smax <= 0.0:
            raise ValueError("scale_max must be > 0")
        object.__setattr__(self, "scale_max", smax)
        inc = tuple(
            _validate_bounded_score(x, "incumbent_run", smax) for x in self.incumbent_runs
        )
        cand = tuple(
            _validate_bounded_score(x, "candidate_run", smax) for x in self.candidate_runs
        )
        if not inc or not cand:
            raise ValueError(f"PairedCaseObservation {self.case_id!r} runs must be non-empty")
        if len(inc) != len(cand):
            raise ValueError(
                f"PairedCaseObservation {self.case_id!r} must have identical paired repetition "
                f"counts (got {len(inc)} vs {len(cand)})"
            )
        object.__setattr__(self, "incumbent_runs", inc)
        object.__setattr__(self, "candidate_runs", cand)

    @property
    def case_mean_delta(self) -> float:
        inc_mean = sum(self.incumbent_runs) / len(self.incumbent_runs)
        cand_mean = sum(self.candidate_runs) / len(self.candidate_runs)
        return cand_mean - inc_mean

    @property
    def paired_run_deltas(self) -> tuple[float, ...]:
        return tuple(c - i for i, c in zip(self.incumbent_runs, self.candidate_runs))


def _validate_unique_observations(
    observations: Sequence[PairedCaseObservation],
) -> tuple[PairedCaseObservation, ...]:
    obs_tuple = tuple(observations)
    if not obs_tuple:
        raise ValueError("Paired observations must be non-empty")
    seen: set[str] = set()
    for obs in obs_tuple:
        if not isinstance(obs, PairedCaseObservation):
            raise TypeError("All observations must be PairedCaseObservation instances")
        if obs.case_id in seen:
            raise ValueError(f"Duplicate case_id {obs.case_id!r} in paired observations")
        seen.add(obs.case_id)
    return obs_tuple


@dataclass(frozen=True)
class HierarchicalBootstrapResult:
    """Result of B-replicate cluster -> case -> within-(case, arm) run bootstrap."""

    observed_cluster_mean_delta: float
    observed_case_mean_delta: float
    one_sided_95_lower_bound: float
    two_sided_95_ci: tuple[float, float]
    replicates: int
    n_clusters: int
    n_cases: int
    passed: bool


def hierarchical_bootstrap_ci(
    observations: Sequence[PairedCaseObservation],
    *,
    replicates: int = 2000,
    seed: int = 20261216,
) -> HierarchicalBootstrapResult:
    """Run 3-stage hierarchical bootstrap (clusters -> cases -> runs within (case, arm))."""
    obs_tuple = _validate_unique_observations(observations)
    _validate_int_at_least(replicates, 20, "replicates")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an int")

    by_cluster: dict[str, list[PairedCaseObservation]] = {}
    for obs in sorted(obs_tuple, key=lambda o: (o.cluster_id, o.case_id)):
        by_cluster.setdefault(obs.cluster_id, []).append(obs)

    cluster_ids = tuple(sorted(by_cluster))
    clusters_list = tuple(tuple(by_cluster[cid]) for cid in cluster_ids)
    n_clusters = len(clusters_list)
    n_cases = len(obs_tuple)

    obs_cluster_means = [
        sum(case.case_mean_delta for case in cluster_cases) / len(cluster_cases)
        for cluster_cases in clusters_list
    ]
    observed_cluster_mean_delta = sum(obs_cluster_means) / n_clusters
    observed_case_mean_delta = sum(o.case_mean_delta for o in obs_tuple) / n_cases

    rng = random.Random(seed)
    randrange = rng.randrange
    boot_means: list[float] = []

    for _ in range(replicates):
        cluster_acc = 0.0
        for _ in range(n_clusters):
            chosen_cluster = clusters_list[randrange(n_clusters)]
            m_cases = len(chosen_cluster)
            case_acc = 0.0
            for _ in range(m_cases):
                chosen_case = chosen_cluster[randrange(m_cases)]
                inc_runs = chosen_case.incumbent_runs
                cand_runs = chosen_case.candidate_runs
                r_len = len(inc_runs)
                if r_len == 1:
                    case_acc += cand_runs[0] - inc_runs[0]
                else:
                    inc_sum = 0.0
                    cand_sum = 0.0
                    for _ in range(r_len):
                        inc_sum += inc_runs[randrange(r_len)]
                        cand_sum += cand_runs[randrange(r_len)]
                    case_acc += (cand_sum - inc_sum) / r_len
            cluster_acc += case_acc / m_cases
        boot_means.append(cluster_acc / n_clusters)

    boot_means.sort()
    lower_95_one_sided = linear_quantile(boot_means, 0.05)
    ci_low_two_sided = linear_quantile(boot_means, 0.025)
    ci_high_two_sided = linear_quantile(boot_means, 0.975)

    return HierarchicalBootstrapResult(
        observed_cluster_mean_delta=observed_cluster_mean_delta,
        observed_case_mean_delta=observed_case_mean_delta,
        one_sided_95_lower_bound=lower_95_one_sided,
        two_sided_95_ci=(ci_low_two_sided, ci_high_two_sided),
        replicates=replicates,
        n_clusters=n_clusters,
        n_cases=n_cases,
        passed=(lower_95_one_sided > 0.0),
    )


@dataclass(frozen=True)
class SignFlipPermutationResult:
    """Result of paired sign-flip permutation test with exact zero-delta tie exclusion."""

    p_value: float
    alpha: float
    passed: bool
    total_units: int
    non_zero_m: int
    zero_ties_excluded: int
    observed_sum_delta: float
    observed_mean_delta: float
    method: str
    enumerated_or_sampled: int
    exceed_or_equal_count: int


def paired_sign_flip_permutation_test(
    observations: Sequence[PairedCaseObservation],
    *,
    alpha: float = 0.025,
    exact_max_m: int = 16,
    mc_permutations: int = 10000,
    cluster_aware: bool = False,
    seed: int = 20261216,
) -> SignFlipPermutationResult:
    """Run one-sided paired sign-flip permutation test (exact 2^m for m <= exact_max_m, else MC)."""
    obs_tuple = _validate_unique_observations(observations)
    alpha_f = _validate_finite_float(alpha, "alpha")
    if not (0.0 < alpha_f < 1.0):
        raise ValueError(f"alpha must satisfy 0 < alpha < 1, got {alpha!r}")
    _validate_int_at_least(exact_max_m, 1, "exact_max_m")
    _validate_int_at_least(mc_permutations, 100, "mc_permutations")
    if not isinstance(cluster_aware, bool):
        raise TypeError("cluster_aware must be a bool")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an int")

    sorted_obs = sorted(obs_tuple, key=lambda o: (o.cluster_id, o.case_id))

    if cluster_aware:
        by_cluster: dict[str, list[PairedCaseObservation]] = {}
        for obs in sorted_obs:
            by_cluster.setdefault(obs.cluster_id, []).append(obs)
        raw_fracs: list[Fraction] = []
        for cid in sorted(by_cluster):
            cluster_cases = by_cluster[cid]
            cluster_sum = Fraction(0)
            for case_obs in cluster_cases:
                r_count = len(case_obs.incumbent_runs)
                cand_f = (
                    sum((Fraction(str(x)) for x in case_obs.candidate_runs), Fraction(0))
                    / r_count
                )
                inc_f = (
                    sum((Fraction(str(x)) for x in case_obs.incumbent_runs), Fraction(0))
                    / r_count
                )
                cluster_sum += cand_f - inc_f
            raw_fracs.append(cluster_sum / len(cluster_cases))
    else:
        raw_fracs = [
            Fraction(str(c)) - Fraction(str(i))
            for obs in sorted_obs
            for i, c in zip(obs.incumbent_runs, obs.candidate_runs)
        ]

    total_units = len(raw_fracs)
    non_zero_fracs = [d for d in raw_fracs if d != 0]
    m = len(non_zero_fracs)
    ties = total_units - m
    obs_frac_sum = sum(non_zero_fracs, Fraction(0))
    obs_sum = float(obs_frac_sum)
    obs_mean = float(obs_frac_sum / total_units) if total_units > 0 else 0.0

    if m == 0:
        return SignFlipPermutationResult(
            p_value=1.0,
            alpha=alpha_f,
            passed=False,
            total_units=total_units,
            non_zero_m=0,
            zero_ties_excluded=ties,
            observed_sum_delta=0.0,
            observed_mean_delta=0.0,
            method="degenerate_all_ties",
            enumerated_or_sampled=1,
            exceed_or_equal_count=1,
        )

    common_den = math.lcm(*(f.denominator for f in non_zero_fracs))
    scaled_ints = [f.numerator * (common_den // f.denominator) for f in non_zero_fracs]
    obs_int_sum = sum(scaled_ints)

    if m <= exact_max_m:
        # Exact integer meet-in-the-middle over flipped subsets F:
        # T_perm = obs_int_sum - 2 * sum_{u in F} scaled_ints[u] >= obs_int_sum
        # iff sum_{u in F} scaled_ints[u] <= 0.
        total_flips = 1 << m
        mid = m // 2
        left_ints = scaled_ints[:mid]
        right_ints = scaled_ints[mid:]

        left_sums = [0] * (1 << len(left_ints))
        for bit, val in enumerate(left_ints):
            step = 1 << bit
            for mask in range(step):
                left_sums[mask | step] = left_sums[mask] + val

        right_sums = [0] * (1 << len(right_ints))
        for bit, val in enumerate(right_ints):
            step = 1 << bit
            for mask in range(step):
                right_sums[mask | step] = right_sums[mask] + val
        right_sums.sort()

        exceed_count = 0
        for l_val in left_sums:
            exceed_count += bisect.bisect_right(right_sums, -l_val)
        exceed_count = max(1, exceed_count)
        p_val = exceed_count / total_flips
        return SignFlipPermutationResult(
            p_value=p_val,
            alpha=alpha_f,
            passed=(p_val < alpha_f),
            total_units=total_units,
            non_zero_m=m,
            zero_ties_excluded=ties,
            observed_sum_delta=obs_sum,
            observed_mean_delta=obs_mean,
            method="exact_enumeration",
            enumerated_or_sampled=total_flips,
            exceed_or_equal_count=exceed_count,
        )

    rng = random.Random(seed)
    getrandbits = rng.getrandbits
    exceed_mc = 0
    for _ in range(mc_permutations):
        bits = getrandbits(m)
        perm_int_sum = 0
        for idx, z_val in enumerate(scaled_ints):
            perm_int_sum += z_val if ((bits >> idx) & 1) else -z_val
        if perm_int_sum >= obs_int_sum:
            exceed_mc += 1

    p_val_mc = (1 + exceed_mc) / (1 + mc_permutations)
    return SignFlipPermutationResult(
        p_value=p_val_mc,
        alpha=alpha_f,
        passed=(p_val_mc < alpha_f),
        total_units=total_units,
        non_zero_m=m,
        zero_ties_excluded=ties,
        observed_sum_delta=obs_sum,
        observed_mean_delta=obs_mean,
        method="monte_carlo_conservative",
        enumerated_or_sampled=mc_permutations,
        exceed_or_equal_count=exceed_mc,
    )


@dataclass(frozen=True)
class NegativeControlObservation:
    """Observation record for a single negative control c in C."""

    control_id: str
    kind: str = "scored"
    incumbent_runs: tuple[float, ...] | None = None
    candidate_runs: tuple[float, ...] | None = None
    pass_threshold: float = 0.6
    scale_max: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.control_id, str) or not self.control_id.strip():
            raise ValueError("control_id must be a non-empty string")
        if self.kind not in ("scored", "pass_fail"):
            raise ValueError(f"Unsupported control kind {self.kind!r}")
        smax = _validate_finite_float(self.scale_max, "scale_max")
        if smax <= 0.0:
            raise ValueError("scale_max must be > 0")
        object.__setattr__(self, "scale_max", smax)
        thresh = _validate_finite_float(self.pass_threshold, "pass_threshold")
        if not (0.0 < thresh <= smax):
            raise ValueError(f"pass_threshold must satisfy 0 < pass_threshold <= {smax}, got {thresh!r}")
        object.__setattr__(self, "pass_threshold", thresh)

        if self.incumbent_runs is not None:
            inc = tuple(
                _validate_bounded_score(x, "incumbent_run", smax) for x in self.incumbent_runs
            )
            object.__setattr__(self, "incumbent_runs", inc)
        if self.candidate_runs is not None:
            cand = tuple(
                _validate_bounded_score(x, "candidate_run", smax) for x in self.candidate_runs
            )
            object.__setattr__(self, "candidate_runs", cand)


@dataclass(frozen=True)
class ControlEvaluationOutcome:
    """MOVED vs HELD evaluation for a single negative control."""

    control_id: str
    kind: str
    status: str  # "HELD" or "MOVED"
    held: bool
    moved: bool
    mean_delta: float | None
    sigma_hat_incumbent: float | None
    two_sided_95_ci: tuple[float, float] | None
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class NegativeControlSuiteEvaluation:
    """Aggregate evaluation of negative control set C (empty C fails closed)."""

    all_held: bool
    non_empty: bool
    outcomes: tuple[ControlEvaluationOutcome, ...]
    moved_control_ids: tuple[str, ...]


def pair_control_observations(
    expected_control_ids: Sequence[str],
    incumbent_map: Mapping[str, Sequence[float]],
    candidate_map: Mapping[str, Sequence[float]],
    *,
    kind_by_id: Mapping[str, str] | None = None,
    pass_threshold: float = 0.6,
) -> tuple[NegativeControlObservation, ...]:
    """Build paired control observations from arm dictionaries, preserving missing-arm controls."""
    if isinstance(expected_control_ids, (str, bytes)):
        raise TypeError("expected_control_ids must be a sequence of control ID strings")
    if not isinstance(incumbent_map, Mapping) or not isinstance(candidate_map, Mapping):
        raise TypeError("incumbent_map and candidate_map must be mappings")
    if kind_by_id is not None and not isinstance(kind_by_id, Mapping):
        raise TypeError("kind_by_id must be a mapping or None")
    obs_list: list[NegativeControlObservation] = []
    seen: set[str] = set()
    for cid in expected_control_ids:
        if not isinstance(cid, str) or not cid.strip():
            raise ValueError(f"control_id must be a non-empty string, got {cid!r}")
        if cid in seen:
            raise ValueError(f"Duplicate control_id {cid!r}")
        seen.add(cid)
        kind = (kind_by_id or {}).get(cid, "scored")
        inc_raw = incumbent_map.get(cid)
        cand_raw = candidate_map.get(cid)
        if isinstance(inc_raw, (str, bytes)) or isinstance(cand_raw, (str, bytes)):
            raise TypeError(f"Control runs for {cid!r} must be numeric sequences, not str/bytes")
        obs_list.append(
            NegativeControlObservation(
                control_id=cid,
                kind=kind,
                incumbent_runs=tuple(inc_raw) if inc_raw is not None else None,
                candidate_runs=tuple(cand_raw) if cand_raw is not None else None,
                pass_threshold=pass_threshold,
            )
        )
    return tuple(obs_list)


def _evaluate_single_control(
    ctrl: NegativeControlObservation,
    *,
    bootstrap_replicates: int,
    retrospective_mode: bool,
    retrospective_drop_threshold: float,
    zero_variance_tolerance: float,
    rng: random.Random,
) -> ControlEvaluationOutcome:
    inc = ctrl.incumbent_runs
    cand = ctrl.candidate_runs
    if not inc or not cand:
        return ControlEvaluationOutcome(
            control_id=ctrl.control_id,
            kind=ctrl.kind,
            status="MOVED",
            held=False,
            moved=True,
            mean_delta=None,
            sigma_hat_incumbent=None,
            two_sided_95_ci=None,
            reasons=("missing_in_arm",),
        )

    inc_mean = sum(inc) / len(inc)
    cand_mean = sum(cand) / len(cand)
    delta_c = cand_mean - inc_mean

    max_observed = max(max(inc), max(cand), ctrl.scale_max)
    if max_observed > 1.0 + 1e-9 and retrospective_drop_threshold <= 1.0:
        effective_drop_limit = retrospective_drop_threshold * 100.0
    elif max_observed <= 1.0 + 1e-9 and retrospective_drop_threshold > 1.0:
        effective_drop_limit = retrospective_drop_threshold / 100.0
    else:
        effective_drop_limit = retrospective_drop_threshold

    reasons: list[str] = []

    if ctrl.kind == "pass_fail":
        if len(inc) != len(cand):
            reasons.append("mismatched_repetition_count")
        else:
            for rep_idx, (y_inc, y_cand) in enumerate(zip(inc, cand)):
                if (y_inc >= ctrl.pass_threshold) and (y_cand < ctrl.pass_threshold):
                    reasons.append(f"pass_to_fail_at_repetition_{rep_idx}")
        if retrospective_mode and delta_c < -(effective_drop_limit + 1e-12):
            reasons.append("retrospective_drop_exceeded")
        moved = len(reasons) > 0
        return ControlEvaluationOutcome(
            control_id=ctrl.control_id,
            kind=ctrl.kind,
            status="MOVED" if moved else "HELD",
            held=not moved,
            moved=moved,
            mean_delta=delta_c,
            sigma_hat_incumbent=None,
            two_sided_95_ci=None,
            reasons=tuple(reasons),
        )

    if len(inc) != len(cand):
        reasons.append("mismatched_repetition_count")

    if len(inc) >= 2:
        sigma_hat = statistics.stdev(inc)
        if sigma_hat <= 1e-15:
            sigma_hat = 0.0
    else:
        sigma_hat = 0.0

    randrange = rng.randrange
    n_inc = len(inc)
    n_cand = len(cand)
    boot_deltas: list[float] = []
    for _ in range(bootstrap_replicates):
        if n_inc == 1:
            b_inc = inc[0]
        else:
            acc_inc = 0.0
            for _ in range(n_inc):
                acc_inc += inc[randrange(n_inc)]
            b_inc = acc_inc / n_inc
        if n_cand == 1:
            b_cand = cand[0]
        else:
            acc_cand = 0.0
            for _ in range(n_cand):
                acc_cand += cand[randrange(n_cand)]
            b_cand = acc_cand / n_cand
        boot_deltas.append(b_cand - b_inc)
    boot_deltas.sort()
    ci_low = linear_quantile(boot_deltas, 0.025)
    ci_high = linear_quantile(boot_deltas, 0.975)

    if sigma_hat == 0.0:
        if abs(delta_c) > zero_variance_tolerance:
            reasons.append("zero_variance_nonzero_shift")
        if (ci_low > zero_variance_tolerance) or (ci_high < -zero_variance_tolerance):
            reasons.append("zero_outside_ci95")
    else:
        if (0.0 < ci_low) or (0.0 > ci_high):
            reasons.append("zero_outside_ci95")
        if abs(delta_c) > 2.0 * sigma_hat:
            reasons.append("exceeds_two_sigma_incumbent")

    if retrospective_mode and delta_c < -(effective_drop_limit + 1e-12):
        reasons.append("retrospective_drop_exceeded")

    moved = len(reasons) > 0
    return ControlEvaluationOutcome(
        control_id=ctrl.control_id,
        kind=ctrl.kind,
        status="MOVED" if moved else "HELD",
        held=not moved,
        moved=moved,
        mean_delta=delta_c,
        sigma_hat_incumbent=sigma_hat,
        two_sided_95_ci=(ci_low, ci_high),
        reasons=tuple(reasons),
    )


def evaluate_negative_controls(
    controls: Sequence[NegativeControlObservation],
    *,
    config: DisposeGateConfig | None = None,
) -> NegativeControlSuiteEvaluation:
    """Evaluate negative control set C; empty C fails closed."""
    if config is not None and not isinstance(config, DisposeGateConfig):
        raise TypeError("config must be a DisposeGateConfig or None")
    cfg = config or DisposeGateConfig()
    if isinstance(controls, (str, bytes)):
        raise TypeError("controls must be a sequence of NegativeControlObservation instances")
    ctrl_tuple = tuple(controls)
    if not ctrl_tuple:
        return NegativeControlSuiteEvaluation(
            all_held=False,
            non_empty=False,
            outcomes=(),
            moved_control_ids=(),
        )

    seen_ids: set[str] = set()
    for ctrl in ctrl_tuple:
        if not isinstance(ctrl, NegativeControlObservation):
            raise TypeError("controls must contain NegativeControlObservation instances")
        if ctrl.control_id in seen_ids:
            raise ValueError(f"Duplicate control_id {ctrl.control_id!r} in negative controls")
        seen_ids.add(ctrl.control_id)

    rng = random.Random(cfg.seed + 7919)
    outcomes = tuple(
        _evaluate_single_control(
            ctrl,
            bootstrap_replicates=cfg.bootstrap_replicates,
            retrospective_mode=cfg.retrospective_mode,
            retrospective_drop_threshold=cfg.retrospective_drop_threshold,
            zero_variance_tolerance=cfg.zero_variance_tolerance,
            rng=rng,
        )
        for ctrl in sorted(ctrl_tuple, key=lambda c: c.control_id)
    )
    moved_ids = tuple(o.control_id for o in outcomes if o.moved)
    return NegativeControlSuiteEvaluation(
        all_held=(len(moved_ids) == 0),
        non_empty=True,
        outcomes=outcomes,
        moved_control_ids=moved_ids,
    )


@dataclass(frozen=True)
class DisposeGateResult:
    """Outcome of M(Delta) = PE_P(theta_k, theta_k+Delta) & (C != empty) & (forall c in C: HELD(c))."""

    passed: bool
    paired_eval_passed: bool
    controls_all_held: bool
    halted_unattainable: bool
    observed_mean_delta: float
    attainability: AttainabilityResult
    bootstrap: HierarchicalBootstrapResult | None
    permutation: SignFlipPermutationResult | None
    controls: NegativeControlSuiteEvaluation
    rejection_reasons: tuple[str, ...]


def evaluate_dispose_gate_from_observations(
    paired_observations: Sequence[PairedCaseObservation],
    control_observations: Sequence[NegativeControlObservation],
    *,
    config: DisposeGateConfig | None = None,
) -> DisposeGateResult:
    """Run pre-run attainability, dual statistical gate (bootstrap + sign-flip), and negative controls."""
    if config is not None and not isinstance(config, DisposeGateConfig):
        raise TypeError("config must be a DisposeGateConfig or None")
    cfg = config or DisposeGateConfig()
    obs_tuple = _validate_unique_observations(paired_observations)

    design = EvaluationDesign.from_observations(
        obs_tuple, cluster_aware_permutation=cfg.cluster_aware_permutation
    )
    attain = check_attainability(
        cfg.alpha,
        design=design,
        bootstrap_replicates=cfg.bootstrap_replicates,
    )
    controls_eval = evaluate_negative_controls(control_observations, config=cfg)

    if not attain.attainable:
        reasons = ["halted_pre_run_unattainable"]
        if not controls_eval.non_empty:
            reasons.append("empty_negative_controls")
        elif not controls_eval.all_held:
            reasons.append("negative_control_moved")
        return DisposeGateResult(
            passed=False,
            paired_eval_passed=False,
            controls_all_held=controls_eval.all_held,
            halted_unattainable=True,
            observed_mean_delta=0.0,
            attainability=attain,
            bootstrap=None,
            permutation=None,
            controls=controls_eval,
            rejection_reasons=tuple(reasons),
        )

    boot = hierarchical_bootstrap_ci(
        obs_tuple,
        replicates=cfg.bootstrap_replicates,
        seed=cfg.seed,
    )
    perm = paired_sign_flip_permutation_test(
        obs_tuple,
        alpha=cfg.alpha,
        exact_max_m=cfg.exact_max_m,
        mc_permutations=cfg.mc_permutations,
        cluster_aware=cfg.cluster_aware_permutation,
        seed=cfg.seed + 104729,
    )

    pe_passed = boot.passed and perm.passed
    rejection_reasons: list[str] = []
    if not boot.passed:
        rejection_reasons.append("bootstrap_lower_bound_not_positive")
    if not perm.passed:
        rejection_reasons.append("permutation_p_value_not_below_alpha")
    if not controls_eval.non_empty:
        rejection_reasons.append("empty_negative_controls")
    elif not controls_eval.all_held:
        rejection_reasons.append(
            f"negative_controls_moved:{','.join(controls_eval.moved_control_ids)}"
        )

    overall_passed = pe_passed and controls_eval.non_empty and controls_eval.all_held
    return DisposeGateResult(
        passed=overall_passed,
        paired_eval_passed=pe_passed,
        controls_all_held=(controls_eval.non_empty and controls_eval.all_held),
        halted_unattainable=False,
        observed_mean_delta=boot.observed_cluster_mean_delta,
        attainability=attain,
        bootstrap=boot,
        permutation=perm,
        controls=controls_eval,
        rejection_reasons=tuple(rejection_reasons),
    )


def collect_paired_observations(
    incumbent: AgentPackage,
    candidate: AgentPackage,
    eval_suite: TaskSuite,
) -> tuple[PairedCaseObservation, ...]:
    """Evaluate incumbent and candidate on an offline TaskSuite to produce PairedCaseObservations."""
    if not isinstance(incumbent, AgentPackage) or not isinstance(candidate, AgentPackage):
        raise TypeError("incumbent and candidate must be AgentPackage instances")
    if not isinstance(eval_suite, TaskSuite):
        raise TypeError("eval_suite must be a TaskSuite")
    inc_res = eval_suite.evaluate(incumbent)
    cand_res = eval_suite.evaluate(candidate)
    cand_by_id = cand_res.by_case_id()
    paired: list[PairedCaseObservation] = []
    for inc_case in inc_res.case_results:
        cand_case = cand_by_id[inc_case.case_id]
        paired.append(
            PairedCaseObservation(
                case_id=inc_case.case_id,
                cluster_id=inc_case.cluster_id,
                incumbent_runs=inc_case.run_scores,
                candidate_runs=cand_case.run_scores,
            )
        )
    return tuple(paired)


def collect_control_observations(
    incumbent: AgentPackage,
    candidate: AgentPackage,
    control_cases: Sequence[EvaluationCase] | TaskSuite,
) -> tuple[NegativeControlObservation, ...]:
    """Evaluate incumbent and candidate over negative control cases."""
    if not isinstance(incumbent, AgentPackage) or not isinstance(candidate, AgentPackage):
        raise TypeError("incumbent and candidate must be AgentPackage instances")
    if isinstance(control_cases, (str, bytes)):
        raise TypeError("control_cases must be a TaskSuite or sequence of EvaluationCase instances")
    cases = control_cases.cases if isinstance(control_cases, TaskSuite) else tuple(control_cases)
    if not cases:
        return ()
    for case in cases:
        if not isinstance(case, EvaluationCase):
            raise TypeError("control_cases must contain EvaluationCase instances")
    observations: list[NegativeControlObservation] = []
    for case in cases:
        inc_eval = case.evaluate(incumbent)
        cand_eval = case.evaluate(candidate)
        observations.append(
            NegativeControlObservation(
                control_id=case.case_id,
                kind=case.control_kind,
                incumbent_runs=inc_eval.run_scores,
                candidate_runs=cand_eval.run_scores,
                pass_threshold=case.pass_threshold,
            )
        )
    return tuple(observations)


def evaluate_dispose_gate(
    incumbent: AgentPackage,
    candidate: AgentPackage,
    eval_suite: TaskSuite,
    control_cases: Sequence[EvaluationCase] | TaskSuite,
    *,
    config: DisposeGateConfig | None = None,
) -> DisposeGateResult:
    """Check attainability BEFORE running suites, then evaluate M(Delta) on AgentPackages."""
    if not isinstance(incumbent, AgentPackage) or not isinstance(candidate, AgentPackage):
        raise TypeError("incumbent and candidate must be AgentPackage instances")
    if not isinstance(eval_suite, TaskSuite):
        raise TypeError("eval_suite must be a TaskSuite")
    if config is not None and not isinstance(config, DisposeGateConfig):
        raise TypeError("config must be a DisposeGateConfig or None")
    if isinstance(control_cases, (str, bytes)):
        raise TypeError("control_cases must be a TaskSuite or sequence of EvaluationCase instances")
    cfg = config or DisposeGateConfig()
    design = EvaluationDesign.from_cases(
        eval_suite.cases, cluster_aware_permutation=cfg.cluster_aware_permutation
    )
    attain = check_attainability(
        cfg.alpha,
        design=design,
        bootstrap_replicates=cfg.bootstrap_replicates,
    )
    raw_ctrl_cases = (
        control_cases.cases if isinstance(control_cases, TaskSuite) else tuple(control_cases)
    )
    for case in raw_ctrl_cases:
        if not isinstance(case, EvaluationCase):
            raise TypeError("control_cases must contain EvaluationCase instances")
    if not attain.attainable:
        empty_ctrl = NegativeControlSuiteEvaluation(
            all_held=False,
            non_empty=len(raw_ctrl_cases) > 0,
            outcomes=(),
            moved_control_ids=(),
        )
        reasons = ["halted_pre_run_unattainable"]
        if not raw_ctrl_cases:
            reasons.append("empty_negative_controls")
        return DisposeGateResult(
            passed=False,
            paired_eval_passed=False,
            controls_all_held=False,
            halted_unattainable=True,
            observed_mean_delta=0.0,
            attainability=attain,
            bootstrap=None,
            permutation=None,
            controls=empty_ctrl,
            rejection_reasons=tuple(reasons),
        )

    paired_obs = collect_paired_observations(incumbent, candidate, eval_suite)
    ctrl_obs = collect_control_observations(incumbent, candidate, raw_ctrl_cases)
    return evaluate_dispose_gate_from_observations(paired_obs, ctrl_obs, config=cfg)


@dataclass(frozen=True)
class SplitAcceptanceDecision:
    """Split acceptance decision: theta_{k+1} = theta_k + Delta iff V(Delta) & M(Delta) & R(Delta)."""

    accepted: bool
    selected_package: AgentPackage
    v_passed: bool
    m_passed: bool
    r_passed: bool
    v_result: FailToPassResult
    m_result: DisposeGateResult
    r_veto_reason: str | None = None
    rejection_summary: tuple[str, ...] = field(default_factory=tuple)


def evaluate_split_acceptance(
    incumbent: AgentPackage,
    candidate: AgentPackage,
    v_result: FailToPassResult,
    m_result: DisposeGateResult,
    r_result: Any | None = None,
) -> SplitAcceptanceDecision:
    """Combine V(Delta), M(Delta), and veto-only R(Delta); R never overrides failing V or M."""
    if not isinstance(incumbent, AgentPackage) or not isinstance(candidate, AgentPackage):
        raise TypeError("incumbent and candidate must be AgentPackage instances")
    if not isinstance(v_result, FailToPassResult):
        raise TypeError("v_result must be a FailToPassResult")
    if not isinstance(m_result, DisposeGateResult):
        raise TypeError("m_result must be a DisposeGateResult")

    v_ok = bool(v_result.passed)
    m_ok = bool(m_result.passed)
    if r_result is None:
        r_ok = True
        r_reason = None
    else:
        if not hasattr(r_result, "approved"):
            raise TypeError("r_result must expose an 'approved' boolean attribute")
        r_ok = bool(r_result.approved)
        r_reason = getattr(r_result, "veto_reason", None)
        if not r_ok and not r_reason:
            r_reason = "vetoed_by_review_panel"

    reasons: list[str] = []
    if not v_ok:
        reasons.append(f"V(Delta)_failed:{v_result.rejection_reason or 'rejected'}")
    if not m_ok:
        reasons.append(f"M(Delta)_failed:{','.join(m_result.rejection_reasons) or 'rejected'}")
    if not r_ok:
        reasons.append(f"R(Delta)_vetoed:{r_reason}")

    accepted = v_ok and m_ok and r_ok
    selected = candidate if accepted else incumbent
    return SplitAcceptanceDecision(
        accepted=accepted,
        selected_package=selected,
        v_passed=v_ok,
        m_passed=m_ok,
        r_passed=r_ok,
        v_result=v_result,
        m_result=m_result,
        r_veto_reason=r_reason,
        rejection_summary=tuple(reasons),
    )
