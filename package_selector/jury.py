"""Multi-vendor rubric aggregation, Wilson 95% seat calibration, finding promotion, and R(Delta) veto."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
from types import MappingProxyType
from typing import Callable, Iterable, Mapping, Sequence

RUBRIC_DIMENSIONS: tuple[str, ...] = (
    "correctness",
    "evidence",
    "scope",
    "autonomy",
    "expert_value",
)
VALID_VERDICTS: tuple[str, ...] = ("PASS", "PARTIAL", "FAIL")
VALID_SEVERITIES: tuple[str, ...] = ("low", "medium", "high")

_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "into",
        "when",
        "were",
        "was",
        "are",
        "has",
        "have",
        "had",
        "not",
        "but",
        "can",
        "did",
        "does",
        "its",
        "per",
        "via",
    }
)


def _content_tokens(text: str) -> frozenset[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    filtered = {w for w in words if len(w) >= 3 and w not in _STOPWORDS}
    if filtered:
        return frozenset(filtered)
    return frozenset(w for w in words if w)


@dataclass(frozen=True)
class JudgeSeat:
    """Registered evaluator seat with vendor identity and role flags."""

    seat_id: str
    vendor: str
    is_in_house: bool = False
    is_outside: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.seat_id, str) or not self.seat_id.strip():
            raise ValueError("seat_id must be a non-empty string")
        if not isinstance(self.vendor, str) or not self.vendor.strip():
            raise ValueError("vendor must be a non-empty string")
        if not isinstance(self.is_in_house, bool) or not isinstance(self.is_outside, bool):
            raise TypeError("is_in_house and is_outside must be booleans")
        if self.is_in_house and self.is_outside:
            raise ValueError("A seat cannot simultaneously be is_in_house and is_outside")


def _validate_seat_id_iterable(
    seat_ids: Iterable[str], name: str
) -> set[str]:
    if isinstance(seat_ids, (str, bytes)) or not isinstance(seat_ids, Iterable):
        raise TypeError(f"{name} must be an iterable of seat ID strings, not {type(seat_ids).__name__}")
    out: set[str] = set()
    for sid in seat_ids:
        if not isinstance(sid, str) or not sid.strip():
            raise ValueError(f"{name} entries must be non-empty strings, got {sid!r}")
        out.add(sid)
    return out


def validate_distinct_vendor_panel(
    seats: Sequence[JudgeSeat], *, min_seats: int = 3
) -> tuple[JudgeSeat, ...]:
    """Validate a jury panel has N >= min_seats distinct seats from distinct vendors."""
    if isinstance(min_seats, bool) or not isinstance(min_seats, int) or min_seats < 1:
        raise ValueError("min_seats must be a positive integer")
    if isinstance(seats, (str, bytes)) or not isinstance(seats, Iterable):
        raise TypeError("seats must be a sequence of JudgeSeat instances")
    all_seats = tuple(seats)
    for seat in all_seats:
        if not isinstance(seat, JudgeSeat):
            raise TypeError("All panel entries must be JudgeSeat instances")
    panel = tuple(s for s in all_seats if not s.is_outside)
    if len(panel) < min_seats:
        raise ValueError(f"Jury panel requires at least {min_seats} counted seats, got {len(panel)}")
    seen_ids: set[str] = set()
    vendors: set[str] = set()
    for seat in panel:
        if seat.seat_id in seen_ids:
            raise ValueError(f"Duplicate seat_id {seat.seat_id!r} in jury panel")
        seen_ids.add(seat.seat_id)
        vendors.add(seat.vendor.strip().lower())
    if len(vendors) < min_seats:
        raise ValueError(
            f"Jury panel requires at least {min_seats} distinct vendors, got {len(vendors)}"
        )
    return panel


@dataclass(frozen=True)
class RaisedIssue:
    """Candidate issue raised by a judge seat or outside reviewer on specific runs."""

    seat_id: str
    category: str
    severity: str
    run_ids: frozenset[str]
    summary: str
    is_outside_source: bool = False
    confirmed_by_in_house_seat_id: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.seat_id, str) or not self.seat_id.strip():
            raise ValueError("seat_id must be a non-empty string")
        if not isinstance(self.category, str) or not self.category.strip():
            raise ValueError("category must be a non-empty string")
        object.__setattr__(self, "category", self.category.strip().lower())

        if not isinstance(self.severity, str):
            raise TypeError("severity must be a string")
        sev = self.severity.strip().lower()
        if sev not in VALID_SEVERITIES:
            raise ValueError(f"severity must be one of {VALID_SEVERITIES}, got {self.severity!r}")
        object.__setattr__(self, "severity", sev)

        if isinstance(self.run_ids, (str, bytes)) or not isinstance(self.run_ids, Iterable):
            raise TypeError("run_ids must be an iterable of run identifier strings")
        cleaned_runs: set[str] = set()
        for r in self.run_ids:
            if not isinstance(r, str):
                raise TypeError(f"run_ids entries must be strings, got {type(r).__name__}")
            if not r.strip():
                raise ValueError("run_ids entries must be non-empty strings")
            cleaned_runs.add(r.strip())
        runs_clean = frozenset(cleaned_runs)
        if not runs_clean:
            raise ValueError("run_ids must contain at least one non-empty run ID")
        object.__setattr__(self, "run_ids", runs_clean)

        if not isinstance(self.summary, str) or not self.summary.strip():
            raise ValueError("summary must be a non-empty string")
        if not isinstance(self.is_outside_source, bool):
            raise TypeError("is_outside_source must be a bool")
        if self.confirmed_by_in_house_seat_id is not None and (
            not isinstance(self.confirmed_by_in_house_seat_id, str)
            or not self.confirmed_by_in_house_seat_id.strip()
        ):
            raise ValueError("confirmed_by_in_house_seat_id must be None or non-empty string")


@dataclass(frozen=True)
class JudgeBallot:
    """Single judge ballot scoring the 5 fixed rubric dimensions in {0, 1, 2}."""

    seat_id: str
    vendor: str
    scores: Mapping[str, int]
    verdict: str | None = None
    issues: tuple[RaisedIssue, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not isinstance(self.seat_id, str) or not self.seat_id.strip():
            raise ValueError("seat_id must be a non-empty string")
        if not isinstance(self.vendor, str) or not self.vendor.strip():
            raise ValueError("vendor must be a non-empty string")
        if not isinstance(self.scores, Mapping):
            raise TypeError("scores must be a mapping over RUBRIC_DIMENSIONS")

        expected_keys = set(RUBRIC_DIMENSIONS)
        provided_keys = set(self.scores.keys())
        if provided_keys != expected_keys:
            missing = sorted(expected_keys - provided_keys)
            extra = sorted(repr(k) for k in (provided_keys - expected_keys))
            raise ValueError(f"scores keys mismatch: missing={missing}, extra={extra}")

        validated_scores: dict[str, int] = {}
        for dim in RUBRIC_DIMENSIONS:
            raw_s = self.scores[dim]
            if isinstance(raw_s, bool) or not isinstance(raw_s, int) or raw_s not in (0, 1, 2):
                raise ValueError(
                    f"Score for {dim!r} must be an integer in {{0, 1, 2}}, got {raw_s!r}"
                )
            validated_scores[dim] = raw_s
        object.__setattr__(self, "scores", MappingProxyType(validated_scores))

        norm_score = sum(validated_scores.values()) / (2.0 * len(RUBRIC_DIMENSIONS))
        if self.verdict is None:
            if norm_score >= 0.7:
                derived = "PASS"
            elif norm_score >= 0.4:
                derived = "PARTIAL"
            else:
                derived = "FAIL"
            object.__setattr__(self, "verdict", derived)
        else:
            if not isinstance(self.verdict, str):
                raise TypeError("verdict must be a string")
            v_up = self.verdict.strip().upper()
            if v_up not in VALID_VERDICTS:
                raise ValueError(f"verdict must be one of {VALID_VERDICTS}, got {self.verdict!r}")
            object.__setattr__(self, "verdict", v_up)

        if isinstance(self.issues, (str, bytes)) or not isinstance(self.issues, Iterable):
            raise TypeError("issues must be an iterable of RaisedIssue instances")
        issues_tuple = tuple(self.issues)
        for iss in issues_tuple:
            if not isinstance(iss, RaisedIssue):
                raise TypeError("issues must contain RaisedIssue instances")
            if iss.seat_id != self.seat_id:
                raise ValueError(
                    f"JudgeBallot from seat {self.seat_id!r} cannot attach issue from {iss.seat_id!r}"
                )
            if iss.is_outside_source:
                raise ValueError("Counted JudgeBallot cannot attach outside-source issues")
        object.__setattr__(self, "issues", issues_tuple)

    @property
    def normalized_score(self) -> float:
        return sum(self.scores[d] for d in RUBRIC_DIMENSIONS) / (2.0 * len(RUBRIC_DIMENSIONS))


@dataclass(frozen=True)
class TurnJuryAggregation:
    """Aggregated turn score r(h_t, a_t) in [0, 1] and majority verdict over answering judges."""

    turn_score: float
    verdict: str
    quorum_met: bool
    answering_count: int
    min_quorum: int
    dimension_means: Mapping[str, float]
    verdict_counts: Mapping[str, int]
    counted_seat_ids: tuple[str, ...]


def aggregate_turn_ballots(
    ballots: Sequence[JudgeBallot | None],
    *,
    calibrated_seat_ids: Iterable[str] | None = None,
    min_quorum: int = 2,
) -> TurnJuryAggregation:
    """Compute r = (1/|J_t|) * sum_{j in J_t} (1/(2|K|)) * sum_{d in K} s_{j,d} and majority verdict."""
    if isinstance(min_quorum, bool) or not isinstance(min_quorum, int) or min_quorum < 1:
        raise ValueError("min_quorum must be a positive integer")
    allowed = (
        _validate_seat_id_iterable(calibrated_seat_ids, "calibrated_seat_ids")
        if calibrated_seat_ids is not None
        else None
    )

    answering: list[JudgeBallot] = []
    seen_seats: set[str] = set()
    for ballot in ballots:
        if ballot is None:
            continue
        if not isinstance(ballot, JudgeBallot):
            raise TypeError("Non-None ballots must be JudgeBallot instances")
        if ballot.seat_id in seen_seats:
            raise ValueError(f"Duplicate ballot from seat_id {ballot.seat_id!r}")
        seen_seats.add(ballot.seat_id)
        if allowed is not None and ballot.seat_id not in allowed:
            continue
        answering.append(ballot)

    n_ans = len(answering)
    distinct_vendors = {b.vendor.strip().lower() for b in answering}
    quorum_met = (n_ans >= min_quorum) and (len(distinct_vendors) >= min_quorum)
    counts = {v: 0 for v in VALID_VERDICTS}
    for b in answering:
        assert b.verdict is not None
        counts[b.verdict] += 1

    if n_ans == 0:
        dim_means = {d: 0.0 for d in RUBRIC_DIMENSIONS}
        turn_score = 0.0
    else:
        dim_means = {
            d: sum(b.scores[d] for b in answering) / (2.0 * n_ans) for d in RUBRIC_DIMENSIONS
        }
        turn_score = sum(b.normalized_score for b in answering) / n_ans

    if not quorum_met:
        resolved_verdict = "PARTIAL"
    else:
        ranked = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
        top_verdict, top_votes = ranked[0]
        if top_votes > (n_ans / 2.0):
            resolved_verdict = top_verdict
        else:
            resolved_verdict = "PARTIAL"

    return TurnJuryAggregation(
        turn_score=turn_score,
        verdict=resolved_verdict,
        quorum_met=quorum_met,
        answering_count=n_ans,
        min_quorum=min_quorum,
        dimension_means=MappingProxyType(dim_means),
        verdict_counts=MappingProxyType(counts),
        counted_seat_ids=tuple(b.seat_id for b in answering),
    )


def evaluate_turn_jury_with_retry(
    seats: Sequence[JudgeSeat],
    evaluator: Callable[[JudgeSeat, int], JudgeBallot | None],
    *,
    calibrated_seat_ids: Iterable[str] | None = None,
    max_retries: int = 1,
    min_quorum: int = 2,
) -> TurnJuryAggregation:
    """Query jury seats with up to max_retries=1 retry per failing seat, then aggregate."""
    if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
        raise ValueError("max_retries must be a non-negative integer")
    if not callable(evaluator):
        raise TypeError("evaluator must be callable")
    if isinstance(seats, (str, bytes)) or not isinstance(seats, Iterable):
        raise TypeError("seats must be a sequence of JudgeSeat instances")
    allowed = (
        _validate_seat_id_iterable(calibrated_seat_ids, "calibrated_seat_ids")
        if calibrated_seat_ids is not None
        else None
    )

    collected: list[JudgeBallot | None] = []
    for seat in seats:
        if not isinstance(seat, JudgeSeat):
            raise TypeError("seats must contain JudgeSeat instances")
        if seat.is_outside:
            continue
        if allowed is not None and seat.seat_id not in allowed:
            continue
        ballot: JudgeBallot | None = None
        for attempt in range(max_retries + 1):
            try:
                candidate_ballot = evaluator(seat, attempt)
            except Exception:  # noqa: BLE001
                candidate_ballot = None
            if (
                isinstance(candidate_ballot, JudgeBallot)
                and candidate_ballot.seat_id == seat.seat_id
            ):
                ballot = candidate_ballot
                break
        collected.append(ballot)

    return aggregate_turn_ballots(
        collected, calibrated_seat_ids=allowed, min_quorum=min_quorum
    )


@dataclass(frozen=True)
class WilsonInterval:
    """Proportion point estimate with exact 95% Wilson score confidence interval."""

    successes: int
    trials: int
    proportion: float
    ci_lower: float
    ci_upper: float
    z: float = 1.96


def wilson_score_interval(successes: int, trials: int, *, z: float = 1.96) -> WilsonInterval:
    """Compute exact Wilson score confidence interval (default z=1.96 for 95% CI)."""
    if isinstance(successes, bool) or not isinstance(successes, int):
        raise TypeError("successes must be an integer")
    if isinstance(trials, bool) or not isinstance(trials, int):
        raise TypeError("trials must be an integer")
    if trials < 0 or successes < 0 or successes > trials:
        raise ValueError(f"Invalid counts: successes={successes}, trials={trials}")
    if isinstance(z, bool) or not isinstance(z, (int, float)) or not math.isfinite(z) or z <= 0.0:
        raise ValueError("z must be a positive finite number")

    z_f = float(z)
    if trials == 0:
        return WilsonInterval(
            successes=0, trials=0, proportion=0.0, ci_lower=0.0, ci_upper=0.0, z=z_f
        )

    p_hat = successes / trials
    z2 = z_f * z_f
    denom = 1.0 + (z2 / trials)
    center = (p_hat + (z2 / (2.0 * trials))) / denom
    radicand = ((p_hat * (1.0 - p_hat)) / trials) + (z2 / (4.0 * trials * trials))
    half_width = (z_f * math.sqrt(max(0.0, radicand))) / denom
    lower = max(0.0, center - half_width)
    upper = min(1.0, center + half_width)
    return WilsonInterval(
        successes=successes,
        trials=trials,
        proportion=p_hat,
        ci_lower=lower,
        ci_upper=upper,
        z=z_f,
    )


@dataclass(frozen=True)
class CalibrationFloors:
    """Registered minimum calibration floors for counting a judge seat."""

    catch_rate: float = 0.70
    kept_pass_rate: float = 0.85
    cause_agreement: float = 0.65

    def __post_init__(self) -> None:
        for attr in ("catch_rate", "kept_pass_rate", "cause_agreement"):
            val = getattr(self, attr)
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise TypeError(f"{attr} must be numeric")
            fval = float(val)
            if not math.isfinite(fval) or not (0.0 <= fval <= 1.0):
                raise ValueError(f"{attr} must be in [0.0, 1.0], got {val!r}")
            object.__setattr__(self, attr, fval)


@dataclass(frozen=True)
class CalibrationSample:
    """Single held-aside graded run or expert-labelled turn for seat calibration."""

    sample_id: str
    ground_truth_failed: bool
    seat_flagged_fail: bool
    ground_truth_cause: str | None = None
    seat_predicted_cause: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.sample_id, str) or not self.sample_id.strip():
            raise ValueError("sample_id must be a non-empty string")
        if not isinstance(self.ground_truth_failed, bool) or not isinstance(
            self.seat_flagged_fail, bool
        ):
            raise TypeError("ground_truth_failed and seat_flagged_fail must be booleans")


@dataclass(frozen=True)
class SeatCalibrationReport:
    """Calibration report with Wilson 95% intervals and eligibility decision for one seat."""

    seat_id: str
    vendor: str
    is_calibrated: bool
    catch_rate: WilsonInterval
    kept_pass_rate: WilsonInterval
    cause_agreement: WilsonInterval
    floors: CalibrationFloors
    disqualification_reasons: tuple[str, ...]


def calibrate_seat_from_counts(
    seat: JudgeSeat,
    *,
    tp_fail: int,
    fn_fail: int,
    tn_pass: int,
    fp_pass: int,
    matched_causes: int,
    total_evaluated_failures: int,
    floors: CalibrationFloors | None = None,
    z: float = 1.96,
) -> SeatCalibrationReport:
    """Compute catch_rate, kept_pass_rate, cause_agreement and Wilson 95% CIs from confusion counts."""
    if not isinstance(seat, JudgeSeat):
        raise TypeError("seat must be a JudgeSeat")
    for name, count in (
        ("tp_fail", tp_fail),
        ("fn_fail", fn_fail),
        ("tn_pass", tn_pass),
        ("fp_pass", fp_pass),
        ("matched_causes", matched_causes),
        ("total_evaluated_failures", total_evaluated_failures),
    ):
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError(f"{name} must be a non-negative integer, got {count!r}")
    if matched_causes > total_evaluated_failures:
        raise ValueError("matched_causes cannot exceed total_evaluated_failures")

    active_floors = floors or CalibrationFloors()
    fail_total = tp_fail + fn_fail
    pass_total = tn_pass + fp_pass

    catch_est = wilson_score_interval(tp_fail, fail_total, z=z)
    kept_est = wilson_score_interval(tn_pass, pass_total, z=z)
    cause_est = wilson_score_interval(matched_causes, total_evaluated_failures, z=z)

    reasons: list[str] = []
    if fail_total == 0:
        reasons.append("no_ground_truth_failure_samples")
    elif catch_est.proportion < active_floors.catch_rate:
        reasons.append(
            f"catch_rate_below_floor:{catch_est.proportion:.3f}<{active_floors.catch_rate:.3f}"
        )

    if pass_total == 0:
        reasons.append("no_ground_truth_pass_samples")
    elif kept_est.proportion < active_floors.kept_pass_rate:
        reasons.append(
            f"kept_pass_rate_below_floor:{kept_est.proportion:.3f}<{active_floors.kept_pass_rate:.3f}"
        )

    if total_evaluated_failures == 0:
        reasons.append("no_evaluated_failure_causes")
    elif cause_est.proportion < active_floors.cause_agreement:
        reasons.append(
            f"cause_agreement_below_floor:{cause_est.proportion:.3f}<{active_floors.cause_agreement:.3f}"
        )

    return SeatCalibrationReport(
        seat_id=seat.seat_id,
        vendor=seat.vendor,
        is_calibrated=(len(reasons) == 0),
        catch_rate=catch_est,
        kept_pass_rate=kept_est,
        cause_agreement=cause_est,
        floors=active_floors,
        disqualification_reasons=tuple(reasons),
    )


def calibrate_seat(
    seat: JudgeSeat,
    samples: Sequence[CalibrationSample],
    *,
    floors: CalibrationFloors | None = None,
    z: float = 1.96,
) -> SeatCalibrationReport:
    """Calibrate a seat over held-aside graded runs or expert-labelled turns."""
    seen_ids: set[str] = set()
    tp_fail = 0
    fn_fail = 0
    tn_pass = 0
    fp_pass = 0
    matched_causes = 0
    evaluated_failures = 0

    for sample in samples:
        if not isinstance(sample, CalibrationSample):
            raise TypeError("samples must contain CalibrationSample instances")
        if sample.sample_id in seen_ids:
            raise ValueError(f"Duplicate calibration sample_id {sample.sample_id!r}")
        seen_ids.add(sample.sample_id)

        if sample.ground_truth_failed:
            if sample.seat_flagged_fail:
                tp_fail += 1
            else:
                fn_fail += 1
            if sample.ground_truth_cause is not None and sample.ground_truth_cause.strip():
                evaluated_failures += 1
                gt_norm = sample.ground_truth_cause.strip().lower()
                pred_norm = (sample.seat_predicted_cause or "").strip().lower()
                if sample.seat_flagged_fail and pred_norm == gt_norm:
                    matched_causes += 1
        else:
            if sample.seat_flagged_fail:
                fp_pass += 1
            else:
                tn_pass += 1

    return calibrate_seat_from_counts(
        seat,
        tp_fail=tp_fail,
        fn_fail=fn_fail,
        tn_pass=tn_pass,
        fp_pass=fp_pass,
        matched_causes=matched_causes,
        total_evaluated_failures=evaluated_failures,
        floors=floors,
        z=z,
    )


def filter_calibrated_seat_ids(reports: Sequence[SeatCalibrationReport]) -> frozenset[str]:
    """Return frozenset of seat_ids passing all registered calibration floors."""
    if isinstance(reports, (str, bytes)) or not isinstance(reports, Iterable):
        raise TypeError("reports must be a sequence of SeatCalibrationReport instances")
    selected: list[str] = []
    for rep in reports:
        if not isinstance(rep, SeatCalibrationReport):
            raise TypeError("reports must contain SeatCalibrationReport instances")
        if rep.is_calibrated:
            selected.append(rep.seat_id)
    return frozenset(selected)


@dataclass(frozen=True)
class PromotedFinding:
    """Validated finding promoted by calibrated seat quorum or calibrated in-house confirmation."""

    finding_id: str
    category: str
    severity: str
    run_ids: frozenset[str]
    supporting_seat_ids: tuple[str, ...]
    promotion_rule: str  # "calibrated_quorum" or "outside_high_confirmed_by_in_house"
    summary: str
    canonical_tokens: tuple[str, ...]


def _issues_match(a: RaisedIssue, b: RaisedIssue) -> bool:
    if a.category != b.category:
        return False
    if not (a.run_ids & b.run_ids):
        return False
    toks_a = _content_tokens(a.summary)
    toks_b = _content_tokens(b.summary)
    return len(toks_a & toks_b) > 0


_SEVERITY_RANK: Mapping[str, int] = {"low": 1, "medium": 2, "high": 3}


def promote_findings(
    issues: Sequence[RaisedIssue],
    seats: Sequence[JudgeSeat],
    calibrated_seat_ids: Iterable[str],
    *,
    min_seat_quorum: int = 2,
) -> tuple[PromotedFinding, ...]:
    """Promote issues meeting >= 2 calibrated counted seats OR outside high-severity + in-house confirmation."""
    if isinstance(min_seat_quorum, bool) or not isinstance(min_seat_quorum, int) or min_seat_quorum < 2:
        raise ValueError("min_seat_quorum must be an integer >= 2")
    if isinstance(seats, (str, bytes)) or not isinstance(seats, Iterable):
        raise TypeError("seats must be a sequence of JudgeSeat instances")
    if isinstance(issues, (str, bytes)) or not isinstance(issues, Iterable):
        raise TypeError("issues must be a sequence of RaisedIssue instances")

    seat_by_id: dict[str, JudgeSeat] = {}
    for s in seats:
        if not isinstance(s, JudgeSeat):
            raise TypeError("seats must contain JudgeSeat instances")
        if s.seat_id in seat_by_id:
            raise ValueError(f"Duplicate seat_id {s.seat_id!r} in seats")
        seat_by_id[s.seat_id] = s

    validated_issues: list[RaisedIssue] = []
    for iss in issues:
        if not isinstance(iss, RaisedIssue):
            raise TypeError("issues must contain RaisedIssue instances")
        validated_issues.append(iss)
    issues = validated_issues

    calibrated = _validate_seat_id_iterable(calibrated_seat_ids, "calibrated_seat_ids")
    calibrated_counted_ids = {
        sid for sid, seat in seat_by_id.items() if (sid in calibrated) and (not seat.is_outside)
    }
    calibrated_in_house_ids = {
        sid for sid, seat in seat_by_id.items() if (sid in calibrated) and seat.is_in_house
    }

    counted_issues = [
        iss
        for iss in issues
        if (iss.seat_id in calibrated_counted_ids) and (not iss.is_outside_source)
    ]
    in_house_issues = [
        iss for iss in issues if (iss.seat_id in calibrated_in_house_ids)
    ]

    promoted: list[PromotedFinding] = []
    used_counted_indices: set[int] = set()

    n_cnt = len(counted_issues)
    for i in range(n_cnt):
        if i in used_counted_indices:
            continue
        cluster_indices = [i]
        cursor_idx = 0
        while cursor_idx < len(cluster_indices):
            curr = cluster_indices[cursor_idx]
            cursor_idx += 1
            for j in range(n_cnt):
                if j not in cluster_indices and j not in used_counted_indices:
                    if _issues_match(counted_issues[curr], counted_issues[j]):
                        cluster_indices.append(j)
        distinct_seats = sorted({counted_issues[idx].seat_id for idx in cluster_indices})
        distinct_vendors = {
            seat_by_id[sid].vendor.strip().lower()
            for sid in distinct_seats
            if sid in seat_by_id
        }
        if (
            len(distinct_seats) >= min_seat_quorum
            and len(distinct_vendors) >= min_seat_quorum
        ):
            for idx in cluster_indices:
                used_counted_indices.add(idx)
            cluster_objs = [counted_issues[idx] for idx in cluster_indices]
            max_sev = max((o.severity for o in cluster_objs), key=lambda s: _SEVERITY_RANK[s])
            merged_runs = frozenset().union(*(o.run_ids for o in cluster_objs))
            shared_tokens = set(_content_tokens(cluster_objs[0].summary))
            all_tokens: set[str] = set()
            for obj in cluster_objs:
                tset = _content_tokens(obj.summary)
                shared_tokens &= tset
                all_tokens |= tset
            canon_toks = tuple(sorted(shared_tokens if shared_tokens else all_tokens))
            promoted.append(
                PromotedFinding(
                    finding_id=f"finding-quorum-{len(promoted) + 1:03d}",
                    category=cluster_objs[0].category,
                    severity=max_sev,
                    run_ids=merged_runs,
                    supporting_seat_ids=tuple(distinct_seats),
                    promotion_rule="calibrated_quorum",
                    summary=cluster_objs[0].summary,
                    canonical_tokens=canon_toks,
                )
            )

    for iss in issues:
        seat_obj = seat_by_id.get(iss.seat_id)
        is_outside = iss.is_outside_source or (seat_obj is not None and seat_obj.is_outside)
        if not is_outside or iss.severity != "high":
            continue

        confirming_in_house: set[str] = set()
        confirmed_runs: set[str] = set()

        for ih_iss in in_house_issues:
            if ih_iss.severity != "high":
                continue
            if (
                iss.confirmed_by_in_house_seat_id is not None
                and ih_iss.seat_id != iss.confirmed_by_in_house_seat_id
            ):
                continue
            if _issues_match(iss, ih_iss):
                shared_runs = iss.run_ids & ih_iss.run_ids
                if shared_runs:
                    confirming_in_house.add(ih_iss.seat_id)
                    confirmed_runs.update(shared_runs)

        if confirming_in_house and confirmed_runs:
            confirmed_run_set = frozenset(confirmed_runs)
            supporters = tuple(sorted({iss.seat_id} | confirming_in_house))
            toks = tuple(sorted(_content_tokens(iss.summary)))
            already_covered = any(
                pf.category == iss.category
                and bool(pf.run_ids & confirmed_run_set)
                and bool(set(pf.canonical_tokens) & set(toks))
                for pf in promoted
            )
            if not already_covered:
                promoted.append(
                    PromotedFinding(
                        finding_id=f"finding-inhouse-{len(promoted) + 1:03d}",
                        category=iss.category,
                        severity="high",
                        run_ids=confirmed_run_set,
                        supporting_seat_ids=supporters,
                        promotion_rule="outside_high_confirmed_by_in_house",
                        summary=iss.summary,
                        canonical_tokens=toks,
                    )
                )

    return tuple(promoted)


@dataclass(frozen=True)
class ReviewVote:
    """Single seat review vote for veto-only R(Delta)."""

    seat_id: str
    vendor: str
    approve: bool
    issues: tuple[RaisedIssue, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not isinstance(self.seat_id, str) or not self.seat_id.strip():
            raise ValueError("seat_id must be a non-empty string")
        if not isinstance(self.vendor, str) or not self.vendor.strip():
            raise ValueError("vendor must be a non-empty string")
        if not isinstance(self.approve, bool):
            raise TypeError("approve must be a bool")
        if isinstance(self.issues, (str, bytes)) or not isinstance(self.issues, Iterable):
            raise TypeError("issues must be an iterable of RaisedIssue instances")
        issues_tuple = tuple(self.issues)
        for iss in issues_tuple:
            if not isinstance(iss, RaisedIssue):
                raise TypeError("issues must contain RaisedIssue instances")
            if iss.seat_id != self.seat_id:
                raise ValueError(
                    f"ReviewVote from seat {self.seat_id!r} cannot attach issue from {iss.seat_id!r}"
                )
            if iss.is_outside_source:
                raise ValueError("ReviewVote cannot attach outside-source issues")
        object.__setattr__(self, "issues", issues_tuple)


@dataclass(frozen=True)
class ReviewVetoResult:
    """Outcome of veto-only multi-vendor review R(Delta)."""

    approved: bool
    approvals: int
    total_counted: int
    quorum_met: bool
    majority_met: bool
    promoted_findings: tuple[PromotedFinding, ...]
    high_severity_blockers: tuple[PromotedFinding, ...]
    veto_reason: str | None = None


def evaluate_review_veto(
    votes: Sequence[ReviewVote],
    seats: Sequence[JudgeSeat],
    calibrated_seat_ids: Iterable[str],
    *,
    extra_issues: Sequence[RaisedIssue] = (),
    min_quorum: int = 2,
) -> ReviewVetoResult:
    """Evaluate R(Delta): requires calibrated quorum, majority approval, and zero high-severity blockers."""
    if isinstance(min_quorum, bool) or not isinstance(min_quorum, int) or min_quorum < 1:
        raise ValueError("min_quorum must be a positive integer")

    if isinstance(extra_issues, (str, bytes)) or not isinstance(extra_issues, Iterable):
        raise TypeError("extra_issues must be an iterable of RaisedIssue instances")
    validated_extra: list[RaisedIssue] = []
    for extra_iss in extra_issues:
        if not isinstance(extra_iss, RaisedIssue):
            raise TypeError("extra_issues must contain RaisedIssue instances")
        validated_extra.append(extra_iss)

    if isinstance(seats, (str, bytes)) or not isinstance(seats, Iterable):
        raise TypeError("seats must be a sequence of JudgeSeat instances")
    seat_by_id: dict[str, JudgeSeat] = {}
    for s in seats:
        if not isinstance(s, JudgeSeat):
            raise TypeError("seats must contain JudgeSeat instances")
        if s.seat_id in seat_by_id:
            raise ValueError(f"Duplicate seat_id {s.seat_id!r} in seats")
        seat_by_id[s.seat_id] = s
    calibrated = _validate_seat_id_iterable(calibrated_seat_ids, "calibrated_seat_ids")

    counted_votes: list[ReviewVote] = []
    seen_voters: set[str] = set()
    all_issues: list[RaisedIssue] = list(validated_extra)

    for vote in votes:
        if not isinstance(vote, ReviewVote):
            raise TypeError("votes must contain ReviewVote instances")
        if vote.seat_id in seen_voters:
            raise ValueError(f"Duplicate ReviewVote from seat_id {vote.seat_id!r}")
        seen_voters.add(vote.seat_id)
        seat_meta = seat_by_id.get(vote.seat_id)
        if (
            seat_meta is not None
            and (not seat_meta.is_outside)
            and (vote.seat_id in calibrated)
            and (vote.vendor.strip().lower() == seat_meta.vendor.strip().lower())
        ):
            counted_votes.append(vote)
            all_issues.extend(vote.issues)

    findings = promote_findings(all_issues, seats, calibrated)
    blockers = tuple(f for f in findings if f.severity == "high")

    total_counted = len(counted_votes)
    approvals = sum(1 for v in counted_votes if v.approve)
    distinct_vendors = {
        seat_by_id[v.seat_id].vendor.strip().lower()
        for v in counted_votes
        if v.seat_id in seat_by_id
    }
    quorum_met = (total_counted >= min_quorum) and (len(distinct_vendors) >= min_quorum)
    majority_met = quorum_met and (approvals > (total_counted / 2.0))

    veto_reason: str | None = None
    if not quorum_met:
        veto_reason = "insufficient_calibrated_review_quorum"
    elif blockers:
        veto_reason = f"high_severity_blocker:{blockers[0].finding_id}"
    elif not majority_met:
        veto_reason = "majority_approval_not_met"

    return ReviewVetoResult(
        approved=(quorum_met and majority_met and len(blockers) == 0),
        approvals=approvals,
        total_counted=total_counted,
        quorum_met=quorum_met,
        majority_met=majority_met,
        promoted_findings=findings,
        high_severity_blockers=blockers,
        veto_reason=veto_reason,
    )
