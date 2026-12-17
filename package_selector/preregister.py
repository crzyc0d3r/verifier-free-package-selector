"""Deterministic SHA-256 protocol pinning, amendment ledger, and V(Delta) fail-to-pass verifier."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
from types import MappingProxyType
from typing import Any, Mapping, Sequence

from .models import (
    AgentPackage,
    CheckOutcome,
    EvaluationCase,
    PackageCheck,
    TaskSuite,
    TaskSuiteResult,
)


def _normalize_for_canonical_json(obj: Any) -> Any:
    """Recursively normalize objects for deterministic JSON serialization without Python hash()."""
    if obj is None or isinstance(obj, (str, bool, int)):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float {obj!r} is forbidden in canonical serialization")
        return 0.0 if obj == 0.0 else obj
    if hasattr(obj, "canonical_dict") and callable(obj.canonical_dict):
        return _normalize_for_canonical_json(obj.canonical_dict())
    if isinstance(obj, Mapping):
        normalized_map: dict[str, Any] = {}
        for key, val in obj.items():
            if not isinstance(key, str):
                raise TypeError(f"Canonical mapping keys must be strings, got {type(key).__name__}")
            normalized_map[key] = _normalize_for_canonical_json(val)
        return {k: normalized_map[k] for k in sorted(normalized_map)}
    if isinstance(obj, (frozenset, set)):
        normalized_items = [_normalize_for_canonical_json(item) for item in obj]
        return sorted(
            normalized_items,
            key=lambda x: json.dumps(x, sort_keys=True, separators=(",", ":"), ensure_ascii=True),
        )
    if isinstance(obj, (list, tuple)):
        return [_normalize_for_canonical_json(item) for item in obj]
    raise TypeError(f"Unsupported type for canonical JSON serialization: {type(obj).__name__}")


def canonical_json_bytes(payload: Any) -> bytes:
    """Serialize payload into canonical UTF-8 JSON bytes independent of PYTHONHASHSEED."""
    normalized = _normalize_for_canonical_json(payload)
    encoded = json.dumps(
        normalized,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    return encoded.encode("utf-8")


def sha256_hex(payload: Any) -> str:
    """Compute deterministic SHA-256 hex digest over canonical JSON representation."""
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def _validate_unique_id_tuple(values: Sequence[str], field_name: str) -> tuple[str, ...]:
    if isinstance(values, (str, bytes, bytearray, set, frozenset)) or not isinstance(
        values, Sequence
    ):
        raise TypeError(
            f"{field_name} must be an ordered sequence of ID strings, not {type(values).__name__}"
        )
    result: list[str] = []
    seen: set[str] = set()
    for item in values:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"{field_name} entries must be non-empty strings, got {item!r}")
        if item in seen:
            raise ValueError(f"Duplicate identifier {item!r} in {field_name}")
        seen.add(item)
        result.append(item)
    return tuple(result)


DEFAULT_CALIBRATION_FLOORS: Mapping[str, float] = MappingProxyType(
    {
        "catch_rate": 0.70,
        "kept_pass_rate": 0.85,
        "cause_agreement": 0.65,
    }
)


@dataclass(frozen=True)
class AcceptanceProtocol:
    """Pre-registered acceptance criteria pinned via SHA-256 prior to evaluation."""

    protocol_id: str
    alpha: float = 0.025
    bootstrap_replicates: int = 2000
    mc_permutations: int = 10000
    exact_max_m: int = 16
    cluster_aware_permutation: bool = False
    pass_threshold: float = 0.6
    retrospective_mode: bool = False
    retrospective_drop_threshold: float = 0.20
    calibration_floors: Mapping[str, float] = field(
        default_factory=lambda: dict(DEFAULT_CALIBRATION_FLOORS)
    )
    fail_first_case_ids: tuple[str, ...] = field(default_factory=tuple)
    eval_case_ids: tuple[str, ...] = field(default_factory=tuple)
    negative_control_ids: tuple[str, ...] = field(default_factory=tuple)
    budget_cap: float = 100.0
    final_comparison_reserve: float = 20.0

    def __post_init__(self) -> None:
        if not isinstance(self.protocol_id, str) or not self.protocol_id.strip():
            raise ValueError("protocol_id must be a non-empty string")
        if isinstance(self.alpha, bool) or not isinstance(self.alpha, (int, float)):
            raise TypeError("alpha must be a float")
        alpha_f = float(self.alpha)
        if not math.isfinite(alpha_f) or not (0.0 < alpha_f < 1.0):
            raise ValueError(f"alpha must satisfy 0 < alpha < 1, got {self.alpha!r}")
        object.__setattr__(self, "alpha", alpha_f)

        for int_field, minimum in (
            ("bootstrap_replicates", 20),
            ("mc_permutations", 100),
            ("exact_max_m", 1),
        ):
            raw_val = getattr(self, int_field)
            if isinstance(raw_val, bool) or not isinstance(raw_val, int) or raw_val < minimum:
                raise ValueError(f"{int_field} must be an integer >= {minimum}, got {raw_val!r}")

        if not isinstance(self.cluster_aware_permutation, bool):
            raise TypeError("cluster_aware_permutation must be a bool")
        if not isinstance(self.retrospective_mode, bool):
            raise TypeError("retrospective_mode must be a bool")

        for float_field, low_exclusive, high_inclusive in (
            ("pass_threshold", 0.0, 1.0),
            ("retrospective_drop_threshold", 0.0, 100.0),
        ):
            raw_val = getattr(self, float_field)
            if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
                raise TypeError(f"{float_field} must be numeric")
            fval = float(raw_val)
            if not math.isfinite(fval) or not (low_exclusive < fval <= high_inclusive):
                raise ValueError(
                    f"{float_field} must be in ({low_exclusive}, {high_inclusive}], got {raw_val!r}"
                )
            object.__setattr__(self, float_field, fval)

        if not isinstance(self.calibration_floors, Mapping):
            raise TypeError("calibration_floors must be a mapping")
        floors_clean: dict[str, float] = {}
        for k, v in self.calibration_floors.items():
            if not isinstance(k, str) or not k.strip():
                raise ValueError("calibration_floors keys must be non-empty strings")
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise TypeError(f"calibration_floors[{k!r}] must be numeric")
            fv = float(v)
            if not math.isfinite(fv) or not (0.0 <= fv <= 1.0):
                raise ValueError(f"calibration_floors[{k!r}] must be in [0.0, 1.0]")
            floors_clean[k] = fv
        object.__setattr__(
            self,
            "calibration_floors",
            MappingProxyType({k: floors_clean[k] for k in sorted(floors_clean)}),
        )

        ff_ids = _validate_unique_id_tuple(self.fail_first_case_ids, "fail_first_case_ids")
        ev_ids = _validate_unique_id_tuple(self.eval_case_ids, "eval_case_ids")
        nc_ids = _validate_unique_id_tuple(self.negative_control_ids, "negative_control_ids")
        if set(ff_ids) & set(nc_ids):
            raise ValueError("fail_first_case_ids and negative_control_ids must be disjoint")
        if set(ev_ids) & set(nc_ids):
            raise ValueError("eval_case_ids and negative_control_ids must be disjoint")
        object.__setattr__(self, "fail_first_case_ids", ff_ids)
        object.__setattr__(self, "eval_case_ids", ev_ids)
        object.__setattr__(self, "negative_control_ids", nc_ids)

        if isinstance(self.budget_cap, bool) or not isinstance(self.budget_cap, (int, float)):
            raise TypeError("budget_cap must be numeric")
        if isinstance(self.final_comparison_reserve, bool) or not isinstance(
            self.final_comparison_reserve, (int, float)
        ):
            raise TypeError("final_comparison_reserve must be numeric")
        bcap = float(self.budget_cap)
        fres = float(self.final_comparison_reserve)
        if not math.isfinite(bcap) or bcap <= 0.0:
            raise ValueError("budget_cap must be finite and > 0")
        if not math.isfinite(fres) or fres < 0.0 or fres > bcap:
            raise ValueError("final_comparison_reserve must satisfy 0 <= reserve <= budget_cap")
        object.__setattr__(self, "budget_cap", bcap)
        object.__setattr__(self, "final_comparison_reserve", fres)

    def canonical_dict(self) -> dict[str, Any]:
        return {
            "protocol_id": self.protocol_id,
            "alpha": self.alpha,
            "bootstrap_replicates": self.bootstrap_replicates,
            "mc_permutations": self.mc_permutations,
            "exact_max_m": self.exact_max_m,
            "cluster_aware_permutation": self.cluster_aware_permutation,
            "pass_threshold": self.pass_threshold,
            "retrospective_mode": self.retrospective_mode,
            "retrospective_drop_threshold": self.retrospective_drop_threshold,
            "calibration_floors": dict(self.calibration_floors),
            "fail_first_case_ids": list(self.fail_first_case_ids),
            "eval_case_ids": list(self.eval_case_ids),
            "negative_control_ids": list(self.negative_control_ids),
            "budget_cap": self.budget_cap,
            "final_comparison_reserve": self.final_comparison_reserve,
        }

    def sha256_digest(self) -> str:
        return sha256_hex(self.canonical_dict())


@dataclass(frozen=True)
class ProtocolAmendment:
    """Single immutable hash-chained amendment record in the preregistration ledger."""

    sequence_index: int
    previous_protocol_sha256: str
    new_protocol_sha256: str
    previous_entry_sha256: str
    reason: str
    timestamp_utc: str
    changed_fields: tuple[str, ...]
    entry_sha256: str

    def canonical_payload_without_entry_hash(self) -> dict[str, Any]:
        return {
            "sequence_index": self.sequence_index,
            "previous_protocol_sha256": self.previous_protocol_sha256,
            "new_protocol_sha256": self.new_protocol_sha256,
            "previous_entry_sha256": self.previous_entry_sha256,
            "reason": self.reason,
            "timestamp_utc": self.timestamp_utc,
            "changed_fields": list(self.changed_fields),
        }


def _parse_iso8601_utc(timestamp_utc: str, field_name: str) -> datetime:
    if not isinstance(timestamp_utc, str) or not timestamp_utc.strip():
        raise ValueError(f"{field_name} must be a non-empty ISO-8601 UTC timestamp string")
    raw = timestamp_utc.strip()
    normalized = raw[:-1] + "+00:00" if raw.endswith(("Z", "z")) else raw
    try:
        dt = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise ValueError(f"Invalid ISO-8601 timestamp for {field_name}: {timestamp_utc!r}") from exc
    if dt.tzinfo is None:
        raise ValueError(f"{field_name} must include an explicit UTC timezone offset or 'Z'")
    return dt.astimezone(timezone.utc)


class PreregistrationLedger:
    """Append-only SHA-256 protocol pin and hash-chained amendment ledger."""

    def __init__(self, initial_protocol: AcceptanceProtocol, launched_at_utc: str = "1970-01-01T00:00:00Z") -> None:
        if not isinstance(initial_protocol, AcceptanceProtocol):
            raise TypeError("initial_protocol must be an AcceptanceProtocol")
        launched_dt = _parse_iso8601_utc(launched_at_utc, "launched_at_utc")
        self._initial_protocol = initial_protocol
        self._active_protocol = initial_protocol
        self._launched_at_utc = launched_at_utc.strip()
        self._launched_dt = launched_dt
        self._last_timestamp_dt = launched_dt
        self._initial_sha256 = initial_protocol.sha256_digest()
        self._genesis_entry_sha256 = sha256_hex(
            {
                "genesis_protocol_sha256": self._initial_sha256,
                "launched_at_utc": self._launched_at_utc,
            }
        )
        self._amendments: list[ProtocolAmendment] = []

    @property
    def initial_protocol(self) -> AcceptanceProtocol:
        return self._initial_protocol

    @property
    def active_protocol(self) -> AcceptanceProtocol:
        return self._active_protocol

    @property
    def initial_protocol_sha256(self) -> str:
        return self._initial_sha256

    @property
    def active_protocol_sha256(self) -> str:
        return self._active_protocol.sha256_digest()

    @property
    def amendments(self) -> tuple[ProtocolAmendment, ...]:
        return tuple(self._amendments)

    @property
    def is_amended(self) -> bool:
        return len(self._amendments) > 0

    def amend(
        self,
        new_protocol: AcceptanceProtocol,
        *,
        reason: str,
        timestamp_utc: str | None = None,
    ) -> ProtocolAmendment:
        """Append a documented protocol amendment to the cryptographic chain."""
        if not isinstance(new_protocol, AcceptanceProtocol):
            raise TypeError("new_protocol must be an AcceptanceProtocol")
        if new_protocol.protocol_id != self._initial_protocol.protocol_id:
            raise ValueError(
                f"Cannot change pinned protocol_id from {self._initial_protocol.protocol_id!r} "
                f"to {new_protocol.protocol_id!r}"
            )
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("Amendment reason must be a non-empty string")
        if timestamp_utc is None:
            amend_dt = self._last_timestamp_dt + timedelta(seconds=1)
            resolved_ts = amend_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        else:
            amend_dt = _parse_iso8601_utc(timestamp_utc, "timestamp_utc")
            if amend_dt < self._last_timestamp_dt:
                raise ValueError(
                    f"Amendment timestamp_utc {timestamp_utc!r} cannot precede previous ledger "
                    f"timestamp {self._last_timestamp_dt.isoformat()}"
                )
            resolved_ts = timestamp_utc.strip()

        old_dict = self._active_protocol.canonical_dict()
        new_dict = new_protocol.canonical_dict()
        changed = tuple(sorted(k for k in new_dict if old_dict.get(k) != new_dict.get(k)))
        if not changed:
            raise ValueError("Cannot record amendment when protocol content is identical")

        prev_proto_sha = self._active_protocol.sha256_digest()
        new_proto_sha = new_protocol.sha256_digest()
        prev_entry_sha = (
            self._amendments[-1].entry_sha256 if self._amendments else self._genesis_entry_sha256
        )
        seq_idx = len(self._amendments) + 1

        provisional_payload = {
            "sequence_index": seq_idx,
            "previous_protocol_sha256": prev_proto_sha,
            "new_protocol_sha256": new_proto_sha,
            "previous_entry_sha256": prev_entry_sha,
            "reason": reason.strip(),
            "timestamp_utc": resolved_ts,
            "changed_fields": list(changed),
        }
        entry_sha = sha256_hex(provisional_payload)
        record = ProtocolAmendment(
            sequence_index=seq_idx,
            previous_protocol_sha256=prev_proto_sha,
            new_protocol_sha256=new_proto_sha,
            previous_entry_sha256=prev_entry_sha,
            reason=reason.strip(),
            timestamp_utc=resolved_ts,
            changed_fields=changed,
            entry_sha256=entry_sha,
        )
        self._amendments.append(record)
        self._active_protocol = new_protocol
        self._last_timestamp_dt = amend_dt
        return record

    def verify_integrity(self) -> bool:
        """Verify genesis digest, protocol_id immutability, monotonic timestamps, and hash chain."""
        if self._initial_protocol.sha256_digest() != self._initial_sha256:
            return False
        if self._active_protocol.protocol_id != self._initial_protocol.protocol_id:
            return False
        try:
            prev_dt = _parse_iso8601_utc(self._launched_at_utc, "launched_at_utc")
        except ValueError:
            return False
        expected_genesis = sha256_hex(
            {
                "genesis_protocol_sha256": self._initial_sha256,
                "launched_at_utc": self._launched_at_utc,
            }
        )
        if self._genesis_entry_sha256 != expected_genesis:
            return False
        expected_prev_proto = self._initial_sha256
        expected_prev_entry = expected_genesis
        for idx, item in enumerate(self._amendments, start=1):
            if item.sequence_index != idx:
                return False
            if "protocol_id" in item.changed_fields:
                return False
            try:
                curr_dt = _parse_iso8601_utc(item.timestamp_utc, "timestamp_utc")
            except ValueError:
                return False
            if curr_dt < prev_dt:
                return False
            prev_dt = curr_dt
            if item.previous_protocol_sha256 != expected_prev_proto:
                return False
            if item.previous_entry_sha256 != expected_prev_entry:
                return False
            recomputed = sha256_hex(item.canonical_payload_without_entry_hash())
            if recomputed != item.entry_sha256:
                return False
            expected_prev_proto = item.new_protocol_sha256
            expected_prev_entry = item.entry_sha256
        return self._active_protocol.sha256_digest() == expected_prev_proto

    def build_report_header(self) -> dict[str, Any]:
        """Hash pinned acceptance criteria into an evaluation report header before running."""
        if not self.verify_integrity():
            raise RuntimeError("PreregistrationLedger integrity check failed")
        chain_tip = (
            self._amendments[-1].entry_sha256 if self._amendments else self._genesis_entry_sha256
        )
        header = {
            "protocol_id": self._active_protocol.protocol_id,
            "launched_at_utc": self._launched_at_utc,
            "initial_protocol_sha256": self._initial_sha256,
            "active_protocol_sha256": self.active_protocol_sha256,
            "ledger_chain_tip_sha256": chain_tip,
            "is_amended": self.is_amended,
            "amendment_count": len(self._amendments),
            "amendments": [
                {
                    "sequence_index": a.sequence_index,
                    "reason": a.reason,
                    "timestamp_utc": a.timestamp_utc,
                    "changed_fields": list(a.changed_fields),
                    "entry_sha256": a.entry_sha256,
                }
                for a in self._amendments
            ],
        }
        header["report_header_sha256"] = sha256_hex(header)
        return header


@dataclass(frozen=True)
class StagedFailFirstSuite:
    """Verified fail-first TaskSuite confirmed to fail on incumbent theta_k at staging time."""

    incumbent_sha256: str
    suite: TaskSuite
    incumbent_result: TaskSuiteResult


def stage_fail_first_cases(
    incumbent: AgentPackage, cases: Sequence[EvaluationCase], *, suite_id: str = "staged-fail-first"
) -> StagedFailFirstSuite:
    """Stage fail-first cases, rejecting any case that already passes on incumbent theta_k."""
    suite = TaskSuite(suite_id=suite_id, cases=tuple(cases))
    inc_res = suite.evaluate(incumbent)
    already_passing = [c.case_id for c in inc_res.case_results if c.passed]
    if already_passing:
        raise ValueError(
            f"Cannot stage fail-first cases that already pass on incumbent: {already_passing}"
        )
    return StagedFailFirstSuite(
        incumbent_sha256=incumbent.sha256_digest(),
        suite=suite,
        incumbent_result=inc_res,
    )


@dataclass(frozen=True)
class FailToPassResult:
    """Result of V(Delta) = !T(theta_k) & T(theta_k + Delta) & CI(theta_k + Delta)."""

    passed: bool
    incumbent_failed: bool
    candidate_passed: bool
    ci_passed: bool
    incumbent_score: float
    candidate_score: float
    ci_score: float
    ci_outcomes: tuple[CheckOutcome, ...]
    incumbent_suite_result: TaskSuiteResult
    candidate_suite_result: TaskSuiteResult
    rejection_reason: str | None = None


def verify_fail_to_pass(
    incumbent: AgentPackage,
    candidate: AgentPackage,
    fail_first_suite: TaskSuite,
    ci_checks: Sequence[PackageCheck] = (),
    *,
    require_every_case_fail_on_incumbent: bool = True,
) -> FailToPassResult:
    """Evaluate V(Delta) = (!T|_{theta_k}) & T|_{theta_k+Delta} & CI(theta_k+Delta)."""
    if not isinstance(incumbent, AgentPackage) or not isinstance(candidate, AgentPackage):
        raise TypeError("incumbent and candidate must be AgentPackage instances")
    if not isinstance(fail_first_suite, TaskSuite):
        raise TypeError("fail_first_suite must be a TaskSuite")
    if not isinstance(require_every_case_fail_on_incumbent, bool):
        raise TypeError("require_every_case_fail_on_incumbent must be a bool")
    if isinstance(ci_checks, (str, bytes)):
        raise TypeError("ci_checks must be a sequence of PackageCheck instances")
    effective_ci = tuple(ci_checks)
    for chk in effective_ci:
        if not isinstance(chk, PackageCheck):
            raise TypeError("ci_checks must contain PackageCheck instances")

    inc_res = fail_first_suite.evaluate(incumbent)
    cand_res = fail_first_suite.evaluate(candidate)

    if require_every_case_fail_on_incumbent:
        incumbent_failed = all(not c.passed for c in inc_res.case_results)
    else:
        incumbent_failed = not inc_res.passed

    candidate_passed = cand_res.passed

    if effective_ci:
        ci_outcomes = tuple(chk.evaluate(candidate, 0) for chk in effective_ci)
        ci_passed = all(out.passed and out.error is None for out in ci_outcomes)
        ci_score = sum(out.score for out in ci_outcomes) / len(ci_outcomes)
    else:
        structural_ok = len(candidate.system_prompt.strip()) > 0
        default_outcome = CheckOutcome(
            check_id="ci_default_nonempty_prompt",
            score=1.0 if structural_ok else 0.0,
            passed=structural_ok,
            error=None,
        )
        ci_outcomes = (default_outcome,)
        ci_passed = structural_ok
        ci_score = default_outcome.score

    rejection_reason: str | None = None
    if not incumbent_failed:
        rejection_reason = "fail_first_already_passes_on_incumbent"
    elif not candidate_passed:
        rejection_reason = "fail_first_still_fails_on_candidate"
    elif not ci_passed:
        rejection_reason = "ci_checks_failed_on_candidate"

    overall_passed = incumbent_failed and candidate_passed and ci_passed
    return FailToPassResult(
        passed=overall_passed,
        incumbent_failed=incumbent_failed,
        candidate_passed=candidate_passed,
        ci_passed=ci_passed,
        incumbent_score=inc_res.mean_score,
        candidate_score=cand_res.mean_score,
        ci_score=ci_score,
        ci_outcomes=ci_outcomes,
        incumbent_suite_result=inc_res,
        candidate_suite_result=cand_res,
        rejection_reason=rejection_reason,
    )
