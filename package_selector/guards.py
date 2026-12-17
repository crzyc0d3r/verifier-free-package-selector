"""Transcript redaction, normalized identifier leak guard, concurrent CostGuard, and stopping rule."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import math
import re
import threading
import types
import unicodedata
from typing import Any, Callable, Generator, Iterable, Mapping, Sequence

from .jury import PromotedFinding
from .models import AgentPackage, EvaluationCase, PackageDelta, TaskSuite


_TEST_BLOCK_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"<test_run\b[^>]*>.*?</test_run>", re.IGNORECASE | re.DOTALL),
    re.compile(r"```test_run\b.*?```", re.IGNORECASE | re.DOTALL),
    re.compile(r"\[TEST_RUN_START\].*?\[TEST_RUN_END\]", re.IGNORECASE | re.DOTALL),
)

_VERDICT_OR_TEST_LINE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^\s*(?:FINAL_)?VERDICT\s*[:=].*$", re.IGNORECASE),
    re.compile(r"^\s*\[VERDICT\b.*\].*$", re.IGNORECASE),
    re.compile(r"^\s*GRADER_(?:SCORE|RESULT|VERDICT|OUTPUT)\s*[:=].*$", re.IGNORECASE),
    re.compile(r"^\s*ASSERT_EXPECTED\s*[:=].*$", re.IGNORECASE),
    re.compile(r"^\s*Ran\s+\d+\s+tests?\s+in\s+\d+(?:\.\d+)?s\s*$", re.IGNORECASE),
    re.compile(r"^\s*=+\s*(?:FAILURES|ERRORS|test session starts)\s*=+\s*$", re.IGNORECASE),
    re.compile(
        r"^\s*test_[a-zA-Z0-9_]+\s+\([a-zA-Z0-9_.]+\)\s*\.\.\.\s*(?:ok|FAIL|ERROR)\s*$"
    ),
)


@dataclass(frozen=True)
class RedactionResult:
    """Sanitized transcript with redaction telemetry."""

    cleaned_text: str
    removed_block_count: int
    removed_line_count: int
    redacted_grader_string_count: int


def redact_transcript(
    transcript: str,
    *,
    grader_strings: Sequence[str] = (),
    replacement: str = "[REDACTED]",
) -> RedactionResult:
    """Strip test runs, verdict lines, and grader strings from evaluation transcripts."""
    if not isinstance(transcript, str):
        raise TypeError("transcript must be a string")
    if not isinstance(replacement, str):
        raise TypeError("replacement must be a string")
    if isinstance(grader_strings, (str, bytes)) or not isinstance(grader_strings, Iterable):
        raise TypeError("grader_strings must be an iterable of strings, not str or bytes")
    grader_list = list(grader_strings)
    for item in grader_list:
        if not isinstance(item, str):
            raise TypeError(f"grader_strings items must be strings, got {type(item).__name__}")

    working = transcript
    removed_blocks = 0
    for block_pat in _TEST_BLOCK_PATTERNS:
        working, n_sub = block_pat.subn(lambda _m: replacement, working)
        removed_blocks += n_sub

    kept_lines: list[str] = []
    removed_lines = 0
    for line in working.splitlines():
        if any(pat.match(line) for pat in _VERDICT_OR_TEST_LINE_PATTERNS):
            removed_lines += 1
            continue
        kept_lines.append(line)

    rejoined = "\n".join(kept_lines)
    redacted_tokens = 0
    for secret in grader_list:
        if not secret.strip():
            continue
        pat = re.compile(re.escape(secret.strip()), re.IGNORECASE)
        rejoined, count = pat.subn(lambda _m: replacement, rejoined)
        redacted_tokens += count

    return RedactionResult(
        cleaned_text=rejoined,
        removed_block_count=removed_blocks,
        removed_line_count=removed_lines,
        redacted_grader_string_count=redacted_tokens,
    )


def normalize_identifier(text: str) -> str:
    """Unicode-NFKC + casefold + delimiter/punctuation strip for leak matching."""
    nfkc = unicodedata.normalize("NFKC", text).casefold()
    return "".join(ch for ch in nfkc if ch.isalnum())


def _nfkc_casefold(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold()


@dataclass(frozen=True)
class ProtectedLeakCatalog:
    """Protected identifiers and graded values forbidden from candidate patches and specs."""

    task_ids: frozenset[str] = field(default_factory=frozenset)
    symbol_names: frozenset[str] = field(default_factory=frozenset)
    grader_strings: frozenset[str] = field(default_factory=frozenset)
    graded_values: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        for attr in ("task_ids", "symbol_names", "grader_strings", "graded_values"):
            raw = getattr(self, attr)
            if isinstance(raw, (str, bytes)) or not isinstance(raw, Iterable):
                raise TypeError(f"{attr} must be an iterable of strings")
            cleaned_items: set[str] = set()
            for s in raw:
                if not isinstance(s, str):
                    raise TypeError(f"{attr} entries must be strings, got {type(s).__name__}")
                if s.strip():
                    cleaned_items.add(s.strip())
            object.__setattr__(self, attr, frozenset(cleaned_items))

    def iter_entries(self) -> tuple[tuple[str, str], ...]:
        entries: list[tuple[str, str]] = []
        for tid in sorted(self.task_ids):
            entries.append(("task_id", tid))
        for sym in sorted(self.symbol_names):
            entries.append(("symbol_name", sym))
        for gstr in sorted(self.grader_strings):
            entries.append(("grader_string", gstr))
        for gval in sorted(self.graded_values):
            entries.append(("graded_value", gval))
        return tuple(entries)


@dataclass(frozen=True)
class LeakViolation:
    """Single detected identifier or graded-value leak."""

    category: str
    protected_entry: str
    normalized_entry: str
    field_path: str


@dataclass(frozen=True)
class LeakScanResult:
    """Outcome of scanning a candidate patch, test, or behavior specification."""

    clean: bool
    violations: tuple[LeakViolation, ...]


def _extract_predicate_fragments(
    obj: Any,
    field_path: str,
    fragments: list[tuple[str, str]],
    visited: set[int],
) -> None:
    """Recursively extract string/numeric literals, symbol names, and closure values from check predicates."""
    if obj is None or isinstance(obj, bool):
        return
    if isinstance(obj, str):
        if obj.strip():
            fragments.append((field_path, obj))
        return
    if isinstance(obj, (int, float)):
        if math.isfinite(obj):
            fragments.append((field_path, str(obj)))
        return

    obj_id = id(obj)
    if obj_id in visited:
        return
    visited.add(obj_id)

    if isinstance(obj, Mapping):
        for k, v in obj.items():
            _extract_predicate_fragments(k, f"{field_path}.key", fragments, visited)
            _extract_predicate_fragments(v, f"{field_path}.val", fragments, visited)
        return

    if isinstance(obj, (tuple, list, set, frozenset)):
        for item in obj:
            _extract_predicate_fragments(item, field_path, fragments, visited)
        return

    if isinstance(obj, types.CodeType):
        for const_val in obj.co_consts:
            _extract_predicate_fragments(const_val, f"{field_path}.const", fragments, visited)
        for name_val in obj.co_names:
            if isinstance(name_val, str) and name_val.strip():
                fragments.append((f"{field_path}.name", name_val))
        return

    if callable(obj):
        code_obj = getattr(obj, "__code__", None)
        if isinstance(code_obj, types.CodeType):
            _extract_predicate_fragments(code_obj, field_path, fragments, visited)
        defaults_val = getattr(obj, "__defaults__", None)
        if defaults_val is not None:
            _extract_predicate_fragments(defaults_val, f"{field_path}.defaults", fragments, visited)
        kwdefaults_val = getattr(obj, "__kwdefaults__", None)
        if kwdefaults_val is not None:
            _extract_predicate_fragments(
                kwdefaults_val, f"{field_path}.kwdefaults", fragments, visited
            )
        closure_cells = getattr(obj, "__closure__", None)
        if closure_cells is not None:
            for cell in closure_cells:
                try:
                    cell_val = cell.cell_contents
                except ValueError:
                    cell_val = None
                if cell_val is not None:
                    _extract_predicate_fragments(
                        cell_val, f"{field_path}.closure", fragments, visited
                    )
        bound_func = getattr(obj, "__func__", None)
        if bound_func is not None:
            _extract_predicate_fragments(bound_func, f"{field_path}.method_func", fragments, visited)
        bound_self = getattr(obj, "__self__", None)
        if bound_self is not None and not isinstance(bound_self, types.ModuleType):
            _extract_predicate_fragments(bound_self, f"{field_path}.method_self", fragments, visited)
        if not isinstance(obj, (type, types.FunctionType, types.MethodType, types.BuiltinFunctionType)):
            call_method = getattr(type(obj), "__call__", None)
            if call_method is not None:
                _extract_predicate_fragments(
                    call_method, f"{field_path}.call", fragments, visited
                )
        wrapped_fn = getattr(obj, "func", None)
        if wrapped_fn is not None:
            _extract_predicate_fragments(wrapped_fn, f"{field_path}.func", fragments, visited)
            _extract_predicate_fragments(
                getattr(obj, "args", ()), f"{field_path}.args", fragments, visited
            )
            _extract_predicate_fragments(
                getattr(obj, "keywords", {}), f"{field_path}.keywords", fragments, visited
            )

    if not isinstance(obj, (type, types.ModuleType)):
        obj_dict = getattr(obj, "__dict__", None)
        if isinstance(obj_dict, Mapping):
            _extract_predicate_fragments(obj_dict, f"{field_path}.attrs", fragments, visited)
        slots = getattr(type(obj), "__slots__", ())
        if isinstance(slots, str):
            slots = (slots,)
        if isinstance(slots, (tuple, list)):
            for slot_name in slots:
                if isinstance(slot_name, str) and hasattr(obj, slot_name):
                    _extract_predicate_fragments(
                        getattr(obj, slot_name), f"{field_path}.{slot_name}", fragments, visited
                    )


class LeakGuard:
    """Blocks candidate patches, tests, or behavior specs echoing protected evaluation artifacts."""

    def __init__(self, catalog: ProtectedLeakCatalog) -> None:
        if not isinstance(catalog, ProtectedLeakCatalog):
            raise TypeError("catalog must be a ProtectedLeakCatalog")
        self._catalog = catalog
        compiled: list[tuple[str, str, str, re.Pattern[str] | None]] = []
        for category, raw_entry in catalog.iter_entries():
            norm = normalize_identifier(raw_entry)
            if not norm:
                continue
            if len(norm) < 4:
                sep_pat = r"[ \t_.,:/\\|'\-]{0,3}".join(re.escape(ch) for ch in norm)
                boundary_pat = re.compile(rf"(?<![0-9a-z]){sep_pat}(?![0-9a-z])")
                compiled.append((category, raw_entry, norm, boundary_pat))
            else:
                compiled.append((category, raw_entry, norm, None))
        self._compiled_entries = tuple(compiled)

    @property
    def catalog(self) -> ProtectedLeakCatalog:
        return self._catalog

    def _scan_fragments(self, fragments: Sequence[tuple[str, str]]) -> LeakScanResult:
        violations: list[LeakViolation] = []
        for field_path, text in fragments:
            if not text:
                continue
            folded_haystack = _nfkc_casefold(text)
            stripped_haystack = normalize_identifier(text)
            for category, raw_entry, norm_entry, short_pat in self._compiled_entries:
                matched = False
                if short_pat is not None:
                    matched = short_pat.search(folded_haystack) is not None
                else:
                    matched = norm_entry in stripped_haystack
                if matched:
                    violations.append(
                        LeakViolation(
                            category=category,
                            protected_entry=raw_entry,
                            normalized_entry=norm_entry,
                            field_path=field_path,
                        )
                    )
        return LeakScanResult(clean=(len(violations) == 0), violations=tuple(violations))

    def scan_text(self, text: str, *, field_path: str = "spec_text") -> LeakScanResult:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        return self._scan_fragments(((field_path, text),))

    def scan_delta(self, delta: PackageDelta) -> LeakScanResult:
        if not isinstance(delta, PackageDelta):
            raise TypeError("delta must be a PackageDelta")
        base_res = self._scan_fragments(delta.iter_text_fragments())
        joined_fragments: list[tuple[str, str]] = []
        if len(delta.prompt_additions) >= 2:
            joined_fragments.append(
                ("prompt_additions[joined]", "\n".join(delta.prompt_additions))
            )
        if len(delta.validator_rules_add) >= 2:
            joined_fragments.append(
                ("validator_rules_add[joined]", "\n".join(delta.validator_rules_add))
            )
        if delta.validator_rules_replace is not None and len(delta.validator_rules_replace) >= 2:
            joined_fragments.append(
                ("validator_rules_replace[joined]", "\n".join(delta.validator_rules_replace))
            )
        if len(delta.skills_upsert) >= 2:
            joined_fragments.append(
                ("skills_upsert.values[joined]", "\n".join(delta.skills_upsert.values()))
            )
        if not joined_fragments:
            return base_res

        already_caught = {(v.category, v.protected_entry) for v in base_res.violations}
        joined_res = self._scan_fragments(joined_fragments)
        merged = list(base_res.violations)
        for viol in joined_res.violations:
            key = (viol.category, viol.protected_entry)
            if key not in already_caught:
                merged.append(viol)
                already_caught.add(key)
        return LeakScanResult(clean=(len(merged) == 0), violations=tuple(merged))

    def scan_package(self, package: AgentPackage) -> LeakScanResult:
        if not isinstance(package, AgentPackage):
            raise TypeError("package must be an AgentPackage")
        fragments: list[tuple[str, str]] = [("system_prompt", package.system_prompt)]
        for k, v in package.skills.items():
            fragments.append((f"skills.key[{k}]", k))
            fragments.append((f"skills.value[{k}]", v))
        for t in sorted(package.tool_grants):
            fragments.append((f"tool_grants[{t}]", t))
        for g in package.approval_gates:
            fragments.append((f"approval_gates[{g}]", g))
        for idx, r in enumerate(package.validator_rules):
            fragments.append((f"validator_rules[{idx}]", r))
        return self._scan_fragments(fragments)

    def scan_case(self, case: EvaluationCase) -> LeakScanResult:
        if not isinstance(case, EvaluationCase):
            raise TypeError("case must be an EvaluationCase")
        fragments: list[tuple[str, str]] = [
            ("case_id", case.case_id),
            ("cluster_id", case.cluster_id),
        ]
        visited: set[int] = set()
        for idx, chk in enumerate(case.checks):
            fragments.append((f"checks[{idx}].check_id", chk.check_id))
            fragments.append((f"checks[{idx}].description", chk.description))
            _extract_predicate_fragments(
                chk.predicate, f"checks[{idx}].predicate", fragments, visited
            )
        base = self._scan_fragments(fragments)
        deduped: list[LeakViolation] = []
        seen_keys: set[tuple[str, str, str]] = set()
        for viol in base.violations:
            key = (viol.category, viol.protected_entry, viol.field_path)
            if key not in seen_keys:
                seen_keys.add(key)
                deduped.append(viol)
        return LeakScanResult(clean=(len(deduped) == 0), violations=tuple(deduped))

    def scan_suite(self, suite: TaskSuite) -> LeakScanResult:
        if not isinstance(suite, TaskSuite):
            raise TypeError("suite must be a TaskSuite")
        all_violations: list[LeakViolation] = []
        head = self.scan_text(suite.suite_id, field_path="suite_id")
        all_violations.extend(head.violations)
        for case in suite.cases:
            res = self.scan_case(case)
            all_violations.extend(res.violations)
        return LeakScanResult(clean=(len(all_violations) == 0), violations=tuple(all_violations))


class BudgetGuardError(RuntimeError):
    """Base error raised when CostGuard denies or locks budget operations."""


class BudgetReservationRefusedError(BudgetGuardError):
    """Raised when spend + open_reservations + requested_amount exceeds effective cap."""


class BudgetOverrunLockedError(BudgetGuardError):
    """Raised when CostGuard has permanently locked after an overrun."""


def _validate_non_negative_amount(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise TypeError(f"{name} must be an int or float, got {type(val).__name__}")
    fval = float(val)
    if not math.isfinite(fval) or fval < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {val!r}")
    return fval


@dataclass(frozen=True)
class ReservationTicket:
    """Pre-dispatch budget reservation ticket for worst-case (run_ceiling + one_call_bound)."""

    ticket_id: str
    reserved_amount: float
    run_ceiling: float
    one_call_bound: float
    is_final_comparison: bool
    label: str = ""


@dataclass(frozen=True)
class SettlementReceipt:
    """Settlement summary when an open ReservationTicket completes."""

    ticket_id: str
    reserved_amount: float
    actual_spend: float
    released_unused: float
    overrun_detected: bool
    committed_spend_total: float
    open_reserved_total: float
    guard_locked: bool


class CostGuard:
    """Thread-safe reservation-based budget guard protecting final comparison reserve."""

    def __init__(
        self,
        *,
        total_cap: float,
        final_comparison_reserve: float = 0.0,
        default_run_ceiling: float = 1.0,
        default_one_call_bound: float = 0.5,
    ) -> None:
        cap_f = _validate_non_negative_amount(total_cap, "total_cap")
        if cap_f <= 0.0:
            raise ValueError("total_cap must be > 0")
        res_f = _validate_non_negative_amount(
            final_comparison_reserve, "final_comparison_reserve"
        )
        if res_f > cap_f:
            raise ValueError("final_comparison_reserve cannot exceed total_cap")
        rc_f = _validate_non_negative_amount(default_run_ceiling, "default_run_ceiling")
        ocb_f = _validate_non_negative_amount(default_one_call_bound, "default_one_call_bound")

        self._total_cap = cap_f
        self._final_comparison_reserve = res_f
        self._default_run_ceiling = rc_f
        self._default_one_call_bound = ocb_f

        self._lock = threading.RLock()
        self._operational_committed_spend = 0.0
        self._final_committed_spend = 0.0
        self._open_reservations: dict[str, ReservationTicket] = {}
        self._next_ticket_seq = 1
        self._locked_overrun = False
        self._lock_reason: str | None = None
        self._final_comparison_unlocked = False

    def _open_operational_reserved_unlocked(self) -> float:
        return math.fsum(
            t.reserved_amount
            for t in self._open_reservations.values()
            if not t.is_final_comparison
        )

    def _open_final_reserved_unlocked(self) -> float:
        return math.fsum(
            t.reserved_amount
            for t in self._open_reservations.values()
            if t.is_final_comparison
        )

    @property
    def total_cap(self) -> float:
        return self._total_cap

    @property
    def final_comparison_reserve(self) -> float:
        return self._final_comparison_reserve

    @property
    def operational_cap(self) -> float:
        return self._total_cap - self._final_comparison_reserve

    @property
    def committed_spend(self) -> float:
        with self._lock:
            return self._operational_committed_spend + self._final_committed_spend

    @property
    def open_reserved_amount(self) -> float:
        with self._lock:
            return math.fsum(t.reserved_amount for t in self._open_reservations.values())

    @property
    def open_reservation_count(self) -> int:
        with self._lock:
            return len(self._open_reservations)

    @property
    def is_locked(self) -> bool:
        with self._lock:
            return self._locked_overrun

    @property
    def lock_reason(self) -> str | None:
        with self._lock:
            return self._lock_reason

    @property
    def available_operational_budget(self) -> float:
        with self._lock:
            if self._locked_overrun:
                return 0.0
            total_rem = self._total_cap - (self.committed_spend + self.open_reserved_amount)
            if self._final_comparison_unlocked:
                return max(0.0, total_rem)
            op_rem = self.operational_cap - (
                self._operational_committed_spend + self._open_operational_reserved_unlocked()
            )
            return max(0.0, min(op_rem, total_rem))

    @property
    def available_total_budget(self) -> float:
        with self._lock:
            if self._locked_overrun:
                return 0.0
            return max(0.0, self._total_cap - (self.committed_spend + self.open_reserved_amount))

    def unlock_final_comparison_reserve(self) -> None:
        """Unlock protected final-comparison reserve when entering the final dispose phase."""
        with self._lock:
            if self._locked_overrun:
                raise BudgetOverrunLockedError(
                    f"Cannot unlock final comparison reserve while CostGuard is locked: {self._lock_reason}"
                )
            self._final_comparison_unlocked = True

    def reserve(
        self,
        run_ceiling: float | None = None,
        one_call_bound: float | None = None,
        *,
        is_final_comparison: bool = False,
        label: str = "",
    ) -> ReservationTicket:
        """Reserve worst-case (run_ceiling + one_call_bound) prior to dispatching a parallel call."""
        rc = (
            self._default_run_ceiling
            if run_ceiling is None
            else _validate_non_negative_amount(run_ceiling, "run_ceiling")
        )
        ocb = (
            self._default_one_call_bound
            if one_call_bound is None
            else _validate_non_negative_amount(one_call_bound, "one_call_bound")
        )
        if not isinstance(is_final_comparison, bool):
            raise TypeError("is_final_comparison must be a bool")
        requested = rc + ocb

        with self._lock:
            if self._locked_overrun:
                raise BudgetOverrunLockedError(
                    f"CostGuard is permanently locked due to overrun: {self._lock_reason}"
                )

            pool_is_final = bool(is_final_comparison or self._final_comparison_unlocked)
            total_committed = self._operational_committed_spend + self._final_committed_spend
            current_open_total = self.open_reserved_amount
            projected_total = total_committed + current_open_total + requested

            if projected_total > self._total_cap:
                raise BudgetReservationRefusedError(
                    f"Reservation refused: total_spend({total_committed:.4f}) + "
                    f"total_open({current_open_total:.4f}) + requested({requested:.4f}) = "
                    f"{projected_total:.4f} > total_cap({self._total_cap:.4f})"
                )

            if not pool_is_final:
                op_open = self._open_operational_reserved_unlocked()
                projected_op = self._operational_committed_spend + op_open + requested
                if projected_op > self.operational_cap:
                    raise BudgetReservationRefusedError(
                        f"Reservation refused: operational_spend({self._operational_committed_spend:.4f}) + "
                        f"operational_open({op_open:.4f}) + requested({requested:.4f}) = "
                        f"{projected_op:.4f} > operational_cap({self.operational_cap:.4f})"
                    )

            tid = f"res-{self._next_ticket_seq:06d}"
            self._next_ticket_seq += 1
            ticket = ReservationTicket(
                ticket_id=tid,
                reserved_amount=requested,
                run_ceiling=rc,
                one_call_bound=ocb,
                is_final_comparison=pool_is_final,
                label=label,
            )
            self._open_reservations[tid] = ticket
            return ticket

    def settle(self, ticket_id: str, actual_spend: float) -> SettlementReceipt:
        """Settle an open ticket, releasing unused budget or locking all future calls on overrun."""
        spend_f = _validate_non_negative_amount(actual_spend, "actual_spend")
        with self._lock:
            if ticket_id not in self._open_reservations:
                raise KeyError(f"Unknown or already settled reservation ticket_id {ticket_id!r}")
            ticket = self._open_reservations.pop(ticket_id)
            if ticket.is_final_comparison:
                self._final_committed_spend += spend_f
            else:
                self._operational_committed_spend += spend_f

            total_committed = self._operational_committed_spend + self._final_committed_spend
            remaining_open_total = self.open_reserved_amount
            remaining_open_op = self._open_operational_reserved_unlocked()

            eps = 1e-12 * max(ticket.reserved_amount, self._total_cap, 1e-300)
            ticket_overrun = spend_f > (ticket.reserved_amount + eps)
            total_overrun = (total_committed + remaining_open_total) > (self._total_cap + eps)
            op_overrun = (
                (not ticket.is_final_comparison)
                and (not self._final_comparison_unlocked)
                and (
                    (self._operational_committed_spend + remaining_open_op)
                    > (self.operational_cap + eps)
                )
            )
            overrun = ticket_overrun or total_overrun or op_overrun
            if overrun:
                effective_cap = (
                    self._total_cap
                    if (ticket.is_final_comparison or self._final_comparison_unlocked)
                    else self.operational_cap
                )
                self._locked_overrun = True
                self._lock_reason = (
                    f"overrun_on_{ticket_id}:actual={spend_f:.6g},"
                    f"reserved={ticket.reserved_amount:.6g},"
                    f"committed_total={total_committed:.6g},"
                    f"effective_cap={effective_cap:.6g}"
                )
                released = 0.0
            else:
                released = max(0.0, ticket.reserved_amount - spend_f)

            return SettlementReceipt(
                ticket_id=ticket_id,
                reserved_amount=ticket.reserved_amount,
                actual_spend=spend_f,
                released_unused=released,
                overrun_detected=overrun,
                committed_spend_total=total_committed,
                open_reserved_total=remaining_open_total,
                guard_locked=self._locked_overrun,
            )

    @contextmanager
    def reservation_scope(
        self,
        run_ceiling: float | None = None,
        one_call_bound: float | None = None,
        *,
        is_final_comparison: bool = False,
        label: str = "",
    ) -> Generator[tuple[ReservationTicket, Callable[[float], None]], None, None]:
        """Context manager reserving budget up front and settling on block exit."""
        ticket = self.reserve(
            run_ceiling=run_ceiling,
            one_call_bound=one_call_bound,
            is_final_comparison=is_final_comparison,
            label=label,
        )
        recorded_spend: list[float] = []

        def _record_spend(amount: float) -> None:
            validated = _validate_non_negative_amount(amount, "actual_spend")
            if recorded_spend:
                recorded_spend[0] = validated
            else:
                recorded_spend.append(validated)

        try:
            yield ticket, _record_spend
        except BaseException:
            with self._lock:
                still_open = ticket.ticket_id in self._open_reservations
            if still_open:
                final_spend = recorded_spend[0] if recorded_spend else 0.0
                self.settle(ticket.ticket_id, final_spend)
            raise
        else:
            with self._lock:
                still_open = ticket.ticket_id in self._open_reservations
            if still_open:
                final_spend = recorded_spend[0] if recorded_spend else ticket.reserved_amount
                self.settle(ticket.ticket_id, final_spend)


@dataclass(frozen=True)
class StoppingDecision:
    """Decision emitted by the 2-round / zero-failure / round-cap / CostGuard stopping rule."""

    should_stop: bool
    reason: str | None
    round_index: int
    consecutive_rounds_without_new_high: int
    total_seen_high_findings: int


class StoppingRuleTracker:
    """Halts optimization after 2 rounds without new high-severity findings, 0 failures, cap, or CostGuard."""

    def __init__(
        self,
        *,
        round_cap: int = 5,
        no_new_high_patience: int = 2,
        min_next_round_budget: float = 0.0,
    ) -> None:
        if isinstance(round_cap, bool) or not isinstance(round_cap, int) or round_cap < 1:
            raise ValueError("round_cap must be an integer >= 1")
        if (
            isinstance(no_new_high_patience, bool)
            or not isinstance(no_new_high_patience, int)
            or no_new_high_patience < 1
        ):
            raise ValueError("no_new_high_patience must be an integer >= 1")
        min_b = _validate_non_negative_amount(min_next_round_budget, "min_next_round_budget")
        self._round_cap = round_cap
        self._patience = no_new_high_patience
        self._min_next_round_budget = min_b
        self._seen_high_keys: set[str] = set()
        self._consecutive_no_new_high = 0
        self._rounds_evaluated = 0
        self._latched_reason: str | None = None

    @staticmethod
    def _finding_signature(finding: PromotedFinding) -> str:
        runs = ",".join(sorted(finding.run_ids))
        toks = ",".join(finding.canonical_tokens)
        return f"{finding.category}::{runs}::{toks}"

    def evaluate_round(
        self,
        *,
        incumbent_failures: int,
        promoted_findings: Sequence[PromotedFinding],
        cost_guard: CostGuard | None = None,
        cost_guard_triggered: bool = False,
    ) -> StoppingDecision:
        """Advance round state and evaluate whether optimization must halt (latching terminal stop)."""
        if isinstance(incumbent_failures, bool) or not isinstance(incumbent_failures, int) or incumbent_failures < 0:
            raise ValueError("incumbent_failures must be a non-negative integer")
        if cost_guard is not None and not isinstance(cost_guard, CostGuard):
            raise TypeError("cost_guard must be a CostGuard or None")
        if not isinstance(cost_guard_triggered, bool):
            raise TypeError("cost_guard_triggered must be a bool")
        if isinstance(promoted_findings, (str, bytes)) or not isinstance(promoted_findings, Iterable):
            raise TypeError("promoted_findings must be a sequence of PromotedFinding instances")
        validated_findings = tuple(promoted_findings)
        for finding in validated_findings:
            if not isinstance(finding, PromotedFinding):
                raise TypeError("promoted_findings must contain PromotedFinding instances")

        self._rounds_evaluated += 1
        round_idx = self._rounds_evaluated

        new_high = 0
        for finding in validated_findings:
            if finding.severity == "high":
                sig = self._finding_signature(finding)
                if sig not in self._seen_high_keys:
                    self._seen_high_keys.add(sig)
                    new_high += 1

        if new_high == 0:
            self._consecutive_no_new_high += 1
        else:
            self._consecutive_no_new_high = 0

        if self._latched_reason is not None:
            return StoppingDecision(
                should_stop=True,
                reason=self._latched_reason,
                round_index=round_idx,
                consecutive_rounds_without_new_high=self._consecutive_no_new_high,
                total_seen_high_findings=len(self._seen_high_keys),
            )

        budget_halt = cost_guard_triggered
        if cost_guard is not None:
            if cost_guard.is_locked:
                budget_halt = True
            elif (
                self._min_next_round_budget > 0.0
                and cost_guard.available_operational_budget < self._min_next_round_budget
            ):
                budget_halt = True

        reason: str | None = None
        if budget_halt:
            reason = "cost_guard_triggered"
        elif incumbent_failures == 0:
            reason = "incumbent_zero_failures"
        elif self._consecutive_no_new_high >= self._patience:
            reason = f"no_new_high_severity_finding_for_{self._patience}_consecutive_rounds"
        elif round_idx >= self._round_cap:
            reason = "round_cap_reached"

        if reason is not None:
            self._latched_reason = reason

        return StoppingDecision(
            should_stop=(reason is not None),
            reason=reason,
            round_index=round_idx,
            consecutive_rounds_without_new_high=self._consecutive_no_new_high,
            total_seen_high_findings=len(self._seen_high_keys),
        )
