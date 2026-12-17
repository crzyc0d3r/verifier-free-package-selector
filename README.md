# Verifier-Free Package Selector

**Statistically Gated Agent-Package Evolution Without Ground-Truth Verifiers**

Tool-using agents perform open-ended analytical and operational work where programmatic ground-truth verifiers do not exist, and API-only deployments can update only the **agent package** $`\theta_k`$ (system prompt, skills, tool grants, approval gates, and validator rules). Naive self-improvement loops that retain whichever candidate patch $`\Delta`$ scores highest or satisfies an uncalibrated LLM evaluator routinely accept pure measurement noise (roughly 30%–48% single-candidate false wins, escalating past 58%–88% under best-of-eight selection) while silently regressing existing capabilities.

`verifier-free-package-selector` (`package_selector`) implements a clean **Propose / Dispose** separation inspired by [arXiv:2612.21080](https://arxiv.org/abs/2612.21080) and [AIDAChip-Inc/Onus](https://github.com/AIDAChip-Inc/Onus):

- **Propose Phase (Multi-Vendor Diagnostic Jury & Patch Synthesis):** Distinct-vendor rubric evaluators score redacted transcripts across five fixed dimensions, filter seats through registered point-estimate calibration floors accompanied by 95% Wilson score confidence intervals, promote findings only on calibrated quorum (or calibrated in-house confirmation of outside high-severity issues), and propose leak-checked `PackageDelta` patches under a thread-safe reservation-based `CostGuard`.
- **Dispose Phase (Deterministic Dual Statistical Acceptance & Negative Controls):** Candidate updates $`\theta_k + \Delta`$ are accepted **only** when they pass pre-run attainability, flip staged fail-first tests from fail to pass with green CI checks, clear **both** a 3-stage hierarchical bootstrap confidence bound ($`B = 2000`$) and a zero-tie-excluded paired sign-flip permutation test ($`p \lt \alpha`$), hold every registered negative control $`c \in C`$, and survive veto-only review $`R(\Delta)`$.

---

## Architecture Overview

![Verifier-Free Package Selector Propose and Dispose Architecture](docs/architecture.svg)

---

## Mathematical Specification

### 1. Split Acceptance Rule

Let $`\theta_k`$ be the current package and $`\Delta`$ the proposed patch. Applying the patch gives the candidate $`\theta'=\theta_k+\Delta`$. The update requires all three checks to pass.

```math
\theta_{k+1} =
\begin{cases}
  \theta' & \text{if } V(\Delta) \land M(\Delta) \land R(\Delta), \\
  \theta_k & \text{otherwise.}
\end{cases}
```

**Staged tests.** The staged suite $`T`$ must fail on the incumbent and pass on the candidate. The candidate must also pass continuous integration. Any check execution error scores `0.0`.

```math
V(\Delta) =
\neg T(\theta_k) \land T(\theta') \land \mathrm{CI}(\theta')
```

**Paired evaluation.** Both statistical checks in $`\mathrm{PE}_P`$ must pass. There must be at least one negative control, and every control must hold.

```math
\begin{aligned}
M(\Delta) ={}& \mathrm{PE}_P(\theta_k,\theta') \\
             &{}\land (C \ne \emptyset) \land \bigl(\forall c \in C,\ \mathrm{HELD}(c)\bigr)
\end{aligned}
```

**Veto review.** $`R(\Delta)`$ requires a calibrated quorum, strict majority approval and no high-severity blocker. A positive review cannot override a failure in $`V(\Delta)`$ or $`M(\Delta)`$.

### 2. Pre-Run Attainability & Dual Statistical Criterion

**Attainability.** Before any paid evaluation, check that the design supports hierarchical resampling and can cross the registered significance threshold. With at most $`m_{\max}`$ differing units, this requires

```math
p_{\min}=2^{-m_{\max}}\lt\alpha.
```

With five units, $`p_{\min}=2^{-5}=0.03125`$. That passes at $`\alpha=0.05`$ and fails at $`\alpha=0.025`$. Six units give $`p_{\min}=2^{-6}=0.015625`$, which passes both.

**Hierarchical bootstrap.** Resample clusters, cases within each cluster, and runs within each case and arm. Sample with replacement at all three levels. Use $`B=2000`$ replicates by default. The one-sided 95% lower bound is the fifth percentile of the replicate cluster-mean differences. It must satisfy $`\mathrm{LB}_{95}\gt 0`$.

**Paired sign-flip test.** Exclude exact ties and let $`m`$ count the remaining differences. For $`1\le m\le 16`$, enumerate every sign pattern. Above the default cutoff of 16, draw $`B_{\mathrm{mc}}=10{,}000`$ patterns by default with a fixed seed. Let $`E`$ count patterns whose statistic is at least the observed value.

```math
p =
\begin{cases}
  1 & m=0, \\
  E/2^m & 1 \le m \le 16, \\
  (1+E)/(1+B_{\mathrm{mc}}) & m\gt 16.
\end{cases}
```

The test passes only when $`p\lt\alpha`$, with $`\alpha=0.025`$ by default.

### 3. Negative Control Criteria ($`C`$)

- **Pass/Fail Controls:** Marked `MOVED` if any repetition passing on incumbent fails on candidate, or if missing in either arm.
- **Scored Controls:** Marked `MOVED` iff $`0 \notin \mathrm{CI}_{95}(\Delta_c)`$ (two-sided `[2.5th, 97.5th]` percentile bootstrap interval over $`B = 2000`$ replicates), or $`\lvert \Delta_c \rvert \gt 2 \hat{\sigma}_c`$ (where $`\hat{\sigma}_c`$ is incumbent base-arm run-to-run sample SD), or $`c`$ is missing in either arm. When $`\hat{\sigma}_c = 0`$, any non-zero shift $`\lvert \Delta_c \rvert \gt 10^{-12}`$ immediately triggers `MOVED`. Optional retrospective mode also flags drops exceeding 20 percentage points.

### 4. Multi-Vendor Rubric Jury, Wilson Calibration & Guards

**Turn score.** A panel of $`N \ge 3`$ judges from distinct vendors scores correctness, evidence, scope, autonomy and expert value. Let $`K`$ denote these five dimensions and $`J_t`$ the calibrated judges who answered on turn $`t`$. Each score $`s_{j,d}`$ belongs to $`\{0,1,2\}`$. With at least one answer, the normalized mean is

```math
r=\frac{1}{2\lvert J_t\rvert\lvert K\rvert}
\sum_{j\in J_t}\sum_{d\in K}s_{j,d}\in[0,1].
```

If nobody answers, $`r=0`$. The jury retries once to reach a quorum of at least two judges from at least two vendors. A missing quorum or lack of a strict majority yields `PARTIAL`.

- **Calibration & Wilson 95% Confidence Intervals:** Computes `catch_rate`, `kept_pass_rate`, and `cause_agreement` point estimates alongside 95% Wilson score confidence intervals ($`z = 1.96`$), filtering out seats whose point estimates fall below registered floors (`0.70`, `0.85`, `0.65`).
- **Leak & Cost Guards:** Redacts test blocks, verdict lines, and grader strings from transcripts; blocks patches echoing Unicode-NFKC / case-folded / delimiter-stripped task IDs, symbols, or graded values; reserves worst-case `(run_ceiling + one_call_bound)` per parallel call while protecting `final_comparison_reserve` and permanently locking on overrun.

---

## Code Map

| File Path | Responsibility |
| --- | --- |
| `.gitignore` | Repository ignore patterns for bytecode caches, virtual environments, and local artifacts |
| `README.md` | Project overview, mathematical specification, practical use cases, benchmarks, and usage guide |
| `requirements.txt` | Dependency manifest (pure Python 3.10+ standard library; zero third-party runtime dependencies) |
| `docs/architecture.svg` | SVG diagram of the proposal process and the three acceptance checks |
| `package_selector/__init__.py` | Public package exports for models, statistical criteria, jury calibration, guards, and benchmarks |
| `package_selector/__main__.py` | Module execution entrypoint enabling `python -m package_selector` |
| `package_selector/models.py` | Deeply immutable `AgentPackage` and `PackageDelta`, deterministic `apply_delta`, offline `TaskSuite`, and reference enterprise fixture |
| `package_selector/preregister.py` | Canonical JSON SHA-256 protocol pinning, hash-chained `PreregistrationLedger`, fail-first staging, and $`V(\Delta)`$ verifier |
| `package_selector/dispose_gate.py` | Pre-run `check_attainability`, $`B=2000`$ `hierarchical_bootstrap_ci`, exact/MC `paired_sign_flip_permutation_test`, `MOVED`/`HELD` negative controls, and split acceptance |
| `package_selector/jury.py` | 5-dimension multi-vendor rubric aggregation, retry quorum resolver, Wilson 95% calibration engine, finding promotion, and $`R(\Delta)`$ veto review |
| `package_selector/guards.py` | Transcript redactor, NFKC/case-folded/delimiter-stripped `LeakGuard`, thread-safe reservation `CostGuard`, and 2-round `StoppingRuleTracker` |
| `package_selector/resampling_bench.py` | `A/A` and `sham-harm` self-checks, Adapted RRSI 2,000-split baseline & flaw isolator, and Split-half / Best-of-$`k`$ ($`k=1,4,8`$) false-win benchmark |
| `package_selector/llm_adapter.py` | Optional `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` standard-library HTTPS propose/review adapter with deterministic offline fallback |
| `package_selector/cli.py` | Command-line interface implementing `demo`, `attainability`, `verify-gate`, and `benchmark` subcommands |
| `use_cases/__init__.py` | Lazy-loaded registry and `run_all_use_cases` runner for practical real-world scenarios |
| `use_cases/__main__.py` | Module entrypoint enabling `python -B -m use_cases --json` |
| `use_cases/_common.py` | Shared strict configuration merging, numeric/identifier validation, and defensive copying helpers |
| `use_cases/clinical_triage_release_gate.py` | Multi-site clinical triage copilot release gate with preregistration, LeakGuard, Wilson calibration, and negative-control regression shielding |
| `use_cases/secops_multi_candidate_triage.py` | Cloud SecOps incident-response Best-of-$`k`$ null false-win audit, RRSI flaw isolation, and veto-only security review tournament |
| `use_cases/fintech_cluster_power_and_budget_planner.py` | FinTech AML/KYC cluster-aware power planner, zero-tie exclusion, `CostGuard` reserve/overrun drills, and 2-round staged evolution |
| `benchmarks/__init__.py` | PEP 562 lazy exports for the offline benchmark harness |
| `benchmarks/bench_use_cases.py` | Wall-clock latency (`perf_counter`), isolated `tracemalloc` peak delta memory, and deterministic quality-metric benchmarks |
| `tests/__init__.py` | Unit test package marker |
| `tests/test_attainability_and_stats.py` | Scenario 1 unit tests: $`m_{\max}=5,6`$ attainability boundaries, zero-delta tie exclusion, exact $`2^{16}`$ vs conservative MC $`m=17`$, and hierarchical bootstrap |
| `tests/test_dispose_gate_and_controls.py` | Scenario 2 unit tests: `AgentPackage` deep immutability, check-error `0.0` invariant, `A/A` & `sham-harm`, empty/missing/zero-variance controls, and veto-only $`R(\Delta)`$ |
| `tests/test_jury_and_guards.py` | Scenario 3 unit tests: rubric validation, 1-retry quorum, Wilson 95% calibration floors, finding promotion, normalized `LeakGuard`, and multi-threaded `CostGuard` |
| `tests/test_resampling_and_cli.py` | Scenario 4 unit tests: Split-half & Best-of-$`k`$ ($`k=1,4,8`$) false-win benchmark, RRSI zero-tolerance collapse, CLI JSON modes, and `PYTHONHASHSEED` determinism |
| `tests/test_use_cases.py` | End-to-end tests for all 3 practical use cases, strict input validation, copy isolation, `PYTHONHASHSEED` determinism, benchmark CLI & `tracemalloc` delta isolation, and core package invariants |

---

## Practical Use Cases

The [`use_cases/`](use_cases/__init__.py) package provides three standalone, 100% offline operational workflows demonstrating where statistically gated verifier-free package evolution prevents silent regressions and noise-driven updates:

1. **Clinical Triage Copilot Release Gate (`clinical_triage_release_gate`)** — [`use_cases/clinical_triage_release_gate.py`](use_cases/clinical_triage_release_gate.py):
   - Halts an underpowered 5-pair single-site pilot ($`p_{\min} = 0.03125 \ge 0.025`$) pre-run (and short-circuits paid evaluations with zero spend whenever the production design is unattainable) while approving a 4-site, 16-pair clinical design ($`B = 1000`$).
   - Pins the acceptance protocol in a SHA-256 hash-chained `PreregistrationLedger` (with a documented amendment enabling retrospective 20-point drop protection).
   - Filters a noisy vendor seat via registered point-estimate calibration floors accompanied by surfaced 95% Wilson score confidence intervals, evaluates redacted transcripts through a 1-retry quorum feeding live jury ballots directly into finding promotion, and blocks an NFKC/delimiter-obfuscated benchmark shortcut via `LeakGuard`.
   - Isolates every acceptance gate independently: blocks a shadow-control regression patch that clears $`V(\Delta)`$, paired eval ($`\Delta = +0.659`$, where a naive $`\Delta \gt 0`$ baseline falsely accepts), and $`R(\Delta)`$ exclusively via all three negative controls (pediatric pass/fail, scored + retrospective formulary, and zero-variance allergy); blocks a broken-CI patch that clears $`M(\Delta)`$ and $`R(\Delta)`$ exclusively via $`V(\Delta)`$; and accepts only the clean clinical hardening update ($`\Delta = +0.659`$, exact $`p = 1/65536`$).
2. **SecOps Incident-Response Best-of-$`k`$ False-Win Audit & Veto Governance (`secops_multi_candidate_triage`)** — [`use_cases/secops_multi_candidate_triage.py`](use_cases/secops_multi_candidate_triage.py):
   - Builds a dedicated 7-cluster SecOps incident-triage score pool ($`4`$ repetitions/arm, $`100`$ trials/regime, $`B = 150`$ resampling replicates) and compares Naive keep-best, CI-only, Adapted RRSI, and Dual-Gate + Controls across Split-half A/A and Best-of-$`k`$ ($`k \in \{1, 4, 8\}`$) null resampling alongside a paired true-positive sensitivity arm (`target_gain_shift = 0.08` on 6 of 7 incident clusters with $`\alpha`$-scaled `mc_permutations`) measuring paired-evaluation power (`97.0%`), end-to-end true-positive power (`78.0%`), and unchanged negative-control hold stability (`81.0%`).
   - Enforces pre-run attainability on the 12-pair confirmatory tournament (short-circuiting self-checks and paid `CostGuard` reservations with zero spend whenever $`2^{-12} \ge \alpha`$), isolates RRSI's zero-tolerance collapse and control blindness, runs `A/A` and `sham-harm` self-checks, and executes a 3-candidate tournament proving that unanimous review cannot override a failing placebo patch ($`V(\Delta) = \text{False}`$), outside red-team + calibrated in-house high-severity confirmation vetoes a statistically passing lateral-movement patch via $`R(\Delta)`$, and only the hardened SecOps patch advances.
3. **FinTech Compliance Cluster-Aware Power, Budget & Multi-Round Evolution Planner (`fintech_cluster_power_and_budget_planner`)** — [`use_cases/fintech_cluster_power_and_budget_planner.py`](use_cases/fintech_cluster_power_and_budget_planner.py):
   - Audits cluster-aware attainability across 8 AML/KYC regulatory jurisdictions ($`B = 1000`$, $`B_{\mathrm{mc}} = 4000`$), halting 5 clusters at $`\alpha = 0.025`$ and short-circuiting paid runs with zero spend whenever the full design is unattainable.
   - Proves both halves of the dual statistical gate through `evaluate_dispose_gate_from_observations`: a 5-non-zero + 3-zero-tie jurisdiction case where hierarchical bootstrap passes ($`\mathrm{LB}_{95} \gt 0`$) while exact zero-tie-excluded sign-flip permutation rejects ($`m = 5`$, $`p = 0.03125`$), and a high within-jurisdiction variance case where exact cluster permutation passes ($`p = 1/256`$) while hierarchical bootstrap rejects ($`\mathrm{LB}_{95} \le 0`$).
   - Verifies full-precision `CostGuard` `operational_cap` final-reserve protection (`projected_total <= total_cap` while `projected_op > operational_cap`), unused reservation release, permanent overrun lockdown (`BudgetOverrunLockedError`), calibrated quorum finding promotion via `promote_findings()`, and a two-round staged evolution ($`\theta_0 \to \theta_1 \to \theta_2`$) contrasting exact cluster enumeration ($`m = 8`$, $`p = 1/256`$) with pair-level conservative Monte Carlo ($`m = 32 \gt 16`$, $`p = 1/4001`$).

Run all three practical use cases together or individually (each module supports `--json` and `--seed`):

```bash
# Run all practical use cases and emit structured JSON
python -B -m use_cases --json

# Run an individual scenario
python -B -m use_cases.clinical_triage_release_gate --json --seed 20261216
python -B -m use_cases.secops_multi_candidate_triage --json --seed 20261216
python -B -m use_cases.fintech_cluster_power_and_budget_planner --json --seed 20261216
```

---

## Benchmarks

[`benchmarks/bench_use_cases.py`](benchmarks/bench_use_cases.py) measures real `time.perf_counter()` wall-clock latency (`mean_ms`, `p50_ms`, `p95_ms`, `ops_per_sec`) after configurable untimed warm-up passes (`--warmup`, default `1`), isolated `tracemalloc` peak allocation deltas (`peak_memory_kb`), and deterministic baseline-vs-solution `quality_metrics` across every use case:

```bash
# Default per-workload sample sizes (runs=20 for clinical/fintech, runs=8 for SecOps, warmup=1)
python -B -m benchmarks.bench_use_cases --json

# Override iteration count or warm-up explicitly
python -B -m benchmarks.bench_use_cases --runs 10 --warmup 1 --seed 20261216 --json
```

Measured locally on Python 3.13 (pure standard library, offline, `warmup=1`, `seed=20261216`; workload parameters: clinical $`B=1000`$, SecOps `trials=100`, $`B=150`$, `reps=4`, FinTech $`B=1000`$, $`B_{\mathrm{mc}}=4000`$; `quality_metrics` verified bit-identical across `PYTHONHASHSEED=1` and `PYTHONHASHSEED=42`):

| Use Case | Runs | Mean (ms) | P50 (ms) | P95 (ms) | Throughput (ops/s) | Peak Delta (KiB) | Key Verified Quality Outcomes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `clinical_triage_release_gate` | 20 | 58.47 | 57.28 | 61.38 | 17.10 | 155.40 | Pilot halted; 1 seat disqualified (floors + Wilson 95% CIs); leak blocked; naive baseline falsely accepts regression vs 3/3 controls blocking it; broken-CI blocked by $`V(\Delta)`$; hardening accepted ($`\Delta = +0.659`$, $`p = 1.53 \times 10^{-5}`$) |
| `secops_multi_candidate_triage` | 8 | 2408.78 | 2403.74 | 2496.06 | 0.42 | 508.69 | Null false wins (`T=100, B=150, reps=4`): Split-half `54% / 52% / 3% / 1%`, Best-of-1 `45% / 44% / 2% / 0%`, Best-of-4 `72% / 71% / 6% / 1%`, Best-of-8 `87% / 86% / 13% / 1%` (Naive / RRSI / CI-only / Dual-Gate; max Dual-Gate `1.0%`); paired sensitivity `paired_eval_power=97.0%`, `true_positive_power=78.0%`, `null_controls_hold_rate=81.0%`; unsafe high-scorer vetoed; hardened patch accepted |
| `fintech_cluster_power_and_budget_planner` | 20 | 121.13 | 120.38 | 123.21 | 8.26 | 198.23 | 5-cluster halt; dual-gate necessity verified both ways (zero-tie `m=5` perm blocks boot & high-variance boot blocks perm); `operational_cap` reserve refusal & overrun lock enforced; 2/2 evolution rounds accepted (exact `m=8` $`p = 0.00391`$, MC `m=32` $`p = 0.00025`$) |

---

## Requirements

Pure Python 3.10+ standard library only (`requirements.txt` contains zero third-party runtime dependencies). All statistical criteria, calibration checks, guards, self-checks, and resampling benchmarks execute 100% offline without network access or API keys.

---

## Quick Start & CLI Usage

Run all commands from the repository root:

```bash
# 1. Run end-to-end offline propose/dispose package evolution cycle
python -B -m package_selector demo

# 2. Check pre-run attainability boundaries (m_max=5 halts at alpha=0.025; m_max=6 passes)
python -B -m package_selector attainability --m-max 5 --alpha 0.025
python -B -m package_selector attainability --m-max 5 --alpha 0.05
python -B -m package_selector attainability --m-max 6 --alpha 0.025

# 3. Execute A/A, sham-harm, fail-closed negative control, and RRSI self-checks
python -B -m package_selector verify-gate

# 4. Run Split-half A/A and Best-of-k (k=1, 4, 8) null false-win resampling benchmark
python -B -m package_selector benchmark --trials 160 --bootstrap-replicates 250
```

Every subcommand also supports `--json` for structured machine-readable output (e.g., `python -B -m package_selector demo --json`).

### Optional Live Multi-Vendor Propose Mode

When `MultiVendorProposeAdapter(live=True)` is instantiated and `OPENAI_API_KEY` and/or `ANTHROPIC_API_KEY` are set in the environment (with optional `OPENAI_MODEL` and `ANTHROPIC_MODEL` overrides), propose-phase rubric scoring and issue extraction (`score_turn_seat`), patch synthesis (`propose_package_delta`), and veto review (`review_candidate_votes`) communicate with the respective HTTPS JSON endpoints via `urllib.request` under `CostGuard` reservations, `redact_transcript` sanitization, and `LeakGuard` validation. When keys are unset or empty, the adapter falls back automatically to deterministic offline evaluation with zero network calls.

---

## Running Tests

```bash
python -B -m unittest discover -s tests -v
```

---

## References

- Paper: *Statistically Gated Agent-Package Evolution Without Ground-Truth Verifiers*, [https://arxiv.org/abs/2612.21080](https://arxiv.org/abs/2612.21080)
- Upstream Reference: [https://github.com/AIDAChip-Inc/Onus](https://github.com/AIDAChip-Inc/Onus)
