# Verifier-Free Package Selector

**Statistically Gated Agent-Package Evolution Without Ground-Truth Verifiers**

Tool-using agents perform open-ended analytical and operational work where programmatic ground-truth verifiers do not exist, and API-only deployments can update only the **agent package** $`\theta_k`$ (system prompt, skills, tool grants, approval gates, and validator rules). Naive self-improvement loops that retain whichever candidate patch $`\Delta`$ scores highest or satisfies an uncalibrated LLM evaluator routinely accept pure measurement noise (~30%–48% single-candidate false wins, escalating past 58%–88% under best-of-eight selection) while silently regressing existing capabilities.

`verifier-free-package-selector` (`package_selector`) implements a clean **Propose / Dispose** separation inspired by [arXiv:2612.21080](https://arxiv.org/abs/2612.21080) and [AIDAChip-Inc/Onus](https://github.com/AIDAChip-Inc/Onus):

- **Propose Phase (Multi-Vendor Diagnostic Jury & Patch Synthesis):** Distinct-vendor rubric evaluators score redacted transcripts across five fixed dimensions, filter seats through exact 95% Wilson calibration floors, promote findings only on calibrated quorum (or calibrated in-house confirmation of outside high-severity issues), and propose leak-checked `PackageDelta` patches under a thread-safe reservation-based `CostGuard`.
- **Dispose Phase (Deterministic Dual Statistical Acceptance & Negative Controls):** Candidate updates $`\theta_k + \Delta`$ are accepted **only** when they pass pre-run attainability, flip staged fail-first tests from fail to pass with green CI checks, clear **both** a 3-stage hierarchical bootstrap confidence bound ($`B = 2000`$) and a zero-tie-excluded paired sign-flip permutation test ($`p < \alpha`$), hold every registered negative control $`c \in C`$, and survive veto-only review $`R(\Delta)`$.

---

## Architecture Overview

![Verifier-Free Package Selector Propose and Dispose Architecture](docs/architecture.svg)

---

## Mathematical Specification

### 1. Split Acceptance Rule

Given incumbent package $`\theta_k`$ and proposed patch $`\Delta`$, the package update rule is:

```math
\theta_{k+1} = \begin{cases}
\theta_k + \Delta & \text{if } V(\Delta) \land M(\Delta) \land R(\Delta) \\
\theta_k & \text{otherwise}
\end{cases}
```

- **$`V(\Delta) = \neg T\vert_{\theta_k} \land T\vert_{\theta_k + \Delta} \land \mathrm{CI}(\theta_k + \Delta)`$**: Staged fail-first suite $`T`$ must fail on incumbent $`\theta_k`$ (already-passing tests are rejected), pass on candidate $`\theta_k + \Delta`$, and pass all continuous integration checks. Any check execution error scores strictly `0.0`.
- **$`M(\Delta) = \mathrm{PE}_P(\theta_k, \theta_k + \Delta) \land (C \neq \emptyset) \land (\forall c \in C: \mathrm{HELD}(c))`$**: Dual paired statistical acceptance plus non-empty negative controls all holding (empty $`C`$ fails closed).
- **$`R(\Delta)`$**: Strictly veto-only multi-vendor review requiring calibrated quorum, strict majority approval, and zero high-severity blockers. $`R(\Delta)`$ can block a candidate, never override a failing $`V(\Delta)`$ or $`M(\Delta)`$.

### 2. Pre-Run Attainability & Dual Statistical Criterion

- **Pre-Run Attainability Invariant:** Before running paid evaluations for registered significance level $`\alpha`$ and design maximum differing units $`m_{\max}`$, the engine verifies exact $`p_{\min} = 2^{-m_{\max}} < \alpha`$ alongside bootstrap resampling feasibility. For example, $`m_{\max} = 5`$ yields $`2^{-5} = 0.03125 \ge 0.025`$ and halts immediately at $`\alpha = 0.025`$ while passing at $`\alpha = 0.05`$; $`m_{\max} = 6`$ yields $`2^{-6} = 0.015625 < 0.025`$.
- **Hierarchical Bootstrap ($`B = 2000`$ default):** Resamples clusters with replacement $`\to`$ cases within cluster with replacement $`\to`$ runs within `(case, arm)` with replacement, requiring the one-sided 95% lower bound (the 5th percentile of the $`B`$ replicate cluster-mean deltas) to satisfy $`\mathrm{LB}_{95} > 0`$.
- **Paired Sign-Flip Permutation Test:** Excludes exact zero-delta ties so $`m`$ counts **only** non-zero differing pairs ($`m = 0 \implies p = 1.0`$). Runs exact $`2^m`$ enumeration for $`m \le 16`$ and seeded conservative Monte Carlo $`p = \frac{1 + \#\{T_{\mathrm{perm}} \ge T_{\mathrm{obs}}\}}{1 + B_{\mathrm{mc}}}`$ ($`B_{\mathrm{mc}} = 10000`$ default) for $`m > 16`$, requiring $`p < \alpha`$ ($`\alpha = 0.025`$ default).

### 3. Negative Control Criteria ($`C`$)

- **Pass/Fail Controls:** Marked `MOVED` if any repetition passing on incumbent fails on candidate, or if missing in either arm.
- **Scored Controls:** Marked `MOVED` iff $`0 \notin \mathrm{CI}_{95}(\Delta_c)`$ (two-sided `[2.5th, 97.5th]` percentile bootstrap interval over $`B = 2000`$ replicates), or $`\lvert \Delta_c \rvert > 2 \hat{\sigma}_c`$ (where $`\hat{\sigma}_c`$ is incumbent base-arm run-to-run sample SD), or $`c`$ is missing in either arm. When $`\hat{\sigma}_c = 0`$, any non-zero shift $`\lvert \Delta_c \rvert > 10^{-12}`$ immediately triggers `MOVED`. Optional retrospective mode also flags drops exceeding 20 percentage points.

### 4. Multi-Vendor Rubric Jury, Wilson Calibration & Guards

- **Turn Score:** $`N \ge 3`$ distinct-vendor judges score $`K = (\text{Correctness}, \text{Evidence}, \text{Scope}, \text{Autonomy}, \text{Expert value})`$ in $`\{0, 1, 2\}`$ with normalized score $`r = \frac{1}{\lvert J_t \rvert} \sum_{j \in J_t} \frac{1}{2\lvert K \rvert} \sum_{d \in K} s_{j,d} \in [0, 1]`$, requiring quorum $`\lvert J_t \rvert \ge 2`$ after 1 retry and resolving ties or quorum failures to `PARTIAL`.
- **Wilson 95% Calibration:** Computes `catch_rate`, `kept_pass_rate`, and `cause_agreement` with exact Wilson score intervals ($`z = 1.96`$), filtering out seats below registered floors (`0.70`, `0.85`, `0.65`).
- **Leak & Cost Guards:** Redacts test blocks, verdict lines, and grader strings from transcripts; blocks patches echoing Unicode-NFKC / case-folded / delimiter-stripped task IDs, symbols, or graded values; reserves worst-case `(run_ceiling + one_call_bound)` per parallel call while protecting `final_comparison_reserve` and permanently locking on overrun.

---

## Code Map

| File Path | Responsibility |
| --- | --- |
| `docs/architecture.svg` | Self-contained light/dark SVG diagram of the Propose/Dispose pipeline and three-part acceptance gate |
| `package_selector/__init__.py` | Public package exports for models, statistical criteria, jury calibration, guards, and benchmarks |
| `package_selector/__main__.py` | Module execution entrypoint enabling `python -m package_selector` |
| `package_selector/models.py` | Deeply immutable `AgentPackage` and `PackageDelta`, deterministic `apply_delta`, offline `TaskSuite`, and reference enterprise fixture |
| `package_selector/preregister.py` | Canonical JSON SHA-256 protocol pinning, hash-chained `PreregistrationLedger`, fail-first staging, and `V(Delta)` verifier |
| `package_selector/dispose_gate.py` | Pre-run `check_attainability`, $`B=2000`$ `hierarchical_bootstrap_ci`, exact/MC `paired_sign_flip_permutation_test`, `MOVED`/`HELD` negative controls, and split acceptance |
| `package_selector/jury.py` | 5-dimension multi-vendor rubric aggregation, retry quorum resolver, Wilson 95% calibration engine, finding promotion, and `R(Delta)` veto review |
| `package_selector/guards.py` | Transcript redactor, NFKC/case-folded/delimiter-stripped `LeakGuard`, thread-safe reservation `CostGuard`, and 2-round `StoppingRuleTracker` |
| `package_selector/resampling_bench.py` | `A/A` and `sham-harm` self-checks, Adapted RRSI 2,000-split baseline & flaw isolator, and Split-half / Best-of-$`k`$ ($`k=1,4,8`$) false-win benchmark |
| `package_selector/llm_adapter.py` | Optional `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` standard-library HTTPS propose/review adapter with deterministic offline fallback |
| `package_selector/cli.py` | Command-line interface implementing `demo`, `attainability`, `verify-gate`, and `benchmark` subcommands |
| `tests/__init__.py` | Unit test package marker |
| `tests/test_attainability_and_stats.py` | Scenario 1 unit tests: $`m_{\max}=5,6`$ attainability boundaries, zero-delta tie exclusion, exact $`2^{16}`$ vs conservative MC $`m=17`$, and hierarchical bootstrap |
| `tests/test_dispose_gate_and_controls.py` | Scenario 2 unit tests: `AgentPackage` deep immutability, check-error `0.0` invariant, `A/A` & `sham-harm`, empty/missing/zero-variance controls, and veto-only `R(Delta)` |
| `tests/test_jury_and_guards.py` | Scenario 3 unit tests: rubric validation, 1-retry quorum, Wilson 95% calibration floors, finding promotion, normalized `LeakGuard`, and multi-threaded `CostGuard` |
| `tests/test_resampling_and_cli.py` | Scenario 4 unit tests: Split-half & Best-of-$`k`$ ($`k=1,4,8`$) false-win benchmark, RRSI zero-tolerance collapse, CLI JSON modes, and `PYTHONHASHSEED` determinism |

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
