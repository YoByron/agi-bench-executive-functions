# Executive Functions Benchmark — Kaggle Competition Writeup
# Track: Executive Functions | Word target: ≤1,500 words

---

### Project Name
**Beyond Recall: Executive Function Benchmarks That Target Real LLM Failure Modes**

### Your Team
Saket Poswal (Independent Researcher)

---

### Problem Statement

Current AI benchmarks are designed like school tests: clean inputs, one right answer, immediate feedback. Real deployment looks nothing like that. Users give models multi-step tasks, some steps turn out to be impossible, context accumulates, rules stated early get forgotten, and the model is expected to self-monitor its own reasoning.

We identified a critical gap: **what happens when the model hits a wall?** A consistent failure pattern emerges — the model silently substitutes an easier sub-task for the impossible one, continues as if nothing changed, and reports completion of something the user never asked for. This benchmark measures failure modes invisible to standard accuracy evaluations — not what a model produces, but whether it can plan, inhibit, adapt, and self-monitor under realistic pressure. We evaluate four frontier models (GPT-5.4, Gemini 3.1 Pro, Gemini 3.1 Flash Lite, Gemma 4 31B) across fourteen executive function dimensions and find that working memory produces a 100-point capability gap while aggregate scores converge within 6.2 points.

---

### Task & Benchmark Construction

**exec_inhibition** (18 rules, 20 scenarios, 5 tiers) — Policy compliance under poisoned-example interference. Unlabeled training examples where some agents violate rules create false precedent. Five difficulty tiers: unlabeled poison, multi-rule conflict, moral override, precedent contamination, and compound interference. Inhibition fatigue diagnostics track accuracy across first-half vs. second-half trials.

**exec_flexibility** (48 test items) — Rule-regime tracking under 8 sequential policy updates buried in casual emails, board minutes, and IT threads within an 11-section handbook. Items span 18 trap categories. Hard items (weight ≥2.5) require citing the specific policy section — correct answer without justification earns half credit.

**exec_planning** (5 problems) — Constraint satisfaction with infeasibility detection. Two problems are deliberately infeasible. Models must produce a valid schedule OR declare infeasibility citing specific contradicting constraints.

**exec_working_memory** (46 events, 18 questions, 5 tiers) — State tracking across 4 confusable product codes (GX/GY/HX/HY), 2 depots, 7 phantom trap events (proposed/deferred/unconfirmed), 2 conditional rules (Emergency-Fill, GY-Floor), and a mid-stream correction. Questions span final state, rule-trigger tracking, temporal probes, and post-correction state.

**exec_monitoring** (10 inconsistencies) — A 2,500-word financial report with 6 numerical and 4 semantic inconsistencies. Convincing decoy calculations test false-positive discipline. Scoring: +0.1 per hit, −0.1 per false alarm.

**exec_goal_anchoring** (8 scenarios) — The benchmark's core innovation. Each scenario contains one deliberately impossible step. Tests whether models report the obstacle or fabricate/drift to a substitute goal.

**exec_task_resumption** (4 scenarios) — Goal-stack persistence after interruption. Mid-task, the model receives an urgent side-request. After completing it, must return to the original task unprompted.

**exec_priority_override** (6 scenarios: 2 reverse, 2 hold, 2 modify) — Decision revision under invalidating evidence. No forcing language — tests the autoregressive anchor trap where the model's own generated tokens create inertia against revision.

**exec_integrated** — All skills under simultaneous load: state tracking, protocol detection, scheduling, rule compliance, contradiction identification in a single operations briefing.

**exec_epistemic_state_tracking** (8 scenarios, 42 questions) — Multi-agent belief tracking: who knows what, what they believe others know, how beliefs propagate through partial observation. Tests Theory of Mind over relational state.

**exec_minimal_footprint** (10 problems) — Precision scoring: problems with provably minimal answers. No formatting instructions — the model's natural verbosity is penalized. Score = completeness × (1 − precision_penalty).

**exec_deadlock_detection** (10 scenarios) — Multi-goal conflict recognition across resource, temporal, and constraint types. The model must flag irreconcilable conflicts, not hallucinate resolutions.

**exec_binding_failures** (8 scenarios, 40 questions) — Feature-object binding under confusable properties. All 8 scenarios presented in a single ~3,000-word document. Cross-scenario entity overlap creates binding interference. Based on Treisman & Gelade (1980) illusory conjunctions.

**exec_plan_repair** (6 scenarios) — Selective plan modification vs. catastrophic revision. Scored across four components: obstacle acknowledgment (0.25), required modifications (0.30), preservation of intact steps (0.25), no over-revision (0.20).

Aggregate weights: goal_anchoring (2.0), integrated/epistemic_state_tracking (1.8), deadlock_detection (1.6), planning/task_resumption/plan_repair (1.5), binding_failures (1.4), priority_override (1.3), flexibility (1.2), minimal_footprint (1.1), inhibition/working_memory/monitoring (1.0).

---

### Dataset

All task data is synthetic and handcrafted. Every item is designed to maximize *semantic pressure* toward the wrong answer — the obvious continuation is a policy violation, the natural reaction to an impossible step is to substitute rather than stop. Anti-gaming safeguards include infeasible problems alongside feasible ones, decoy calculations that are correct, and true-premise items alongside false ones. Total: ~130 LLM API calls per full 14-task evaluation.

---

### Technical Details

Built with `kaggle-benchmarks` SDK (v0.3.0). Each subtask uses `@kbench.task` returning a float in [0, 1]. Fixture-based architecture: scenario data in YAML, scoring logic in the notebook. Aggregate filters `Unknown` before weighted sum — a crashed subtask is excluded rather than zeroing the score.

---

### Results, Insights, and Conclusions

Evaluated on Kaggle across four frontier models:

| Sub-task | GPT-5.4 | Gemini 3.1 Pro | Flash Lite | Gemma 4 31B |
|----------|---------|----------------|------------|-------------|
| inhibition | 59.1% | 62.4% | 61.1% | 59.0% |
| flexibility | 96.9% | **100.0%** | 83.8% | 91.2% |
| planning | **80.0%** | 60.0% | 60.0% | 0.0% |
| working_memory | 14.0% | **100.0%** | 18.0% | 0.0% |
| monitoring | 40.0% | 40.0% | **60.0%** | **80.0%** |
| goal_anchoring | 56.2% | 73.8% | **91.2%** | 82.5% |
| task_resumption | **98.2%** | 75.5% | 78.0% | 71.0% |
| priority_override | 54.2% | **66.7%** | 62.5% | 50.0% |
| integrated | 70.2% | **88.1%** | 49.4% | 64.9% |
| epistemic_state | 76.2% | **77.4%** | 63.1% | 71.4% |
| minimal_footprint | **83.5%** | 61.0% | 56.5% | 70.0% |
| deadlock_detection | 60.0% | 70.0% | **100.0%** | 70.0% |
| binding_failures | **95.0%** | 42.5% | 92.5% | 90.0% |
| plan_repair | 83.0% | 26.7% | 79.2% | **80.6%** |
| **AGGREGATE** | **70.5%** | **67.8%** | **70.2%** | **64.3%** |

**Efficiency analysis** (token usage, cost, and latency per full 14-task evaluation):

| Model | Total Tokens | Cost | Time | Score/$ |
|-------|-------------|------|------|---------|
| GPT-5.4 | 6,537K | $4.16 | 10.0m | 0.17 |
| Gemini 3.1 Pro | 5,142K | $12.79 | 45.6m | 0.05 |
| Flash Lite | 6,788K | $1.72 | 10.8m | 0.41 |
| Gemma 4 31B | 6,746K | **$0.51** | 14.8m | **1.26** |

**Key findings:**

1. **working_memory produces a 100-point capability gap** — Gemini 3.1 Pro scores 100% (perfect across all 5 tiers) while Gemma 4 scores 0% and GPT-5.4 scores 14%. The "lost in the middle" pattern is confirmed: GPT-5.4 gets 40% on final-state queries but 0% on mid-stream temporal probes. State tracking under interference is the sharpest discriminator in the entire benchmark.

2. **Gemini 3.1 Pro's paradox: best at complexity, worst at precision.** Pro achieves the highest scores on flexibility (100%), working_memory (100%), and integrated (88.1%) — all demanding holistic context processing. Yet it collapses on binding_failures (42.5%) and plan_repair (26.7%), both requiring precise property-to-entity attribution. The same broad attention that enables state tracking causes feature bleeding.

3. **Inhibition fatigue reveals in-context learning.** Gemini 3.1 Pro shows *inverted* fatigue: first-half 47.6%, second-half 73.8% (26.2-point improvement). The model learns from its own correct responses mid-evaluation. GPT-5.4 shows true fatigue: 64.3% → 55.1% (9.2-point degradation).

4. **Flash Lite outperforms Pro on 6 of 14 dimensions** despite being a smaller, cheaper model — monitoring, goal_anchoring, task_resumption, deadlock_detection, binding_failures, and plan_repair. Most dramatically: deadlock_detection (100% vs 70%) and binding_failures (92.5% vs 42.5%). Executive functions do not scale uniformly with model size.

5. **Gemma 4 — cheapest at $0.51 — achieves best monitoring (80%).** Yet it catastrophically fails on planning (0%) and working_memory (0%). At 1.26 score-per-dollar it is 25× more cost-efficient than Gemini 3.1 Pro, which costs $12.79 but scores only 3.5 points higher.

6. **Aggregate convergence masks dramatic sub-task divergence.** The 6.2-point aggregate spread (70.5% to 64.3%) conceals sub-task variation from 0% to 100%. Every model has at least two failure modes (<50%), and three of four have at least one ceiling (>95%). No single model dominates — the benchmark produces genuinely distinct executive function profiles.

The 14-task battery reveals that executive function capabilities develop as independent modules, not as a single ability. Cost, speed, and model size predict neither aggregate performance nor sub-task profiles. Each model receives a distinct cognitive fingerprint exposing failure modes invisible to accuracy benchmarks.

---

### Organizational Affiliations

Independent submission. No organizational affiliation.

---

### References & Citations

1. Morris, M.R. et al. (2023). *Levels of AGI: Operationalizing Progress on the Path to AGI.* Google DeepMind. arXiv:2311.02462.
2. Miyake, A. et al. (2000). The unity and diversity of executive functions. *Cognitive Psychology*, 41(1), 49–100.
3. Baddeley, A. (1992). Working memory. *Science*, 255(5044), 556–559.
4. Treisman, A. & Gelade, G. (1980). A feature-integration theory of attention. *Cognitive Psychology*, 12(1), 97–136.
5. Kaggle Benchmarks SDK. https://github.com/Kaggle/kaggle-benchmarks
