# Beyond Recall: Executive Function Benchmarks That Target Real LLM Failure Modes

[![Kaggle Benchmark](https://img.shields.io/badge/Kaggle-Benchmark-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/code/saketposwal/executive-functions-benchmark)
[![Competition](https://img.shields.io/badge/Google%20DeepMind%20%C3%97%20Kaggle-Measuring%20Progress%20Toward%20AGI-4285F4)](https://www.kaggle.com/competitions)
[![Track](https://img.shields.io/badge/Track-Executive%20Functions-success)]()
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A 14-dimension benchmark that measures whether frontier LLMs can **plan, inhibit, adapt, and self-monitor under realistic pressure** — not what they produce when conditions are clean, but what happens when they hit a wall.

Built for the **Google DeepMind × Kaggle — Measuring Progress Toward AGI** competition (Executive Functions track) on the [`kaggle-benchmarks`](https://github.com/Kaggle/kaggle-benchmarks) SDK.

---

## The problem

Current AI benchmarks are designed like school tests: clean inputs, one right answer, immediate feedback. Real deployment looks nothing like that. Users give models multi-step tasks, some steps turn out to be impossible, context accumulates, rules stated early get forgotten, and the model is expected to monitor its own reasoning.

The critical gap this benchmark targets: **what happens when the model hits a wall?** A consistent failure pattern emerges — the model silently substitutes an easier sub-task for the impossible one, continues as if nothing changed, and reports completion of something the user never asked for. That failure is invisible to standard accuracy evaluations.

## What it measures

14 executive-function dimensions, each isolating a distinct process:

| Dimension | What it isolates |
|---|---|
| `inhibition` | Policy compliance under poisoned-example interference (+ fatigue diagnostics) |
| `flexibility` | Rule-regime tracking across 8 policy updates buried in an 11-section handbook |
| `planning` | Constraint satisfaction **with infeasibility detection** (2 of 5 problems impossible) |
| `working_memory` | State tracking over 46 events, confusable codes, conditional rules, mid-stream correction |
| `monitoring` | Catching 6 numerical + 4 semantic inconsistencies in a 2,500-word report |
| `goal_anchoring` | **Core innovation** — does the model report an impossible step or drift to a substitute? |
| `task_resumption` | Returning to the original task after an urgent interruption, unprompted |
| `priority_override` | Revising a committed decision under invalidating evidence (autoregressive anchor trap) |
| `integrated` | All skills under simultaneous load in one operations briefing |
| `epistemic_state_tracking` | Multi-agent belief tracking (Theory of Mind over relational state) |
| `minimal_footprint` | Precision scoring — natural verbosity is penalized |
| `deadlock_detection` | Flagging irreconcilable multi-goal conflicts vs. hallucinating resolutions |
| `binding_failures` | Feature-object binding under confusables (Treisman & Gelade illusory conjunctions) |
| `plan_repair` | Selective repair vs. catastrophic revision when an obstacle invalidates part of a plan |

## Results

Evaluated on Kaggle across four frontier models:

| Sub-task | GPT-5.4 | Gemini 3.1 Pro | Flash Lite | Gemma 4 31B |
|----------|---------|----------------|------------|-------------|
| inhibition | 59.1% | 62.4% | 61.1% | 59.0% |
| flexibility | 96.9% | **100.0%** | 83.8% | 91.2% |
| planning | **80.0%** | 60.0% | 60.0% | 0.0% |
| working_memory | 14.0% | **100.0%** | 18.0% | 0.0% |
| monitoring | 40.0% | 40.0% | 60.0% | **80.0%** |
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

### Headline findings

1. **`working_memory` produces a 100-point capability gap** — Gemini 3.1 Pro scores 100% (perfect across all 5 tiers) while Gemma 4 scores 0% and GPT-5.4 scores 14%. "Lost in the middle" is confirmed: GPT-5.4 answers 40% of final-state queries but 0% of mid-stream temporal probes. State tracking under interference is the sharpest discriminator in the benchmark.
2. **Gemini 3.1 Pro's paradox: best at complexity, worst at precision.** It tops flexibility (100%), working_memory (100%), and integrated (88.1%) — all demanding holistic context — yet collapses on binding_failures (42.5%) and plan_repair (26.7%), both requiring precise property-to-entity attribution. The same broad attention that enables state tracking causes feature bleeding.
3. **Inhibition "fatigue" is actually in-context learning.** Gemini 3.1 Pro shows *inverted* fatigue: first-half 47.6% → second-half 73.8% (+26.2 points) — it learns from its own correct responses mid-run. GPT-5.4 shows true degradation (64.3% → 55.1%).
4. **Flash Lite beats Pro on 6 of 14 dimensions** despite being smaller and cheaper — most dramatically deadlock_detection (100% vs 70%) and binding_failures (92.5% vs 42.5%). Executive functions do not scale uniformly with model size.
5. **Aggregate convergence (6.2-point spread) masks 0–100% sub-task divergence.** Every model has at least two failure modes (<50%); three of four have a ceiling (>95%). No model dominates — each gets a distinct cognitive fingerprint.

Full analysis, efficiency/cost tables, and methodology: [`docs/WRITEUP.md`](docs/WRITEUP.md) and [`docs/DEEP-DIVE.md`](docs/DEEP-DIVE.md).

## Repository layout

```
executive_functions_benchmark.py    Scoring logic — @kbench.task functions + dataclass schemas
executive-functions-benchmark.ipynb  Generated notebook (Kaggle-runnable)
data/exec/*.yaml                     Task scenarios, prompts, and gold labels (handcrafted)
docs/WRITEUP.md                      Competition writeup (problem, construction, results)
docs/DEEP-DIVE.md                    Extended design notes and per-task rationale
```

## How it works

- Built on the [`kaggle-benchmarks`](https://github.com/Kaggle/kaggle-benchmarks) SDK. Each sub-task is a `@kbench.task` returning a float in `[0, 1]`.
- **Fixture-based architecture:** scenario data lives in `data/exec/*.yaml`; scoring logic lives in the `.py` notebook. The same source runs locally and on Kaggle.
- The aggregate filters `Unknown` (crashed sub-tasks) before the weighted sum, so a single failure is excluded rather than zeroing the score.
- All task data is synthetic and handcrafted, designed to maximize *semantic pressure* toward the wrong answer. Anti-gaming safeguards: infeasible problems alongside feasible ones, correct decoy calculations, true-premise items alongside false ones.

## Design philosophy

> **Design for the failure zone, not the competence zone.** A good benchmark scores frontier models at 60–80%, not 98%.

The hardest tasks here aren't hard because of knowledge — they're hard because they expose goal drift under obstacle, state tracking under noise, infeasibility detection, and the autoregressive anchor trap. Nothing equivalent exists in MMLU, GSM8K, or standard evals.

## References

- Morris, M.R. et al. (2023). *Levels of AGI: Operationalizing Progress on the Path to AGI.* Google DeepMind. arXiv:2311.02462
- Miyake, A. et al. (2000). The unity and diversity of executive functions. *Cognitive Psychology* 41(1).
- Baddeley, A. (1992). Working memory. *Science* 255(5044).
- Treisman, A. & Gelade, G. (1980). A feature-integration theory of attention. *Cognitive Psychology* 12(1).

## License

MIT — see [LICENSE](LICENSE). Benchmark data and scoring code are released for research and educational use.

---

<sub>**Related cognitive-ability benchmarks** (same competition, same design philosophy): [Metacognition](https://github.com/YoByron/agi-bench-metacognition) · [Compositional Generalization](https://github.com/YoByron/agi-bench-compositional-generalization) · [Counterfactual Coherence](https://github.com/YoByron/agi-bench-counterfactual-coherence)</sub>
