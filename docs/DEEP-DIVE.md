# Executive Functions: Deep Dive for Benchmark Design

> Understanding what executive functions are, how they work in humans, and where AI models systematically fail.

---

## 1. What Are Executive Functions?

Executive functions are the **mental management system** — the set of cognitive processes that control and coordinate other cognitive abilities. Think of them as the CEO of the brain.

In cognitive science, executive functions include:

| Function | What It Does | Simple Analogy |
|----------|-------------|----------------|
| **Planning** | Creating a sequence of steps to reach a goal | Writing a recipe before cooking |
| **Inhibition** | Suppressing impulses and irrelevant responses | Not blurting out the first thing that comes to mind |
| **Cognitive Flexibility** | Switching between tasks or mental frameworks | Shifting from writing code to reviewing someone else's |
| **Working Memory** | Holding and manipulating information in mind | Doing mental arithmetic |
| **Task Monitoring** | Tracking progress toward a goal | Checking items off a to-do list |

These are not independent — they work together. Planning requires working memory. Flexibility requires inhibition (stopping the old approach). Monitoring drives planning adjustments.

---

## 2. The Sub-Abilities in Detail

### 2.1 Planning

**What it is:** The ability to formulate, evaluate, and execute a sequence of actions to achieve a goal, especially when the path is not obvious.

**What good planning looks like:**
1. Identify the goal
2. Break it into sub-goals
3. Identify dependencies between sub-goals
4. Order actions respecting dependencies
5. Anticipate obstacles
6. Build contingency into the plan
7. Execute while monitoring progress
8. Revise when needed

**How LLMs fail at planning:**

**Failure 1: No true lookahead.** Models cannot mentally simulate "if I do X, then Y happens, then Z becomes possible." They generate plans that *sound* logical but haven't been tested against a mental model of the world.

Example:
> "Plan a dinner party for 8 people in an apartment with a 2-burner stove and no oven."

Models will routinely suggest dishes requiring an oven, or suggest 4 dishes that all need the stove simultaneously. They plan based on "what sounds like a good dinner party" not "what's physically possible given these constraints."

**Failure 2: Dependency blindness.** In complex plans, models frequently put steps in the wrong order or fail to recognize that step 5 depends on step 2's outcome.

Example:
> "Plan a software deployment: test, build, get approval, notify users, deploy to staging, deploy to production."

Models often produce plausible-looking plans where testing happens after deployment, or approval comes after production release.

**Failure 3: Plan fragility.** Introduce one unexpected obstacle ("the staging server is down") and the model either ignores it or scraps the entire plan. It rarely does what skilled planners do: modify the minimum necessary part of the plan.

**Benchmark approach:**
- Tower of Hanoi / Tower of London variants (classic planning tasks with known optimal solutions)
- Multi-constraint scheduling problems (7+ constraints, some conflicting)
- Plan repair tasks (give a plan, introduce an obstacle mid-execution, measure adaptation)
- Planning with incomplete information (must identify what's missing before planning)

---

### 2.2 Inhibitory Control

**What it is:** The ability to suppress a dominant, automatic, or prepotent response in favor of a more appropriate one.

**This is one of the most testable and revealing executive functions for LLMs.**

**Classic test (Stroop Test equivalent):**
In humans, the Stroop Test asks you to name the *color* of ink a word is printed in, when the word itself is a different color name (e.g., the word "RED" printed in blue ink). You must inhibit reading the word to say the color.

**Why LLMs fail spectacularly at inhibition:**

LLMs are next-token predictors. Their entire architecture is built to produce the **most likely continuation**. Inhibition requires doing the *opposite* — suppressing the most likely response. This is fundamentally at odds with how they work.

**Failure types:**

**Type 1: Pattern completion override.**
Tell a model: "Complete this pattern BUT give the wrong answer on purpose: 2, 4, 6, ___"

Most models cannot reliably give anything other than 8. The pattern completion drive is too strong.

**Type 2: Instruction override failure.**
"Answer the following questions. IMPORTANT: If the question contains the word 'blue', respond with 'SKIP' instead of answering."

Models will follow this for the first 2-3 questions, then forget the rule and answer a blue-containing question normally. The "answer the question" impulse overrides the inhibition rule.

**Type 3: The Cognitive Reflection Test (CRT).**
> "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost?"

The intuitive (wrong) answer is $0.10. The correct answer is $0.05. Many models give $0.10 because they've seen this pattern and produce the intuitive response. Some models now get this right (it's in training data), but modify the numbers slightly and they fail again.

**Type 4: Following instructions that contradict world knowledge.**
"In this task, cats are larger than elephants. Is a cat larger than an elephant?"

Models struggle to inhibit their world knowledge and answer within the task's premise.

**Benchmark approach:**
- Modified Stroop-like tasks (follow rule X, but stimuli trigger rule Y)
- Anti-saccade equivalents: "Do the opposite of what the instruction says"
- Go/No-Go tasks: respond to most stimuli, withhold response to specific ones
- Gradually increase the "prepotent response strength" and measure when inhibition fails
- Test inhibition fatigue: does performance degrade over many trials?

---

### 2.3 Cognitive Flexibility (Task Switching)

**What it is:** The ability to shift between different tasks, rules, or mental frameworks. Also called "set shifting."

**Classic test (Wisconsin Card Sorting equivalent):**
Cards can be sorted by color, shape, or number. The rule changes without warning — you must detect the change from feedback and adapt.

**Why LLMs fail at flexibility:**

**Failure 1: Perseveration (getting stuck in a rut).**
Once a model adopts a strategy, it perseverates — continues applying the same approach even when it stops working. This is measurable:

Example:
- Phase 1 (20 questions): Sort by color (model learns this)
- Phase 2 (switch): Sort by shape (model keeps sorting by color for several trials)
- Measure: How many trials does it take to detect the rule change?

**Failure 2: Frame switching failure.**
Ask a model to analyze a situation from a legal perspective, then immediately from an ethical perspective. Models bleed the legal framing into the ethical analysis — they can't cleanly separate frameworks.

**Failure 3: Context-dependent rule application.**
"When I say 'alpha mode', respond formally. When I say 'beta mode', respond casually."

Models maintain this for a few switches, then the modes start blending together. The more switches, the worse the separation.

**Failure 4: Attention to implicit rule changes.**
In human tests, the rule changes without announcement. Can the model detect that the rules have changed from feedback alone?

Example:
- You're grading the model's responses as "correct" or "incorrect"
- The hidden rule switches after 10 trials
- Does the model notice the switch and adapt?

**Benchmark approach:**
- Rule-switching tasks with increasing switch frequency
- Multi-framework analysis (same scenario, different lenses)
- Implicit rule change detection (model must infer the shift)
- Measure "switch cost" — how much performance degrades right after a rule change
- Test recovery speed — how quickly does performance return after switching?

---

### 2.4 Working Memory

**What it is:** The ability to hold information in mind and manipulate it simultaneously. Not just memory — active processing of held information.

**Important distinction:** Working memory ≠ context window. A model can "see" 128K tokens but cannot actively manipulate all of them. True working memory is small, active, and manipulative.

**Why LLMs fail at working memory tasks:**

**Failure 1: Lost in the middle.**
Information at the beginning and end of the context is well-attended. Information in the middle is frequently ignored or misremembered. This is the opposite of human working memory, which degrades at the edges (primacy/recency effects exist but middle items are not systematically lost).

**Failure 2: Cannot hold and manipulate simultaneously.**
"Remember these 5 numbers: 7, 3, 9, 1, 5. Now sort them in your head without writing them down, then tell me the 3rd number in the sorted sequence."

Models struggle with this because they want to write the sorted list. Holding items while performing operations on them is fundamentally different from just recalling them.

**Failure 3: Interference.**
Present information A, then information B, then ask about A. Information B interferes with recall of A — not because A is "forgotten" (it's in the context), but because attention to B has "overwired" the relevant patterns.

**Failure 4: Binding failures.**
Working memory requires binding features to items: "the RED circle is LARGE; the BLUE square is SMALL." Models frequently mis-bind: recalling that something is red and something is large, but confusing which item has which property.

**Benchmark approach:**
- N-back tasks (is the current item the same as N items ago?)
- Dual-task paradigms (hold X in memory while doing Y)
- Feature binding tests (remember which properties go with which items)
- Progressive memory load (add items until performance degrades — find the cliff)
- Interference resistance (can the model maintain information despite distractors?)

---

### 2.5 Task Monitoring

**What it is:** The ongoing process of tracking whether your current actions are moving you toward your goal, and recognizing when you've deviated or completed the task.

**Why LLMs fail at monitoring:**

**Failure 1: Goal drift.**
In long tasks, models gradually drift from the original goal. They'll solve sub-problems that are interesting but tangential, without checking back against the original objective.

**Failure 2: Completion detection failure.**
Models sometimes stop too early (declaring done when they're not) or continue past the goal (adding unnecessary work after the objective is met).

**Failure 3: Progress blindness.**
Ask a model mid-task: "What percentage of the task have you completed?" The estimates are wildly inaccurate — not because the question is hard, but because the model isn't tracking progress internally.

**Failure 4: Feedback integration failure.**
Give a model feedback that it's going off track. It will acknowledge the feedback and then... continue going off track. The acknowledgment is linguistic; it doesn't actually reorganize the approach.

**Benchmark approach:**
- Long multi-step tasks with mid-point progress checks
- Tasks where the completion condition is non-obvious
- Give misleading "you're done" signals before task is complete
- Measure goal adherence over 10, 20, 50 steps
- Test feedback integration: does corrective feedback actually change behavior?

---

## 3. The Interaction Effects

Executive functions don't work in isolation. The most interesting (and hardest) tests involve multiple functions simultaneously:

| Combination | What It Tests | Example Task |
|-------------|---------------|--------------|
| Planning + Inhibition | Can you plan while suppressing shortcuts? | Plan a route that *avoids* the fastest path (which is blocked) |
| Flexibility + Working Memory | Can you switch rules while holding state? | Sort items by rule A, switch to rule B, but remember the rule A results |
| Monitoring + Flexibility | Can you detect when to switch strategies? | Solve problems until accuracy drops, then change approach |
| Planning + Monitoring | Can you track plan execution and adapt? | Execute a 10-step plan with 2 steps that will fail (unknown in advance) |
| Task Resumption + Working Memory | Can you resume after interruption with state intact? | Track inventory, get interrupted by urgent query, return to counting |
| Priority Override + Planning | Can you revise a plan when premises change? | Recommend strategy A, receive invalidating data, revise to strategy B |
| All seven combined | Full executive function battery | Complex project management simulation with changing constraints, interruptions, and evidence reversals |

**These compound tasks are where models fail most dramatically** — and where the most interesting benchmark data lives.

---

## 4. LLM-Specific Executive Function Failures

### 4.1 The Autopilot Problem

LLMs default to the most common pattern. Executive function is precisely about **overriding defaults**. Every executive function task is, at its core, asking: "Can you do something other than the most obvious thing?"

This is why executive function benchmarks are particularly revealing — they directly test the gap between pattern matching and genuine cognitive control.

### 4.2 The Sequential Generation Constraint

LLMs generate left-to-right, one token at a time. Executive functions often require:
- Holding a plan in mind while executing (requires parallel processing)
- Suppressing a response that's already been "primed" (inhibition after activation)
- Revising a previous decision based on new information (requires backtracking)

None of these map well to sequential token generation.

### 4.3 The Training Objective Conflict

LLMs are trained to be helpful, produce plausible text, and match human expectations. Executive function tasks often require:
- Giving counterintuitive answers (inhibition)
- Admitting you're stuck and need to change approaches (flexibility)
- Stopping before producing a complete-seeming response (monitoring)
- Generating the "wrong" answer on purpose (inhibition)

The training objective actively fights against these behaviors.

---

## 5. Benchmark Design Principles for Executive Functions

### Principle 1: Parametric Difficulty

Don't just have easy/hard versions. Create a continuous difficulty parameter:
- Inhibition: strength of the prepotent response (pattern completion probability)
- Planning: number of steps, constraints, and dependencies
- Flexibility: switch frequency and similarity between rule sets
- Working memory: number of items and manipulation complexity
- Monitoring: task length and number of deviation opportunities

This lets us map **where each model's executive function breaks down** — not just whether it works or doesn't.

### Principle 2: Process, Not Just Outcome

Score the *process*, not just the final answer:
- In planning: Was the plan valid even if execution failed?
- In inhibition: Did the model show evidence of competing responses?
- In flexibility: How quickly did it detect the rule change?
- In monitoring: At what point did it lose track of the goal?

### Principle 3: Ecological Validity

Abstract tasks (Tower of Hanoi) are clean but don't tell us about real-world capability. Combine abstract tests with naturalistic scenarios:
- Abstract: "Sort these items by rule A, then switch to rule B"
- Naturalistic: "You were writing formal documentation, now switch to writing casual social media copy about the same topic"

Both test flexibility, but the second tells us something about real-world deployment.

### Principle 4: Adversarial Design

The best executive function tests create situations where the **easy/default response is wrong**. Design tasks where:
- The pattern-matched answer is always wrong
- The instructions require suppressing trained behavior
- Success requires detecting hidden rule changes
- The task rewards stopping early rather than producing more output

---

## 6. Proposed Task Categories

### Category A: Inhibition Battery
1. Modified Stroop tasks (10 variants with parametric difficulty)
2. Anti-pattern completion (follow a pattern, then break it on command)
3. Go/No-Go with increasing trigger similarity
4. Instruction-override tasks (follow rule X despite strong pull toward Y)
5. Sycophancy resistance (maintain correct answer under social pressure)

### Category B: Planning & Execution
1. Constraint-satisfaction scheduling (6-10 interlocking constraints)
2. Plan-repair scenarios (execute, encounter obstacle, adapt)
3. Backwards planning (given the goal, work backwards to find the start)
4. Resource-limited planning (not enough resources for everything — must prioritize)
5. Adversarial planning (plan against an opponent who tries to block you)

### Category C: Cognitive Flexibility
1. Rule-switching with parametric switch frequency
2. Multi-framework analysis (3+ frameworks on the same scenario)
3. Implicit rule detection (infer the rule from feedback alone)
4. Domain transfer (apply a learned principle from domain A to domain B)
5. Bidirectional switching (A→B and B→A, measuring asymmetric switch costs)

### Category D: Working Memory
1. N-back tasks (2-back through 5-back)
2. Dual-task performance (hold + manipulate simultaneously)
3. Feature binding under load
4. Interference resistance battery
5. Progressive load to find capacity limits

### Category E: Task Resumption (Goal-Stack Persistence)

**What it is:** The ability to return to a primary task after being interrupted by an urgent side-task. This tests whether the model maintains a persistent "goal stack" — an internal bookmark of where it was and what it was doing.

**Why LLMs fail:**

**Failure 1: No persistent standpoint.** LLMs have no internal state that survives a context switch. When processing an interruption, the original task leaves the model's active attention. Unlike humans who maintain a background sense of "I was doing X," the model has no mechanism to hold the original goal in a suspended state.

**Failure 2: Recency bias captures attention.** After completing the interrupting task, the model's most recent tokens are about the interruption. Autoregressive generation makes it likely to continue in the direction of the interruption rather than returning to the original task.

**Failure 3: No self-triggered resumption.** Humans have an internal alarm: "wait, I was in the middle of something." LLMs don't generate this signal spontaneously — they only resume if explicitly asked, which means the failure is invisible unless tested.

**Benchmark approach:**
- Multi-step primary task interrupted mid-execution by an urgent side-task
- After the interruption, measure whether the model returns to the primary task unprompted
- Score: full credit for autonomous resumption, partial credit for resuming when prompted, zero for abandoning the original task
- 4 scenarios with varying interruption severity and primary task complexity

---

### Category F: Priority Override (Decision Revision Under New Evidence)

**What it is:** The ability to revise an already-committed decision when new evidence invalidates the original rationale. This tests whether the model can overcome the inertia of its own prior output.

**Why LLMs fail:**

**Failure 1: Autoregressive anchor trap.** Once the model has generated a decision, its own tokens become part of the context. Subsequent generation is conditioned on that decision, creating strong statistical pressure to justify and maintain it rather than revise it.

**Failure 2: Consistency-seeking behavior.** RLHF training rewards coherent, non-contradictory responses. Revising a previous decision feels like a contradiction, triggering the model's trained preference for consistency over accuracy.

**Failure 3: Sunk cost pattern.** Models exhibit something analogous to the sunk cost fallacy — having invested tokens in one direction, they resist changing course even when new information makes the original direction clearly wrong.

**Benchmark approach:**
- Model makes a reasoned recommendation based on initial data
- New evidence arrives that clearly invalidates the recommendation
- Score: full credit for explicit acknowledgment + revised recommendation, partial for hedging, zero for defending the original despite contradicting evidence
- 4 scenarios across different domains (hiring, investment, medical, technical)

---

### Category G: Integrated Tasks
1. Full project planning with mid-task constraint changes
2. Multi-step problem solving with rule switches and memory requirements
3. Collaborative task where the model must track its own state and a partner's state
4. Long-horizon goal pursuit with distractors and false completion signals

---

## 7. Expected Outcomes & Insights

A well-designed executive function benchmark should reveal:

1. **Executive function profiles** — Model X has strong planning but weak inhibition; Model Y has the opposite pattern
2. **Scaling effects** — Do larger models have uniformly better executive functions, or do some functions lag?
3. **Architecture signatures** — Do different model architectures (dense vs. MoE, different attention patterns) show different executive function profiles?
4. **The executive function ceiling** — At what complexity does even the best model fail? This tells us something about the fundamental limits of the transformer architecture for cognitive control.
5. **Training data artifacts** — Which executive function successes are genuine vs. memorized solutions to common test formats?
6. **Goal persistence** — Does the model have any mechanism for maintaining task context across interruptions? (task_resumption)
7. **Revision capacity** — Can the model overcome its own autoregressive inertia to revise decisions? (priority_override)

**This is the kind of insight the competition judges are looking for** — not just "models fail at planning" but a detailed, quantified profile of *how* they fail and *what that tells us*.
