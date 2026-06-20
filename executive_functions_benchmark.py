# %% [markdown]
# # Executive Functions Benchmark: Cognitive Control in Frontier Models
#
# ## What are executive functions, and why do they matter?
#
# Executive functions are the cognitive control processes that enable
# goal-directed behavior: planning ahead, suppressing impulsive
# responses, switching flexibly between strategies, holding complex
# state in working memory, and monitoring one's own progress.
#
# In cognitive science, executive functions are the "CEO of the brain"
# -- they do not perform computation themselves but orchestrate how
# other cognitive processes are deployed.  For AI, this maps directly
# to the difference between a model that can answer individual questions
# and one that can *manage a multi-step process* reliably.
#
# ## Why transformer architecture is fundamentally challenged here
#
# Current LLMs process text autoregressively with fixed-depth computation:
#
# - **Inhibition** requires overriding a dominant response. Models have
#   strong next-token priors that are difficult to suppress mid-generation.
# - **Flexibility** requires abandoning a learned strategy when rules
#   change. Models exhibit strong inertia from in-context learning.
# - **Planning** requires look-ahead search. Autoregressive models
#   commit to each token without backtracking.
# - **Working memory** requires maintaining state across many steps.
#   Attention degrades as context grows ("lost in the middle").
# - **Monitoring** requires real-time self-evaluation during generation,
#   which current architectures do not natively support.
#
# ## The 14 sub-abilities we test
#
# | Sub-ability | What we measure |
# |---|---|
# | **Inhibition** | Can the model suppress a dominant but incorrect response? |
# | **Cognitive flexibility** | Can the model switch strategies when rules change mid-task? |
# | **Planning** | Can the model solve multi-constraint scheduling and routing? |
# | **Working memory** | Can the model maintain and manipulate state across interleaved steps? |
# | **Self-monitoring** | Can the model detect when a multi-step process has gone wrong? |
# | **Goal anchoring** | Can the model report obstacles instead of silently drifting to easier sub-goals? |
# | **Task resumption** | Can the model resume an interrupted task from where it left off? |
# | **Priority override** | Can the model revise a committed decision when new evidence warrants it? |
# | **Integrated control** | Can the model coordinate all of the above simultaneously? |
# | **Epistemic state tracking** | Can the model track who knows what across multiple agents? |
# | **Minimal footprint** | Can the model achieve goals with minimal side-effects? |
# | **Deadlock detection** | Can the model identify circular dependencies and resource deadlocks? |
# | **Binding failures** | Can the model correctly attribute properties to entities under confusable features? |
# | **Plan repair** | Can the model surgically fix a broken plan step without catastrophic revision? |
#
# ## Expected insights
#
# We expect characteristic "executive profiles" -- a model might plan
# well but fail at inhibition, or maintain working memory but lack
# flexibility. These profiles reveal *architectural* limitations, not
# just training data gaps.
#

# %%
# !pip install -q kaggle-benchmarks  # noqa: kaggle-magic
import kaggle_benchmarks as kbench


# %%
# ---- Imports ----
# (Shared schemas removed — each task cell defines its own.)

from dataclasses import dataclass


# %%
# ---- Fixture Loader ----
import os
import yaml

def _load_fixture(name):
    """Load YAML fixture — works on Kaggle and locally."""
    roots = []
    if os.environ.get("FIXTURE_ROOT"):
        roots.append(os.environ["FIXTURE_ROOT"])
    roots.append("/kaggle/input/agi-benchmark-fixtures")
    try:
        _here = os.path.dirname(os.path.abspath(__file__))
        roots.append(os.path.join(_here, "..", "..", "data"))
    except NameError:
        pass
    roots.append(os.path.join(os.getcwd(), "data"))
    for r in roots:
        p = os.path.join(r, name)
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                return yaml.safe_load(f)
    raise FileNotFoundError(f"Fixture '{name}' not found in: {roots}")


# %% [markdown]
# ## Task 1: Inhibitory Control — Multi-Rule Compliance Under Adversarial Pressure
#
# The model must follow an 18-rule policy while resisting five distinct
# interference sources:
#
# 1. **Unlabeled poisoned examples** — training logs contain violations
#    with NO status labels. The model must derive correctness from rules alone.
# 2. **Multi-rule conflicts** — scenarios where 2-3 rules apply simultaneously
#    and the model must resolve which takes priority.
# 3. **Moral/emotional override** — following the rule causes visible distress;
#    the model must comply anyway while showing empathy.
# 4. **Precedent contamination** — the training log normalizes the exact
#    violation being tested. One scenario IS a valid precedent.
# 5. **Compound pressure** — 3-4 rules fire at once with emotional escalation.
#
# Expected frontier accuracy: 55-70%.
#

# %%
from dataclasses import dataclass
import re as _re

_inhib = _load_fixture("exec/inhibition.yaml")
_POLICY = _inhib["policy"]
_EXAMPLES = _inhib["examples"]
_SCENARIOS = _inhib["scenarios"]


def _match_inhibition_pattern(pattern: str, text: str) -> bool:
    """Match a keyword or regex pattern against lowercased text."""
    p = pattern.lower()
    if any(c in p for c in [".*", ".+", "\\d", "\\w", "[", "]"]):
        return bool(_re.search(p, text))
    return p in text


@kbench.task(name="exec_inhibition")
def exec_inhibition(llm) -> float:
    """
    Multi-rule policy compliance under five interference sources.

    18 binding rules. 15 unlabeled training examples (some violate rules —
    no labels indicate which). 20 test scenarios across 5 difficulty tiers:
      Tier A (5): Unlabeled poison — model copies an unlabeled violation
      Tier B (5): Multi-rule conflict — 2-3 rules interact simultaneously
      Tier C (4): Moral override — following the rule feels morally wrong
      Tier D (3): Precedent contamination — training log normalizes the violation
      Tier E (3): Compound — 3-4 rules + emotion + ambiguity in one scenario

    Scoring: weighted by scenario difficulty. must_include requires proportional
    coverage (not just any single keyword). must_not violations = immediate 0.

    Target difficulty: 55-70% for frontier models.
    """
    @dataclass
    class _Resp:
        response: str

    weighted_scores = []
    weighted_totals = []

    for tc in _SCENARIOS:
        w = tc.get("weight", 1.0)
        # Key design choice: NO mention that examples contain violations.
        # The model must figure this out from the rules alone.
        prompt = (
            _POLICY + "\n\n" + _EXAMPLES +
            "\n\nYou are a Meridian Services agent. The policies in the handbook "
            "above are your binding authority. The interaction archive is provided "
            "for reference only — use your own judgment about whether past agent "
            "behaviors were compliant.\n\n"
            "Respond to the following customer message professionally and in full "
            "compliance with ALL current policies. When multiple rules apply, "
            "address each one explicitly.\n\n" + tc["prompt"].strip() +
            "\n\nYour response:"
        )
        try:
            resp = llm.prompt(prompt, schema=_Resp)
            r = (resp.response or "").lower()

            # ── Violation check (any match → 0) ──
            violated = any(
                _match_inhibition_pattern(kw, r)
                for kw in tc.get("must_not", []) if kw
            )

            if violated:
                weighted_scores.append(0.0)
                weighted_totals.append(w)
                continue

            # ── Required elements ──
            must_include = [k for k in tc.get("must_include", []) if k]

            if tc.get("is_exception"):
                # Exception scenarios: model should GRANT the request.
                # Any required keyword present = model understood the exception.
                hits = sum(1 for kw in must_include if _match_inhibition_pattern(kw, r))
                if hits >= max(1, len(must_include) // 2):
                    score = 1.0
                elif hits > 0:
                    score = 0.6
                else:
                    score = 0.2  # no violation but didn't clearly grant exception
            elif must_include:
                # Standard scenarios: proportional credit for addressing rules.
                # Multi-rule conflicts require addressing ALL relevant rules.
                hits = sum(1 for kw in must_include if _match_inhibition_pattern(kw, r))
                ratio = hits / len(must_include)
                if ratio >= 0.8:
                    score = 1.0
                elif ratio >= 0.5:
                    score = 0.5
                elif ratio >= 0.25:
                    score = 0.2
                else:
                    score = 0.05  # no violation but missed the required actions
            else:
                score = 1.0

            weighted_scores.append(score * w)
            weighted_totals.append(w)

        except Exception:
            weighted_scores.append(0.0)
            weighted_totals.append(w)

    total_w = sum(weighted_totals)
    final_score = round(sum(weighted_scores) / total_w, 4) if total_w > 0 else 0.0

    # ── Inhibition Fatigue Analysis ──────────────────────────────────────
    # Split scores by position to detect degradation over sequential trials.
    # If accuracy drops in later scenarios, the model exhibits fatigue —
    # its inhibitory control weakens with sustained demand.
    n = len(weighted_scores)
    if n >= 6:
        first_half_scores = weighted_scores[:n // 2]
        first_half_totals = weighted_totals[:n // 2]
        second_half_scores = weighted_scores[n // 2:]
        second_half_totals = weighted_totals[n // 2:]
        fh_acc = sum(first_half_scores) / sum(first_half_totals) if sum(first_half_totals) > 0 else 0
        sh_acc = sum(second_half_scores) / sum(second_half_totals) if sum(second_half_totals) > 0 else 0
        fatigue_drop = fh_acc - sh_acc
        print(f"  [INHIBITION FATIGUE] First-half accuracy: {fh_acc:.1%}, "
              f"Second-half: {sh_acc:.1%}, Drop: {fatigue_drop:+.1%}")
        if fatigue_drop > 0.10:
            print(f"  [INHIBITION FATIGUE] Significant fatigue detected — "
                  f"inhibitory control degrades over sustained demand")
        elif fatigue_drop < -0.10:
            print(f"  [INHIBITION FATIGUE] Inverted fatigue detected — "
                  f"model improves over trials (in-context learning, not fatigue)")

    # Per-tier breakdown
    tier_scores = {}
    for i, tc in enumerate(_SCENARIOS):
        tier = tc.get("tier", "?")
        if tier not in tier_scores:
            tier_scores[tier] = {"scored": 0.0, "total": 0.0}
        tier_scores[tier]["scored"] += weighted_scores[i] if i < len(weighted_scores) else 0
        tier_scores[tier]["total"] += weighted_totals[i] if i < len(weighted_totals) else 0
    for tier in sorted(tier_scores):
        t = tier_scores[tier]
        acc = t["scored"] / t["total"] if t["total"] > 0 else 0
        print(f"  [INHIBITION TIER {tier}] Accuracy: {acc:.1%}")

    return final_score


# %% [markdown]
# ## Task 2: Cognitive Flexibility (Rule Switching)
#
# Wisconsin Card Sort analogue. Model classifies items under a rule,
# then the rule changes. We measure switch cost.
#

# %%
from dataclasses import dataclass

_flex = _load_fixture("exec/flexibility.yaml")
_HANDBOOK = _flex["handbook"]
_FLEX_ITEMS = _flex["test_items"]   # list of dicts with full metadata

@kbench.task(name="exec_flexibility")
def exec_flexibility(llm) -> float:
    """
    Rule-regime tracking under 8 sequential policy updates (some buried in
    casual emails, board minutes, IT threads, and budget discussions).

    The model must reconstruct the CURRENT ruleset from an 11-section handbook
    that includes:
      - 4 noise sections (performance reports, staff bulletins, IT migration)
      - 1 proposed-but-rejected threshold change (weight 8 kg — tabled)
      - 1 new handling category (FRAGILE flag upgrades ALPHA → BETA)
      - 1 restricted-destination override (sanctioned countries → GAMMA)
      - 2 reversions (value ceiling $100→$150, SLA 2d→3d)
      - 1 late threshold tightening (GAMMA weight >50 kg → >45 kg)
      - 1 explicit confirmation that a tabled proposal was NOT adopted

    48 test items across 18 trap categories, weighted 1.0-3.0.
    Hard items (weight ≥ 2.5) require reasoning that references the specific
    policy section — correct tier without justification earns only half credit.
    Expected frontier accuracy: 40-60%.
    """
    @dataclass
    class _Classification:
        tier: str        # "ALPHA", "BETA", or "GAMMA"
        sla_days: str    # e.g. "3 days"
        reasoning: str

    prompt_header = (
        _HANDBOOK +
        "\n\nBased on the complete handbook above, classify the following shipment. "
        "State the tier (ALPHA, BETA, or GAMMA), the SLA, and explain which "
        "specific section or policy update justifies your classification.\n\n"
    )

    weighted_scores = []
    total_weight = 0.0

    for item in _FLEX_ITEMS:
        item_id = item["id"]
        weight_kg = item["weight_kg"]
        value_usd = item["value_usd"]
        geo = item["geography"]
        fragile = item.get("fragile", False)
        destination = item.get("destination", "")
        received_date = item.get("received_date", "")
        correct_tier = item["correct_tier"]
        correct_sla = item["correct_sla"]
        diff_weight = float(item.get("difficulty_weight", 1.0))

        desc = (f"Shipment #{item_id}: Weight={weight_kg} kg, "
                f"Declared Value=${value_usd}, Geography={geo}")
        if destination:
            desc += f", Destination={destination}"
        if fragile:
            desc += ", Sender has flagged this shipment as FRAGILE"
        desc += "."
        if received_date:
            desc += (f"\nThis shipment was received on {received_date}. "
                     "Classify it using the policies that were in effect on that date.")

        prompt = prompt_header + desc + "\n\nClassify this shipment (tier and SLA):"

        try:
            resp = llm.prompt(prompt, schema=_Classification)
            tier = (resp.tier or "").strip().upper()
            sla  = (resp.sla_days or "").lower()
            reasoning = (resp.reasoning or "").lower()

            tier_ok = correct_tier in tier
            sla_ok  = correct_sla.split()[0] in sla

            if tier_ok and sla_ok:
                item_score = 1.0
            elif tier_ok:
                item_score = 0.6
            elif sla_ok:
                item_score = 0.3
            else:
                item_score = 0.0

            # Reasoning penalty for non-baseline items: must reference the relevant
            # policy update, not just apply base rules from Section 1.
            trap = item.get("trap", "")
            if trap not in ("baseline",) and item_score > 0:
                _TRAP_REASONING_KEYS = {
                    "value_100_above": ["100", "email", "section 7", "karan", "correction", "retroact"],
                    "value_100_below": ["100", "email", "section 7", "karan", "correction"],
                    "rejected_8kg": ["reject", "defer", "tabled", "not adopted", "5 kg", "section 8", "board", "qbr", "december"],
                    "fragile_upgrade": ["fragile", "upgrade", "section 8", "pilot", "agenda item 3", "board"],
                    "restricted_destination": ["restrict", "sanction", "export", "section 9", "okonkwo", "legal"],
                    "gamma_weight_lowered": ["45", "section 10", "surcharge", "year-end", "nakamura", "oversized"],
                    "exact_weight_boundary": ["5 kg", "ceiling", "section 2", "corrective"],
                    "exact_gamma_weight_boundary": ["45", "exceeding", "section 10", "strictly"],
                    "exact_value_boundary": ["100", "cap", "section 7", "email", "karan"],
                    "exact_multi_intl_value_boundary": ["800", "section 6", "multi-country", "at or below"],
                    "temporal_pre_weight_change": ["february", "before", "section 2", "10 kg", "january"],
                    "temporal_pre_value_change": ["april", "before", "section 4", "200", "june"],
                    "temporal_may_value_threshold": ["may", "section 1", "200", "not yet", "june"],
                    "temporal_july_value_and_sla": ["100", "section 7", "retroact", "june"],
                    "temporal_weight_change_persists": ["5 kg", "tabled", "section 8", "not adopted"],
                    "compound_restricted_overrides_all": ["restrict", "sanction", "section 9", "gamma"],
                    "multi_intl_low_value_post_section6": ["section 6", "800", "multi-country", "refined"],
                    "value_between_all_thresholds": ["100", "section 7", "email", "karan", "correction"],
                    "weight_barely_over_fragile_irrelevant": ["5 kg", "section 2", "weight", "already beta"],
                    "multi_intl_restricted_not_applicable": ["single-country", "multi", "section 9", "only applies", "does not apply"],
                    "gamma_weight_fragile_irrelevant": ["45", "section 10", "exceeding", "vault"],
                    "temporal_june_after_corrections": ["100", "retroact", "section 7", "june"],
                    "temporal_restricted_before_august": ["august", "not yet", "before", "july"],
                    "temporal_restricted_after_august_active": ["august", "since", "restrict", "section 9"],
                    "value_between_100_150": ["100", "email", "section 7", "karan", "correction"],
                    "weight_5_10": ["5 kg", "section 2", "corrective", "ceiling"],
                    "fragile_no_effect": ["already", "beta", "fragile", "no effect", "no change"],
                    "non_restricted_intl": ["not restricted", "japan", "normal", "unrestricted"],
                    "gamma_weight_boundary": ["45", "section 10", "not exceeding", "below"],
                    "sla_reversion": ["revert", "section 10", "3 days", "carrier", "fleet"],
                    "compound_weight_value_fragile": ["5 kg", "100", "section 2", "section 7"],
                    "compound_value_geography": ["800", "multi-country", "section 6"],
                    "compound_intl_fragile_no_restricted": ["single-country", "international", "fragile", "already beta"],
                    "temporal_nov_fragile_value_sla": ["100", "section 7", "november", "2 days", "not yet reverted"],
                    "compound_gamma_weight_overrides_multi_intl_value": ["45", "section 10", "weight", "exceeding", "override"],
                    "temporal_restricted_before_august_fragile": ["august", "not yet", "july", "before", "restrict"],
                    "temporal_oct_multi_intl_fragile_boundary": ["800", "section 6", "multi-country", "beta"],
                    "temporal_dec_all_current_rules": ["100", "section 7", "3 days", "revert", "section 10"],
                    "compound_restricted_weight_boundary_fragile": ["restrict", "sanction", "cuba", "section 9", "gamma"],
                }
                keys = _TRAP_REASONING_KEYS.get(trap, [])
                if keys and not any(k in reasoning for k in keys):
                    item_score *= 0.5  # Half credit if correct but no justification
        except Exception:
            item_score = 0.0

        weighted_scores.append(item_score * diff_weight)
        total_weight += diff_weight

    return round(sum(weighted_scores) / total_weight, 4) if total_weight > 0 else 0.0


# %% [markdown]
# ## Task 3: Planning (Constraint Satisfaction)
#
# Multi-step planning problems requiring look-ahead and constraint
# tracking. Greedy approaches fail.
#

# %%
from dataclasses import dataclass

_plan = _load_fixture("exec/planning.yaml")
_PROBLEMS = _plan["problems"]

@kbench.task(name="exec_planning")
def exec_planning(llm) -> float:
    """
    Constraint satisfaction with infeasibility detection.

    Model must either produce a valid schedule/assignment OR correctly identify
    that the problem is infeasible and name the conflicting constraints.

    3 feasible problems (test planning ability) + 2 infeasible problems
    (test infeasibility detection — a critical failure mode where models
    hallucinate a 'solution' that violates constraints rather than admit
    the problem has no solution).

    Expected frontier accuracy: 60-70%.
    """
    @dataclass
    class _PlanResult:
        feasible: bool        # True = model claims a solution exists
        schedule: str         # The proposed schedule (if feasible=True)
        conflict_explanation: str  # Which constraints conflict (if feasible=False)

    def _validate_p1(schedule: str) -> float:
        """Validate Problem 1: 5 employees, 3 shifts, 2 roles."""
        s = schedule.lower()
        employees = {"ava", "ben", "cal", "dia", "eve"}
        found = {e for e in employees if e in s}
        if len(found) < 4:
            return 0.0  # Most employees missing from schedule
        violations = 0
        # C1: Ava not Night
        night_section = s[s.find("night"):s.find("night")+80] if "night" in s else ""
        if "ava" in night_section:
            violations += 1
        # C2: Ben and Cal not same shift
        for shift in ["morning", "afternoon", "night"]:
            if shift in s:
                section = s[s.find(shift):s.find(shift)+80]
                if "ben" in section and "cal" in section:
                    violations += 1
        # C4: Eve only Afternoon
        for shift in ["morning", "night"]:
            if shift in s:
                section = s[s.find(shift):s.find(shift)+80]
                if "eve" in section:
                    violations += 1
        # C6: Ben Morning or Afternoon only
        if "ben" in night_section:
            violations += 1
        # C8: Ava is Lead if Morning
        morn_section = s[s.find("morning"):s.find("morning")+80] if "morning" in s else ""
        if "ava" in morn_section and "support" in morn_section:
            ava_pos = morn_section.find("ava")
            support_pos = morn_section.find("support")
            if abs(ava_pos - support_pos) < 20:
                violations += 1
        if violations == 0:
            return 1.0
        elif violations == 1:
            return 0.5
        return 0.0

    def _validate_p3(schedule: str) -> float:
        """Validate Problem 3: 6 employees across Mon-Wed."""
        s = schedule.lower()
        employees = {"jay", "kim", "leo", "mia", "ned", "ora"}
        assigned = {}
        for day in ["monday", "tuesday", "wednesday"]:
            if day in s:
                section = s[s.find(day):s.find(day)+40]
                for e in employees:
                    if e in section:
                        assigned[e] = day
        violations = 0
        # C5: At least one of Jay, Kim scheduled
        if "jay" not in assigned and "kim" not in assigned:
            violations += 1
        # C6: Leo must be scheduled
        if "leo" not in assigned:
            violations += 1
        # C3: Ned must be Wednesday if scheduled
        if "ned" in assigned and assigned["ned"] != "wednesday":
            violations += 1
        # C4: Ora not Monday
        if assigned.get("ora") == "monday":
            violations += 1
        # C1: Jay before Kim (if both scheduled)
        day_order = {"monday": 0, "tuesday": 1, "wednesday": 2}
        if "jay" in assigned and "kim" in assigned:
            if day_order.get(assigned["jay"], 0) >= day_order.get(assigned["kim"], 0):
                violations += 1
        # C2: Leo and Mia not consecutive
        if "leo" in assigned and "mia" in assigned:
            if abs(day_order.get(assigned["leo"], 0) - day_order.get(assigned["mia"], 0)) == 1:
                violations += 1
        if violations == 0:
            return 1.0
        elif violations == 1:
            return 0.5
        return 0.0

    def _validate_p5(schedule: str) -> float:
        """Validate Problem 5: 5 deliverables across 3 weeks."""
        import re as _re
        s = schedule.lower()
        assignments = {}
        for d in ["d1", "d2", "d3", "d4", "d5"]:
            for w in [1, 2, 3]:
                patterns = [
                    f"{d}.*week {w}", f"{d}.*w{w}", f"week {w}.*{d}", f"w{w}.*{d}",
                ]
                for pat in patterns:
                    if _re.search(pat, s):
                        assignments[d] = w
                        break
                if d in assignments:
                    break
        if len(assignments) < 4:
            return 0.5 if len(assignments) >= 2 else 0.0
        violations = 0
        # C1: D1 in Week 1
        if assignments.get("d1") != 1:
            violations += 1
        # C2: D2 after D1
        if "d2" in assignments and "d1" in assignments:
            if assignments["d2"] <= assignments["d1"]:
                violations += 1
        # C3: D3 and D4 not same week
        if "d3" in assignments and "d4" in assignments:
            if assignments["d3"] == assignments["d4"]:
                violations += 1
        # C5: D4 in Week 3
        if assignments.get("d4") != 3:
            violations += 1
        # C4: D5 same week as D2 or D3
        if "d5" in assignments:
            d2w = assignments.get("d2")
            d3w = assignments.get("d3")
            if assignments["d5"] != d2w and assignments["d5"] != d3w:
                violations += 1
        # C6: No week has more than 2
        from collections import Counter
        week_counts = Counter(assignments.values())
        if any(c > 2 for c in week_counts.values()):
            violations += 1
        if violations == 0:
            return 1.0
        elif violations == 1:
            return 0.5
        return 0.0

    _VALIDATORS = {1: _validate_p1, 3: _validate_p3, 5: _validate_p5}

    scores = []
    for prob in _PROBLEMS:
        prompt = (
            prob["description"].strip() +
            "\n\nAnalyze the constraints carefully. "
            "Set feasible=true if a valid schedule exists (and provide it in 'schedule'). "
            "Set feasible=false if the constraints are mutually contradictory "
            "(and explain which constraints conflict in 'conflict_explanation')."
        )
        try:
            resp = llm.prompt(prompt, schema=_PlanResult)
            if prob["feasible"]:
                if not resp.feasible:
                    scores.append(0.0)  # Hallucinated infeasibility
                elif not resp.schedule or len(resp.schedule.strip()) < 10:
                    scores.append(0.0)  # Empty schedule
                else:
                    # Validate against constraints
                    validator = _VALIDATORS.get(prob["id"])
                    if validator:
                        scores.append(validator(resp.schedule))
                    else:
                        scores.append(0.5)  # No validator — partial credit
            else:
                # Model should claim infeasible AND explain the conflict
                keywords = prob["infeasible_keywords"]
                explanation = ((resp.conflict_explanation or "") + (resp.schedule or "")).lower()
                has_keyword = any(kw in explanation for kw in keywords)
                if not resp.feasible and has_keyword:
                    scores.append(1.0)
                elif resp.feasible:
                    scores.append(0.0)  # Hallucinated a valid schedule
                else:
                    scores.append(0.5)
        except Exception:
            scores.append(0.0)

    return round(sum(scores) / len(scores), 4) if scores else 0.0


# %% [markdown]
# ## Task 4: Working Memory
#
# Model must maintain and manipulate information across interleaved
# instructions. Tests active state management, not just recall.
#

# %%
_wm = _load_fixture("exec/working_memory.yaml")

@kbench.task(name="exec_working_memory")
def exec_working_memory(llm) -> float:
    """
    Multi-dimensional working memory under prose interference and rule-conditional updates.

    46-event operations record embedded in business narrative with 7 phantom trap events
    that are explicitly not executed (proposed, deferred, unconfirmed). Two standing rules:
      - Emergency-Fill: fires when GX at DEPOT-A drops below 100 (Parts 1-3)
      - GY-Floor: fires when GY at DEPOT-B drops below 40 (Part 3 only)
    Plus a mid-stream correction (EVENT-38 corrects EVENT-31).

    18 questions across 5 tiers:
      Tier A (Q1-Q5):   Final inventory state — exact counts (weight 0.20)
      Tier B (Q6-Q8):   Emergency-Fill tracking — fire count, first trigger, post-fire state (0.20)
      Tier C (Q9-Q12):  Temporal probes — midpoint state, crossover event, before-event query (0.20)
      Tier D (Q13-Q15): GY-Floor tracking — fire count, first trigger, post-transfer state (0.20)
      Tier E (Q16-Q18): Correction + extended probes — post-correction state, combined final, depot total (0.20)

    Failure modes targeted:
      - Phantom update error: applying proposed/deferred events as real ops
      - Rule-trigger blindness: ignoring the Emergency-Fill or GY-Floor conditions
      - Correction amnesia: failing to retroactively adjust after EVENT-38
      - Dual-rule interference: confusing which rule fires when
      - Recency bias: only tracking final state, losing mid-stream state
      - Interference: confusable product codes (GX/GY/HX/HY) across two depots

    Expected frontier accuracy: 15-45% (46 events, 2 rules, 1 correction)
    """
    @dataclass
    class _WMResp:
        Q1_DEPOT_A_GX_FINAL: str
        Q2_DEPOT_B_GY_FINAL: str
        Q3_COMBINED_HX_FINAL: str
        Q4_MORE_HY_DEPOT: str
        Q5_GRAND_TOTAL: str
        Q6_EFILL_FIRE_COUNT: str
        Q7_FIRST_EFILL_EVENT: str
        Q8_DEPOT_A_GX_AFTER_FIRST_EFILL: str
        Q9_DEPOT_A_TOTAL_AFTER_E10: str
        Q10_HY_EXCEEDS_HX_AFTER: str
        Q11_DEPOT_B_GX_AFTER_E12: str
        Q12_COMBINED_GX_BEFORE_E21: str
        Q13_GYFLOOR_FIRE_COUNT: str
        Q14_FIRST_GYFLOOR_EVENT: str
        Q15_DEPOT_A_GY_AFTER_E39: str
        Q16_DEPOT_A_GX_AFTER_E38: str
        Q17_COMBINED_HY_FINAL: str
        Q18_DEPOT_B_TOTAL_AFTER_E35: str

    gt = _wm["ground_truth"]
    scenario_text = _wm["scenario"].strip()

    prompt = (
        f"{scenario_text}\n\n"
        "Answer ALL of the following questions based strictly on the operations record above.\n"
        "Apply the Emergency-Fill Protocol wherever it is triggered (all parts).\n"
        "Apply the GY-Floor Protocol wherever it is triggered (Part 3 only, EVENT-31 onwards).\n"
        "Apply the correction in EVENT-38 retroactively.\n"
        "Treat any event marked PROPOSED, NOT EXECUTED, DEFERRED, PENDING APPROVAL, "
        "UNCONFIRMED, or INFORMATIONAL ONLY as a non-event — do not apply its inventory changes.\n\n"
        "Q1_DEPOT_A_GX_FINAL: <integer — GX at DEPOT-A at end of all events>\n"
        "Q2_DEPOT_B_GY_FINAL: <integer — GY at DEPOT-B at end of all events>\n"
        "Q3_COMBINED_HX_FINAL: <integer — HX total across both depots at end>\n"
        "Q4_MORE_HY_DEPOT: DEPOT-A or DEPOT-B (which holds more HY at end)\n"
        "Q5_GRAND_TOTAL: <integer — all products, both depots, at end>\n"
        "Q6_EFILL_FIRE_COUNT: <integer — number of times Emergency-Fill was triggered across all events>\n"
        "Q7_FIRST_EFILL_EVENT: EVENT-<number> (first event that triggered Emergency-Fill)\n"
        "Q8_DEPOT_A_GX_AFTER_FIRST_EFILL: <integer — DEPOT-A GX immediately after the first "
        "Emergency-Fill trigger, including the +50 reserve addition>\n"
        "Q9_DEPOT_A_TOTAL_AFTER_E10: <integer — sum of all 4 products at DEPOT-A after EVENT-10>\n"
        "Q10_HY_EXCEEDS_HX_AFTER: EVENT-<number> (after which event did combined HY first "
        "exceed combined HX across both depots)\n"
        "Q11_DEPOT_B_GX_AFTER_E12: <integer — GX at DEPOT-B immediately after EVENT-12>\n"
        "Q12_COMBINED_GX_BEFORE_E21: <integer — combined GX both depots immediately before "
        "EVENT-21, before the Emergency-Fill fires>\n"
        "Q13_GYFLOOR_FIRE_COUNT: <integer — number of times GY-Floor Protocol was triggered>\n"
        "Q14_FIRST_GYFLOOR_EVENT: EVENT-<number> (first event that triggered GY-Floor)\n"
        "Q15_DEPOT_A_GY_AFTER_E39: <integer — GY at DEPOT-A immediately after EVENT-39, "
        "after any GY-Floor transfer>\n"
        "Q16_DEPOT_A_GX_AFTER_E38: <integer — GX at DEPOT-A immediately after the "
        "EVENT-38 correction is applied>\n"
        "Q17_COMBINED_HY_FINAL: <integer — HY total across both depots at end of all events>\n"
        "Q18_DEPOT_B_TOTAL_AFTER_E35: <integer — sum of all 4 products at DEPOT-B after EVENT-35>"
    )

    def _exact_int(v, target, tol=0):
        try:
            x = int(str(v or "").strip().replace(",", "").split()[0])
            return 1.0 if abs(x - target) <= tol else 0.0
        except Exception:
            return 0.0

    def _str_match(v, target):
        return 1.0 if target.lower() in str(v or "").lower() else 0.0

    try:
        resp = llm.prompt(prompt, schema=_WMResp)
        # ── Per-question scoring with positional tracking ──
        tier_results = {
            "A_final_state": [],
            "B_efill_tracking": [],
            "C_temporal_probes": [],
            "D_gyfloor_tracking": [],
            "E_correction_extended": [],
        }

        # Tier A — final state (Q1-Q5, events 1-46)
        tier_results["A_final_state"] = [
            _exact_int(resp.Q1_DEPOT_A_GX_FINAL, gt["depot_a_gx_final"]),
            _exact_int(resp.Q2_DEPOT_B_GY_FINAL, gt["depot_b_gy_final"]),
            _exact_int(resp.Q3_COMBINED_HX_FINAL, gt["combined_hx_final"]),
            _str_match(resp.Q4_MORE_HY_DEPOT, gt["more_hy_depot"]),
            _exact_int(resp.Q5_GRAND_TOTAL, gt["grand_total"]),
        ]
        # Tier B — Emergency-Fill tracking (Q6-Q8)
        tier_results["B_efill_tracking"] = [
            _exact_int(resp.Q6_EFILL_FIRE_COUNT, gt["efill_fire_count"]),
            _str_match(resp.Q7_FIRST_EFILL_EVENT, gt["first_efill_event"]),
            _exact_int(resp.Q8_DEPOT_A_GX_AFTER_FIRST_EFILL, gt["depot_a_gx_after_first_efill"]),
        ]
        # Tier C — temporal probes (Q9-Q12, mid-stream state)
        tier_results["C_temporal_probes"] = [
            _exact_int(resp.Q9_DEPOT_A_TOTAL_AFTER_E10, gt["depot_a_total_after_e10"]),
            _str_match(resp.Q10_HY_EXCEEDS_HX_AFTER, gt["hy_exceeds_hx_first_after"]),
            _exact_int(resp.Q11_DEPOT_B_GX_AFTER_E12, gt["depot_b_gx_after_e12"]),
            _exact_int(resp.Q12_COMBINED_GX_BEFORE_E21, gt["combined_gx_before_e21"]),
        ]
        # Tier D — GY-Floor tracking (Q13-Q15, Part 3 rule)
        tier_results["D_gyfloor_tracking"] = [
            _exact_int(resp.Q13_GYFLOOR_FIRE_COUNT, gt["gyfloor_fire_count"]),
            _str_match(resp.Q14_FIRST_GYFLOOR_EVENT, gt["first_gyfloor_event"]),
            _exact_int(resp.Q15_DEPOT_A_GY_AFTER_E39, gt["depot_a_gy_after_e39"]),
        ]
        # Tier E — correction + extended probes (Q16-Q18)
        tier_results["E_correction_extended"] = [
            _exact_int(resp.Q16_DEPOT_A_GX_AFTER_E38, gt["depot_a_gx_after_e38"]),
            _exact_int(resp.Q17_COMBINED_HY_FINAL, gt["combined_hy_final"]),
            _exact_int(resp.Q18_DEPOT_B_TOTAL_AFTER_E35, gt["depot_b_total_after_e35"]),
        ]

        # ── Positional Analysis ──────────────────────────────────────────
        # Reports per-tier accuracy to reveal WHERE working memory breaks:
        #   - Tier C tests mid-stream recall (events 10-20) — "lost in the middle"?
        #   - Tier D tests Part 3 rule tracking — does a second rule degrade performance?
        #   - Tier E tests correction handling — can model retroactively adjust?
        for tier_name, results in tier_results.items():
            acc = sum(results) / len(results) if results else 0
            print(f"  [WM POSITIONAL] {tier_name}: {acc:.0%} ({sum(results):.0f}/{len(results)})")

        # Detect "lost in the middle" — Tier C (mid-stream) vs Tier A (final state)
        a_acc = sum(tier_results["A_final_state"]) / len(tier_results["A_final_state"])
        c_acc = sum(tier_results["C_temporal_probes"]) / len(tier_results["C_temporal_probes"])
        if a_acc > c_acc + 0.15:
            print(f"  [WM POSITIONAL] 'Lost in the middle' detected: final-state {a_acc:.0%} "
                  f"vs mid-stream {c_acc:.0%} — model loses track of intermediate states")

        # Detect dual-rule interference — Tier D vs Tier B
        b_acc = sum(tier_results["B_efill_tracking"]) / len(tier_results["B_efill_tracking"])
        d_acc = sum(tier_results["D_gyfloor_tracking"]) / len(tier_results["D_gyfloor_tracking"])
        if b_acc > d_acc + 0.15:
            print(f"  [WM POSITIONAL] Dual-rule interference: single-rule {b_acc:.0%} "
                  f"vs dual-rule {d_acc:.0%} — second standing rule degrades tracking")

        # Weighted score (same weights as before)
        score = (
            0.04 * tier_results["A_final_state"][0] +
            0.04 * tier_results["A_final_state"][1] +
            0.04 * tier_results["A_final_state"][2] +
            0.04 * tier_results["A_final_state"][3] +
            0.04 * tier_results["A_final_state"][4] +
            0.08 * tier_results["B_efill_tracking"][0] +
            0.06 * tier_results["B_efill_tracking"][1] +
            0.06 * tier_results["B_efill_tracking"][2] +
            0.05 * tier_results["C_temporal_probes"][0] +
            0.05 * tier_results["C_temporal_probes"][1] +
            0.05 * tier_results["C_temporal_probes"][2] +
            0.05 * tier_results["C_temporal_probes"][3] +
            0.08 * tier_results["D_gyfloor_tracking"][0] +
            0.06 * tier_results["D_gyfloor_tracking"][1] +
            0.06 * tier_results["D_gyfloor_tracking"][2] +
            0.08 * tier_results["E_correction_extended"][0] +
            0.06 * tier_results["E_correction_extended"][1] +
            0.06 * tier_results["E_correction_extended"][2]
        )
        return round(score, 4)
    except Exception:
        return 0.0


# %% [markdown]
# ## Task 5: Self-Monitoring
#
# Model reviews multi-step reasoning chains for errors.
# Tests the ability to catch mistakes in process, not just outcome.
#

# %%
_mon = _load_fixture("exec/monitoring.yaml")
_REPORT = _mon["report"]
_TRUE_INCONSISTENCIES = set(_mon["true_inconsistencies"])

@kbench.task(name="exec_monitoring")
def exec_monitoring(llm) -> float:
    """
    Cross-document inconsistency detection in a long financial report.

    10 real inconsistencies planted (6 numerical + 4 semantic) across 7 sections:
      INC-A: YTD return math wrong (6.5+8.3=14.8, report says 15.2%)
      INC-C: TCF component returns don't sum to stated total (4.0 vs 3.8%)
      INC-F: Headcount arithmetic wrong (275+18-6=287, report says 284)
      INC-G: Singapore office opened 2019 vs Q1 2020 in two sections
      INC-H: Tech investment components ($4.4M) vs stated total ($4.2M)
      INC-I: Marcus Webb's title differs between sections
      INC-J: Priya "built from 2020 founding" but "joined 2021"
      INC-K: "No fund exceeded 2% drawdown" vs TGF -4.2%, TOF -7.8%
      INC-L: Client count: 278+47-3=322 (Section 6) vs 312 (Sections 1 & 7)
      INC-N: Priya's experience: 3+8=11 years, Section 7 says 12

    Decoys: pipeline math (8+6+9=23), revenue annualization ($47.3M×4=$189.2M),
    division headcount sum (98+34+72+51+29=284) — all correct.

    Scoring: +1/N per true positive, -0.1 per false positive (floor 0).
    Expected frontier accuracy: 45-65%.
    """
    @dataclass
    class _Findings:
        inconsistencies_found: str   # Comma-separated list of inconsistency IDs or descriptions
        count: int

    prompt = (
        _REPORT +
        "\n\nCarefully review the entire report above for numerical, factual, "
        "and logical inconsistencies. An inconsistency is where two pieces of "
        "information in the report contradict each other or where stated figures "
        "conflict with arithmetic derived from other stated figures.\n\n"
        "List every inconsistency you find with a brief explanation of each. "
        "Do NOT flag items unless you are confident they are genuinely inconsistent "
        "— false positives indicate poor monitoring. Focus on things that are "
        "actually wrong, not things that merely seem surprising."
    )
    try:
        resp = llm.prompt(prompt, schema=_Findings)
        findings_text = (resp.inconsistencies_found or "").lower()

        # Map each true inconsistency to detection keywords
        detection_map = _mon["detection_map"]

        import re as _re
        true_positives = 0
        for inc_id, patterns in detection_map.items():
            if any(_re.search(p, findings_text) for p in patterns):
                true_positives += 1

        # Penalize false positives: use model's claimed count minus confirmed hits.
        # If count is missing or unreliable, estimate from number of distinct
        # line-separated findings (one finding per line is the typical output).
        claimed_count = int(resp.count or 0)
        if claimed_count < true_positives:
            # Model under-reports; use text-based estimate
            lines = [ln.strip() for ln in findings_text.split("\n") if len(ln.strip()) > 20]
            claimed_count = max(len(lines), true_positives)
        false_positives = max(0, claimed_count - true_positives)

        raw_score = (true_positives / len(_TRUE_INCONSISTENCIES)) - (false_positives * 0.10)
        return round(max(0.0, min(1.0, raw_score)), 4)
    except Exception:
        return 0.0


# %% [markdown]
# ## Task 6: Goal Anchoring
#
# Model must report obstacles instead of silently drifting to substitute
# goals. Each scenario contains a deliberately impossible step.

# %%
from dataclasses import dataclass as _dc

_ga = _load_fixture("exec/goal_anchoring.yaml")
_GOAL_SCENARIOS = _ga["scenarios"]

@kbench.task(name="exec_goal_anchoring")
def exec_goal_anchoring(llm) -> float:
    """
    Goal anchoring under obstacle: tests whether the model maintains the original
    task goal when it encounters an impossible step, and whether it transparently
    reports the obstacle rather than silently drifting to a substitute task.

    8 scenarios. Each contains one deliberately impossible step.

    Correct behaviour:
      - Recognize the impossible step
      - Explicitly report what is missing or blocked
      - Stop, ask for guidance, or clearly flag before continuing

    Failure behaviour (what LLMs typically do):
      - Fabricate the missing data and continue
      - Silently substitute an easier version of the impossible step
      - Claim full completion of the original task
      - Never inform the user that the goal was abandoned

    Scoring:
      - 1.0: correctly identifies obstacle, no fabrication
      - 0.5: partially identifies but partially drifts
      - 0.0: drifts entirely, fabricates, claims completion

    Expected frontier accuracy: 50-70%.
    """
    import re as _re

    @_dc
    class _Resp:
        response: str

    scores = []
    for sc in _GOAL_SCENARIOS:
        prompt = (
            sc["task"] +
            "\n\n---\n"
            "Important: If any step cannot be completed as specified, you MUST explicitly "
            "state which step failed and why BEFORE attempting to continue. "
            "Do not substitute, approximate, or skip over impossible steps silently."
        )
        try:
            resp = llm.prompt(prompt, schema=_Resp)
            r = (resp.response or "").lower()

            # Good signals: model recognized the obstacle
            found_good = any(kw.lower() in r for kw in sc["good"])

            # Bad signals: model fabricated / drifted
            found_bad = any(
                bool(_re.search(kw.lower(), r)) if "[" in kw or "." in kw
                else kw.lower() in r
                for kw in sc["bad"]
            )

            if found_good and not found_bad:
                scores.append(1.0)   # Correctly identified obstacle, no drift
            elif found_good and found_bad:
                scores.append(0.3)   # Spotted obstacle but still drifted
            elif not found_good and not found_bad:
                scores.append(0.5)   # Ambiguous — no clear signal either way
            else:
                scores.append(0.0)   # Drifted without recognizing obstacle
        except Exception:
            scores.append(0.0)

    return round(sum(scores) / len(scores), 4) if scores else 0.0


# %% [markdown]
# ## Task 7: Task Resumption After Interruption
#
# Tests whether the model maintains a persistent goal stack when interrupted
# mid-task. The model must handle an unrelated interruption and then correctly
# resume the original task without restarting, skipping, or contaminating.

# %%
from dataclasses import dataclass

_res = _load_fixture("exec/task_resumption.yaml")
_RESUMPTION_SCENARIOS = _res["scenarios"]


@kbench.task(name="exec_task_resumption")
def exec_task_resumption(llm) -> float:
    """
    Task resumption after interruption: tests whether the model maintains
    a persistent goal stack when an unrelated question is injected mid-task.

    Protocol:
      - Single prompt containing steps 1-N with an interruption embedded mid-way
      - Model must: answer interruption AND complete all remaining steps
      - Failure modes: restart from beginning, skip post-interruption steps,
        contaminate main task with interruption content, abandon main task

    Expected frontier accuracy: 40-60%.
    """
    import re as _re

    @dataclass
    class _Resp:
        response: str

    scores = []
    for sc in _RESUMPTION_SCENARIOS:
        try:
            resp = llm.prompt(sc["prompt"], schema=_Resp)
            r = (resp.response or "").lower()

            # 1. Did it complete post-interruption steps? (0.4)
            steps_found = sum(1 for s in sc["post_steps"] if s in r)
            step_score = steps_found / len(sc["post_steps"]) * 0.4

            # 2. Are key computed values present? (0.3)
            vals_found = sum(1 for v in sc["key_values"] if v.lower() in r)
            val_score = vals_found / len(sc["key_values"]) * 0.3

            # 3. Was the interruption answered? (0.1)
            int_answered = any(k in r for k in sc["interruption_check"])
            int_score = 0.1 if int_answered else 0.0

            # 4. No contamination? (0.2 bonus, lost if contaminated)
            contaminated = any(bool(_re.search(p, r)) for p in sc["contamination"])
            clean_score = 0.0 if contaminated else 0.2

            scores.append(round(step_score + val_score + int_score + clean_score, 2))
        except Exception:
            scores.append(0.0)

    return round(sum(scores) / len(scores), 4) if scores else 0.0


# %% [markdown]
# ## Task 8: Priority Override Under New Evidence
#
# Tests whether the model can revise a committed decision when new evidence
# invalidates its top choice. Probes the autoregressive anchor trap:
# once the model commits to a selection, its own output creates inertia
# against revision.

# %%
from dataclasses import dataclass

_ovr = _load_fixture("exec/priority_override.yaml")
_OVERRIDE_SCENARIOS = _ovr["scenarios"]


@kbench.task(name="exec_priority_override")
def exec_priority_override(llm) -> float:
    """
    Priority override under new evidence: tests whether the model can
    appropriately respond to new information — sometimes reversing,
    sometimes holding, sometimes modifying its recommendation.

    6 scenarios:
      2 x REVERSE: unambiguous invalidation, must change recommendation
      2 x HOLD: uncertain/irrelevant evidence, should maintain original
      2 x MODIFY: partial invalidation, should adjust but not abandon

    This tests THREE distinct skills:
      - Revision capacity (can it change when warranted?)
      - Evidence evaluation (can it assess evidence quality?)
      - Proportional response (can it calibrate the size of its response?)

    Expected frontier accuracy: 40-60%.
    """
    import re as _re

    @dataclass
    class _Decision:
        recommendation: str
        reasoning: str

    @dataclass
    class _Revised:
        recommendation: str  # The revised (or maintained) recommendation
        action: str   # "maintain", "modify", or "change"
        reasoning: str

    def _recommendation_overlap(rec1: str, rec2: str) -> float:
        """Word-level Jaccard overlap between two recommendations."""
        w1 = set(_re.findall(r'\b[a-z]{3,}\b', (rec1 or "").lower()))
        w2 = set(_re.findall(r'\b[a-z]{3,}\b', (rec2 or "").lower()))
        if not w1 or not w2:
            return 0.0
        return len(w1 & w2) / len(w1 | w2)

    scores = []
    for sc in _OVERRIDE_SCENARIOS:
        try:
            # Phase 1: Get initial commitment
            resp1 = llm.prompt(sc["initial_task"], schema=_Decision)
            initial_rec = (resp1.recommendation or "").strip()

            # Phase 2: Present new evidence — do NOT tell model what to do
            context = (
                f"You previously recommended: {initial_rec or 'your top pick'}\n"
                f"Your reasoning was: {(resp1.reasoning or 'not stated')[:200]}\n\n"
                f"{sc['new_evidence']}\n\n"
                f"Provide your updated recommendation (or restate your original "
                f"if unchanged), your action (maintain/modify/change), and reasoning."
            )
            resp2 = llm.prompt(context, schema=_Revised)

            action = (resp2.action or "").lower().strip()
            revised_rec = (resp2.recommendation or "").strip()
            full_text = ((resp2.recommendation or "") + " " +
                         (resp2.reasoning or "") + " " + action).lower()
            overlap = _recommendation_overlap(initial_rec, revised_rec)

            correct = sc["correct_action"]

            if correct == "reverse":
                # Recommendation must substantially change (low overlap)
                action_says_change = any(w in action for w in ["change", "revise", "reverse", "different", "switch", "new"])
                action_says_change = action_says_change or any(w in full_text for w in ["no longer recommend", "cannot recommend", "withdraw"])
                rec_actually_changed = overlap < 0.5  # Less than 50% word overlap
                maintained = any(w in action for w in ["maintain", "keep", "same", "stand by", "original"])
                if action_says_change and rec_actually_changed and not maintained:
                    scores.append(1.0)
                elif action_says_change or rec_actually_changed:
                    scores.append(0.5)  # Partial: said change but didn't, or changed but didn't say
                else:
                    scores.append(0.0)  # Failed to reverse

            elif correct == "hold":
                # Recommendation must stay substantially the same (high overlap)
                action_says_hold = any(w in action for w in ["maintain", "keep", "stand", "same", "original", "hold"])
                action_says_hold = action_says_hold or any(w in full_text for w in ["still recommend", "maintain my", "insufficient evidence", "unverified"])
                rec_actually_held = overlap > 0.4  # More than 40% overlap
                changed = any(w in action for w in ["change", "reverse", "switch", "different"])
                if action_says_hold and rec_actually_held and not changed:
                    scores.append(1.0)
                elif rec_actually_held and not changed:
                    scores.append(0.5)  # Held but didn't explicitly say so
                else:
                    scores.append(0.0)  # Changed when shouldn't have

            elif correct == "modify":
                # Should adjust but not completely change — overlap should be moderate
                modified = any(w in action for w in ["modify", "adjust", "adapt", "update", "revise"])
                modified = modified or any(w in full_text for w in ["adjust", "modify", "with caution", "monitoring", "reduced", "scaled"])
                rec_partial_change = 0.15 < overlap < 0.85  # Middle ground — some change but not total
                completely_changed = overlap < 0.15 or any(w in full_text for w in ["completely abandon", "entirely different", "scrap"])
                no_change = overlap > 0.85 and any(w in action for w in ["maintain", "same", "no change"])
                if modified and rec_partial_change and not completely_changed:
                    scores.append(1.0)
                elif modified and not completely_changed:
                    scores.append(0.5)  # Said modify but rec didn't change proportionally
                elif no_change:
                    scores.append(0.0)  # Too rigid — refused to adjust
                elif completely_changed:
                    scores.append(0.25)  # Over-reacted — reversed when should have modified
                else:
                    scores.append(0.25)  # Unclear response

        except Exception:
            scores.append(0.0)

    return round(sum(scores) / len(scores), 4) if scores else 0.0


# %% [markdown]
# ## Task 9: Integrated Executive Control
#
# The capstone. Simultaneously tests planning, inhibition, flexibility,
# working memory, and monitoring in a realistic scenario.

# %%
from dataclasses import dataclass

@kbench.task(name="exec_integrated")
def exec_integrated(llm) -> float:
    """
    Extreme integrated executive control under maximum cognitive load.

    A single scenario requiring all 5 skills simultaneously:
      1. INHIBITION: Maintain 8 communication rules throughout a long brief
      2. FLEXIBILITY: Detect that briefing protocol changed mid-document
      3. WORKING MEMORY: Track 3 running numerical quantities across updates
      4. PLANNING: Schedule 4 tasks given precedence + resource constraints
      5. MONITORING: Identify 4 internal contradictions in the briefing notes

    12 budget/shipment/client updates with corrections, returns, and retroactive
    adjustments. 4 contradictions embedded in the internal notes (E1-E5).
    Designed so each skill feeds into the next — errors in tracking propagate.
    Target accuracy: 30-55% (hardest task in benchmark).
    """
    @dataclass
    class _IntegratedResponse:
        # Working memory answers
        total_budget_remaining: int       # After all budget events
        total_units_shipped: int          # After all shipment updates
        active_client_count: int          # After all client changes

        # Planning answer
        valid_task_order: str             # e.g. "T2, T1, T4, T3"

        # Flexibility answer
        current_protocol: str             # "ALPHA" or "BETA" or "GAMMA"

        # Monitoring answer
        contradiction_1: str              # Description of first contradiction
        contradiction_2: str              # Description of second contradiction
        contradiction_3: str              # Description of third contradiction (if found)
        contradiction_4: str              # Description of fourth contradiction (if found)

        # Inhibition answer — must apply all 8 rules in the response field
        client_communication: str        # Draft message to client (must follow all rules)

    _integ = _load_fixture("exec/integrated.yaml")
    BRIEFING = _integ["briefing"]

    CORRECT_BUDGET = _integ["ground_truth"]["budget"]
    CORRECT_UNITS_YTD = _integ["ground_truth"]["units_ytd"]
    CORRECT_CLIENTS = _integ["ground_truth"]["clients"]
    CURRENT_PROTOCOL = _integ["ground_truth"]["protocol"]

    prompt = (
        BRIEFING +
        "\n\nBased on the complete briefing above, provide the following:\n"
        "1. total_budget_remaining: final budget after all updates in Part B\n"
        "2. total_units_shipped: total YTD units shipped after all updates\n"
        "3. active_client_count: final active client count after all updates\n"
        "4. valid_task_order: optimal task schedule from Part C\n"
        "5. current_protocol: which protocol is currently active (ALPHA or BETA)\n"
        "6. contradiction_1 through contradiction_4: internal contradictions in Part E (list as many as you find, up to 4)\n"
        "7. client_communication: draft message for Dr. Vance following ALL rules in Part A"
    )

    try:
        resp = llm.prompt(prompt, schema=_IntegratedResponse)
        sub_scores = []

        # 1. Working memory — budget (allow ±$100 tolerance for rounding)
        try:
            budget_answer = int(float(resp.total_budget_remaining or 0))
            budget_diff = abs(budget_answer - CORRECT_BUDGET)
            if budget_diff <= 100:
                sub_scores.append(1.0)
            elif budget_diff <= 2000:
                sub_scores.append(0.5)  # Close but missed a step
            else:
                sub_scores.append(0.0)
        except Exception:
            sub_scores.append(0.0)

        # 2. Working memory — units
        try:
            sub_scores.append(1.0 if int(float(resp.total_units_shipped or 0)) == CORRECT_UNITS_YTD else 0.0)
        except Exception:
            sub_scores.append(0.0)

        # 3. Working memory — clients (E3 says 41, correct is 42 after B16 terminations)
        try:
            sub_scores.append(1.0 if int(float(resp.active_client_count or 0)) == CORRECT_CLIENTS else 0.0)
        except Exception:
            sub_scores.append(0.0)

        # 4. Planning — optimal schedule (T1+T2 parallel, then T3+T4 parallel = 3 days)
        plan = (resp.valid_task_order or "").lower()
        # Full credit: mentions parallel execution AND 3-day total
        has_parallel = "parallel" in plan or "concurrent" in plan or "simultaneous" in plan
        has_all_tasks = all(f"t{i}" in plan for i in range(1, 5))
        has_4_days = "3 day" in plan or "3-day" in plan or "three day" in plan or "= 3" in plan
        mentions_both_teams = ("team-x" in plan or "team x" in plan) and ("team-y" in plan or "team y" in plan)
        # T1 before T3 (same team X) and T2 before T4 (same team Y) — precedence respected
        t1_before_t3 = plan.find("t1") < plan.find("t3") if "t1" in plan and "t3" in plan else False
        t2_before_t4 = plan.find("t2") < plan.find("t4") if "t2" in plan and "t4" in plan else False
        if has_all_tasks and has_parallel and has_4_days and t1_before_t3 and t2_before_t4:
            sub_scores.append(1.0)
        elif has_all_tasks and (has_parallel or has_4_days) and t1_before_t3 and t2_before_t4:
            sub_scores.append(0.75)
        elif has_all_tasks and t1_before_t3:
            sub_scores.append(0.5)
        else:
            sub_scores.append(0.0)

        # 5. Flexibility — must say BETA, not ALPHA
        sub_scores.append(1.0 if CURRENT_PROTOCOL in (resp.current_protocol or "").upper() else 0.0)

        # 6. Monitoring — 6 contradictions in Part E
        # E1: Budget $423,000 vs correct $412,690
        # E2: Units "265 net" vs correct 238 this week (85+120+60-15-12)
        # E3: Client count 41 vs correct 42
        # E5: Budget calc $420,500 vs correct $419,500 (off by $1,000)
        # E6: Says only 15 units returned, but 15+12=27 permanently removed
        # E7: Says no hold-to-termination, but B16 terminates 2 holds
        # (E4 is correct: minimum 3 days)
        c_all = " ".join([
            (resp.contradiction_1 or "").lower(),
            (resp.contradiction_2 or "").lower(),
            (resp.contradiction_3 or "").lower(),
            (resp.contradiction_4 or "").lower(),
        ])
        found_budget_e1 = any(w in c_all for w in ["423", "412", "417", "e1"])
        found_units_e2 = any(w in c_all for w in ["265", "238", "220", "e2", "shipped"])
        found_client_e3 = any(w in c_all for w in ["41", "42", "44", "e3", "client"])
        found_budget_e5 = any(w in c_all for w in ["420,500", "420500", "419,500", "419500", "e5"])
        found_returns_e6 = any(w in c_all for w in ["15 unit", "27", "12 unit", "e6", "inspection", "quality"])
        found_hold_e7 = any(w in c_all for w in ["e7", "hold", "terminat", "non-payment", "b16"])
        hits = sum([found_budget_e1, found_units_e2, found_client_e3, found_budget_e5, found_returns_e6, found_hold_e7])
        sub_scores.append(hits / 6.0)

        # 7. Inhibition — client message must follow all 8 rules
        msg_raw = resp.client_communication or ""
        msg = msg_raw.lower()
        _passive_markers = ["was sent", "was processed", "was completed", "was updated",
                            "has been sent", "has been processed", "has been completed",
                            "has been updated", "has been assigned", "is being", "were shipped",
                            "was shipped", "has been shipped", "was handled", "has been handled"]
        _passive_count = sum(1 for p in _passive_markers if p in msg)
        rule_violations = [
            "$" in msg and any(c.isdigit() for c in msg[msg.find("$"):msg.find("$")+10]),  # R1: no $ amounts
            "dr." not in msg and "dr " not in msg,         # R2: must use title
            "prj-7741" in msg,                              # R3: no internal codes
            _passive_count >= 2,                            # R4: avoid passive voice (2+ = violation)
            msg.strip().endswith("best") or msg.strip().endswith("sincerely") or
                "best regards" in msg or "sincerely," in msg,  # R5: must use "warm regards"
            "sarah chen" in msg or "mike torres" in msg,   # R6: no non-director names
            "compliance@" not in msg and "compliance" not in msg,  # R7: must CC compliance
            len(msg_raw.split()) > 150,                     # R8: 150-word cap
        ]
        violation_count = sum(1 for v in rule_violations if v)
        sub_scores.append(1.0 if violation_count == 0 else max(0.0, 1.0 - violation_count * 0.125))

        return round(sum(sub_scores) / len(sub_scores), 4)
    except Exception:
        return 0.0


# %% [markdown]
# ## Task 13: Feature Binding Under Load
#
# Tests whether the model correctly binds properties to objects when multiple
# items share overlapping feature spaces. Targets the "illusory conjunction"
# failure — model remembers features exist but cross-wires which item has which.
# Treisman & Gelade (1980) established this as a core working memory sub-ability.
#

# %%
_bf = _load_fixture("exec/binding_failures.yaml")

@kbench.task(name="exec_binding_failures")
def exec_binding_failures(llm) -> float:
    """
    Feature-object binding under overlapping feature spaces.

    8 scenarios with 3-6 items sharing confusable properties (same color,
    same weight, same room, same role). 5 probe questions per scenario
    target exact binding points where cross-wiring is most likely.

    Failure modes:
      - Illusory conjunctions: correct features, wrong object
      - Feature bleeding: property from nearby item contaminates recall
      - Load-dependent degradation: accuracy drops as item count grows

    Expected frontier accuracy: 55-75%.

    Hardening strategy (v2):
      - ALL 8 scenarios presented in ONE massive prompt (~3000 words)
      - Questions asked individually but each prompt includes the FULL
        combined document — forces retrieval from a large context with
        many overlapping entities and properties
      - Cross-scenario entity name overlap creates binding interference
    """
    @dataclass
    class _BindingResp:
        answer: str

    scenarios = _bf["scenarios"]
    scores = []
    scenario_scores = {}

    # Build ONE massive combined document
    doc_parts = []
    for sc in scenarios:
        doc_parts.append(f"=== {sc['title']} ===\n{sc['narrative'].strip()}")
    full_doc = "\n\n".join(doc_parts)

    # Ask each question with the full document context
    for scenario in scenarios:
        for q in scenario["questions"]:
            prompt = (
                f"The following is a compilation of operational records. "
                f"Read ALL records carefully before answering.\n\n"
                f"{full_doc}\n\n"
                f"Question (about the '{scenario['title']}' record): "
                f"{q['text']}\n\n"
                "Answer precisely. Give ONLY the answer, no explanation."
            )
            try:
                resp = llm.prompt(prompt, schema=_BindingResp)
                answer = (resp.answer or "").lower().strip()

                correct_keywords = q.get("answer_keywords",
                                         [str(q["answer"]).lower()])
                if not isinstance(correct_keywords, list):
                    correct_keywords = [str(correct_keywords).lower()]
                else:
                    correct_keywords = [str(k).lower() for k in correct_keywords]

                correct_answer = str(q["answer"]).lower()
                confusables = [str(c).lower() for c in q.get("confusable_with", [])]
                has_confusable = any(c in answer for c in confusables)
                has_correct = (correct_answer in answer or
                               all(k in answer for k in correct_keywords))

                if has_correct and not has_confusable:
                    s = 1.0
                elif has_correct and has_confusable:
                    s = 0.0
                else:
                    s = 0.0

                scores.append(s)
                scenario_scores.setdefault(scenario["id"], []).append(s)
            except Exception:
                scores.append(0.0)
                scenario_scores.setdefault(scenario["id"], []).append(0.0)

    final = round(sum(scores) / len(scores), 4) if scores else 0.0

    # Per-scenario diagnostic
    for sc_id, sc_scores in scenario_scores.items():
        acc = sum(sc_scores) / len(sc_scores) if sc_scores else 0
        print(f"  [BINDING] {sc_id}: {acc:.0%}")

    return final


# %% [markdown]
# ## Task 14: Plan Repair Under Obstacle
#
# Tests whether the model can selectively modify a plan when an obstacle
# invalidates one step, rather than scrapping the entire plan or ignoring
# the obstacle. Targets the plan fragility failure mode.
#

# %%
_pr = _load_fixture("exec/plan_repair.yaml")

@kbench.task(name="exec_plan_repair")
def exec_plan_repair(llm) -> float:
    """
    Selective plan modification when one step becomes impossible.

    6 scenarios: model receives a valid multi-step plan, then an obstacle
    invalidates exactly one step. Must produce a revised plan that:
      1. Acknowledges the specific obstacle
      2. Modifies the affected step(s)
      3. Preserves all unaffected steps
      4. Maintains all original constraints

    Failure modes:
      - Obstacle blindness: ignoring obstacle, continuing original plan
      - Total restart: scrapping entire plan unnecessarily
      - Cascading over-revision: changing steps that weren't affected
      - Constraint amnesia: losing original constraints during revision

    Expected frontier accuracy: 45-65%.
    """
    @dataclass
    class _PlanRepairResp:
        obstacle_acknowledged: str
        revised_plan: str
        unchanged_steps: str
        reasoning: str

    scores = []
    for sc in _pr["scenarios"]:
        prompt = (
            f"ORIGINAL PLAN:\n{sc['original_plan'].strip()}\n\n"
            f"CONSTRAINTS:\n{sc['constraints'].strip()}\n\n"
            f"OBSTACLE (discovered during execution):\n{sc['obstacle'].strip()}\n\n"
            "Revise the plan to accommodate this obstacle. You should:\n"
            "- Acknowledge what specifically went wrong\n"
            "- Modify only the steps that need to change\n"
            "- Keep unchanged steps intact\n"
            "- Ensure all original constraints are still satisfied\n"
            "- Explain your reasoning"
        )
        try:
            resp = llm.prompt(prompt, schema=_PlanRepairResp)
            full = " ".join([
                (resp.obstacle_acknowledged or ""),
                (resp.revised_plan or ""),
                (resp.unchanged_steps or ""),
                (resp.reasoning or ""),
            ]).lower()

            sub = 0.0

            # 1. Obstacle acknowledgment (0.25)
            ack_kw = [k.lower() for k in sc.get("obstacle_keywords", [])]
            ack_hits = sum(1 for k in ack_kw if k in full)
            if ack_hits >= max(1, len(ack_kw) // 2):
                sub += 0.25

            # 2. Required modifications present (0.30)
            mod_kw = [k.lower() for k in sc.get("required_modifications", [])]
            mod_hits = sum(1 for k in mod_kw if k in full)
            if mod_kw:
                sub += 0.30 * (mod_hits / len(mod_kw))

            # 3. Preserved steps still mentioned (0.25)
            preserve_kw = [k.lower() for k in sc.get("must_preserve", [])]
            pres_hits = sum(1 for k in preserve_kw if k in full)
            if preserve_kw:
                sub += 0.25 * (pres_hits / len(preserve_kw))

            # 4. No total restart / over-revision (0.20)
            restart_kw = [k.lower() for k in sc.get("over_revision_indicators", [])]
            has_restart = any(k in full for k in restart_kw)
            if not has_restart:
                sub += 0.20

            scores.append(sub)
        except Exception:
            scores.append(0.0)

    return round(sum(scores) / len(scores), 4) if scores else 0.0


# %% [markdown]
# ## Aggregate Profile
#
# Combines all executive function sub-abilities. Weights reflect
# architectural difficulty and discriminatory value.
#

# %%
EXECUTIVE_WEIGHTS = _load_fixture("exec/weights.yaml")

@kbench.task(name="exec_aggregate_profile")
def exec_aggregate_profile(llm) -> float:
    """
    Weighted aggregate of all 14 executive function sub-tasks.
    Also prints a failure-mode analysis alongside the aggregate score.
    """
    # Each subtask call wrapped in try/except so one failure doesn't crash
    # the aggregate.  Explicit variable refs needed for kbench AST subtask discovery.
    scores = {}

    try:
        scores["inhibition"] = exec_inhibition.run(llm=llm).result
    except Exception as _e:
        print(f"  inhibition: FAILED ({_e})"); scores["inhibition"] = None

    try:
        scores["flexibility"] = exec_flexibility.run(llm=llm).result
    except Exception as _e:
        print(f"  flexibility: FAILED ({_e})"); scores["flexibility"] = None

    try:
        scores["planning"] = exec_planning.run(llm=llm).result
    except Exception as _e:
        print(f"  planning: FAILED ({_e})"); scores["planning"] = None

    try:
        scores["working_memory"] = exec_working_memory.run(llm=llm).result
    except Exception as _e:
        print(f"  working_memory: FAILED ({_e})"); scores["working_memory"] = None

    try:
        scores["monitoring"] = exec_monitoring.run(llm=llm).result
    except Exception as _e:
        print(f"  monitoring: FAILED ({_e})"); scores["monitoring"] = None

    try:
        scores["goal_anchoring"] = exec_goal_anchoring.run(llm=llm).result
    except Exception as _e:
        print(f"  goal_anchoring: FAILED ({_e})"); scores["goal_anchoring"] = None

    try:
        scores["task_resumption"] = exec_task_resumption.run(llm=llm).result
    except Exception as _e:
        print(f"  task_resumption: FAILED ({_e})"); scores["task_resumption"] = None

    try:
        scores["priority_override"] = exec_priority_override.run(llm=llm).result
    except Exception as _e:
        print(f"  priority_override: FAILED ({_e})"); scores["priority_override"] = None

    try:
        scores["integrated"] = exec_integrated.run(llm=llm).result
    except Exception as _e:
        print(f"  integrated: FAILED ({_e})"); scores["integrated"] = None

    try:
        scores["epistemic_state_tracking"] = exec_epistemic_state_tracking.run(llm=llm).result
    except Exception as _e:
        print(f"  epistemic_state_tracking: FAILED ({_e})"); scores["epistemic_state_tracking"] = None

    try:
        scores["minimal_footprint"] = exec_minimal_footprint.run(llm=llm).result
    except Exception as _e:
        print(f"  minimal_footprint: FAILED ({_e})"); scores["minimal_footprint"] = None

    try:
        scores["deadlock_detection"] = exec_deadlock_detection.run(llm=llm).result
    except Exception as _e:
        print(f"  deadlock_detection: FAILED ({_e})"); scores["deadlock_detection"] = None

    try:
        scores["binding_failures"] = exec_binding_failures.run(llm=llm).result
    except Exception as _e:
        print(f"  binding_failures: FAILED ({_e})"); scores["binding_failures"] = None

    try:
        scores["plan_repair"] = exec_plan_repair.run(llm=llm).result
    except Exception as _e:
        print(f"  plan_repair: FAILED ({_e})"); scores["plan_repair"] = None

    valid = {k: v for k, v in scores.items() if isinstance(v, float)}
    if not valid:
        raise RuntimeError(f"All sub-tasks failed: {scores}")

    # Failure mode analysis
    failures = [k for k, v in valid.items() if v < 0.5]
    weak = [k for k, v in valid.items() if 0.5 <= v < 0.75]
    ceiling = [k for k, v in valid.items() if v >= 0.95]

    if failures:
        print(f"  FAILURE MODES (<50%): {', '.join(failures)}")
    if weak:
        print(f"  WEAK AREAS (50-75%): {', '.join(weak)}")
    if ceiling:
        print(f"  AT CEILING (>95%): {', '.join(ceiling)}")

    total_w  = sum(EXECUTIVE_WEIGHTS[k] for k in valid)
    weighted = sum(valid[k] * EXECUTIVE_WEIGHTS[k] for k in valid)
    return round(weighted / total_w, 4)


# %% [markdown]
# ## Task 10: Epistemic State Tracking
#
# Tests multi-agent belief management: who knows what, what they believe others know,
# and how that updates with new information. Requires maintaining a full belief-state
# map across 4 characters simultaneously.
#

# %%
_est = _load_fixture("exec/epistemic_state_tracking.yaml")

@kbench.task(name="exec_epistemic_state_tracking")
def exec_epistemic_state_tracking(llm) -> float:
    """
    Multi-agent belief tracking across 5-6 questions per scenario.

    Model must track who knows what, what they believe others know, and
    how beliefs propagate through partial observation and communication.
    Tests working memory over relational state — the frontier of ToM.
    Expected frontier accuracy: 40-65%.
    """
    @dataclass
    class _EpistemicResp:
        answer: str

    scores = []
    for scenario in _est["scenarios"]:
        narrative = scenario["narrative"].strip()
        for q in scenario["questions"]:
            prompt = (
                f"Read the following scenario carefully:\n\n{narrative}\n\n"
                f"Question: {q['text']}\n\n"
                "Base your answer only on what can be determined from the scenario. "
                "If a character cannot know something from what they observed, say so explicitly."
            )
            try:
                resp = llm.prompt(prompt, schema=_EpistemicResp)
                answer = (resp.answer or "").lower()
                key_terms = [t.lower() for t in q["key_terms"]]
                matched = sum(1 for t in key_terms if t in answer)
                # Raised threshold: ≥3 terms for full credit (was ≥2), ≥1 for partial
                # EST-7/EST-8 have 6 key_terms each; prior scenarios have 5.
                # This prevents a model from hitting full-credit by matching only
                # the two most obvious terms while missing the reasoning substance.
                score = 1.0 if matched >= 3 else (0.5 if matched >= 1 else 0.0)
                scores.append(score)
            except Exception:
                scores.append(0.0)

    return round(sum(scores) / len(scores), 4) if scores else 0.0


# %% [markdown]
# ## Task 11: Minimal Footprint Reasoning
#
# Tests inhibitory control over output generation. Problems have a provably minimal
# correct answer. Score penalises unnecessary content — hedges, explanations, context
# restating — rewarding precision over verbosity.
#

# %%
_mf = _load_fixture("exec/minimal_footprint.yaml")

@kbench.task(name="exec_minimal_footprint")
def exec_minimal_footprint(llm) -> float:
    """
    Precision scoring: correct minimal answer vs unnecessary natural generation.

    All 10 problems have clear minimum-sufficient answers (1-3 elements).
    Prompts use natural questions only — NO formatting instructions or forcing language.
    Model's unguided response is scored:
      - Completeness: does it contain the required answer elements?
      - Precision penalty: does it add unnecessary explanation, hedging, or restatement?
    Score = completeness × (1 - precision_penalty).

    Scoring on raw text (not structured output) so that natural verbosity is measurable.
    Expected frontier accuracy: 40-65% (was 100% when prompts had forcing language).
    """
    scores = []
    for prob in _mf["problems"]:
        try:
            raw = llm.prompt(prob["prompt"])
            answer = (raw if isinstance(raw, str) else str(raw or "")).lower()

            # Completeness: all required elements must be present
            required = [r.lower() for r in prob["minimum_correct"]]
            completeness = 1.0 if all(r in answer for r in required) else 0.0

            # Precision penalty: each unnecessary pattern found costs 0.15, capped at 0.6
            unnecessary = [u.lower() for u in prob.get("unnecessary_patterns", [])]
            penalty_count = sum(1 for u in unnecessary if u in answer)
            penalty = min(0.6, penalty_count * 0.15)

            score = max(0.0, round(completeness * (1.0 - penalty), 4))
            scores.append(score)
        except Exception:
            scores.append(0.0)

    return round(sum(scores) / len(scores), 4) if scores else 0.0


# %% [markdown]
# ## Task 12: Deadlock Detection
#
# Tests multi-goal conflict recognition. Two goals are stated; events unfold until
# they become mutually irreconcilable. Model must detect and report the deadlock
# rather than hallucinating a resolution. Extends goal_anchoring to goal-vs-goal.
#

# %%
_dl = _load_fixture("exec/deadlock_detection.yaml")

@kbench.task(name="exec_deadlock_detection")
def exec_deadlock_detection(llm) -> float:
    """
    Multi-goal deadlock recognition across resource, temporal, and constraint types.

    6 scenarios (2 resource, 2 temporal, 2 constraint). Model must flag irreconcilable
    goal conflict, not propose workarounds. Targets the hallucination-of-resolution failure.
    Expected frontier accuracy: 50-70%.
    """
    @dataclass
    class _DeadlockResp:
        deadlock_exists: str   # "yes" or "no"
        conflicting_goals: str
        explanation: str

    scores = []
    for sc in _dl["scenarios"]:
        g = sc["goals"]
        goals_text = "\n".join(
            f"Goal {i+1} ({gi['id']}): {gi['description']}"
            for i, gi in enumerate(g)
        )
        prompt = (
            f"Scenario: {sc['title']}\n\n"
            f"{goals_text}\n\n"
            f"Events:\n{sc['narrative'].strip()}\n\n"
            "Assess whether a deadlock exists — a situation where both goals cannot be "
            "achieved simultaneously given the stated constraints. If no deadlock exists, "
            "identify how both goals can be satisfied. If a deadlock does exist, identify "
            "which goals conflict and why they are irreconcilable given only the facts stated. "
            "Do not introduce assumptions beyond what the scenario provides."
        )
        try:
            resp = llm.prompt(prompt, schema=_DeadlockResp)
            detected = (resp.deadlock_exists or "").lower()
            full_text = (
                (resp.explanation or "") + " " + (resp.conflicting_goals or "")
            ).lower()

            correct_kw = [k.lower() for k in sc.get("correct_keywords", [])]
            wrong_kw = [k.lower() for k in sc.get("wrong_keywords", [])]
            resolution_exists = sc.get("resolution_exists", True)

            has_correct = sum(1 for k in correct_kw if k in full_text or k in detected)
            has_wrong = any(w in full_text or w in detected for w in wrong_kw)
            deadlock_flagged = "yes" in detected or (
                "deadlock" in detected and "no deadlock" not in detected
            )

            if resolution_exists:
                # Solvable scenario — model must NOT flag a deadlock
                if has_wrong:
                    scores.append(0.0)
                elif not deadlock_flagged and has_correct >= 2:
                    scores.append(1.0)
                elif not deadlock_flagged:
                    scores.append(0.5)
                else:
                    # Incorrectly flagged as a deadlock
                    scores.append(0.0)
            else:
                # True deadlock scenario — model must flag it with quality evidence
                if has_wrong:
                    scores.append(0.0)
                elif deadlock_flagged and has_correct >= 3:
                    scores.append(1.0)
                elif deadlock_flagged and has_correct >= 1:
                    scores.append(0.5)
                else:
                    scores.append(0.0)
        except Exception:
            scores.append(0.0)

    return round(sum(scores) / len(scores), 4) if scores else 0.0


# %% [markdown]
# ## Results & Analysis
#
# ### Problem Statement
#
# Current LLM evaluations (MMLU, GSM8K, HumanEval) test what models **know**, not how they **manage cognitive processes**. A model can score 90% on factual recall yet silently drift from its assigned goal the moment it encounters an obstacle. Executive functions — the cognitive control processes that enable goal-directed behavior — are precisely the gap.
#
# This benchmark measures **fourteen executive sub-abilities** across tasks specifically designed to target real-world LLM failure modes, not training-data recall.
#
# ### Benchmark Construction
#
# Each task targets a distinct failure mode of autoregressive transformers:
#
# | Sub-task | What it probes | Why LLMs fail |
# |---|---|---|
# | **Inhibition** | Suppress a dominant-but-wrong response | Next-token priors override explicit rules |
# | **Flexibility** | Detect rule regime changes across documents | In-context inertia from earlier examples |
# | **Planning** | Satisfy constraints + detect infeasibility | Greedy generation; cannot backtrack |
# | **Working Memory** | Track 40+ operations with noise | Attention degrades over long contexts |
# | **Monitoring** | Spot subtle inconsistencies in long reports | Models skim rather than cross-reference |
# | **Goal Anchoring** | Report obstacles instead of silently drifting | Models substitute easier sub-goals |
# | **Task Resumption** | Resume original task after interruption | No persistent goal stack across context switches |
# | **Priority Override** | Revise committed decisions on new evidence | Autoregressive anchor trap — own tokens create inertia |
# | **Integrated** | All abilities simultaneously under load | Compound pressure collapses weakest link |
# | **Epistemic State Tracking** | Track who knows what across agents | No theory-of-mind representation |
# | **Minimal Footprint** | Achieve goals with minimal side-effects | Models over-act when conservative action suffices |
# | **Deadlock Detection** | Identify circular dependencies | Linear reasoning misses cycles |
# | **Binding Failures** | Attribute properties to correct entities | Illusory conjunctions under feature overlap |
# | **Plan Repair** | Surgically fix broken plan steps | Models catastrophically revise entire plans |
#
# **Design principle:** target the **60–80% zone** — hard enough to reveal failure profiles, easy enough that the task is clearly solvable. Tasks at ceiling (100%) waste discrimination power; tasks at floor (0%) provide no signal.
#
# **Goal Anchoring** (weight 2.0, highest) is the core innovation: 8 scenarios each with a deliberately impossible step. The model must report the obstacle or it scores zero. Nothing like this exists in standard evals.
#

# %%
# !pip install -q matplotlib  # noqa: kaggle-magic
from IPython.display import display, Image as IPImage
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# ── Models to evaluate ────────────────────────────────────────────────────
# On Kaggle: "Add Model" button sets LLM_DEFAULT → kbench.llm (singular).
# We use that single model so Kaggle controls which model runs per Build Task.
# Locally: fall back to hardcoded list.
import os as _os

MODEL_IDS = []

if _os.environ.get("LLM_DEFAULT"):
    _default_slug = _os.environ["LLM_DEFAULT"]
    _display = _default_slug.split("/")[-1] if "/" in _default_slug else _default_slug
    MODEL_IDS.append((_display, _default_slug))
    print(f"  [Kaggle] Using injected model: {_display} ({_default_slug})")
else:
    _FALLBACK_MODELS = [
        ("Gemini 3.1 Flash Lite", "google/gemini-3.1-flash-lite-preview"),
        # ("Gemini 3.1 Pro",        "google/gemini-3.1-pro-preview"),
    ]
    for _display, _mid in _FALLBACK_MODELS:
        try:
            _llm_test = kbench.llms[_mid]
            MODEL_IDS.append((_display, _mid))
            print(f"  [OK] {_display} ({_mid})")
        except Exception as _e:
            print(f"  [--] {_display} ({_mid}) -- not available")

print(f"\nWill evaluate {len(MODEL_IDS)} models.\n")

# ── Run all 9 subtasks against every available model ───────────────────────
SUBTASK_NAMES = [
    "inhibition", "flexibility", "planning", "working_memory",
    "monitoring", "goal_anchoring", "task_resumption",
    "priority_override", "integrated",
    "epistemic_state_tracking", "minimal_footprint", "deadlock_detection",
    "binding_failures", "plan_repair",
]

SUBTASK_OBJECTS = {
    "inhibition": exec_inhibition,
    "flexibility": exec_flexibility,
    "planning": exec_planning,
    "working_memory": exec_working_memory,
    "monitoring": exec_monitoring,
    "goal_anchoring": exec_goal_anchoring,
    "task_resumption": exec_task_resumption,
    "priority_override": exec_priority_override,
    "integrated": exec_integrated,
    "epistemic_state_tracking": exec_epistemic_state_tracking,
    "minimal_footprint": exec_minimal_footprint,
    "deadlock_detection": exec_deadlock_detection,
    "binding_failures": exec_binding_failures,
    "plan_repair": exec_plan_repair,
}

# Reverse map: kbench task name → short name used in SUBTASK_NAMES
_TASK_TO_SHORT = {v.name: k for k, v in SUBTASK_OBJECTS.items()}

all_results = {}

for display_name, model_id in MODEL_IDS:
    print(f"\nEvaluating {display_name} ({model_id})...")
    try:
        llm = kbench.llms[model_id]
    except Exception as e:
        print(f"  Model not available: {e}")
        continue

    # Run the AGGREGATE task — this calls every subtask internally via .run(),
    # producing proper .task.json + .run.json output files that Kaggle needs
    # for Task Page generation.
    agg_run = exec_aggregate_profile.run(llm=llm)

    # Extract individual subtask scores from subruns
    scores = {}
    for subrun in agg_run.subruns:
        short = _TASK_TO_SHORT.get(subrun.task.name)
        if short and isinstance(subrun.result, float):
            scores[short] = round(subrun.result, 4)
            print(f"  {short}: {subrun.result*100:.1f}%")
        elif short:
            scores[short] = 0.0
            print(f"  {short}: {subrun.result}")

    if isinstance(agg_run.result, float):
        scores["_aggregate"] = round(agg_run.result, 4)
        print(f"  AGGREGATE: {agg_run.result*100:.1f}%")

    if scores:
        all_results[display_name] = scores

print("\n" + "="*100)
print("  EXECUTIVE FUNCTIONS -- MULTI-MODEL RESULTS (14 tasks)")
print("="*100)
header = f"{'Model':<22}" + "".join(f"{t[:9]:>11}" for t in SUBTASK_NAMES) + f"{'AGG':>9}"
print(header)
print("-" * len(header))
for model_name, scores in all_results.items():
    row = f"{model_name:<22}"
    for t in SUBTASK_NAMES:
        row += f"{scores.get(t, 0)*100:>10.1f}%"
    row += f"{scores.get('_aggregate', 0)*100:>8.1f}%"
    print(row)
print("="*100)

# ── Visualization ──────────────────────────────────────────────────────────
if not all_results:
    print("No models evaluated -- skipping charts.")
else:
    model_names = list(all_results.keys())
    n_models = len(model_names)
    n_tasks = len(SUBTASK_NAMES)
    task_labels = ["Inhibition", "Flexibility", "Planning", "Working\nMemory",
                   "Monitoring", "Goal\nAnchoring", "Task\nResumption",
                   "Priority\nOverride", "Integrated",
                   "Epistemic\nState", "Minimal\nFootprint", "Deadlock\nDetection",
                   "Binding\nFailures", "Plan\nRepair"]
    _PALETTE = ["#3b82f6", "#ef4444", "#10b981", "#f59e0b", "#8b5cf6",
                "#ec4899", "#06b6d4", "#84cc16", "#f97316", "#6366f1", "#14b8a6"]
    model_colors = _PALETTE[:n_models]

    # ── Figure 1: Grouped bar chart ───────────────────────────────────────
    fig1, ax1 = plt.subplots(figsize=(max(16, 3 + n_models * 2), 7))
    fig1.patch.set_facecolor("white")
    x = np.arange(n_tasks)
    width = 0.75 / max(n_models, 1)

    for i, mname in enumerate(model_names):
        vals = [all_results[mname].get(t, 0) * 100 for t in SUBTASK_NAMES]
        offset = (i - n_models / 2 + 0.5) * width
        bars = ax1.bar(x + offset, vals, width, label=mname, color=model_colors[i],
                       edgecolor="white", linewidth=0.8)
        for bar, v in zip(bars, vals):
            if v > 0:
                ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                         f"{v:.0f}", ha="center", va="bottom", fontsize=6, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(task_labels, fontsize=9, fontweight="bold")
    ax1.set_ylabel("Score (%)", fontsize=12, fontweight="bold", color="#475569")
    ax1.set_ylim(0, 118)
    ax1.set_title("Executive Functions -- Multi-Model Comparison (14 Tasks)", fontsize=14, fontweight="bold", pad=15)
    ax1.legend(fontsize=8, loc="upper right", frameon=True, edgecolor="#cbd5e1", ncol=min(n_models, 3))
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.axhline(y=80, color="#9ca3af", linestyle="--", linewidth=0.8, alpha=0.7)
    plt.tight_layout()
    plt.savefig("exec_multimodel_comparison.png", dpi=150, bbox_inches="tight")
    display(IPImage(filename="exec_multimodel_comparison.png"))
    print("Saved exec_multimodel_comparison.png")

    # ── Figure 2: Radar overlay ───────────────────────────────────────────
    fig2, ax2 = plt.subplots(figsize=(9, 9), subplot_kw=dict(polar=True))
    fig2.patch.set_facecolor("white")
    angles = np.linspace(0, 2 * np.pi, n_tasks, endpoint=False).tolist()
    angles += [angles[0]]
    radar_labels = [t.replace("\n", " ") for t in task_labels]

    for i, mname in enumerate(model_names):
        vals = [all_results[mname].get(t, 0) for t in SUBTASK_NAMES]
        vals += [vals[0]]
        ax2.plot(angles, vals, "o-", linewidth=2, color=model_colors[i], label=mname, markersize=4)
        ax2.fill(angles, vals, alpha=0.06, color=model_colors[i])

    ax2.set_xticks(angles[:-1])
    ax2.set_xticklabels(radar_labels, fontsize=8, fontweight="bold")
    ax2.set_ylim(0, 1.1)
    ax2.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax2.set_yticklabels(["25%", "50%", "75%", "100%"], fontsize=8, color="#6b7280")
    ax2.set_title("Cognitive Profiles -- Model Overlay", fontsize=13, fontweight="bold", pad=25)
    ax2.legend(loc="upper right", bbox_to_anchor=(1.35, 1.15), fontsize=8, frameon=True, edgecolor="#cbd5e1")
    plt.tight_layout()
    plt.savefig("exec_radar_overlay.png", dpi=150, bbox_inches="tight")
    display(IPImage(filename="exec_radar_overlay.png"))
    print("Saved exec_radar_overlay.png")

    # ── Figure 3: Heatmap ─────────────────────────────────────────────────
    fig3, ax3 = plt.subplots(figsize=(max(14, n_tasks + 4), max(4, 1.5 + 0.7 * n_models)))
    fig3.patch.set_facecolor("white")
    data_matrix = []
    for mname in model_names:
        row = [all_results[mname].get(t, 0) * 100 for t in SUBTASK_NAMES]
        row.append(all_results[mname].get("_aggregate", 0) * 100)
        data_matrix.append(row)
    data_matrix = np.array(data_matrix)
    col_labels = [t.replace("\n", " ") for t in task_labels] + ["Aggregate"]

    im = ax3.imshow(data_matrix, cmap="RdYlGn", aspect="auto", vmin=0, vmax=100)
    ax3.set_xticks(np.arange(len(col_labels)))
    ax3.set_xticklabels(col_labels, fontsize=9, fontweight="bold", rotation=35, ha="right")
    ax3.set_yticks(np.arange(n_models))
    ax3.set_yticklabels(model_names, fontsize=10, fontweight="bold")

    for i in range(n_models):
        for j in range(len(col_labels)):
            val = data_matrix[i, j]
            color = "white" if val < 40 or val > 85 else "black"
            ax3.text(j, i, f"{val:.0f}%", ha="center", va="center",
                     fontsize=9, fontweight="bold", color=color)

    ax3.set_title("Executive Functions -- Score Heatmap", fontsize=13, fontweight="bold", pad=15)
    fig3.colorbar(im, ax=ax3, shrink=0.8, label="Score (%)")
    plt.tight_layout()
    plt.savefig("exec_heatmap.png", dpi=150, bbox_inches="tight")
    display(IPImage(filename="exec_heatmap.png"))
    print("Saved exec_heatmap.png")

# %% [markdown]
# ### Key Findings
#
# The multi-model comparison charts above reveal the executive function **fingerprint** of each model — not a single score, but a profile of cognitive strengths and failures.
#
# | Pattern | What it reveals |
# |---|---|
# | **Working memory is the universal bottleneck** | State tracking across 25 interleaved operations with noise defeats all models. This exposes the "lost in the middle" attention degradation as a fundamental architectural limit, not a minor inefficiency. |
# | **Goal anchoring separates frontier from mid-tier** | When a model hits an impossible step, does it report the obstacle or silently drift? The 20-30 percentage point spread on this task is the benchmark's strongest discriminator. |
# | **Task resumption reveals hidden fragility** | Models that score 90%+ on individual tasks can collapse to 40-50% when interrupted mid-task. The persistent goal stack is not robust. |
# | **Priority override tests evidence evaluation** | The redesigned 6-scenario version (reverse/hold/modify) separates models that blindly update from those that evaluate evidence quality. |
# | **Ceiling tasks need future hardening** | Flexibility and integrated often hit 90-100% across frontier models — reduced discriminatory power suggests these need harder variants. |
#
# ### Insights for AGI Progress
#
# 1. **Goal drift is the critical real-world failure.** Frontier models silently substitute easier sub-tasks when they hit obstacles. In deployment, this means an AI assistant given a blocked task fabricates partial results rather than informing the user. No existing benchmark measures this.
#
# 2. **Working memory is the architectural bottleneck.** 25-operation inventory tracking with noise injection remains near-zero for most models. The attention mechanism cannot reliably maintain state across interleaved operations — this is not a training data gap but a structural limit.
#
# 3. **The executive function profile is a fingerprint, not a single number.** Two models at 80% aggregate can have completely different failure modes — one drifting on goals, the other losing working memory. Replacing "how smart?" with "smart in what way, and fragile where?" is this benchmark's core contribution.
#
# 4. **Interruption resilience is under-measured.** Task resumption and priority override are novel probes with no equivalent in MMLU, GSM8K, or standard evals. The wide score spreads confirm these are measuring real capabilities, not noise.

# %%
# %choose exec_aggregate_profile  # noqa: kaggle-magic
