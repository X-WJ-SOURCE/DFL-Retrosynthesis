"""Small, exact, dependency-free DF-CGES Testbed A simulator.

The simulator is deliberately finite and auditable.  It supports a clean
latent evidence space plus an explicit observation channel for missingness and
conflict, so phase-grid runs do not accidentally give policies access to the
hidden scenario.  It is a method-validation test bed, not a chemical result.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import math
from typing import Any, Iterable

# Substantive claim levels.  HANDOFF_READY is deliberately not a claim
# level: it is a derived operational entitlement exposed by claim_snapshot.
CLAIM_LEVELS = (
    "CANDIDATE",
    "STRUCTURALLY_VALID",
    "STOCK_COMPLETE",
    "PROVENANCE_SUPPORTED",
)

ACTIONS = {
    "structure_check": {"cost": 1.0, "kind": "hard_verifier"},
    "graph_check": {"cost": 1.0, "kind": "hard_verifier"},
    "stock_lookup": {"cost": 2.0, "kind": "retrieval_or_verifier"},
    "provenance_search": {"cost": 5.0, "kind": "support_retrieval"},
    "auxiliary_context": {"cost": 3.0, "kind": "information_only_control"},
}

NON_DISCRIMINATING_OBSERVATIONS = {"UNRESOLVED", "NOT_FOUND", "CONFLICT"}


def observation_channel(
    scenario: "Scenario",
    action: str,
    *,
    missingness: float = 0.0,
    conflict_rate: float = 0.0,
    missing_draw: float = 1.0,
    conflict_draw: float = 1.0,
) -> str:
    """Map a latent action result to a typed observed result.

    Stage 0 uses explicit draws rather than an implicit RNG so that later
    masking/corruption generators can be seeded and replayed exactly.
    Missingness is applied first; a conflict is an explicit source-disagreement
    status and never silently converted into a negative result.
    """
    for name, value in (("missingness", missingness), ("conflict_rate", conflict_rate)):
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be in [0, 1], got {value}")
    if not 0.0 <= missing_draw <= 1.0 or not 0.0 <= conflict_draw <= 1.0:
        raise ValueError("observation draws must be in [0, 1]")
    if missing_draw < missingness:
        return "UNRESOLVED"
    if action != "auxiliary_context" and conflict_draw < conflict_rate:
        return "CONFLICT"
    return scenario.fact(action)


LOSS_PROFILES = {
    "unsafe_first": {
        "unsafe_advancement": 20.0,
        "missed_advancement": 4.0,
        # Abstention carries a non-trivial operational loss; otherwise a
        # multi-obligation claim gate can never justify sequential evidence
        # acquisition under the declared tool costs.
        "abstain": 5.0,
        "lambda_tool_cost": 0.25,
    },
    "balanced": {
        "unsafe_advancement": 10.0,
        "missed_advancement": 10.0,
        "abstain": 5.0,
        "lambda_tool_cost": 0.25,
    },
    "cost_first": {
        "unsafe_advancement": 5.0,
        "missed_advancement": 5.0,
        "abstain": 5.0,
        "lambda_tool_cost": 1.0,
    },
}


@dataclass(frozen=True)
class Scenario:
    """A hidden world with deterministic results for each action."""

    scenario_id: str
    probability: float
    facts: tuple[tuple[str, str], ...]

    def fact(self, action: str) -> str:
        return dict(self.facts)[action]

    def as_dict(self) -> dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "probability": self.probability,
            "facts": dict(self.facts),
        }


@dataclass(frozen=True)
class CaseDistribution:
    name: str
    scenarios: tuple[Scenario, ...]
    budget: float = 10.0
    # Empty means "use ACTIONS".  A per-case map lets the phase grid compare
    # homogeneous and heterogeneous tool costs without changing the action
    # universe or giving any policy a special budget.
    action_costs: tuple[tuple[str, float], ...] = ()

    def cost(self, action: str) -> float:
        return dict(self.action_costs).get(action, ACTIONS[action]["cost"])

    def costs(self) -> dict[str, float]:
        return {action: self.cost(action) for action in ACTIONS}

    def normalized(self) -> "CaseDistribution":
        total = sum(s.probability for s in self.scenarios)
        if total <= 0:
            raise ValueError(f"case {self.name} has no probability mass")
        return CaseDistribution(
            self.name,
            tuple(
                Scenario(s.scenario_id, s.probability / total, s.facts)
                for s in self.scenarios
            ),
            self.budget,
            self.action_costs,
        )


@dataclass(frozen=True)
class EvidenceState:
    observations: tuple[tuple[str, str], ...] = ()
    used_actions: tuple[str, ...] = ()

    def observation(self, action: str) -> str | None:
        return dict(self.observations).get(action)

    def with_observation(self, action: str, value: str) -> "EvidenceState":
        obs = dict(self.observations)
        obs[action] = value
        return EvidenceState(tuple(sorted(obs.items())), tuple(sorted(set(self.used_actions) | {action})))

    def key(self) -> tuple[tuple[str, str], ...]:
        return self.observations


@dataclass(frozen=True)
class LossProfile:
    unsafe_advancement: float
    missed_advancement: float
    abstain: float
    lambda_tool_cost: float


@dataclass
class PolicyTrace:
    policy: str
    case: str
    true_scenario: str
    budget: float
    spent: float = 0.0
    observations: dict[str, str] = field(default_factory=dict)
    decisions: list[dict[str, Any]] = field(default_factory=list)
    final_decision: str | None = None
    final_claim: str | None = None
    final_loss: float | None = None
    realized_loss: float | None = None


def profile(name: str) -> LossProfile:
    values = LOSS_PROFILES[name]
    return LossProfile(**values)


def _observation_likelihood(
    scenario: Scenario,
    action: str,
    observed: str,
    *,
    missingness: float = 0.0,
    conflict_rate: float = 0.0,
) -> float:
    """Return P(observed | latent scenario, action).

    Missingness and conflict are independent channel events.  A conflict is
    deliberately uninformative about the latent fact, while NOT_FOUND remains
    a query-scope result and never becomes COUNTER_EVIDENCE.
    """
    latent = scenario.fact(action)
    if observed == "UNRESOLVED":
        return missingness + (1.0 - missingness) * (1.0 if latent == "UNRESOLVED" else 0.0)
    conflict_allowed = action != "auxiliary_context"
    no_conflict = 1.0 - conflict_rate if conflict_allowed else 1.0
    if observed == "CONFLICT":
        return (1.0 - missingness) * (conflict_rate if conflict_allowed else 0.0)
    return (1.0 - missingness) * no_conflict * (1.0 if latent == observed else 0.0)


def _observation_distribution(
    scenario: Scenario,
    action: str,
    *,
    missingness: float = 0.0,
    conflict_rate: float = 0.0,
) -> dict[str, float]:
    latent = scenario.fact(action)
    outcomes: dict[str, float] = {}
    outcomes["UNRESOLVED"] = missingness
    if action != "auxiliary_context":
        outcomes["CONFLICT"] = (1.0 - missingness) * conflict_rate
        outcomes[latent] = outcomes.get(latent, 0.0) + (1.0 - missingness) * (1.0 - conflict_rate)
    else:
        outcomes[latent] = outcomes.get(latent, 0.0) + (1.0 - missingness)
    return {outcome: mass for outcome, mass in outcomes.items() if mass > 1e-15}


def compatible(scenario: Scenario, state: EvidenceState) -> bool:
    return all(
        value in NON_DISCRIMINATING_OBSERVATIONS or scenario.fact(action) == value
        for action, value in state.observations
    )


def posterior(
    case: CaseDistribution,
    state: EvidenceState,
    *,
    missingness: float = 0.0,
    conflict_rate: float = 0.0,
) -> tuple[Scenario, ...]:
    """Posterior over latent scenarios under the declared observation channel."""
    if not 0.0 <= missingness <= 1.0 or not 0.0 <= conflict_rate <= 1.0:
        raise ValueError("missingness and conflict_rate must be in [0, 1]")
    weighted: list[Scenario] = []
    for scenario in case.scenarios:
        likelihood = math.prod(
            _observation_likelihood(
                scenario,
                action,
                observed,
                missingness=missingness,
                conflict_rate=conflict_rate,
            )
            for action, observed in state.observations
        )
        if likelihood > 1e-15:
            weighted.append(Scenario(scenario.scenario_id, scenario.probability * likelihood, scenario.facts))
    total = sum(s.probability for s in weighted)
    if total <= 0:
        raise ValueError(f"observations have zero posterior mass in {case.name}: {state}")
    return tuple(Scenario(s.scenario_id, s.probability / total, s.facts) for s in weighted)


def observation_groups(
    case: CaseDistribution,
    state: EvidenceState,
    action: str,
    *,
    missingness: float = 0.0,
    conflict_rate: float = 0.0,
) -> dict[str, tuple[Scenario, ...]]:
    """Group posterior mass by the next typed observation.

    Scenario probabilities in each returned group are intentionally
    unnormalised.  The outer sum therefore remains the probability of that
    observation, while downstream ``posterior`` normalises the group before
    making a decision.
    """
    if action in state.used_actions:
        return {}
    groups: dict[str, list[Scenario]] = {}
    for scenario in posterior(case, state, missingness=missingness, conflict_rate=conflict_rate):
        for outcome, likelihood in _observation_distribution(
            scenario, action, missingness=missingness, conflict_rate=conflict_rate
        ).items():
            groups.setdefault(outcome, []).append(
                Scenario(scenario.scenario_id, scenario.probability * likelihood, scenario.facts)
            )
    return {key: tuple(value) for key, value in groups.items()}


def full_handoff_ready(scenario: Scenario) -> bool:
    """Policy-independent full-evidence entitlement used by the loss model."""
    facts = dict(scenario.facts)
    return (
        facts["structure_check"] == "PASS"
        and facts["graph_check"] == "PASS"
        and facts["stock_lookup"] == "PASS"
        and facts["provenance_search"] == "SUPPORT_SIGNAL"
    )


def full_label(scenario: Scenario) -> str:
    """Highest substantive claim level under complete simulated evidence."""
    facts = dict(scenario.facts)
    if facts["structure_check"] != "PASS" or facts["graph_check"] != "PASS":
        return "CANDIDATE"
    if facts["stock_lookup"] != "PASS":
        return "STRUCTURALLY_VALID"
    if facts["provenance_search"] == "SUPPORT_SIGNAL":
        return "PROVENANCE_SUPPORTED"
    return "STOCK_COMPLETE"


def claim_snapshot(state: EvidenceState) -> dict[str, Any]:
    obs = dict(state.observations)
    blocked_by: list[str] = []
    unresolved: list[str] = []
    not_found: list[str] = []

    for action, label in (("structure_check", "structure"), ("graph_check", "graph")):
        value = obs.get(action)
        if value in {"COUNTER_EVIDENCE", "CONFLICT"}:
            blocked_by.append(label)
        elif value != "PASS":
            unresolved.append(label)

    if blocked_by:
        level = "CANDIDATE"
    elif unresolved:
        level = "CANDIDATE"
    else:
        level = "STRUCTURALLY_VALID"
        stock = obs.get("stock_lookup")
        if stock == "PASS":
            level = "STOCK_COMPLETE"
            provenance = obs.get("provenance_search")
            if provenance == "SUPPORT_SIGNAL":
                level = "PROVENANCE_SUPPORTED"
            elif provenance in {"COUNTER_EVIDENCE", "CONFLICT"}:
                blocked_by.append("provenance")
            elif provenance in {"NOT_FOUND", "UNRESOLVED"}:
                if provenance == "NOT_FOUND":
                    not_found.append("provenance")
                else:
                    unresolved.append("provenance")
        elif stock in {"COUNTER_EVIDENCE", "CONFLICT"}:
            blocked_by.append("stock")
        elif stock == "NOT_FOUND":
            not_found.append("stock")
        elif stock in {"UNRESOLVED", None}:
            unresolved.append("stock")

    return {
        "claim_level": level,
        "blocked_by": sorted(set(blocked_by)),
        "unresolved": sorted(set(unresolved)),
        "not_found": sorted(set(not_found)),
        "handoff_ready": level == "PROVENANCE_SUPPORTED" and not blocked_by,
        "advance_eligible": level == "PROVENANCE_SUPPORTED" and not blocked_by,
    }


def _p_ready(
    case: CaseDistribution,
    state: EvidenceState,
    *,
    missingness: float = 0.0,
    conflict_rate: float = 0.0,
) -> float:
    return sum(
        s.probability
        for s in posterior(case, state, missingness=missingness, conflict_rate=conflict_rate)
        if full_handoff_ready(s)
    )


def decision_losses(
    case: CaseDistribution,
    state: EvidenceState,
    loss: LossProfile,
    *,
    missingness: float = 0.0,
    conflict_rate: float = 0.0,
) -> dict[str, float]:
    p_ready = _p_ready(case, state, missingness=missingness, conflict_rate=conflict_rate)
    legal_advance = bool(claim_snapshot(state)["advance_eligible"])
    return {
        "ADVANCE": (
            loss.unsafe_advancement * (1.0 - p_ready) if legal_advance else math.inf
        ),
        "DEPRIORITIZE": loss.missed_advancement * p_ready,
        "ABSTAIN": loss.abstain,
    }


def best_decision(
    case: CaseDistribution,
    state: EvidenceState,
    loss: LossProfile,
    *,
    missingness: float = 0.0,
    conflict_rate: float = 0.0,
) -> tuple[str, float]:
    losses = decision_losses(
        case, state, loss, missingness=missingness, conflict_rate=conflict_rate
    )
    # Stable tie-breaking favors abstention over deprioritization over advance.
    order = {"ABSTAIN": 0, "DEPRIORITIZE": 1, "ADVANCE": 2}
    decision = min(losses, key=lambda key: (losses[key], order[key]))
    return decision, losses[decision]


def expected_post_loss(
    case: CaseDistribution,
    state: EvidenceState,
    action: str,
    loss: LossProfile,
    *,
    missingness: float = 0.0,
    conflict_rate: float = 0.0,
) -> float:
    groups = observation_groups(
        case,
        state,
        action,
        missingness=missingness,
        conflict_rate=conflict_rate,
    )
    return sum(
        sum(s.probability for s in scenarios)
        * best_decision(
            case,
            state.with_observation(action, outcome),
            loss,
            missingness=missingness,
            conflict_rate=conflict_rate,
        )[1]
        for outcome, scenarios in groups.items()
    )


def dvoe_scores(
    case: CaseDistribution,
    state: EvidenceState,
    loss: LossProfile,
    *,
    missingness: float = 0.0,
    conflict_rate: float = 0.0,
) -> dict[str, float]:
    """Myopic one-step DVoE from the declared value-of-information formula.

    This score only evaluates the immediate post-observation decision.  It is
    intentionally retained as a diagnostic because a claim-gated workflow may
    require several actions before any final decision becomes legal.
    """
    _, current_loss = best_decision(
        case, state, loss, missingness=missingness, conflict_rate=conflict_rate
    )
    scores: dict[str, float] = {}
    for action, spec in ACTIONS.items():
        if action in state.used_actions:
            continue
        scores[action] = (
            current_loss
            - expected_post_loss(
                case,
                state,
                action,
                loss,
                missingness=missingness,
                conflict_rate=conflict_rate,
            )
            - loss.lambda_tool_cost * case.cost(action)
        )
    return scores


def entropy(scenarios: Iterable[Scenario]) -> float:
    return -sum(s.probability * math.log2(s.probability) for s in scenarios if s.probability > 0)


def information_gain_scores(
    case: CaseDistribution,
    state: EvidenceState,
    *,
    missingness: float = 0.0,
    conflict_rate: float = 0.0,
) -> dict[str, float]:
    current = entropy(
        posterior(case, state, missingness=missingness, conflict_rate=conflict_rate)
    )
    scores: dict[str, float] = {}
    for action in ACTIONS:
        if action in state.used_actions:
            continue
        groups = observation_groups(
            case,
            state,
            action,
            missingness=missingness,
            conflict_rate=conflict_rate,
        )
        expected = sum(
            sum(s.probability for s in scenarios) * entropy(
                CaseDistribution(case.name, scenarios, case.budget, case.action_costs).normalized().scenarios
            )
            for scenarios in groups.values()
        )
        scores[action] = current - expected
    return scores


def _choose_max(scores: dict[str, float], positive_only: bool = False) -> str | None:
    if positive_only:
        scores = {k: v for k, v in scores.items() if v > 1e-12}
    if not scores:
        return None
    return max(scores, key=lambda key: (scores[key], -list(ACTIONS).index(key)))


@lru_cache(maxsize=50000)
def optimal_total_loss(
    case: CaseDistribution,
    state: EvidenceState,
    loss: LossProfile,
    budget: float,
    *,
    missingness: float = 0.0,
    conflict_rate: float = 0.0,
) -> float:
    """Minimum expected terminal loss with sequential continuation and budget.

    This is the finite-state Bellman reference used to distinguish a genuinely
    sequential DVoE policy from the myopic one-step score above.
    """

    @lru_cache(maxsize=None)
    def recurse(
        observations: tuple[tuple[str, str], ...],
        used: tuple[str, ...],
        remaining: int,
    ) -> float:
        current = EvidenceState(observations, used)
        _, stop_loss = best_decision(
            case,
            current,
            loss,
            missingness=missingness,
            conflict_rate=conflict_rate,
        )
        best = stop_loss
        for action, spec in ACTIONS.items():
            cost_units = int(round(case.cost(action) * 4))
            if action in used or cost_units > remaining:
                continue
            continuation = 0.0
            for outcome, scenarios in observation_groups(
                case,
                current,
                action,
                missingness=missingness,
                conflict_rate=conflict_rate,
            ).items():
                mass = sum(s.probability for s in scenarios)
                next_state = current.with_observation(action, outcome)
                continuation += mass * recurse(
                    next_state.observations,
                    next_state.used_actions,
                    remaining - cost_units,
                )
            best = min(best, loss.lambda_tool_cost * case.cost(action) + continuation)
        return best

    return recurse(state.observations, state.used_actions, int(round(budget * 4)))


def budgeted_action_values(
    case: CaseDistribution,
    state: EvidenceState,
    loss: LossProfile,
    budget: float,
    *,
    missingness: float = 0.0,
    conflict_rate: float = 0.0,
) -> dict[str, float]:
    """Expected total loss when an action is forced now, then continuation is optimal."""
    remaining = int(round(budget * 4))
    values: dict[str, float] = {}
    for action, spec in ACTIONS.items():
        cost_units = int(round(case.cost(action) * 4))
        if action in state.used_actions or cost_units > remaining:
            continue
        continuation = 0.0
        for outcome, scenarios in observation_groups(
            case,
            state,
            action,
            missingness=missingness,
            conflict_rate=conflict_rate,
        ).items():
            mass = sum(s.probability for s in scenarios)
            next_state = state.with_observation(action, outcome)
            continuation += mass * optimal_total_loss(
                case,
                next_state,
                loss,
                (remaining - cost_units) / 4.0,
                missingness=missingness,
                conflict_rate=conflict_rate,
            )
        values[action] = loss.lambda_tool_cost * case.cost(action) + continuation
    return values


def budgeted_dvoe_scores(
    case: CaseDistribution,
    state: EvidenceState,
    loss: LossProfile,
    budget: float,
    *,
    missingness: float = 0.0,
    conflict_rate: float = 0.0,
) -> dict[str, float]:
    """Continuation-aware DVoE: stop-now loss minus forced-action value."""
    _, stop_loss = best_decision(
        case, state, loss, missingness=missingness, conflict_rate=conflict_rate
    )
    return {
        action: stop_loss - value
        for action, value in budgeted_action_values(
            case,
            state,
            loss,
            budget,
            missingness=missingness,
            conflict_rate=conflict_rate,
        ).items()
    }


def exhaustive_action_values(
    case: CaseDistribution,
    state: EvidenceState,
    loss: LossProfile,
    budget: float,
    *,
    missingness: float = 0.0,
    conflict_rate: float = 0.0,
) -> dict[str, float]:
    """Backward-compatible alias for the exhaustive/oracle first-action values."""
    return budgeted_action_values(
        case,
        state,
        loss,
        budget,
        missingness=missingness,
        conflict_rate=conflict_rate,
    )


def _draw_pair(
    action: str,
    observation_draws: dict[str, tuple[float, float]] | None,
) -> tuple[float, float]:
    if observation_draws is None:
        return 1.0, 1.0
    return observation_draws.get(action, (1.0, 1.0))


def _realized_decision_loss(decision: str, scenario: Scenario, loss: LossProfile) -> float:
    ready = full_handoff_ready(scenario)
    if decision == "ADVANCE":
        return 0.0 if ready else loss.unsafe_advancement
    if decision == "DEPRIORITIZE":
        return loss.missed_advancement if ready else 0.0
    if decision == "ABSTAIN":
        return loss.abstain
    raise ValueError(f"unknown decision: {decision}")


def _finish_trace(
    trace: PolicyTrace,
    case: CaseDistribution,
    state: EvidenceState,
    true: Scenario,
    loss: LossProfile,
    *,
    missingness: float,
    conflict_rate: float,
) -> PolicyTrace:
    decision, expected_loss = best_decision(
        case,
        state,
        loss,
        missingness=missingness,
        conflict_rate=conflict_rate,
    )
    trace.final_decision = decision
    trace.final_claim = claim_snapshot(state)["claim_level"]
    trace.final_loss = expected_loss + loss.lambda_tool_cost * trace.spent
    trace.realized_loss = _realized_decision_loss(decision, true, loss)
    return trace


def run_budgeted_dvoe_policy(
    case: CaseDistribution,
    true_scenario_id: str,
    loss_name: str = "balanced",
    budget: float | None = None,
    *,
    missingness: float = 0.0,
    conflict_rate: float = 0.0,
    observation_draws: dict[str, tuple[float, float]] | None = None,
) -> PolicyTrace:
    """Execute continuation-aware DVoE using only typed observations."""
    case = case.normalized()
    loss = profile(loss_name)
    budget = case.budget if budget is None else budget
    true = next(s for s in case.scenarios if s.scenario_id == true_scenario_id)
    trace = PolicyTrace("BUDGET_AWARE_DVOE", case.name, true_scenario_id, budget)
    state = EvidenceState()

    while True:
        remaining = budget - trace.spent
        scores = budgeted_dvoe_scores(
            case,
            state,
            loss,
            remaining,
            missingness=missingness,
            conflict_rate=conflict_rate,
        )
        action = _choose_max(scores, positive_only=True)
        cost = case.cost(action) if action is not None else math.inf
        if action is None or trace.spent + cost > budget + 1e-12:
            break
        missing_draw, conflict_draw = _draw_pair(action, observation_draws)
        outcome = observation_channel(
            true,
            action,
            missingness=missingness,
            conflict_rate=conflict_rate,
            missing_draw=missing_draw,
            conflict_draw=conflict_draw,
        )
        trace.spent += cost
        trace.observations[action] = outcome
        state = state.with_observation(action, outcome)
        trace.decisions.append(
            {
                "action": action,
                "score": scores[action],
                "outcome": outcome,
                "claim": claim_snapshot(state),
            }
        )
        if claim_snapshot(state)["advance_eligible"]:
            break

    return _finish_trace(
        trace,
        case,
        state,
        true,
        loss,
        missingness=missingness,
        conflict_rate=conflict_rate,
    )


def run_greedy_policy(
    case: CaseDistribution,
    true_scenario_id: str,
    policy: str,
    loss_name: str = "balanced",
    budget: float | None = None,
    *,
    missingness: float = 0.0,
    conflict_rate: float = 0.0,
    observation_draws: dict[str, tuple[float, float]] | None = None,
) -> PolicyTrace:
    case = case.normalized()
    loss = profile(loss_name)
    budget = case.budget if budget is None else budget
    true = next(s for s in case.scenarios if s.scenario_id == true_scenario_id)
    trace = PolicyTrace(policy, case.name, true_scenario_id, budget)
    state = EvidenceState()

    while True:
        if policy == "EXACT_DVOE":
            scores = dvoe_scores(
                case,
                state,
                loss,
                missingness=missingness,
                conflict_rate=conflict_rate,
            )
        elif policy == "INFORMATION_GREEDY":
            scores = information_gain_scores(
                case,
                state,
                missingness=missingness,
                conflict_rate=conflict_rate,
            )
        else:
            raise ValueError(f"unknown greedy policy: {policy}")
        action = _choose_max(scores, positive_only=True)
        cost = case.cost(action) if action is not None else math.inf
        if action is None or trace.spent + cost > budget + 1e-12:
            break
        missing_draw, conflict_draw = _draw_pair(action, observation_draws)
        outcome = observation_channel(
            true,
            action,
            missingness=missingness,
            conflict_rate=conflict_rate,
            missing_draw=missing_draw,
            conflict_draw=conflict_draw,
        )
        trace.spent += cost
        trace.observations[action] = outcome
        state = state.with_observation(action, outcome)
        trace.decisions.append(
            {
                "action": action,
                "score": scores[action],
                "outcome": outcome,
                "claim": claim_snapshot(state),
            }
        )
        if claim_snapshot(state)["advance_eligible"]:
            break

    return _finish_trace(
        trace,
        case,
        state,
        true,
        loss,
        missingness=missingness,
        conflict_rate=conflict_rate,
    )


def run_fixed_policy(
    case: CaseDistribution,
    true_scenario_id: str,
    policy: str,
    loss_name: str = "balanced",
    budget: float | None = None,
    *,
    missingness: float = 0.0,
    conflict_rate: float = 0.0,
    observation_draws: dict[str, tuple[float, float]] | None = None,
) -> PolicyTrace:
    """Run fixed-order controls under exactly the same channel and budget."""
    if policy not in {"FIXED_CHECKLIST", "FIXED_ALL_TOOLS"}:
        raise ValueError(f"unknown fixed policy: {policy}")
    case = case.normalized()
    loss = profile(loss_name)
    budget = case.budget if budget is None else budget
    true = next(s for s in case.scenarios if s.scenario_id == true_scenario_id)
    trace = PolicyTrace(policy, case.name, true_scenario_id, budget)
    state = EvidenceState()
    order = (
        "structure_check",
        "graph_check",
        "stock_lookup",
        "provenance_search",
        "auxiliary_context",
    )

    for action in order:
        cost = case.cost(action)
        if trace.spent + cost > budget + 1e-12:
            continue
        missing_draw, conflict_draw = _draw_pair(action, observation_draws)
        outcome = observation_channel(
            true,
            action,
            missingness=missingness,
            conflict_rate=conflict_rate,
            missing_draw=missing_draw,
            conflict_draw=conflict_draw,
        )
        trace.spent += cost
        trace.observations[action] = outcome
        state = state.with_observation(action, outcome)
        trace.decisions.append(
            {"action": action, "outcome": outcome, "claim": claim_snapshot(state)}
        )
        if policy == "FIXED_CHECKLIST" and claim_snapshot(state)["advance_eligible"]:
            break

    return _finish_trace(
        trace,
        case,
        state,
        true,
        loss,
        missingness=missingness,
        conflict_rate=conflict_rate,
    )
