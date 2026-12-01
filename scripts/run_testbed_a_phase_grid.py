#!/usr/bin/env python3
"""Run the exploratory Testbed A evidence-graph phase grid.

This is intentionally a pre-lock candidate run.  It validates that the
observation-aware simulator can expose budget/missingness/conflict regimes
under matched policies; it is not a confirmatory H1/H2 result.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path
from statistics import mean
import math
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from df_cges.simulator import (  # noqa: E402
    ACTIONS,
    CaseDistribution,
    Scenario,
    EvidenceState,
    best_decision,
    budgeted_dvoe_scores,
    exhaustive_action_values,
    full_handoff_ready,
    full_label,
    profile,
    run_budgeted_dvoe_policy,
    run_fixed_policy,
    run_greedy_policy,
)

POLICIES = (
    "BUDGET_AWARE_DVOE",
    "ONE_STEP_DVOE",
    "INFORMATION_GREEDY",
    "FIXED_CHECKLIST",
    "FIXED_ALL_TOOLS",
)
REQUIRED_CERTIFICATE_ACTIONS = (
    "structure_check",
    "graph_check",
    "stock_lookup",
    "provenance_search",
)
DEFAULT_BUDGETS = (2.0, 4.0, 6.0, 9.0, 12.0)
DEFAULT_MISSINGNESS = (0.0, 0.1, 0.3, 0.5)
DEFAULT_CONFLICT = (0.0, 0.1, 0.3)


def _scenario(
    sid: str,
    probability: float,
    failure: str | None,
    aux: str,
) -> Scenario:
    facts = {
        "structure_check": "COUNTER_EVIDENCE" if failure == "structure" else "PASS",
        "graph_check": "COUNTER_EVIDENCE" if failure == "graph" else "PASS",
        "stock_lookup": "NOT_FOUND" if failure == "stock" else "PASS",
        "provenance_search": "COUNTER_EVIDENCE" if failure == "provenance" else "SUPPORT_SIGNAL",
        "auxiliary_context": aux,
    }
    return Scenario(sid, probability, tuple(facts.items()))


def build_phase_case(
    *,
    value_heterogeneity: str,
    cost_heterogeneity: str,
    budget: float,
) -> CaseDistribution:
    """Construct one finite evidence graph with controlled value/cost factors."""
    if value_heterogeneity not in {"homogeneous", "heterogeneous"}:
        raise ValueError(value_heterogeneity)
    if cost_heterogeneity not in {"homogeneous", "heterogeneous"}:
        raise ValueError(cost_heterogeneity)

    # Ready mass is held at 0.5 in both conditions so the decision is not made
    # trivial by a prior shift.  The heterogeneous condition redistributes the
    # non-ready mass and makes an auxiliary signal decision-relevant.
    failure_weights = (
        ("structure", 0.125),
        ("graph", 0.125),
        ("stock", 0.125),
        ("provenance", 0.125),
    )
    if value_heterogeneity == "heterogeneous":
        failure_weights = (
            ("structure", 0.25),
            ("graph", 0.125),
            ("stock", 0.0625),
            ("provenance", 0.0625),
        )

    scenarios: list[Scenario] = []
    # Two auxiliary variants make the auxiliary action a genuine information
    # control in the heterogeneous condition, but not in the homogeneous one.
    for failure, mass in ((None, 0.5), *failure_weights):
        if value_heterogeneity == "heterogeneous":
            aux_values = ("READY", "READY") if failure is None else ("RISK", "RISK")
        else:
            aux_values = ("A", "B")
        for index, aux in enumerate(aux_values):
            scenarios.append(
                _scenario(
                    f"{failure or 'ready'}_{index}",
                    mass / len(aux_values),
                    failure,
                    aux,
                )
            )

    if cost_heterogeneity == "homogeneous":
        costs = tuple((action, 2.0) for action in ACTIONS)
    else:
        costs = tuple((action, ACTIONS[action]["cost"]) for action in ACTIONS)
    return CaseDistribution(
        name=f"phase_{value_heterogeneity}_{cost_heterogeneity}",
        scenarios=tuple(scenarios),
        budget=budget,
        action_costs=costs,
    ).normalized()


def _seed(*parts: object) -> int:
    text = "|".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(text).digest()[:8], "big")


def _draws(seed: int) -> dict[str, tuple[float, float]]:
    rng = random.Random(seed)
    return {action: (rng.random(), rng.random()) for action in ACTIONS}


def _trace_first_action(trace: Any) -> str | None:
    return trace.decisions[0]["action"] if trace.decisions else None


def _certificate_completeness(trace: Any) -> float:
    observations = trace.observations
    expected = {
        "structure_check": "PASS",
        "graph_check": "PASS",
        "stock_lookup": "PASS",
        "provenance_search": "SUPPORT_SIGNAL",
    }
    return sum(observations.get(action) == value for action, value in expected.items()) / 4.0


def _run_trace(
    case: CaseDistribution,
    true_scenario_id: str,
    policy: str,
    *,
    missingness: float,
    conflict_rate: float,
    observation_draws: dict[str, tuple[float, float]],
    loss_name: str,
):
    kwargs = dict(
        case=case,
        true_scenario_id=true_scenario_id,
        loss_name=loss_name,
        budget=case.budget,
        missingness=missingness,
        conflict_rate=conflict_rate,
        observation_draws=observation_draws,
    )
    if policy == "BUDGET_AWARE_DVOE":
        return run_budgeted_dvoe_policy(**kwargs)
    if policy == "ONE_STEP_DVOE":
        return run_greedy_policy(policy="EXACT_DVOE", **kwargs)
    if policy == "INFORMATION_GREEDY":
        return run_greedy_policy(policy="INFORMATION_GREEDY", **kwargs)
    return run_fixed_policy(policy=policy, **kwargs)


def _cell_result(
    *,
    budget: float,
    missingness: float,
    conflict_rate: float,
    cost_heterogeneity: str,
    value_heterogeneity: str,
    replications: int,
    seed: int,
    loss_name: str,
) -> dict[str, Any]:
    case = build_phase_case(
        value_heterogeneity=value_heterogeneity,
        cost_heterogeneity=cost_heterogeneity,
        budget=budget,
    )
    loss = profile(loss_name)
    initial = EvidenceState()
    oracle_values = exhaustive_action_values(
        case,
        initial,
        loss,
        budget,
        missingness=missingness,
        conflict_rate=conflict_rate,
    )
    stop_loss = best_decision(
        case,
        initial,
        loss,
        missingness=missingness,
        conflict_rate=conflict_rate,
    )[1]
    oracle_action = min(oracle_values, key=oracle_values.get) if oracle_values else None
    if oracle_action is not None and oracle_values[oracle_action] >= stop_loss - 1e-12:
        oracle_action = None
    primary_scores = budgeted_dvoe_scores(
        case,
        initial,
        loss,
        budget,
        missingness=missingness,
        conflict_rate=conflict_rate,
    )
    primary_action = max(primary_scores, key=primary_scores.get) if primary_scores else None
    if primary_action is not None and primary_scores[primary_action] <= 1e-12:
        primary_action = None

    metric_rows: dict[str, list[dict[str, float | bool]]] = {policy: [] for policy in POLICIES}
    first_action_agreement: dict[str, list[bool]] = {policy: [] for policy in POLICIES}
    for repetition in range(replications):
        for scenario in case.scenarios:
            draws = _draws(_seed(seed, repetition, scenario.scenario_id))
            for policy in POLICIES:
                trace = _run_trace(
                    case,
                    scenario.scenario_id,
                    policy,
                    missingness=missingness,
                    conflict_rate=conflict_rate,
                    observation_draws=draws,
                    loss_name=loss_name,
                )
                ready = full_handoff_ready(scenario)
                decision = trace.final_decision
                unsupported = decision == "ADVANCE" and not ready
                missed = decision == "DEPRIORITIZE" and ready
                realized = float(trace.realized_loss or 0.0)
                total = realized + loss.lambda_tool_cost * trace.spent
                certificate = _certificate_completeness(trace)
                metric_rows[policy].append(
                    {
                        "weight": scenario.probability / replications,
                        "total_loss": total,
                        "decision_loss": realized,
                        "tool_cost": loss.lambda_tool_cost * trace.spent,
                        "spent": trace.spent,
                        "tool_calls": len(trace.decisions),
                        "unsupported": unsupported,
                        "missed": missed,
                        "abstain": decision == "ABSTAIN",
                        "advance": decision == "ADVANCE",
                        "certificate_completeness": certificate,
                        "claim_sound": not (
                            decision == "ADVANCE" and trace.final_claim != "PROVENANCE_SUPPORTED"
                        ),
                    }
                )
                first_action_agreement[policy].append(
                    _trace_first_action(trace) == oracle_action
                )

    policies: dict[str, Any] = {}
    for policy in POLICIES:
        rows = metric_rows[policy]
        weights = [float(row["weight"]) for row in rows]

        def wmean(key: str) -> float:
            return sum(float(row[key]) * weight for row, weight in zip(rows, weights))

        advance_weight = sum(weight for row, weight in zip(rows, weights) if row["advance"])
        unsafe_weight = sum(weight for row, weight in zip(rows, weights) if row["unsupported"])
        policies[policy] = {
            "decision_regret_plus_tool_cost": wmean("total_loss") - (
                optimal_total_loss := min(stop_loss, min(oracle_values.values(), default=math.inf))
            ),
            "mean_total_loss": wmean("total_loss"),
            "mean_decision_loss": wmean("decision_loss"),
            "mean_tool_cost": wmean("tool_cost"),
            "mean_spent": wmean("spent"),
            "mean_tool_calls": wmean("tool_calls"),
            "unsupported_advancement_rate": wmean("unsupported"),
            "missed_advancement_rate": wmean("missed"),
            "abstention_rate": wmean("abstain"),
            "advance_coverage": advance_weight,
            "unsafe_rate_given_advance": unsafe_weight / advance_weight if advance_weight else 0.0,
            "certificate_completeness": wmean("certificate_completeness"),
            "claim_soundness_violation_count": sum(
                1 for row in rows if not row["claim_sound"]
            ),
            "first_action_agreement_with_exhaustive": mean(first_action_agreement[policy]),
        }
    return {
        "budget": budget,
        "missingness": missingness,
        "conflict_rate": conflict_rate,
        "cost_heterogeneity": cost_heterogeneity,
        "value_heterogeneity": value_heterogeneity,
        "replications": replications,
        "seed": seed,
        "action_costs": case.costs(),
        "scenario_count": len(case.scenarios),
        "initial_ready_prior": sum(s.probability for s in case.scenarios if full_handoff_ready(s)),
        "initial_full_labels": {s.scenario_id: full_label(s) for s in case.scenarios},
        "oracle": {
            "stop_loss": stop_loss,
            "first_action": oracle_action,
            "action_values": oracle_values,
            "primary_dvoe_first_action": primary_action,
            "primary_dvoe_scores": primary_scores,
            "optimal_expected_total_loss": min(stop_loss, min(oracle_values.values(), default=float("inf"))),
        },
        "policies": policies,
    }


def _grid(mode: str):
    if mode == "minimal":
        return (2.0, 6.0, 9.0), (0.0, 0.3), (0.0, 0.3)
    return DEFAULT_BUDGETS, DEFAULT_MISSINGNESS, DEFAULT_CONFLICT


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("minimal", "full"), default="minimal")
    parser.add_argument("--replications", type=int, default=None)
    parser.add_argument("--seed", type=int, default=20260904)
    parser.add_argument("--output", type=Path, default=None, help="Optional output path; defaults to the canonical phase-grid artifact.")
    parser.add_argument("--run-kind", choices=("exploratory", "confirmatory"), default="exploratory")
    parser.add_argument("--loss-profile", choices=("balanced", "unsafe_first", "cost_first"), default="balanced")
    args = parser.parse_args()
    if args.replications is not None and args.replications < 1:
        parser.error("--replications must be positive")
    budgets, missingness_values, conflict_values = _grid(args.mode)
    replications = args.replications or (8 if args.mode == "minimal" else 16)

    cells: list[dict[str, Any]] = []
    for budget in budgets:
        for missingness in missingness_values:
            for conflict_rate in conflict_values:
                for cost_heterogeneity in ("homogeneous", "heterogeneous"):
                    for value_heterogeneity in ("homogeneous", "heterogeneous"):
                        cell_seed = _seed(
                            args.seed,
                            budget,
                            missingness,
                            conflict_rate,
                            cost_heterogeneity,
                            value_heterogeneity,
                        )
                        cells.append(
                            _cell_result(
                                budget=budget,
                                missingness=missingness,
                                conflict_rate=conflict_rate,
                                cost_heterogeneity=cost_heterogeneity,
                                value_heterogeneity=value_heterogeneity,
                                replications=replications,
                                seed=cell_seed,
                                loss_name=args.loss_profile,
                            )
                        )

    summary: dict[str, Any] = {}
    for policy in POLICIES:
        rows = [cell["policies"][policy] for cell in cells]
        summary[policy] = {
            "cells": len(rows),
            "mean_decision_regret_plus_tool_cost": mean(
                row["decision_regret_plus_tool_cost"] for row in rows
            ),
            "mean_total_loss": mean(row["mean_total_loss"] for row in rows),
            "mean_tool_cost": mean(row["mean_tool_cost"] for row in rows),
            "mean_unsupported_advancement_rate": mean(
                row["unsupported_advancement_rate"] for row in rows
            ),
            "mean_abstention_rate": mean(row["abstention_rate"] for row in rows),
            "mean_certificate_completeness": mean(
                row["certificate_completeness"] for row in rows
            ),
            "mean_first_action_agreement_with_exhaustive": mean(
                row["first_action_agreement_with_exhaustive"] for row in rows
            ),
            "claim_soundness_violation_count": sum(
                row["claim_soundness_violation_count"] for row in rows
            ),
        }

    is_confirmatory = args.run_kind == "confirmatory"
    output = {
        "protocol": "EXP-001",
        "testbed": "A_domain_independent_evidence_graph_simulator",
        "status": "confirmatory_target_run" if is_confirmatory else "exploratory_candidate_run",
        "interpretation_boundary": {
            "confirmatory": is_confirmatory,
            "human_lock_required_before_target_result": not is_confirmatory,
            "g1_status_unchanged": "CONDITIONAL_NO_GO",
            "not_chemical_success": True,
            "not_h1_h2_confirmation": True,
        },
        "design": {
            "run_kind": args.run_kind,
            "loss_profile": args.loss_profile,
            "mode": args.mode,
            "seed": args.seed,
            "replications_per_cell": replications,
            "policies": list(POLICIES),
            "same_action_universe": True,
            "same_observation_draws_across_policies": True,
            "noise_is_typed": True,
        },
        "summary": summary,
        "cells": cells,
    }
    out_path = args.output or (ROOT / "results/raw/g1_simulator" / f"testbed_a_phase_grid_{args.mode}.json")
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": output["status"], "mode": args.mode, "run_kind": args.run_kind, "cells": len(cells), "replications": replications, "output": str(out_path)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
