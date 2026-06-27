import math
from typing import Dict, List, Optional


DEFAULT_WEIGHTS = {"F": 0.4, "I": 0.3, "C": 0.3}
DEFAULT_FPGN_LAMBDAS = {
    "strict": 1.0,
    "violation": 1.0,
    "uncertainty": 0.10,
    "exec_cost": 0.00001,
}


def compute_weighted_utility(delta: Dict[str, float], weights: Optional[Dict[str, float]] = None) -> float:
    weights = weights or DEFAULT_WEIGHTS
    return sum(delta.get(key, 0.0) * weights[key] for key in weights)


def shape_policy_reward(
    delta: Dict[str, float],
    scores_before: Optional[Dict[str, float]] = None,
    scores_after: Optional[Dict[str, float]] = None,
    uncertainty: Optional[float] = None,
    weights: Optional[Dict[str, float]] = None,
    translated_policy: Optional[List[Dict[str, object]]] = None,
    strict_thresholds: Optional[Dict[str, float]] = None,
) -> float:
    weights = weights or DEFAULT_WEIGHTS
    strict_thresholds = strict_thresholds or {"F": 0.0, "I": 0.0, "C": 0.0}
    utility = compute_weighted_utility(delta, weights)

    # Compress large swings while preserving sign.
    reward = math.tanh(utility / 10.0)

    positive_dims = sum(1 for key in ("F", "I", "C") if delta.get(key, 0.0) > 0)
    if positive_dims:
        reward += 0.08 * positive_dims
    if all(delta.get(key, 0.0) >= 0 for key in ("F", "I", "C")) and positive_dims > 0:
        reward += 0.12

    strict_violation = sum(
        max(0.0, strict_thresholds.get(key, 0.0) - delta.get(key, 0.0))
        for key in ("F", "I", "C")
    )
    reward -= min(0.50, strict_violation / 25.0)
    if all(delta.get(key, 0.0) > strict_thresholds.get(key, 0.0) for key in ("F", "I", "C")):
        reward += 0.18

    # Penalize negative dimensions more strongly, especially C regressions.
    downside_penalty = (
        max(0.0, -delta.get("F", 0.0)) / 20.0
        + max(0.0, -delta.get("I", 0.0)) / 20.0
        + 1.5 * max(0.0, -delta.get("C", 0.0)) / 15.0
    )
    reward -= 0.18 * downside_penalty

    if scores_before is not None and scores_after is not None:
        c_drop = max(0.0, scores_before.get("C", 0.0) - scores_after.get("C", 0.0))
        reward -= min(0.35, c_drop / 40.0)

        fic_gain = (
            (scores_after.get("F", 0.0) - scores_before.get("F", 0.0))
            + (scores_after.get("I", 0.0) - scores_before.get("I", 0.0))
            + (scores_after.get("C", 0.0) - scores_before.get("C", 0.0))
        ) / 100.0
        reward += 0.08 * fic_gain

    if uncertainty is not None:
        reward -= min(0.25, uncertainty / 25.0)

    if translated_policy is not None:
        action_types = {tx.get("type") for tx in translated_policy}
        missing_types = 3 - len(action_types.intersection({"F", "I", "C"}))
        reward -= 0.08 * missing_types
        c_actions = [tx for tx in translated_policy if tx.get("type") == "C"]
        reward -= 0.06 * max(0, len(c_actions) - 1)
        reward -= 0.03 * max(0, len(translated_policy) - 5)

    return max(-1.5, min(1.5, reward))


def compute_candidate_score(
    predicted_delta: Dict[str, float],
    uncertainty: float,
    scores_before: Optional[Dict[str, float]] = None,
    weights: Optional[Dict[str, float]] = None,
) -> float:
    weights = weights or DEFAULT_WEIGHTS
    base = compute_weighted_utility(predicted_delta, weights)
    score = math.tanh(base / 10.0)

    score += 0.03 * sum(1 for key in ("F", "I", "C") if predicted_delta.get(key, 0.0) > 0)
    score -= min(0.35, 0.10 * uncertainty)
    score -= 0.08 * max(0.0, -predicted_delta.get("F", 0.0))
    score -= 0.20 * max(0.0, -predicted_delta.get("I", 0.0))
    score -= 0.30 * max(0.0, -predicted_delta.get("C", 0.0))

    if scores_before is not None and scores_before.get("C", 0.0) > 40:
        score -= 0.10 * max(0.0, -predicted_delta.get("C", 0.0))

    return score


def compute_fpgn_score(
    predicted_delta: Dict[str, float],
    p_strict: float,
    violation_risk: float,
    uncertainty: float,
    exec_cost: float = 0.0,
    weights: Optional[Dict[str, float]] = None,
    lambdas: Optional[Dict[str, float]] = None,
) -> float:
    """Paper-aligned FPGN candidate score S_pi."""
    lambdas = {**DEFAULT_FPGN_LAMBDAS, **(lambdas or {})}
    utility = compute_weighted_utility(predicted_delta, weights)
    return (
        utility
        + lambdas["strict"] * float(p_strict)
        - lambdas["violation"] * float(violation_risk)
        - lambdas["uncertainty"] * float(uncertainty)
        - lambdas["exec_cost"] * float(exec_cost)
    )
