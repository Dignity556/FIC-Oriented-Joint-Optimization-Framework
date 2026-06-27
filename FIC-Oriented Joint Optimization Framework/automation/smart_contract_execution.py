from __future__ import annotations

import hashlib
import json
import time
from typing import Any, Dict, Iterable, List, Optional, Tuple


ACTION_GAS_ESTIMATE = {
    "F": 42_000,
    "I": 52_000,
    "C": 36_000,
}
BASE_CONTRACT_GAS = 21_000
AUDIT_RECEIPT_GAS = 9_000


def _json_safe(value: Any) -> Any:
    if isinstance(value, tuple):
        return [_json_safe(item) for item in value]
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return value


def _policy_hash(payload: Dict[str, Any]) -> str:
    raw_payload = json.dumps(_json_safe(payload), ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(raw_payload.encode("utf-8")).hexdigest()


def action_function(action: Dict[str, Any]) -> str:
    action_type = action.get("type")
    target = action.get("target")
    amplitude = action.get("amplitude")
    if action_type == "F":
        return "allocateOrders"
    if action_type == "I" and isinstance(amplitude, tuple) and amplitude and amplitude[0] == "priority":
        return "boostPriority"
    if action_type == "I":
        return "adjustUnitPrice"
    if action_type == "C" and target == "block_size":
        return "setBlockSize"
    if action_type == "C" and target == "participant_threshold":
        return "setParticipantThreshold"
    return "unknown"


def action_bounds(action: Dict[str, Any]) -> Dict[str, float]:
    action_type = action.get("type")
    target = action.get("target")
    amplitude = action.get("amplitude")
    if action_type == "F":
        return {"min": 0.0, "max": 240.0}
    if action_type == "I" and isinstance(amplitude, tuple) and amplitude and amplitude[0] == "priority":
        return {"min": 0.0, "max": 5.0}
    if action_type == "I":
        return {"min": 1.0, "max": 10.0}
    if action_type == "C" and target == "block_size":
        return {"min": 500.0, "max": 700.0}
    if action_type == "C" and target == "participant_threshold":
        return {"min": 15.0, "max": 24.0}
    return {"min": float("-inf"), "max": float("inf")}


def numeric_amplitude(action: Dict[str, Any]) -> float:
    amplitude = action.get("amplitude", 0.0)
    if isinstance(amplitude, tuple) and len(amplitude) >= 2:
        return float(amplitude[1])
    return float(amplitude)


def validate_action(
    action: Dict[str, Any],
    valid_entities: Iterable[str],
    seen_controls: Optional[set[str]] = None,
) -> Tuple[bool, str]:
    action_type = action.get("type")
    target = action.get("target")
    valid_entity_set = set(valid_entities)
    seen_controls = seen_controls if seen_controls is not None else set()

    if action_type not in {"F", "I", "C"}:
        return False, "unknown_action_type"
    if action_type in {"F", "I"} and target not in valid_entity_set:
        return False, "unknown_entity_target"
    if action_type == "C" and target not in {"block_size", "participant_threshold"}:
        return False, "unknown_control_target"
    if action_type == "C" and target in seen_controls:
        return False, "duplicated_control_action"

    bounds = action_bounds(action)
    amplitude_value = numeric_amplitude(action)
    if amplitude_value < bounds["min"] or amplitude_value > bounds["max"]:
        return False, "amplitude_out_of_bounds"
    return True, "accepted"


def generate_fic_smart_contract(
    translated_policy: List[Dict[str, Any]],
    valid_entities: Iterable[str],
    scores_before: Optional[Dict[str, float]] = None,
    perf_before: Optional[Dict[str, Any]] = None,
    candidate_record: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], float]:
    generation_start = time.perf_counter()
    scores_before = scores_before or {}
    perf_before = perf_before or {}
    candidate_record = candidate_record or {}
    seen_controls: set[str] = set()
    accepted_actions: List[Dict[str, Any]] = []
    rejected_actions: List[Dict[str, Any]] = []

    for action_index, action in enumerate(translated_policy):
        is_valid, reason = validate_action(action, valid_entities, seen_controls)
        normalized_action = {
            "action_id": action_index,
            "action_type": action.get("type"),
            "target": action.get("target"),
            "function": action_function(action),
            "amplitude": _json_safe(action.get("amplitude")),
            "bounds": action_bounds(action),
            "validation_status": "ACCEPTED" if is_valid else "REJECTED",
            "validation_reason": reason,
            "raw_action": action,
        }
        if is_valid:
            if action.get("type") == "C":
                seen_controls.add(str(action.get("target")))
            accepted_actions.append(normalized_action)
        else:
            rejected_actions.append(normalized_action)

    predicted_delta = {
        "F": float(candidate_record.get("predicted_delta", {}).get("F", candidate_record.get("predicted_delta_F", 0.0))),
        "I": float(candidate_record.get("predicted_delta", {}).get("I", candidate_record.get("predicted_delta_I", 0.0))),
        "C": float(candidate_record.get("predicted_delta", {}).get("C", candidate_record.get("predicted_delta_C", 0.0))),
    }
    policy_payload = {
        "candidate_id": candidate_record.get("candidate_id", "manual"),
        "translated_policy": translated_policy,
        "predicted_delta": predicted_delta,
        "uncertainty": float(candidate_record.get("uncertainty", 0.0)),
    }
    policy_hash = _policy_hash(policy_payload)
    contract_id = f"ficgov-{candidate_record.get('candidate_id', 'manual')}-{policy_hash[:12]}"
    gas_estimate = (
        BASE_CONTRACT_GAS
        + AUDIT_RECEIPT_GAS
        + sum(ACTION_GAS_ESTIMATE.get(action["action_type"], 30_000) for action in accepted_actions)
    )
    status = "READY" if accepted_actions else "NOOP"
    if rejected_actions:
        status = "PARTIAL_READY" if accepted_actions else "REJECTED"

    contract_spec = {
        "contract_id": contract_id,
        "policy_hash": policy_hash,
        "precondition": {
            "strict_fic_required": True,
            "tau_F": 0.0,
            "tau_I": 0.0,
            "tau_C": 0.0,
            "predicted_delta_F": predicted_delta["F"],
            "predicted_delta_I": predicted_delta["I"],
            "predicted_delta_C": predicted_delta["C"],
            "predicted_strict_success": int(candidate_record.get("predicted_strict_success", 0)),
            "uncertainty": float(candidate_record.get("uncertainty", 0.0)),
            "score_before_F": float(scores_before.get("F", 0.0)),
            "score_before_I": float(scores_before.get("I", 0.0)),
            "score_before_C": float(scores_before.get("C", 0.0)),
            "queue_before": float(perf_before.get("queued_transactions", 0.0)),
            "tps_before": float(perf_before.get("block_tps", 0.0)),
        },
        "actions": [_json_safe(action) for action in accepted_actions],
        "rejected_actions": [_json_safe(action) for action in rejected_actions],
        "safety_guard": {
            "deduplicate_control_actions": True,
            "reject_unknown_targets": True,
            "reject_out_of_bounds": True,
            "fallback_to_graph_safe_candidate": True,
        },
        "execution_receipt": {
            "status": status,
            "executed_actions": 0,
            "rejected_actions": len(rejected_actions),
            "gas_used_estimate": gas_estimate,
            "chain_execution_latency_ms": 0.0,
        },
    }
    generation_latency_ms = (time.perf_counter() - generation_start) * 1000.0
    contract_spec["contract_generation_latency_ms"] = generation_latency_ms
    return contract_spec, generation_latency_ms
