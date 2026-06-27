from typing import Dict, Optional

import numpy as np
import torch
from torch_geometric.data import HeteroData


def _safe_distribution(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    values = np.clip(values, 0.0, None)
    total = float(values.sum())
    if total <= 1e-12:
        return np.full(values.shape, 1.0 / max(1, values.size), dtype=float)
    return values / total


def compute_f_score(graph: HeteroData, debug: bool = False) -> float:
    if "entity" not in graph.node_types or graph["entity"].x.shape[0] == 0:
        return 0.0

    if debug:
        volume = graph["entity"].x[:, 1].cpu().numpy()
        return float(min(100.0, np.sum(volume) / 20))

    x = graph["entity"].x.detach().cpu().numpy()
    contribution = x[:, 3] if x.shape[1] > 3 else x[:, 1]
    allocation = x[:, 5] if x.shape[1] > 5 else x[:, 1]

    contribution_share = _safe_distribution(contribution)
    allocation_share = _safe_distribution(allocation)
    f = (1.0 - 0.5 * np.abs(contribution_share - allocation_share).sum()) * 100.0
    return float(np.clip(f, 0, 100))


def compute_i_score(graph: HeteroData, reward_balance: Optional[torch.Tensor] = None, debug: bool = False) -> float:
    if "entity" not in graph.node_types or graph["entity"].x.shape[0] == 0:
        return 0.0

    if debug:
        volume = graph["entity"].x[:, 1].cpu().numpy()
        return float(min(100.0, np.sum(volume) / 20))

    x = graph["entity"].x.detach().cpu().numpy()
    contribution = x[:, 3]
    if reward_balance is not None:
        reward = reward_balance.detach().cpu().numpy()
    elif x.shape[1] > 5:
        reward = x[:, 5]
    else:
        reward = contribution

    weights = np.clip(contribution + x[:, 1], 0.0, None)
    if float(weights.sum()) <= 1e-12:
        weights = np.ones_like(contribution)
    contribution_share = _safe_distribution(contribution)
    reward_share = _safe_distribution(reward)
    response_gap = np.abs(contribution_share - reward_share)
    response_score = np.clip(1.0 - response_gap * max(1, contribution.size), 0.0, 1.0)
    i = float(np.average(response_score, weights=weights)) * 100.0
    return float(np.clip(i, 0, 100))


def compute_c_score(
    graph: HeteroData,
    target_tps: float = 1000.0,
    max_latency: float = 12.0,
    max_queue: float = 1800.0,
    debug: bool = False,
) -> float:
    if "block" not in graph.node_types or graph["block"].x.shape[0] == 0:
        if debug and "entity" in graph.node_types and graph["entity"].x.shape[0] > 0:
            volume = graph["entity"].x[:, 1].cpu().numpy()
            return float(min(100.0, np.sum(volume) / 20))
        return 0.0

    blocks = graph["block"].x.cpu().numpy()
    recent = blocks[-min(5, len(blocks)) :]

    # Columns: tps, confirmation_time, storage, queue, network, cpu, memory, total_tx
    tps = recent[:, 0]
    latency = recent[:, 1]
    queue = recent[:, 3] if recent.shape[1] > 3 else np.minimum(max_queue, recent[:, 2] * 10)
    network = recent[:, 4] if recent.shape[1] > 4 else np.full(len(recent), 0.8)
    cpu = recent[:, 5] if recent.shape[1] > 5 else np.full(len(recent), 0.7)
    memory = recent[:, 6] if recent.shape[1] > 6 else np.full(len(recent), 0.7)

    mean_tps = float(np.mean(tps))
    mean_latency = float(np.mean(latency))
    mean_queue = float(np.mean(queue))

    tps_score = min(1.0, mean_tps / target_tps)
    latency_score = max(0.0, 1.0 - mean_latency / max_latency)
    queue_score = max(0.0, 1.0 - mean_queue / max_queue)
    resource_utilization = float(np.mean([np.mean(network), np.mean(cpu), np.mean(memory)]))
    resource_score = max(0.0, 1.0 - resource_utilization)

    c = (
        0.35 * tps_score
        + 0.25 * latency_score
        + 0.20 * queue_score
        + 0.20 * resource_score
    ) * 100
    return float(np.clip(c, 0, 100))


def compute_all_scores(
    graph: HeteroData,
    reward_balance: Optional[torch.Tensor] = None,
    debug: bool = False,
) -> Dict[str, float]:
    return {
        "F": compute_f_score(graph, debug=debug),
        "I": compute_i_score(graph, reward_balance=reward_balance, debug=debug),
        "C": compute_c_score(graph, debug=debug),
    }
