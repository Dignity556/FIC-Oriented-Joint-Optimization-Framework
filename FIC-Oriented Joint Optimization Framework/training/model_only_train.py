from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from torch_geometric.data import HeteroData

from models.losses import auxiliary_evaluator_loss, evaluator_loss, joint_gaussian_evaluator_loss

Policy = List[Tuple[int, int, int]]


@dataclass
class ModelOnlyBatch:
    graph: HeteroData
    policy: Policy
    delta: torch.Tensor
    contract_valid: torch.Tensor
    action_context: Dict[str, torch.Tensor]


class ModelOnlyDataFactory:
    """Synthetic model-interface data without simulation cases or agent rules."""

    def __init__(
        self,
        num_targets: int,
        num_amplitudes: int,
        graph_feature_dim: int = 8,
        max_seq_len: int = 5,
        device: torch.device | str = "cpu",
    ):
        self.num_targets = int(num_targets)
        self.num_amplitudes = int(num_amplitudes)
        self.graph_feature_dim = int(graph_feature_dim)
        self.max_seq_len = int(max_seq_len)
        self.device = torch.device(device)

    def action_context(self) -> Dict[str, torch.Tensor]:
        return {
            "type_mask": torch.ones(3, dtype=torch.bool, device=self.device),
            "target_mask_by_type": torch.ones(3, self.num_targets, dtype=torch.bool, device=self.device),
            "amp_mask_by_type": torch.ones(3, self.num_amplitudes, dtype=torch.bool, device=self.device),
        }

    def graph(self) -> HeteroData:
        graph = HeteroData()
        graph["entity"].x = torch.randn(16, self.graph_feature_dim, device=self.device)
        graph["policy"].x = torch.randn(6, self.graph_feature_dim, device=self.device)
        graph["contract"].x = torch.randn(3, self.graph_feature_dim, device=self.device)

        graph["entity", "interacts", "entity"].edge_index = self._ring_edges(16)
        graph["entity", "supports", "policy"].edge_index = self._bipartite_edges(16, 6, 24)
        graph["policy", "validated_by", "contract"].edge_index = self._bipartite_edges(6, 3, 9)
        return graph

    def sample(self) -> ModelOnlyBatch:
        policy = self.policy()
        delta = self.delta_from_policy(policy)
        contract_valid = self.contract_valid(policy, delta)
        return ModelOnlyBatch(
            graph=self.graph(),
            policy=policy,
            delta=delta,
            contract_valid=contract_valid,
            action_context=self.action_context(),
        )

    def policy(self) -> Policy:
        seq_len = int(torch.randint(2, self.max_seq_len + 1, (1,), device=self.device).item())
        policy: Policy = []
        for step in range(seq_len):
            tx_type = int((step if step < 3 else torch.randint(0, 3, (1,), device=self.device).item()) % 3)
            target = int(torch.randint(0, self.num_targets, (1,), device=self.device).item())
            amp = int(torch.randint(0, self.num_amplitudes, (1,), device=self.device).item())
            policy.append((tx_type, target, amp))
        return policy

    def delta_from_policy(self, policy: Policy) -> torch.Tensor:
        values = torch.zeros(3, device=self.device)
        conflict_penalty = torch.zeros(3, device=self.device)
        for tx_type, target, amp in policy:
            amplitude = (amp + 1.0) / self.num_amplitudes
            target_phase = math.sin((target + 1) * 0.17)
            values[tx_type] += 0.05 + 0.25 * amplitude + 0.04 * target_phase
            conflict_penalty += 0.015 * amplitude
            conflict_penalty[tx_type] -= 0.010 * amplitude
        delta = values - conflict_penalty
        return torch.clamp(delta, min=-0.5, max=1.5)

    def contract_valid(self, policy: Policy, delta: torch.Tensor) -> torch.Tensor:
        valid_size = 1.0 if 1 <= len(policy) <= self.max_seq_len else 0.0
        valid_delta = 1.0 if torch.isfinite(delta).all() and delta.min().item() > -0.25 else 0.0
        return torch.tensor(valid_size * valid_delta, dtype=torch.float, device=self.device)

    def _ring_edges(self, count: int) -> torch.Tensor:
        src = torch.arange(count, device=self.device)
        dst = torch.roll(src, shifts=-1)
        return torch.stack([src, dst], dim=0)

    def _bipartite_edges(self, src_count: int, dst_count: int, edge_count: int) -> torch.Tensor:
        src = torch.randint(0, src_count, (edge_count,), device=self.device)
        dst = torch.randint(0, dst_count, (edge_count,), device=self.device)
        return torch.stack([src, dst], dim=0)


def pretrain_generator_supervised(encoder, generator, data_factory, steps: int, lr: float) -> float:
    optimizer = torch.optim.Adam(list(encoder.parameters()) + list(generator.parameters()), lr=lr)
    total = 0.0
    for _ in range(steps):
        batch = data_factory.sample()
        graph_embed = encoder(batch.graph)
        loss = generator.sequence_nll(graph_embed, batch.policy, action_context=batch.action_context)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(encoder.parameters()) + list(generator.parameters()), 1.0)
        optimizer.step()
        total += float(loss.item())
    return total / max(1, steps)


def train_evaluator_supervised(encoder, evaluator, data_factory, steps: int, lr: float) -> float:
    optimizer = torch.optim.Adam(list(encoder.parameters()) + list(evaluator.parameters()), lr=lr)
    total = 0.0
    for _ in range(steps):
        batch = data_factory.sample()
        graph_embed = encoder(batch.graph)
        mu, logvar, aux = evaluator(graph_embed, batch.policy, return_aux=True)
        target = batch.delta
        loss = evaluator_loss(mu.unsqueeze(0), logvar.unsqueeze(0), target.unsqueeze(0))
        loss = loss + 0.5 * joint_gaussian_evaluator_loss(mu.unsqueeze(0), aux, target.unsqueeze(0))
        loss = loss + auxiliary_evaluator_loss(
            aux,
            target.unsqueeze(0),
            contract_valid_target=batch.contract_valid.view(1),
        )
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(encoder.parameters()) + list(evaluator.parameters()), 1.0)
        optimizer.step()
        total += float(loss.item())
    return total / max(1, steps)


def train_joint_model_only(encoder, generator, evaluator, data_factory, steps: int, lr: float) -> Dict[str, float]:
    opt_gen = torch.optim.Adam(generator.parameters(), lr=lr)
    opt_eval = torch.optim.Adam(list(encoder.parameters()) + list(evaluator.parameters()), lr=lr)
    gen_total = 0.0
    eval_total = 0.0

    for _ in range(steps):
        batch = data_factory.sample()
        graph_embed = encoder(batch.graph)
        policy, log_prob = generator(graph_embed, temperature=1.0, action_context=batch.action_context)
        pseudo_delta = data_factory.delta_from_policy(policy)
        utility = 0.4 * pseudo_delta[0] + 0.3 * pseudo_delta[1] + 0.3 * pseudo_delta[2]

        _, total_var = evaluator(graph_embed.detach(), policy, return_uncertainty=True)
        uncertainty = torch.sqrt(total_var.sum().clamp_min(0.0))
        gen_loss = -(log_prob * utility.detach()) + 0.1 * uncertainty.detach()
        opt_gen.zero_grad()
        gen_loss.backward()
        torch.nn.utils.clip_grad_norm_(generator.parameters(), 1.0)
        opt_gen.step()
        gen_total += float(gen_loss.item())

        graph_embed = encoder(batch.graph)
        mu, logvar, aux = evaluator(graph_embed, policy, return_aux=True)
        contract_valid = data_factory.contract_valid(policy, pseudo_delta)
        eval_loss = evaluator_loss(mu.unsqueeze(0), logvar.unsqueeze(0), pseudo_delta.unsqueeze(0))
        eval_loss = eval_loss + 0.5 * joint_gaussian_evaluator_loss(mu.unsqueeze(0), aux, pseudo_delta.unsqueeze(0))
        eval_loss = eval_loss + auxiliary_evaluator_loss(
            aux,
            pseudo_delta.unsqueeze(0),
            contract_valid_target=contract_valid.view(1),
        )
        opt_eval.zero_grad()
        eval_loss.backward()
        torch.nn.utils.clip_grad_norm_(list(encoder.parameters()) + list(evaluator.parameters()), 1.0)
        opt_eval.step()
        eval_total += float(eval_loss.item())

    return {
        "generator_loss": gen_total / max(1, steps),
        "evaluator_loss": eval_total / max(1, steps),
    }
