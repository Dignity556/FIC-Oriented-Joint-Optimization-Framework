# models/policy_generator.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
from torch.distributions import Bernoulli
from typing import Dict, List, Optional, Tuple


class PolicyGenerator(nn.Module):
    def __init__(self, graph_embed_dim=128, hidden_dim=256, 
                 max_seq_len=5, num_types=3, num_targets=100, num_amplitudes=5, dropout=0.1,
                 min_seq_len=2):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.max_seq_len = max_seq_len
        self.min_seq_len = min_seq_len
        self.num_types = num_types
        self.num_targets = num_targets
        self.num_amplitudes = num_amplitudes

        self.type_embed = nn.Embedding(num_types, hidden_dim)
        self.target_embed = nn.Embedding(num_targets, hidden_dim)
        self.amp_embed = nn.Embedding(num_amplitudes, hidden_dim)
        
        self.init_h_proj = nn.Linear(graph_embed_dim, hidden_dim)
        self.gru = nn.GRUCell(hidden_dim, hidden_dim)
        
        self.type_head = nn.Linear(hidden_dim, num_types)
        self.target_condition = nn.Linear(hidden_dim * 2, hidden_dim)
        self.target_head = nn.Linear(hidden_dim, num_targets)
        self.target_node_proj = nn.Linear(graph_embed_dim, hidden_dim)
        self.amp_condition = nn.Linear(hidden_dim * 3, hidden_dim)
        self.amp_head = nn.Linear(hidden_dim, num_amplitudes)
        self.stop_condition = nn.Linear(hidden_dim * 4, hidden_dim)
        self.stop_head = nn.Linear(hidden_dim, 1)
        
        self.dropout = nn.Dropout(dropout)

    def _masked_logits(
        self,
        logits: torch.Tensor,
        mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if mask is None:
            return logits
        mask = mask.to(device=logits.device, dtype=torch.bool)
        while mask.dim() < logits.dim():
            mask = mask.unsqueeze(0)
        mask = mask.expand_as(logits)
        return logits.masked_fill(~mask, torch.finfo(logits.dtype).min)

    def _select_type_mask(self, action_context: Optional[Dict[str, torch.Tensor]], device) -> Optional[torch.Tensor]:
        if not action_context:
            return None
        mask = action_context.get("type_mask")
        if mask is None:
            return None
        return mask.to(device=device, dtype=torch.bool)

    def _select_target_mask(
        self,
        action_context: Optional[Dict[str, torch.Tensor]],
        type_id: torch.Tensor,
        device,
    ) -> Optional[torch.Tensor]:
        if not action_context:
            return None
        masks = action_context.get("target_mask_by_type")
        if masks is None:
            return None
        masks = masks.to(device=device, dtype=torch.bool)
        return masks[type_id]

    def _select_amp_mask(
        self,
        action_context: Optional[Dict[str, torch.Tensor]],
        type_id: torch.Tensor,
        target_id: torch.Tensor,
        device,
    ) -> Optional[torch.Tensor]:
        if not action_context:
            return None
        masks = action_context.get("amp_mask_by_type")
        if masks is None:
            return None
        masks = masks.to(device=device, dtype=torch.bool)
        if masks.dim() == 2:
            return masks[type_id]
        if masks.dim() == 3:
            return masks[type_id, target_id]
        return None

    def _add_node_aware_target_scores(
        self,
        target_logits: torch.Tensor,
        target_hidden: torch.Tensor,
        type_id: torch.Tensor,
        action_context: Optional[Dict[str, torch.Tensor]],
    ) -> torch.Tensor:
        if not action_context:
            return target_logits
        target_embeddings = action_context.get("target_embeddings_by_type")
        if target_embeddings is not None:
            target_embeddings = target_embeddings.to(device=target_logits.device, dtype=target_logits.dtype)
            target_embeddings = target_embeddings[type_id]
            if target_embeddings.dim() == 3:
                target_repr = self.target_node_proj(target_embeddings)
                node_scores = torch.bmm(target_repr, target_hidden.unsqueeze(-1)).squeeze(-1)
                node_scores = node_scores / (self.hidden_dim ** 0.5)
                return target_logits + node_scores

        target_embeddings = action_context.get("target_embeddings")
        if target_embeddings is None:
            return target_logits
        target_embeddings = target_embeddings.to(device=target_logits.device, dtype=target_logits.dtype)
        target_embeddings = target_embeddings[: target_logits.size(-1)]
        target_repr = self.target_node_proj(target_embeddings)
        node_scores = torch.matmul(target_hidden, target_repr.t()) / (self.hidden_dim ** 0.5)
        return target_logits + node_scores

    def forward(
        self,
        graph_embed: torch.Tensor,
        temperature: float = 1.0,
        action_context: Optional[Dict[str, torch.Tensor]] = None,
    ):
        # 确保输入有 batch 维度
        if graph_embed.dim() == 1:
            graph_embed = graph_embed.unsqueeze(0)  # (1, embed_dim)
        batch_size = graph_embed.size(0)
        device = graph_embed.device
        
        h = torch.tanh(self.init_h_proj(graph_embed))  # (batch, hidden)
        x = torch.zeros(batch_size, self.hidden_dim, device=device)
        
        policy = []
        log_probs = []
        
        for step in range(self.max_seq_len):
            h = self.gru(x, h)
            h = self.dropout(h)
            
            type_logits = self.type_head(h) / temperature
            type_logits = self._masked_logits(type_logits, self._select_type_mask(action_context, device))
            
            type_dist = Categorical(logits=type_logits)
            type_id = type_dist.sample()

            type_emb = self.type_embed(type_id)
            target_hidden = torch.tanh(self.target_condition(torch.cat([h, type_emb], dim=-1)))
            target_hidden = self.dropout(target_hidden)
            target_logits = self.target_head(target_hidden)
            target_logits = self._add_node_aware_target_scores(
                target_logits,
                target_hidden,
                type_id,
                action_context,
            ) / temperature
            target_logits = self._masked_logits(
                target_logits,
                self._select_target_mask(action_context, type_id, device),
            )
            target_dist = Categorical(logits=target_logits)
            target_id = target_dist.sample()

            target_emb = self.target_embed(target_id)
            amp_hidden = torch.tanh(self.amp_condition(torch.cat([h, type_emb, target_emb], dim=-1)))
            amp_hidden = self.dropout(amp_hidden)
            amp_logits = self.amp_head(amp_hidden) / temperature
            amp_logits = self._masked_logits(
                amp_logits,
                self._select_amp_mask(action_context, type_id, target_id, device),
            )
            amp_dist = Categorical(logits=amp_logits)
            amp_id = amp_dist.sample()
            amp_emb = self.amp_embed(amp_id)
            
            step_log_prob = (
                type_dist.log_prob(type_id)
                + target_dist.log_prob(target_id)
                + amp_dist.log_prob(amp_id)
            )
            
            policy.append((type_id.item(), target_id.item(), amp_id.item()))

            stop_hidden = torch.tanh(self.stop_condition(torch.cat([h, type_emb, target_emb, amp_emb], dim=-1)))
            stop_logit = self.stop_head(stop_hidden).squeeze(-1)
            stop_dist = Bernoulli(logits=stop_logit)
            if step + 1 >= self.min_seq_len and step + 1 < self.max_seq_len:
                stop_sample = stop_dist.sample()
                step_log_prob = step_log_prob + stop_dist.log_prob(stop_sample)
            else:
                stop_sample = torch.zeros(batch_size, device=device)
                if step + 1 == self.max_seq_len:
                    step_log_prob = step_log_prob + stop_dist.log_prob(torch.ones(batch_size, device=device))

            log_probs.append(step_log_prob)
            
            x = type_emb + target_emb + amp_emb
            x = self.dropout(x)

            if bool(stop_sample.item()):
                break
        
        # log_probs 是列表，每个元素形状 (batch, )，堆叠后为 (seq_len, batch)
        log_probs = torch.stack(log_probs)  # (seq_len, batch)
        total_log_probs = log_probs.sum(dim=0)     # (batch, )
        # 如果 batch=1，返回标量
        if total_log_probs.numel() == 1:
            total_log_probs = total_log_probs.squeeze()
        return policy, total_log_probs

    def sequence_nll(
        self,
        graph_embed: torch.Tensor,
        policy: List[Tuple[int, int, int]],
        action_context: Optional[Dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        if graph_embed.dim() == 1:
            graph_embed = graph_embed.unsqueeze(0)
        device = graph_embed.device
        h = torch.tanh(self.init_h_proj(graph_embed))
        x = torch.zeros(1, self.hidden_dim, device=device)
        losses = []

        for step, (tx_type, target, amp) in enumerate(policy[: self.max_seq_len]):
            h = self.gru(x, h)
            h = self.dropout(h)

            type_target = torch.tensor([tx_type], dtype=torch.long, device=device)
            target_target = torch.tensor([target], dtype=torch.long, device=device)
            amp_target = torch.tensor([amp], dtype=torch.long, device=device)

            type_logits = self.type_head(h)
            type_logits = self._masked_logits(type_logits, self._select_type_mask(action_context, device))
            type_loss = F.cross_entropy(type_logits, type_target)

            type_emb = self.type_embed(type_target)
            target_hidden = torch.tanh(self.target_condition(torch.cat([h, type_emb], dim=-1)))
            target_logits = self.target_head(target_hidden)
            target_logits = self._add_node_aware_target_scores(
                target_logits,
                target_hidden,
                type_target,
                action_context,
            )
            target_logits = self._masked_logits(
                target_logits,
                self._select_target_mask(action_context, type_target, device),
            )
            target_loss = F.cross_entropy(target_logits, target_target)

            target_emb = self.target_embed(target_target)
            amp_hidden = torch.tanh(self.amp_condition(torch.cat([h, type_emb, target_emb], dim=-1)))
            amp_logits = self.amp_head(amp_hidden)
            amp_logits = self._masked_logits(
                amp_logits,
                self._select_amp_mask(action_context, type_target, target_target, device),
            )
            amp_loss = F.cross_entropy(amp_logits, amp_target)

            amp_emb = self.amp_embed(amp_target)
            stop_hidden = torch.tanh(self.stop_condition(torch.cat([h, type_emb, target_emb, amp_emb], dim=-1)))
            stop_logit = self.stop_head(stop_hidden).squeeze(-1)
            stop_label = torch.tensor(
                [1.0 if step == min(len(policy), self.max_seq_len) - 1 else 0.0],
                device=device,
            )
            stop_loss = F.binary_cross_entropy_with_logits(stop_logit, stop_label)

            losses.append(type_loss + target_loss + amp_loss + 0.25 * stop_loss)
            x = self.dropout(type_emb + target_emb + amp_emb)

        if not losses:
            return torch.zeros((), device=device, requires_grad=True)
        return torch.stack(losses).mean()

    def sample_multiple(
        self,
        graph_embed: torch.Tensor,
        num_samples: int = 10,
        temperature: float = 1.2,
        action_context: Optional[Dict[str, torch.Tensor]] = None,
    ):
        candidates = []
        log_probs_list = []
        max_retries = 20
        for _ in range(num_samples):
            for _ in range(max_retries):
                policy, log_probs = self.forward(
                    graph_embed,
                    temperature=temperature,
                    action_context=action_context,
                )
                # 检查策略是否至少包含一个 F 交易（type == 0）
                if any(tx_type == 0 for tx_type, _, _ in policy):
                    candidates.append(policy)
                    log_probs_list.append(log_probs)
                    break
            else:
                # 如果重试多次仍无 F 交易，则使用当前策略（作为后备）
                candidates.append(policy)
                log_probs_list.append(log_probs)
        return candidates, log_probs_list
