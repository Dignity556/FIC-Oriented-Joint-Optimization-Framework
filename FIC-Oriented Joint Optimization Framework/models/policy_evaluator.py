from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class PolicyEvaluator(nn.Module):
    def __init__(
        self,
        graph_embed_dim: int = 128,
        hidden_dim: int = 256,
        num_types: int = 3,
        num_targets: int = 100,
        num_amplitudes: int = 5,
        max_seq_len: int = 5,
        dropout: float = 0.1,
        mc_samples: int = 128,
        strict_temperature: float = 0.10,
    ):
        super().__init__()
        del max_seq_len
        self.graph_embed_dim = graph_embed_dim
        self.hidden_dim = hidden_dim
        self.mc_samples = int(mc_samples)
        self.strict_temperature = float(strict_temperature)

        self.type_embed = nn.Embedding(num_types, hidden_dim)
        self.target_embed = nn.Embedding(num_targets, hidden_dim)
        self.amp_embed = nn.Embedding(num_amplitudes, hidden_dim)
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.gru_proj = nn.Linear(hidden_dim * 2, hidden_dim)

        self.fusion = nn.Sequential(
            nn.Linear(graph_embed_dim + hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.mean_head = nn.Linear(hidden_dim, 3)
        self.logvar_head = nn.Linear(hidden_dim, 3)
        self.corr_cholesky_head = nn.Linear(hidden_dim, 6)
        self.contract_valid_head = nn.Linear(hidden_dim, 1)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer("strict_thresholds", torch.zeros(3))

    def encode_policy(self, policy: List[Tuple[int, int, int]]) -> torch.Tensor:
        if not policy:
            return torch.zeros(self.hidden_dim, device=self.gru_proj.weight.device)

        embeds = []
        device = self.type_embed.weight.device
        for t, target, amp in policy:
            embeds.append(
                self.type_embed(torch.tensor(t, device=device))
                + self.target_embed(torch.tensor(target, device=device))
                + self.amp_embed(torch.tensor(amp, device=device))
            )
        seq = torch.stack(embeds, dim=0).unsqueeze(0)
        out, _ = self.gru(seq)
        return self.gru_proj(out[:, -1, :]).squeeze(0)

    def forward(
        self,
        graph_embed: torch.Tensor,
        policy: List[Tuple[int, int, int]],
        return_uncertainty: bool = False,
        num_samples: int = 10,
        return_aux: bool = False,
    ):
        if return_uncertainty:
            mu_list = []
            logvar_list = []
            aux_list = []
            for _ in range(num_samples):
                if return_aux:
                    mu, logvar, aux = self._forward_once(graph_embed, policy, return_aux=True)
                    aux_list.append(aux)
                else:
                    mu, logvar = self._forward_once(graph_embed, policy)
                mu_list.append(mu)
                logvar_list.append(logvar)
            mu_stack = torch.stack(mu_list, dim=0)
            logvar_stack = torch.stack(logvar_list, dim=0)
            mu_mean = mu_stack.mean(dim=0)
            mu_var = mu_stack.var(dim=0, unbiased=False)
            aleatoric_var = torch.exp(logvar_stack).mean(dim=0)
            if return_aux:
                aux = {
                    key: torch.stack([item[key] for item in aux_list], dim=0).mean(dim=0)
                    for key in aux_list[0]
                    if torch.is_tensor(aux_list[0][key]) and aux_list[0][key].dim() <= 1
                }
                return mu_mean, mu_var + aleatoric_var, aux
            return mu_mean, mu_var + aleatoric_var
        return self._forward_once(graph_embed, policy, return_aux=return_aux)

    def _correlation_from_cholesky(self, raw: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        batch = raw.size(0)
        lower = torch.zeros(batch, 3, 3, device=raw.device, dtype=raw.dtype)
        lower[:, 0, 0] = F.softplus(raw[:, 0]) + eps
        lower[:, 1, 0] = raw[:, 1]
        lower[:, 1, 1] = F.softplus(raw[:, 2]) + eps
        lower[:, 2, 0] = raw[:, 3]
        lower[:, 2, 1] = raw[:, 4]
        lower[:, 2, 2] = F.softplus(raw[:, 5]) + eps

        psd = torch.bmm(lower, lower.transpose(1, 2))
        scale = torch.sqrt(torch.diagonal(psd, dim1=1, dim2=2).clamp_min(eps))
        corr = psd / torch.bmm(scale.unsqueeze(2), scale.unsqueeze(1)).clamp_min(eps)
        eye = torch.eye(3, device=raw.device, dtype=raw.dtype).unsqueeze(0)
        return corr * (1.0 - eye) + eye

    def covariance_from_outputs(self, logvar: torch.Tensor, chol_raw: torch.Tensor) -> torch.Tensor:
        if logvar.dim() == 1:
            logvar = logvar.unsqueeze(0)
        if chol_raw.dim() == 1:
            chol_raw = chol_raw.unsqueeze(0)
        corr = self._correlation_from_cholesky(chol_raw)
        std = torch.exp(0.5 * logvar).clamp_min(1e-6)
        return corr * torch.bmm(std.unsqueeze(2), std.unsqueeze(1))

    def strict_probability_and_risk(
        self,
        mu: torch.Tensor,
        covariance: torch.Tensor,
        num_samples: int = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if mu.dim() == 1:
            mu = mu.unsqueeze(0)
        if covariance.dim() == 2:
            covariance = covariance.unsqueeze(0)
        num_samples = int(num_samples or self.mc_samples)
        thresholds = self.strict_thresholds.to(device=mu.device, dtype=mu.dtype).view(1, 1, 3)

        jitter = torch.eye(3, device=mu.device, dtype=mu.dtype).unsqueeze(0) * 1e-5
        chol = torch.linalg.cholesky(covariance + jitter)
        noise = torch.randn(mu.size(0), num_samples, 3, device=mu.device, dtype=mu.dtype)
        samples = mu.unsqueeze(1) + torch.bmm(noise, chol.transpose(1, 2))

        soft_success = torch.sigmoid((samples - thresholds) / self.strict_temperature).prod(dim=-1)
        p_strict = soft_success.mean(dim=1)
        shortfall = torch.clamp(thresholds - samples, min=0.0).sum(dim=-1)
        raw_violation_risk = shortfall.mean(dim=1)
        violation_risk = raw_violation_risk / (1.0 + raw_violation_risk)
        uncertainty = torch.sqrt(torch.diagonal(covariance, dim1=1, dim2=2).sum(dim=1).clamp_min(0.0))
        return (
            p_strict.squeeze(0),
            violation_risk.squeeze(0),
            uncertainty.squeeze(0),
            raw_violation_risk.squeeze(0),
        )

    def _forward_once(self, graph_embed: torch.Tensor, policy: List[Tuple[int, int, int]], return_aux: bool = False):
        if graph_embed.dim() > 1:
            graph_embed = graph_embed.squeeze(0)
        h_pi = self.encode_policy(policy)
        fused = torch.cat([graph_embed, h_pi], dim=0).unsqueeze(0)
        hidden = self.dropout(self.fusion(fused))
        mu = torch.clamp(self.mean_head(hidden).squeeze(0), min=-50.0, max=50.0)
        logvar = torch.clamp(self.logvar_head(hidden).squeeze(0), min=-5.0, max=5.0)
        if return_aux:
            chol_raw = self.corr_cholesky_head(hidden).squeeze(0)
            covariance = self.covariance_from_outputs(logvar, chol_raw)
            p_strict, violation_risk, uncertainty, raw_violation_risk = self.strict_probability_and_risk(mu, covariance)
            aux = {
                "p_strict": p_strict,
                "violation_risk": violation_risk,
                "raw_violation_risk": raw_violation_risk,
                "joint_uncertainty": uncertainty,
                "covariance": covariance,
                "contract_valid_prob": torch.sigmoid(self.contract_valid_head(hidden).squeeze(0)).squeeze(-1),
            }
            return mu, logvar, aux
        return mu, logvar

    def predict_aux(self, graph_embed: torch.Tensor, policy: List[Tuple[int, int, int]]) -> Dict[str, float]:
        self.eval()
        with torch.no_grad():
            _, _, aux = self.forward(graph_embed, policy, return_uncertainty=False, return_aux=True)
        return {key: float(value.item()) for key, value in aux.items()}
