# models/losses.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple
import math


# models/losses.py (已有，无需修改，但可加 epsilon)
def evaluator_loss(mu_pred: torch.Tensor, logvar_pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    var = torch.exp(logvar_pred) + eps
    mse = (target - mu_pred) ** 2 / var
    normalizer = torch.log(torch.tensor(2 * math.pi, device=logvar_pred.device, dtype=logvar_pred.dtype))
    loss = 0.5 * (mse + logvar_pred + normalizer)
    return loss.mean()


def joint_gaussian_evaluator_loss(
    mu_pred: torch.Tensor,
    aux_pred: dict,
    target: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    if target.dim() == 1:
        target = target.unsqueeze(0)
    if mu_pred.dim() == 1:
        mu_pred = mu_pred.unsqueeze(0)
    covariance = aux_pred.get("covariance")
    if covariance is None:
        raise KeyError("aux_pred must contain covariance for joint Gaussian evaluator loss.")
    if covariance.dim() == 2:
        covariance = covariance.unsqueeze(0)
    eye = torch.eye(covariance.size(-1), device=covariance.device, dtype=covariance.dtype).unsqueeze(0)
    covariance = covariance + eps * eye
    dist = torch.distributions.MultivariateNormal(mu_pred, covariance_matrix=covariance)
    return -dist.log_prob(target).mean()


def auxiliary_evaluator_loss(
    aux_pred: dict,
    target_delta: torch.Tensor,
    contract_valid_target: torch.Tensor = None,
    strict_weight: float = 0.25,
    risk_weight: float = 0.20,
    contract_weight: float = 0.10,
    eps: float = 1e-6,
) -> torch.Tensor:
    if target_delta.dim() == 1:
        target_delta = target_delta.unsqueeze(0)
    utility = 0.4 * target_delta[:, 0] + 0.3 * target_delta[:, 1] + 0.3 * target_delta[:, 2]
    strict_target = ((target_delta > 0.0).all(dim=1) & (utility > 0.0)).float()
    negative_mass = torch.clamp(-target_delta, min=0.0).sum(dim=1)
    total_mass = target_delta.abs().sum(dim=1).clamp_min(eps)
    risk_target = (negative_mass / total_mass).clamp(0.0, 1.0)
    if contract_valid_target is None:
        contract_valid_target = torch.ones_like(strict_target)
    else:
        contract_valid_target = contract_valid_target.to(device=target_delta.device, dtype=target_delta.dtype).view_as(strict_target)

    p_strict = aux_pred["p_strict"].view_as(strict_target).clamp(eps, 1.0 - eps)
    risk = aux_pred["violation_risk"].view_as(risk_target).clamp(eps, 1.0 - eps)
    contract_prob = aux_pred["contract_valid_prob"].view_as(contract_valid_target).clamp(eps, 1.0 - eps)

    strict_loss = F.binary_cross_entropy(p_strict, strict_target)
    risk_loss = F.mse_loss(risk, risk_target)
    contract_loss = F.binary_cross_entropy(contract_prob, contract_valid_target)
    return strict_weight * strict_loss + risk_weight * risk_loss + contract_weight * contract_loss


def policy_gradient_loss(log_probs: torch.Tensor, utilities: torch.Tensor, uncertainties: torch.Tensor,
                         lambda_reg: float = 0.1, baseline: torch.Tensor = None) -> torch.Tensor:
    if baseline is None:
        baseline = utilities.mean()
    advantages = utilities - baseline
    adv_std = advantages.std(unbiased=False)
    if torch.isfinite(adv_std) and adv_std.item() > 1e-6:
        advantages = advantages / (adv_std + 1e-6)
    loss_pg = -(log_probs * advantages).mean()
    loss_uncertainty = uncertainties.mean()
    total_loss = loss_pg + lambda_reg * loss_uncertainty
    return total_loss


def combined_loss(evaluator_loss_val: torch.Tensor,
                  generator_loss_val: torch.Tensor,
                  w_eval: float = 1.0,
                  w_gen: float = 1.0) -> torch.Tensor:
    return w_eval * evaluator_loss_val + w_gen * generator_loss_val
