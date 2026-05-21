# Copyright 2026 CASA contributors
#
# Licensed under the Apache License, Version 2.0.

import torch


def huberized_k3_potential(log_ratio: torch.Tensor, clip: float) -> torch.Tensor:
    """C1 Huberized K3 potential with tail gradient exp(clip(r)) - 1."""
    clip_value = float(clip)
    clip_tensor = log_ratio.new_tensor(clip_value)
    neg_clip_tensor = -clip_tensor

    exp_pos = torch.exp(clip_tensor)
    exp_neg = torch.exp(neg_clip_tensor)
    center_r = torch.clamp(log_ratio, min=-clip_value, max=clip_value)
    center = torch.exp(center_r) - center_r - 1
    right = exp_pos - clip_tensor - 1 + (exp_pos - 1) * (log_ratio - clip_tensor)
    left = exp_neg + clip_tensor - 1 + (exp_neg - 1) * (log_ratio + clip_tensor)
    return torch.where(log_ratio > clip_tensor, right, torch.where(log_ratio < neg_clip_tensor, left, center))


def masked_token_mean(value: torch.Tensor, response_mask: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    mask = response_mask.to(dtype=value.dtype, device=value.device)
    denom = mask.sum().clamp_min(eps)
    return (value * mask).sum() / denom


def huberized_k3_stats(
    log_ratio: torch.Tensor,
    response_mask: torch.Tensor,
    clip: float,
    eps: float = 1e-12,
):
    """Return Huberized K3 drift objective and detached diagnostic stats."""
    mask = response_mask.to(dtype=log_ratio.dtype, device=log_ratio.device)
    valid = response_mask.to(device=log_ratio.device).bool()
    potential = huberized_k3_potential(log_ratio, clip)
    drift = masked_token_mean(potential, mask, eps=eps)

    log_ratio_detached = log_ratio.detach()
    clipped_ratio = torch.exp(torch.clamp(log_ratio_detached, min=-float(clip), max=float(clip)))
    ratio_mean = masked_token_mean(clipped_ratio, mask, eps=eps).detach()
    if valid.any():
        ratio_max = clipped_ratio.masked_select(valid).max().detach()
    else:
        ratio_max = log_ratio.new_zeros(()).detach()

    pos_clip_rate = masked_token_mean((log_ratio_detached > float(clip)).to(log_ratio.dtype), mask, eps=eps).detach()
    neg_clip_rate = masked_token_mean((log_ratio_detached < -float(clip)).to(log_ratio.dtype), mask, eps=eps).detach()

    seq_token_count = mask.sum(dim=-1)
    seq_valid = seq_token_count > 0
    seq_mean_log_ratio = (log_ratio_detached * mask).sum(dim=-1) / seq_token_count.clamp_min(1)
    seq_ratio_second = torch.exp(2 * torch.clamp(seq_mean_log_ratio, min=-float(clip), max=float(clip)))
    if seq_valid.any():
        omega = seq_ratio_second.masked_select(seq_valid).mean().clamp_min(1).detach()
    else:
        omega = log_ratio.new_ones(()).detach()

    risk_log1p = torch.log1p((drift.detach().clamp_min(0) * omega).clamp_min(0)).detach()

    stats = {
        "casa/huber_k3_drift": drift.detach(),
        "casa/ratio_mean": ratio_mean,
        "casa/ratio_max": ratio_max,
        "casa/drift_clip_pos_rate": pos_clip_rate,
        "casa/drift_clip_neg_rate": neg_clip_rate,
        "casa/omega": omega,
        "casa/risk_log1p": risk_log1p,
    }
    return drift, stats
