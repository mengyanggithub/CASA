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
    normalizer=None,
):
    """Return Huberized K3 drift objective and detached diagnostic stats."""
    mask = response_mask.to(dtype=log_ratio.dtype, device=log_ratio.device)
    valid = response_mask.to(device=log_ratio.device).bool()
    potential = huberized_k3_potential(log_ratio, clip)
    drift_mean = masked_token_mean(potential, mask, eps=eps)
    if normalizer is None:
        drift = drift_mean
    else:
        normalizer_tensor = torch.as_tensor(normalizer, dtype=log_ratio.dtype, device=log_ratio.device)
        drift = (potential * mask).sum() / normalizer_tensor.clamp_min(eps)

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

    risk_log1p = torch.log1p((drift_mean.detach().clamp_min(0) * omega).clamp_min(0)).detach()

    stats = {
        "casa/huber_k3_drift": drift_mean.detach(),
        "casa/ratio_mean": ratio_mean,
        "casa/ratio_max": ratio_max,
        "casa/drift_clip_pos_rate": pos_clip_rate,
        "casa/drift_clip_neg_rate": neg_clip_rate,
        "casa/omega": omega,
        "casa/risk_log1p": risk_log1p,
    }
    return drift, stats


def casa_strict_projection_coefficients(drift_pred_before, denominator_h, budget=0.0, denominator_eps=1e-12):
    """Strict half-space projection branch for CASA-minimal."""
    budget_tensor = torch.as_tensor(budget, dtype=drift_pred_before.dtype, device=drift_pred_before.device)
    eps_tensor = torch.as_tensor(denominator_eps, dtype=drift_pred_before.dtype, device=drift_pred_before.device)
    zero = drift_pred_before.new_zeros(())
    one = drift_pred_before.new_ones(())

    finite_inputs = (
        torch.isfinite(drift_pred_before) & torch.isfinite(denominator_h) & torch.isfinite(budget_tensor)
    )
    violation = finite_inputs & (drift_pred_before > budget_tensor)
    denominator_ok = finite_inputs & (denominator_h > eps_tensor)
    should_project = violation & denominator_ok

    alpha = torch.where(should_project, (drift_pred_before - budget_tensor) / denominator_h, zero)
    drift_pred_after = torch.where(finite_inputs, drift_pred_before - alpha * denominator_h, zero)
    denominator_skip_rate = torch.where((~finite_inputs) | (violation & (~denominator_ok)), one, zero)
    projection_rate = torch.where(should_project, one, zero)
    return {
        "alpha": alpha,
        "drift_pred_after": drift_pred_after,
        "denominator_skip_rate": denominator_skip_rate,
        "projection_rate": projection_rate,
        "finite_inputs": finite_inputs.to(dtype=drift_pred_before.dtype),
    }


def project_parameter_delta_euclidean(
    params,
    old_params,
    drift_grads,
    budget=0.0,
    denominator_eps=1e-12,
    enabled=True,
    all_reduce_fn=None,
    eps=1e-12,
):
    """Project post-optimizer parameter deltas with Euclidean CASA-minimal geometry."""
    if not params:
        like = torch.tensor(0.0, dtype=torch.float32)
    else:
        like = params[0].detach().new_zeros((), dtype=torch.float32)

    dot = like.clone()
    denominator_h = like.clone()
    update_sq = like.clone()
    drift_sq = like.clone()

    # Self-check: drift grads being all-None (with non-empty params) is the fingerprint of a
    # severed gradient supply (e.g. autograd.grad on sharded mixed-precision FSDP params). Surface
    # it explicitly so a silent no-op shows up in the logs instead of masquerading as baseline.
    drift_grads_all_none = bool(params) and all(grad is None for grad in drift_grads)

    for param, old_param, drift_grad in zip(params, old_params, drift_grads):
        delta = (param.detach() - old_param.detach()).float()
        update_sq = update_sq + delta.pow(2).sum().to(dtype=dot.dtype)
        if drift_grad is None:
            continue
        drift = drift_grad.detach().to(device=param.device).float()
        dot = dot + (drift * delta).sum().to(dtype=dot.dtype)
        denominator_h = denominator_h + drift.pow(2).sum().to(dtype=dot.dtype)
        drift_sq = drift_sq + drift.pow(2).sum().to(dtype=dot.dtype)

    if all_reduce_fn is not None:
        dot = all_reduce_fn(dot)
        denominator_h = all_reduce_fn(denominator_h)
        update_sq = all_reduce_fn(update_sq)
        drift_sq = all_reduce_fn(drift_sq)

    if not enabled:
        zero = dot.new_zeros(())
        return {
            "casa/drift_pred_before": zero.item(),
            "casa/drift_pred_after": zero.item(),
            "casa/projection_alpha": zero.item(),
            "casa/projection_rate": zero.item(),
            "casa/projection_strength": zero.item(),
            "casa/update_norm": zero.item(),
            "casa/drift_norm": zero.item(),
            "casa/alignment": zero.item(),
            "casa/denominator_H": zero.item(),
            "casa/denominator_skip_rate": zero.item(),
            "casa/drift_grads_all_none": 1.0 if drift_grads_all_none else 0.0,
        }

    coeffs = casa_strict_projection_coefficients(
        drift_pred_before=dot,
        denominator_h=denominator_h,
        budget=budget,
        denominator_eps=denominator_eps,
    )
    finite = coeffs["finite_inputs"] > 0
    safe_dot = torch.where(finite, dot, dot.new_zeros(()))
    safe_h = torch.where(finite, denominator_h.clamp_min(0), denominator_h.new_zeros(()))
    safe_update_sq = torch.where(torch.isfinite(update_sq), update_sq.clamp_min(0), update_sq.new_zeros(()))
    safe_drift_sq = torch.where(torch.isfinite(drift_sq), drift_sq.clamp_min(0), drift_sq.new_zeros(()))

    alpha = coeffs["alpha"]
    if bool((coeffs["projection_rate"] > 0).detach().item()):
        for param, old_param, drift_grad in zip(params, old_params, drift_grads):
            if drift_grad is None:
                continue
            alpha_param = alpha.to(device=param.device, dtype=torch.float32)
            old_float = old_param.detach().to(device=param.device, dtype=torch.float32)
            delta = param.detach().to(dtype=torch.float32) - old_float
            projected_delta = delta - alpha_param * drift_grad.detach().to(device=param.device, dtype=torch.float32)
            with torch.no_grad():
                param.copy_((old_float + projected_delta).to(dtype=param.dtype))

    update_norm = safe_update_sq.sqrt()
    drift_norm = safe_drift_sq.sqrt()
    denom = update_norm * drift_norm + torch.as_tensor(eps, dtype=dot.dtype, device=dot.device)
    alignment = safe_dot / denom
    projection_strength = alpha.abs() * safe_h.sqrt() / (update_norm + torch.as_tensor(eps, dtype=dot.dtype, device=dot.device))
    projection_strength = torch.where(torch.isfinite(projection_strength), projection_strength, dot.new_zeros(()))
    alignment = torch.where(torch.isfinite(alignment), alignment, dot.new_zeros(()))

    return {
        "casa/drift_pred_before": safe_dot.detach().item(),
        "casa/drift_pred_after": coeffs["drift_pred_after"].detach().item(),
        "casa/projection_alpha": alpha.detach().item(),
        "casa/projection_rate": coeffs["projection_rate"].detach().item(),
        "casa/projection_strength": projection_strength.detach().item(),
        "casa/update_norm": update_norm.detach().item(),
        "casa/drift_norm": drift_norm.detach().item(),
        "casa/alignment": alignment.detach().item(),
        "casa/denominator_H": safe_h.detach().item(),
        "casa/denominator_skip_rate": coeffs["denominator_skip_rate"].detach().item(),
        "casa/drift_grads_all_none": 1.0 if drift_grads_all_none else 0.0,
    }
