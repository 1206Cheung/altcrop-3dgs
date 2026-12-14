"""Optical-importance Gaussian pruning & canopy floater removal.

Adapted from our Wiener-ADC one-shot optical-importance compression strategy:
- Tracks multi-view visibility & effective opacity contribution of every Gaussian.
- Removes low-contribution floating Gaussians trapped inside occluded crop canopies.
- Compresses Gaussian count so inference latency stays comfortably below the 200 ms KPI.
"""

from __future__ import annotations

from typing import Dict, Tuple
import torch
import torch.nn.functional as F


@torch.no_grad()
def compute_optical_importance(
    opacities_logit: torch.Tensor,
    log_scales: torch.Tensor,
    accum_vis_weight: torch.Tensor,
    vis_count: torch.Tensor,
    accum_grad_contrib: torch.Tensor | None = None,
    max_abs_scale: float | None = None,
) -> torch.Tensor:
    """Compute per-Gaussian optical importance combining visibility, opacity, gradient contribution & scale cap."""
    alpha = torch.sigmoid(opacities_logit.squeeze(-1))
    scales = torch.exp(log_scales)
    # Geometric mean radius^2 approximates surface area contribution
    area = scales.prod(dim=-1).clamp_min(1e-12).pow(2.0 / 3.0)
    mean_vis = accum_vis_weight / vis_count.clamp_min(1.0)
    # Multi-view support bonus penalizes single-view floaters (vis_count <= 2)
    view_support = vis_count.clamp(max=6.0) / 6.0
    imp = alpha * mean_vis * view_support * area.clamp_max(1.0)

    # TrimGS-style photometric gradient contribution weighting
    if accum_grad_contrib is not None:
        mean_g = accum_grad_contrib / vis_count.clamp_min(1.0)
        pos = mean_g[mean_g > 0]
        med = pos.median().clamp_min(1e-6) if len(pos) > 0 else torch.tensor(1.0, device=imp.device)
        grad_factor = 0.25 + (mean_g / med).clamp_max(3.75)
        imp = imp * grad_factor

    # Penalize oversized blobby Gaussians spanning across thin leaf gaps
    if max_abs_scale is not None:
        s_max = scales.max(dim=-1).values
        imp = imp / (1.0 + 4.0 * F.relu(s_max / float(max_abs_scale) - 1.0))

    return imp


@torch.no_grad()
def prune_low_importance_gaussians(
    params: Dict[str, torch.nn.Parameter],
    optimizers: Dict[str, torch.optim.Optimizer],
    importance: torch.Tensor,
    prune_ratio: float = 0.15,
    min_vis_views: int = 2,
    vis_count: torch.Tensor | None = None,
    strategy_state: Dict | None = None,
    extra_prune_mask: torch.Tensor | None = None,
) -> Tuple[int, int]:
    """One-shot prune bottom `prune_ratio` optical-importance Gaussians, free-space floaters & under-observed splats.

    Updates `params`, Adam optimizer states, and optional `strategy_state` tensors in-place.
    Returns (num_removed, num_remaining).
    """
    n = importance.shape[0]
    keep_mask = torch.ones(n, dtype=torch.bool, device=importance.device)

    if vis_count is not None and min_vis_views > 0:
        keep_mask &= (vis_count >= min_vis_views)

    if extra_prune_mask is not None:
        keep_mask &= ~extra_prune_mask.to(keep_mask.device)

    if prune_ratio > 0.0 and keep_mask.sum() > 1000:
        thresh = torch.quantile(importance[keep_mask], min(max(prune_ratio, 0.0), 0.6))
        keep_mask &= (importance > thresh)

    # Safety floor: never drop below 1000 Gaussians
    if keep_mask.sum() < 1000:
        topk = torch.topk(importance, k=min(1000, n)).indices
        keep_mask = torch.zeros(n, dtype=torch.bool, device=importance.device)
        keep_mask[topk] = True

    n_keep = int(keep_mask.sum().item())
    n_removed = n - n_keep
    if n_removed == 0:
        return 0, n

    for name, param in list(params.items()):
        new_p = torch.nn.Parameter(param.data[keep_mask].clone().detach().requires_grad_(True))
        params[name] = new_p
        opt = optimizers.get(name)
        if opt is not None:
            old_state = opt.state.get(param, {})
            new_state = {}
            for k, v in old_state.items():
                if isinstance(v, torch.Tensor) and v.shape[:1] == (n,):
                    new_state[k] = v[keep_mask].clone()
                else:
                    new_state[k] = v
            del opt.state[param]
            opt.param_groups[0]["params"] = [new_p]
            opt.state[new_p] = new_state

    if strategy_state is not None:
        for k, v in list(strategy_state.items()):
            if isinstance(v, torch.Tensor) and v.ndim >= 1 and v.shape[0] == n:
                strategy_state[k] = v[keep_mask].clone()

    return n_removed, n_keep
