"""Geometric regularization losses for multi-view crop 3DGS/2DGS reconstruction.

Key ideas adapted & upgraded from our prior closed-loop physics-geometry 3DGS work:
1. Scale- and resolution-invariant pinhole Monge surface normal smoothness (suppresses
   staircasing and depth jitter on broad/overlapping leaves while preserving sharp leaf edges).
2. Edge-aware log-depth smoothness (preserves occlusion discontinuities between overlapping leaves).
3. Occlusion-aware opacity binary entropy (drives semi-transparent canopy floaters to 0 or 1).
4. Scale anisotropy / needle regularization (prevents elongated spiky Gaussian artifacts on thin stems).
"""

from __future__ import annotations

import math
import torch
import torch.nn.functional as F


def _gaussian_window(window_size: int, sigma: float, channels: int, device: torch.device, dtype: torch.dtype):
    coords = torch.arange(window_size, device=device, dtype=dtype) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    g = g / g.sum()
    w2d = (g[:, None] @ g[None, :]).unsqueeze(0).unsqueeze(0)
    return w2d.expand(channels, 1, window_size, window_size).contiguous()


def ssim_loss(pred: torch.Tensor, target: torch.Tensor, window_size: int = 11) -> torch.Tensor:
    """Compute 1 - SSIM for images of shape (H, W, 3) or (B, C, H, W) in [0, 1]."""
    if pred.ndim == 3:
        pred = pred.permute(2, 0, 1).unsqueeze(0)
        target = target.permute(2, 0, 1).unsqueeze(0)
    c = pred.shape[1]
    window = _gaussian_window(window_size, 1.5, c, pred.device, pred.dtype)
    pad = window_size // 2
    mu1 = F.conv2d(pred, window, padding=pad, groups=c)
    mu2 = F.conv2d(target, window, padding=pad, groups=c)
    mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    sigma1_sq = F.conv2d(pred * pred, window, padding=pad, groups=c) - mu1_sq
    sigma2_sq = F.conv2d(target * target, window, padding=pad, groups=c) - mu2_sq
    sigma12 = F.conv2d(pred * target, window, padding=pad, groups=c) - mu1_mu2
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / ((mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2) + 1e-8)
    return 1.0 - ssim_map.mean()


def depth_to_monge_normals(depth: torch.Tensor, fx: float, fy: float, eps: float = 1e-6) -> torch.Tensor:
    """Compute pinhole Monge surface normals from expected depth map (H, W) -> (H-1, W-1, 3).

    Using pinhole projection X = (u - cx) * Z / fx, Y = (v - cy) * Z / fy:
        dP/du = (Z/fx, 0, dZ/du),  dP/dv = (0, Z/fy, dZ/dv)
        n = normalize( (-fx * dZ/du / Z, -fy * dZ/dv / Z, 1) )
    This formulation is invariant to global scene scale and image resolution!
    """
    z = depth.clamp_min(eps)
    dz_dx = z[:-1, 1:] - z[:-1, :-1]
    dz_dy = z[1:, :-1] - z[:-1, :-1]
    z_c = z[:-1, :-1]
    nx = -(fx * dz_dx) / z_c
    ny = -(fy * dz_dy) / z_c
    nz = torch.ones_like(z_c)
    normals = torch.stack([nx, ny, nz], dim=-1)
    return F.normalize(normals, dim=-1, eps=eps)


def monge_normal_consistency_loss(
    depth: torch.Tensor,
    rgb: torch.Tensor,
    fx: float,
    fy: float,
    alpha: torch.Tensor | None = None,
    edge_beta: float = 8.0,
) -> torch.Tensor:
    """Edge-aware Monge surface normal smoothness loss for thin overlapping foliage."""
    normals = depth_to_monge_normals(depth, fx=fx, fy=fy)  # (H-1, W-1, 3)
    rgb_c = rgb[:-1, :-1, :]  # (H-1, W-1, 3)

    # Horizontal & vertical normal cosine differences
    cos_x = (normals[:, :-1, :] * normals[:, 1:, :]).sum(dim=-1).clamp(-1.0, 1.0)
    cos_y = (normals[:-1, :, :] * normals[1:, :, :]).sum(dim=-1).clamp(-1.0, 1.0)

    # RGB edge weights suppress smoothing across leaf/stem occlusion boundaries
    gx = (rgb_c[:, :-1, :] - rgb_c[:, 1:, :]).abs().mean(dim=-1)
    gy = (rgb_c[:-1, :, :] - rgb_c[1:, :, :]).abs().mean(dim=-1)
    wx = torch.exp(-edge_beta * gx)
    wy = torch.exp(-edge_beta * gy)

    if alpha is not None:
        a = alpha[:-1, :-1].detach()
        wx = wx * (a[:, :-1] * a[:, 1:])
        wy = wy * (a[:-1, :] * a[1:, :])

    loss_x = ((1.0 - cos_x) * wx).sum() / (wx.sum() + 1e-6)
    loss_y = ((1.0 - cos_y) * wy).sum() / (wy.sum() + 1e-6)
    return 0.5 * (loss_x + loss_y)


def edge_aware_depth_smoothness_loss(
    depth: torch.Tensor,
    rgb: torch.Tensor,
    alpha: torch.Tensor | None = None,
    edge_beta: float = 10.0,
) -> torch.Tensor:
    """Edge-aware log-depth TV smoothness loss (scale-invariant)."""
    log_z = torch.log(depth.clamp_min(1e-4))
    dz_x = (log_z[:, :-1] - log_z[:, 1:]).abs()
    dz_y = (log_z[:-1, :] - log_z[1:, :]).abs()
    gx = (rgb[:, :-1, :] - rgb[:, 1:, :]).abs().mean(dim=-1)
    gy = (rgb[:-1, :, :] - rgb[1:, :, :]).abs().mean(dim=-1)
    wx = torch.exp(-edge_beta * gx)
    wy = torch.exp(-edge_beta * gy)

    if alpha is not None:
        a = alpha.detach()
        wx = wx * (a[:, :-1] * a[:, 1:])
        wy = wy * (a[:-1, :] * a[1:, :])

    return 0.5 * ((dz_x * wx).sum() / (wx.sum() + 1e-6) + (dz_y * wy).sum() / (wy.sum() + 1e-6))


def opacity_entropy_loss(opacities_prob: torch.Tensor) -> torch.Tensor:
    """Binary entropy loss pushing Gaussian opacities toward 0 (prunable floater) or 1 (solid foliage)."""
    p = opacities_prob.clamp(1e-5, 1.0 - 1e-5)
    return (-(p * torch.log(p) + (1.0 - p) * torch.log(1.0 - p))).mean()


def scale_anisotropy_loss(log_scales: torch.Tensor, max_ratio: float = 10.0) -> torch.Tensor:
    """Penalize overly stretched needle-like Gaussians that cause thin-stem & canopy artifacts."""
    scales = torch.exp(log_scales)
    s_max = scales.max(dim=-1).values
    s_min = scales.min(dim=-1).values.clamp_min(1e-6)
    ratio = s_max / s_min
    return F.relu(ratio - max_ratio).mean()


def botanical_flatness_loss(
    log_scales: torch.Tensor,
    min_scale_weight: float = 1.0,
    max_ratio: float = 16.0,
    max_abs_scale: float | None = None,
) -> torch.Tensor:
    """GaussianPlant/PGSR-inspired leaf-disk flattening + relaxed thin-stem spike & max-scale caps."""
    scales = torch.exp(log_scales)
    s_sorted, _ = torch.sort(scales, dim=-1)
    s_min = s_sorted[:, 0]
    s_mid = s_sorted[:, 1].clamp_min(1e-6)
    s_max = s_sorted[:, 2]
    flat_loss = (s_min / s_mid).mean()
    spike_loss = F.relu((s_max / s_mid) - max_ratio).mean()
    loss = min_scale_weight * flat_loss + 0.1 * spike_loss
    if max_abs_scale is not None:
        loss = loss + 0.2 * F.relu(s_max - float(max_abs_scale)).mean()
    return loss


def transient_robust_weights(
    pred_rgb: torch.Tensor,
    gt_rgb: torch.Tensor,
    quantile: float = 0.92,
    min_weight: float = 0.25,
) -> torch.Tensor:
    """MVGSR/WildGaussians-inspired robust per-pixel downweighting for outdoor wind/lighting transients."""
    err = (pred_rgb - gt_rgb).detach().abs().mean(dim=-1)
    thr = torch.quantile(err.reshape(-1), quantile).clamp_min(0.05)
    w = 1.0 / (1.0 + (F.relu(err - thr) / thr).pow(2))
    return w.clamp(min=float(min_weight), max=1.0)
