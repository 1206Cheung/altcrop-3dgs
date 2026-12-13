"""Multi-view depth reprojection consistency (PGSR / MVGSR style).

Enforces cross-view geometric coherence across overlapping crop leaves by unprojecting
rendered depth pixels from the current view into a nearby training view and gating
by photometric + relative depth similarity so true leaf occlusions are preserved.
"""

from __future__ import annotations

from typing import Dict, List, Sequence
import numpy as np
import torch
import torch.nn.functional as F


def build_neighbor_table(frames: Sequence, train_indices: Sequence[int], k_neighbors: int = 4) -> Dict[int, List[int]]:
    """Precompute top-k nearest neighbor training views using pose distance and ray alignment."""
    t_ids = list(train_indices)
    table: Dict[int, List[int]] = {}
    if len(t_ids) <= 1:
        for idx in t_ids:
            table[idx] = []
        return table

    centers = np.stack([frames[i].c2w[:3, 3] for i in t_ids], axis=0).astype(np.float64)
    # OpenCV +Z is forward viewing direction
    forwards = np.stack([frames[i].c2w[:3, 2] for i in t_ids], axis=0).astype(np.float64)
    forwards = forwards / np.linalg.norm(forwards, axis=1, keepdims=True).clip(min=1e-8)

    dists = np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=-1)
    cos_sim = np.clip(forwards @ forwards.T, -1.0, 1.0)
    # Prefer close cameras facing a similar direction; ignore cameras looking opposite (<0.2)
    score = dists + np.where(cos_sim > 0.2, (1.0 - cos_sim) * 2.0, 1e6)

    k = min(k_neighbors, len(t_ids) - 1)
    for row_i, idx in enumerate(t_ids):
        order = np.argsort(score[row_i])
        neigh = [t_ids[j] for j in order if t_ids[j] != idx][:k]
        table[idx] = neigh
    return table


def multiview_depth_consistency_loss(
    depth_i: torch.Tensor,
    alpha_i: torch.Tensor,
    gt_rgb_i: torch.Tensor,
    K_i: torch.Tensor,
    c2w_i: torch.Tensor,
    depth_j: torch.Tensor,
    alpha_j: torch.Tensor,
    gt_rgb_j: torch.Tensor,
    K_j: torch.Tensor,
    w2c_j: torch.Tensor,
    num_samples: int = 4096,
    photo_thresh: float = 0.15,
    rel_depth_thresh: float = 0.15,
) -> torch.Tensor:
    """Compute occlusion-gated cross-view relative L1 depth consistency loss."""
    h, w = depth_i.shape[:2]
    valid_i = (alpha_i.detach() > 0.5) & (depth_i.detach() > 1e-4)
    ys, xs = torch.where(valid_i)
    if len(xs) < 64:
        return torch.tensor(0.0, device=depth_i.device, dtype=torch.float32)

    if len(xs) > num_samples:
        pick = torch.randint(0, len(xs), (num_samples,), device=depth_i.device)
        ys, xs = ys[pick], xs[pick]

    d_i = depth_i[ys, xs]
    rgb_i = gt_rgb_i[ys, xs]

    fx_i, fy_i = K_i[0, 0], K_i[1, 1]
    cx_i, cy_i = K_i[0, 2], K_i[1, 2]
    x_cam = (xs.float() - cx_i) * d_i / fx_i
    y_cam = (ys.float() - cy_i) * d_i / fy_i
    p_cam_i = torch.stack([x_cam, y_cam, d_i], dim=-1)  # (S, 3)

    p_world = (c2w_i[:3, :3] @ p_cam_i.T + c2w_i[:3, 3:4]).T
    p_cam_j = (w2c_j[:3, :3] @ p_world.T + w2c_j[:3, 3:4]).T
    z_j = p_cam_j[:, 2]

    hj, wj = depth_j.shape[:2]
    fx_j, fy_j = K_j[0, 0], K_j[1, 1]
    cx_j, cy_j = K_j[0, 2], K_j[1, 2]
    u_j = fx_j * p_cam_j[:, 0] / z_j.clamp_min(1e-4) + cx_j
    v_j = fy_j * p_cam_j[:, 1] / z_j.clamp_min(1e-4) + cy_j

    un = 2.0 * u_j / max(wj - 1, 1) - 1.0
    vn = 2.0 * v_j / max(hj - 1, 1) - 1.0
    in_bounds = (z_j > 1e-4) & (un >= -1.0) & (un <= 1.0) & (vn >= -1.0) & (vn <= 1.0)
    if in_bounds.sum() < 16:
        return torch.tensor(0.0, device=depth_i.device, dtype=torch.float32)

    grid = torch.stack([un, vn], dim=-1).view(1, 1, -1, 2)
    d_j_samp = F.grid_sample(
        depth_j.detach().view(1, 1, hj, wj), grid, mode="bilinear", padding_mode="zeros", align_corners=True
    ).view(-1)
    a_j_samp = F.grid_sample(
        alpha_j.detach().view(1, 1, hj, wj), grid, mode="bilinear", padding_mode="zeros", align_corners=True
    ).view(-1)
    rgb_j_samp = (
        F.grid_sample(
            gt_rgb_j.permute(2, 0, 1).unsqueeze(0), grid, mode="bilinear", padding_mode="zeros", align_corners=True
        )
        .squeeze(0)
        .squeeze(1)
        .T
    )  # (S, 3)

    photo_err = (rgb_i - rgb_j_samp).abs().mean(dim=-1)
    rel_err = (z_j - d_j_samp).abs() / (z_j.detach() + 1e-4)
    gate = (
        in_bounds
        & (a_j_samp > 0.5)
        & (d_j_samp > 1e-4)
        & (photo_err < photo_thresh)
        & (rel_err.detach() < rel_depth_thresh)
    )
    if not gate.any():
        return torch.tensor(0.0, device=depth_i.device, dtype=torch.float32)
    return rel_err[gate].mean()
