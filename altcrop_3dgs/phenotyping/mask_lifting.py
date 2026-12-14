"""Wheat3DGS-style 2D-to-3D multi-view mask back-projection for crop foreground & organ lifting."""

from __future__ import annotations

from typing import Dict, Optional, Sequence
import numpy as np


def compute_exg_vegetation_mask(
    rgb_np: np.ndarray,
    exg_thresh: float = 0.08,
    min_green: float = 0.12,
) -> np.ndarray:
    """Compute Excess Green Index (ExG = 2G - R - B) binary vegetation mask in float32 [0, 1]."""
    rgb = np.asarray(rgb_np, dtype=np.float32)
    if rgb.size == 0:
        return np.zeros(rgb.shape[:2], dtype=np.float32)
    if rgb.max() > 1.5:
        rgb = rgb / 255.0
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    exg = 2.0 * g - r - b
    mask = (exg > float(exg_thresh)) & (g > float(min_green)) & (g > r) & (g > b)
    return mask.astype(np.float32)


def lift_2d_masks_to_3d(
    xyz_world: np.ndarray,
    masks: Sequence[np.ndarray],
    Ks: Sequence[np.ndarray],
    w2cs: Sequence[np.ndarray],
    scene_origin: np.ndarray,
    scene_scale: float,
    rendered_depths: Optional[Sequence[Optional[np.ndarray]]] = None,
    depth_tol_frac: float = 0.06,
    min_votes: int = 2,
    fg_thresh: float = 0.5,
    multiclass: bool = False,
) -> Dict[str, np.ndarray]:
    """Back-project 2D foreground or organ masks onto 3D metric points via occlusion-gated multi-view voting."""
    n = len(xyz_world)
    if n == 0 or len(masks) == 0:
        return {
            "fg_prob": np.zeros(n, dtype=np.float32),
            "vis_votes": np.zeros(n, dtype=np.int32),
            "fg_mask": np.zeros(n, dtype=bool),
            "semantic_label": np.zeros(n, dtype=np.int32),
        }

    xyz_norm = (xyz_world.astype(np.float64) - np.asarray(scene_origin, dtype=np.float64)) / max(float(scene_scale), 1e-8)
    vis_votes = np.zeros(n, dtype=np.int32)
    fg_sum = np.zeros(n, dtype=np.float32)
    class_counts: Dict[int, np.ndarray] = {}

    for i, (m_raw, K_raw, w2c_raw) in enumerate(zip(masks, Ks, w2cs)):
        if m_raw is None:
            continue
        m_arr = np.asarray(m_raw)
        if m_arr.ndim == 3:
            m_arr = m_arr[..., 0]
        h, w = m_arr.shape[:2]
        K = np.asarray(K_raw, dtype=np.float64)
        w2c = np.asarray(w2c_raw, dtype=np.float64)

        p_cam = (w2c[:3, :3] @ xyz_norm.T + w2c[:3, 3:4]).T
        z = p_cam[:, 2]
        z_safe = np.maximum(z, 1e-6)
        u = np.round(K[0, 0] * p_cam[:, 0] / z_safe + K[0, 2]).astype(np.int64)
        v = np.round(K[1, 1] * p_cam[:, 1] / z_safe + K[1, 2]).astype(np.int64)

        in_view = (z > 1e-4) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        idx = np.flatnonzero(in_view)
        if len(idx) == 0:
            continue

        if rendered_depths is not None and i < len(rendered_depths) and rendered_depths[i] is not None:
            d_map = np.asarray(rendered_depths[i], dtype=np.float64)
            d_pix = d_map[v[idx], u[idx]]
            unoccluded = (d_pix <= 1e-4) | (z[idx] <= d_pix * (1.0 + float(depth_tol_frac)))
            idx = idx[unoccluded]
            if len(idx) == 0:
                continue

        vis_votes[idx] += 1
        vals = m_arr[v[idx], u[idx]]
        if multiclass:
            vals_int = vals.astype(np.int32)
            fg_sum[idx] += (vals_int > 0).astype(np.float32)
            for cls_id in np.unique(vals_int):
                cid = int(cls_id)
                if cid <= 0:
                    continue
                if cid not in class_counts:
                    class_counts[cid] = np.zeros(n, dtype=np.int32)
                class_counts[cid][idx] += (vals_int == cid).astype(np.int32)
        else:
            vals_f = vals.astype(np.float32)
            if vals_f.max() > 1.5:
                vals_f = vals_f / 255.0
            fg_sum[idx] += (vals_f > 0.5).astype(np.float32)

    fg_prob = np.where(vis_votes > 0, fg_sum / np.maximum(vis_votes, 1), 0.0).astype(np.float32)
    req_votes = min(int(min_votes), max(1, len(masks)))
    fg_mask = (vis_votes >= req_votes) & (fg_prob >= float(fg_thresh))

    if multiclass and class_counts:
        cids = sorted(class_counts.keys())
        stack = np.stack([class_counts[c] for c in cids], axis=-1)
        best = np.argmax(stack, axis=-1)
        semantic_label = np.where(fg_mask, np.asarray(cids, dtype=np.int32)[best], 0).astype(np.int32)
    else:
        semantic_label = fg_mask.astype(np.int32)

    return {
        "fg_prob": fg_prob,
        "vis_votes": vis_votes,
        "fg_mask": fg_mask,
        "semantic_label": semantic_label,
    }
