"""Explicit hybrid point-cloud extraction & denoising from trained 3DGS/2DGS models."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
from scipy.spatial import cKDTree
import torch

try:
    from plyfile import PlyData, PlyElement
except ImportError:
    PlyData = None
    PlyElement = None


def statistical_outlier_removal(
    xyz: np.ndarray,
    rgb: np.ndarray,
    nb_neighbors: int = 20,
    std_ratio: float = 2.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Remove stray canopy floater points using kNN mean-distance statistical outlier removal."""
    if len(xyz) <= nb_neighbors + 1:
        return xyz, rgb
    tree = cKDTree(xyz)
    dists, _ = tree.query(xyz, k=nb_neighbors + 1, workers=-1)
    mean_d = dists[:, 1:].mean(axis=1)
    mu = float(mean_d.mean())
    sigma = float(mean_d.std())
    keep = mean_d <= (mu + std_ratio * sigma)
    return xyz[keep], rgb[keep]


@torch.no_grad()
def extract_metric_point_cloud(
    means_norm: torch.Tensor,
    opacities_logit: torch.Tensor,
    log_scales: torch.Tensor,
    sh0: torch.Tensor,
    scene_origin: np.ndarray,
    scene_scale: float,
    min_opacity: float = 0.25,
    max_scale_quantile: float = 0.98,
    sor_neighbors: int = 20,
    sor_std_ratio: float = 2.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Filter Gaussians into a clean explicit metric-scale 3D point cloud (in original scene units)."""
    alpha = torch.sigmoid(opacities_logit.squeeze(-1))
    scales = torch.exp(log_scales).max(dim=-1).values
    keep = alpha >= min_opacity

    if keep.sum() > 100 and 0.0 < max_scale_quantile < 1.0:
        s_thresh = torch.quantile(scales[keep], max_scale_quantile)
        keep &= (scales <= s_thresh)

    xyz_norm = means_norm[keep].detach().cpu().numpy().astype(np.float64)
    # SH DC to RGB: rgb = clamp(0.28209479 * sh0 + 0.5, 0, 1)
    C0 = 0.28209479177387814
    dc = sh0[keep].detach().cpu().numpy().reshape(-1, 3)
    rgb = np.clip(dc * C0 + 0.5, 0.0, 1.0).astype(np.float32)

    xyz_world = (xyz_norm * float(scene_scale) + np.asarray(scene_origin, dtype=np.float64)).astype(np.float32)
    if sor_neighbors > 0 and len(xyz_world) > sor_neighbors + 10:
        xyz_world, rgb = statistical_outlier_removal(xyz_world, rgb, nb_neighbors=sor_neighbors, std_ratio=sor_std_ratio)
    return xyz_world, rgb


def save_ply_xyz_rgb(path: str | Path, xyz: np.ndarray, rgb: np.ndarray) -> None:
    """Save XYZ (N,3) float32 + RGB (N,3) [0,1] to a binary PLY file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rgb_u8 = np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)
    verts = np.empty(
        len(xyz),
        dtype=[
            ("x", "f4"),
            ("y", "f4"),
            ("z", "f4"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
        ],
    )
    verts["x"], verts["y"], verts["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    verts["red"], verts["green"], verts["blue"] = rgb_u8[:, 0], rgb_u8[:, 1], rgb_u8[:, 2]
    if PlyData is not None and PlyElement is not None:
        PlyData([PlyElement.describe(verts, "vertex")], text=False).write(str(path))
    else:
        header = (
            "ply\n"
            "format binary_little_endian 1.0\n"
            f"element vertex {len(xyz)}\n"
            "property float x\n"
            "property float y\n"
            "property float z\n"
            "property uchar red\n"
            "property uchar green\n"
            "property uchar blue\n"
            "end_header\n"
        ).encode("ascii")
        with open(path, "wb") as f:
            f.write(header)
            verts.tofile(f)
