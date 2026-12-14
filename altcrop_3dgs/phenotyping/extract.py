"""Explicit hybrid point-cloud extraction & denoising from trained 3DGS/2DGS models."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree
import torch
import torch.nn.functional as F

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


def voxel_downsample_xyz_rgb(
    xyz: np.ndarray,
    rgb: np.ndarray,
    voxel_size_m: float = 0.003,
) -> Tuple[np.ndarray, np.ndarray]:
    """Centroid-average point cloud within cubic voxels of edge `voxel_size_m`."""
    if len(xyz) == 0 or voxel_size_m <= 0.0:
        return xyz, rgb
    keys = np.ascontiguousarray(np.floor(xyz.astype(np.float64) / float(voxel_size_m)).astype(np.int64))
    key_view = keys.view(np.dtype((np.void, keys.dtype.itemsize * 3))).ravel()
    _, inv, counts = np.unique(key_view, return_inverse=True, return_counts=True)
    m = len(counts)
    out_xyz = np.zeros((m, 3), dtype=np.float64)
    out_rgb = np.zeros((m, 3), dtype=np.float64)
    np.add.at(out_xyz, inv, xyz.astype(np.float64))
    np.add.at(out_rgb, inv, rgb.astype(np.float64))
    out_xyz /= counts[:, None]
    out_rgb /= counts[:, None]
    return out_xyz.astype(np.float32), np.clip(out_rgb, 0.0, 1.0).astype(np.float32)


@torch.no_grad()
def extract_fused_surface_point_cloud(
    depths: Sequence[torch.Tensor],
    alphas: Sequence[torch.Tensor],
    rgbs: Sequence[torch.Tensor],
    Ks: Sequence[torch.Tensor],
    w2cs: Sequence[torch.Tensor],
    c2ws: Sequence[torch.Tensor],
    scene_origin: np.ndarray,
    scene_scale: float,
    alpha_thresh: float = 0.65,
    rel_depth_tol: float = 0.03,
    min_consistent_views: int = 2,
    max_points_per_view: int = 12_000,
    voxel_size_m: float = 0.003,
    sor_neighbors: int = 20,
    sor_std_ratio: float = 1.8,
) -> Tuple[np.ndarray, np.ndarray]:
    """PGSR-style multi-view depth-fusion surface point cloud extraction.

    Unprojects opaque rendered depth pixels into normalized 3D coordinates and keeps only
    points whose reprojected depth agrees with at least `min_consistent_views` nearby views.
    """
    n_views = len(depths)
    if n_views == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.float32)

    centers = np.stack([c2w[:3, 3].detach().cpu().numpy() for c2w in c2ws], axis=0).astype(np.float64)
    forwards = np.stack([c2w[:3, 2].detach().cpu().numpy() for c2w in c2ws], axis=0).astype(np.float64)
    forwards = forwards / np.linalg.norm(forwards, axis=1, keepdims=True).clip(min=1e-8)
    dists = np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=-1)
    cos_sim = np.clip(forwards @ forwards.T, -1.0, 1.0)
    score = dists + np.where(cos_sim > 0.1, (1.0 - cos_sim) * 2.0, 1e6)
    k = min(4, max(0, n_views - 1))

    all_pts_norm, all_rgbs, all_cnts = [], [], []
    for i in range(n_views):
        d_i = depths[i]
        a_i = alphas[i]
        rgb_i = rgbs[i]
        K_i = Ks[i]
        c2w_i = c2ws[i]
        valid = (a_i >= float(alpha_thresh)) & (d_i > 1e-4) & torch.isfinite(d_i)
        ys, xs = torch.where(valid)
        if len(xs) < 16:
            continue
        if len(xs) > int(max_points_per_view):
            pick = torch.linspace(0, len(xs) - 1, int(max_points_per_view), dtype=torch.long, device=d_i.device)
            ys, xs = ys[pick], xs[pick]

        d_s = d_i[ys, xs]
        rgb_s = rgb_i[ys, xs]
        fx_i, fy_i = K_i[0, 0], K_i[1, 1]
        cx_i, cy_i = K_i[0, 2], K_i[1, 2]
        p_cam = torch.stack([(xs.float() - cx_i) * d_s / fx_i, (ys.float() - cy_i) * d_s / fy_i, d_s], dim=-1)
        p_world = (c2w_i[:3, :3] @ p_cam.T + c2w_i[:3, 3:4]).T  # (S, 3)

        cons_cnt = torch.zeros(len(p_world), dtype=torch.int32, device=d_i.device)
        if k > 0:
            order = np.argsort(score[i])
            neighs = [int(j) for j in order if j != i][:k]
            for j in neighs:
                dj = depths[j]
                aj = alphas[j]
                Kj = Ks[j]
                w2cj = w2cs[j]
                hj, wj = dj.shape[:2]
                p_cam_j = (w2cj[:3, :3] @ p_world.T + w2cj[:3, 3:4]).T
                z_j = p_cam_j[:, 2]
                u_j = Kj[0, 0] * p_cam_j[:, 0] / z_j.clamp_min(1e-4) + Kj[0, 2]
                v_j = Kj[1, 1] * p_cam_j[:, 1] / z_j.clamp_min(1e-4) + Kj[1, 2]
                un = 2.0 * u_j / max(wj - 1, 1) - 1.0
                vn = 2.0 * v_j / max(hj - 1, 1) - 1.0
                in_bounds = (z_j > 1e-4) & (un >= -1.0) & (un <= 1.0) & (vn >= -1.0) & (vn <= 1.0)
                if not in_bounds.any():
                    continue
                grid = torch.stack([un, vn], dim=-1).view(1, 1, -1, 2)
                d_j_samp = F.grid_sample(dj.view(1, 1, hj, wj), grid, mode="bilinear", padding_mode="zeros", align_corners=True).view(-1)
                a_j_samp = F.grid_sample(aj.view(1, 1, hj, wj), grid, mode="bilinear", padding_mode="zeros", align_corners=True).view(-1)
                rel_err = (z_j - d_j_samp).abs() / z_j.clamp_min(1e-4)
                ok = in_bounds & (a_j_samp > 0.5) & (d_j_samp > 1e-4) & (rel_err <= float(rel_depth_tol))
                cons_cnt += ok.to(torch.int32)

        all_pts_norm.append(p_world.detach().cpu().numpy())
        all_rgbs.append(rgb_s.detach().cpu().numpy())
        all_cnts.append(cons_cnt.detach().cpu().numpy())

    if not all_pts_norm:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.float32)

    pts_norm = np.concatenate(all_pts_norm, axis=0)
    rgbs_all = np.concatenate(all_rgbs, axis=0)
    cnts_all = np.concatenate(all_cnts, axis=0)

    req = min(int(min_consistent_views), max(1, k)) if k > 0 else 0
    keep = cnts_all >= req
    if int(keep.sum()) < 100 and k > 0:
        keep = cnts_all >= 1
    if not keep.any():
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.float32)

    pts_world = (pts_norm[keep].astype(np.float64) * float(scene_scale) + np.asarray(scene_origin, dtype=np.float64)).astype(np.float32)
    rgb_world = np.clip(rgbs_all[keep], 0.0, 1.0).astype(np.float32)
    if voxel_size_m > 0.0:
        pts_world, rgb_world = voxel_downsample_xyz_rgb(pts_world, rgb_world, voxel_size_m=voxel_size_m)
    if sor_neighbors > 0 and len(pts_world) > sor_neighbors + 10:
        pts_world, rgb_world = statistical_outlier_removal(pts_world, rgb_world, nb_neighbors=sor_neighbors, std_ratio=sor_std_ratio)
    return pts_world, rgb_world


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
