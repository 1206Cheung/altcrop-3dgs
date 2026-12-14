"""Dynamic implicit TSDF narrow-band self-constraint (GSPrior CVPR'26 style explicit-implicit hybrid).

Maintains a lightweight dense TSDF volume fused periodically from rendered expected depths,
constraining active Gaussians into a shrinking narrow band around the zero-level surface
and suppressing canopy floaters.
"""

from __future__ import annotations

from typing import List, Tuple
import numpy as np
import torch
import torch.nn.functional as F


class DynamicTSDFBand:
    """GPU-friendly dynamic TSDF voxel grid in normalized scene coordinates."""

    def __init__(self, resolution: int = 128, trunc_voxels: float = 4.0, device: torch.device | str = "cuda"):
        self.resolution = int(resolution)
        self.trunc_voxels = float(trunc_voxels)
        self.device = torch.device(device)
        self.initialized = False
        self.bbox_min = torch.zeros(3, dtype=torch.float32, device=self.device)
        self.bbox_max = torch.ones(3, dtype=torch.float32, device=self.device)
        self.voxel_size = 1.0 / self.resolution
        self.trunc_dist = self.trunc_voxels * self.voxel_size
        self.tsdf = torch.ones((self.resolution, self.resolution, self.resolution), dtype=torch.float32, device=self.device)
        self.weights = torch.zeros((self.resolution, self.resolution, self.resolution), dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def update_from_views(
        self,
        depth_list: List[torch.Tensor],
        alpha_list: List[torch.Tensor],
        K_list: List[torch.Tensor],
        w2c_list: List[torch.Tensor],
        means_norm: torch.Tensor,
        chunk_size: int = 65_536,
        use_camera_roi: bool = False,
        roi_crop_frac: float = 0.65,
        margin_frac: float = 0.15,
    ) -> None:
        """Fuse multi-view rendered expected depth maps into a fresh TSDF volume."""
        if len(depth_list) == 0 or len(means_norm) < 16:
            return

        # Fit bounding box: either camera-focus ROI (high-res on plant canopy) or 2%-98% Gaussian quantiles
        m_lo = torch.quantile(means_norm.detach(), 0.01, dim=0)
        m_hi = torch.quantile(means_norm.detach(), 0.99, dim=0)
        roi_pts_list = []
        if use_camera_roi:
            margin_xy = 0.5 * (1.0 - float(roi_crop_frac))
            for depth, alpha, K, w2c in zip(depth_list, alpha_list, K_list, w2c_list):
                h, w = depth.shape[:2]
                u0, u1 = max(0, int(w * margin_xy)), min(w, int(w * (1.0 - margin_xy)))
                v0, v1 = max(0, int(h * margin_xy)), min(h, int(h * (1.0 - margin_xy)))
                if u1 <= u0 or v1 <= v0:
                    continue
                sub_valid = (
                    (alpha[v0:v1, u0:u1] > 0.5)
                    & (depth[v0:v1, u0:u1] > 1e-4)
                    & torch.isfinite(depth[v0:v1, u0:u1])
                )
                ys, xs = torch.where(sub_valid)
                if len(xs) < 16:
                    continue
                ys = ys + v0
                xs = xs + u0
                if len(xs) > 2048:
                    pick = torch.linspace(0, len(xs) - 1, 2048, dtype=torch.long, device=depth.device)
                    ys, xs = ys[pick], xs[pick]
                d = depth[ys, xs]
                fx, fy = float(K[0, 0]), float(K[1, 1])
                cx, cy = float(K[0, 2]), float(K[1, 2])
                p_cam = torch.stack([(xs.float() - cx) * d / fx, (ys.float() - cy) * d / fy, d], dim=-1)
                try:
                    c2w = torch.linalg.inv(w2c.float())
                except RuntimeError:
                    continue
                p_world = (c2w[:3, :3] @ p_cam.T + c2w[:3, 3:4]).T
                roi_pts_list.append(p_world)

        used_roi = False
        if roi_pts_list:
            pts_roi = torch.cat(roi_pts_list, dim=0)
            if len(pts_roi) >= 128:
                r_lo = torch.maximum(torch.quantile(pts_roi, 0.05, dim=0), m_lo)
                r_hi = torch.minimum(torch.quantile(pts_roi, 0.95, dim=0), m_hi)
                if (r_hi - r_lo > 0.05).all():
                    q_lo, q_hi = r_lo, r_hi
                    pad = float(margin_frac)
                    used_roi = True

        if not used_roi:
            q_lo = torch.quantile(means_norm.detach(), 0.02, dim=0)
            q_hi = torch.quantile(means_norm.detach(), 0.98, dim=0)
            pad = 0.10

        extent = (q_hi - q_lo).clamp_min(0.1)
        self.bbox_min = (q_lo - pad * extent).to(self.device)
        self.bbox_max = (q_hi + pad * extent).to(self.device)
        self.voxel_size = float(((self.bbox_max - self.bbox_min).max() / max(self.resolution - 1, 1)).item())
        self.trunc_dist = max(self.trunc_voxels * self.voxel_size, 1e-4)

        r = self.resolution
        ax_x = torch.linspace(self.bbox_min[0], self.bbox_max[0], r, device=self.device)
        ax_y = torch.linspace(self.bbox_min[1], self.bbox_max[1], r, device=self.device)
        ax_z = torch.linspace(self.bbox_min[2], self.bbox_max[2], r, device=self.device)
        gz, gy, gx = torch.meshgrid(ax_z, ax_y, ax_x, indexing="ij")
        voxels = torch.stack([gx, gy, gz], dim=-1).reshape(-1, 3)  # (R^3, 3)

        n_vox = voxels.shape[0]
        tsdf_sum = torch.zeros(n_vox, dtype=torch.float32, device=self.device)
        w_sum = torch.zeros(n_vox, dtype=torch.float32, device=self.device)

        for depth, alpha, K, w2c in zip(depth_list, alpha_list, K_list, w2c_list):
            h, w = depth.shape[:2]
            d_img = depth.view(1, 1, h, w)
            a_img = alpha.view(1, 1, h, w)
            fx, fy = float(K[0, 0]), float(K[1, 1])
            cx, cy = float(K[0, 2]), float(K[1, 2])
            rot = w2c[:3, :3]
            tvec = w2c[:3, 3:4]

            for s in range(0, n_vox, chunk_size):
                e = min(s + chunk_size, n_vox)
                pts = voxels[s:e]
                p_cam = (rot @ pts.T + tvec).T
                z = p_cam[:, 2]
                in_front = z > 1e-4
                u = fx * p_cam[:, 0] / z.clamp_min(1e-4) + cx
                v = fy * p_cam[:, 1] / z.clamp_min(1e-4) + cy
                un = 2.0 * u / max(w - 1, 1) - 1.0
                vn = 2.0 * v / max(h - 1, 1) - 1.0
                in_img = in_front & (un >= -1.0) & (un <= 1.0) & (vn >= -1.0) & (vn <= 1.0)
                if not in_img.any():
                    continue

                grid = torch.stack([un, vn], dim=-1).view(1, 1, -1, 2)
                d_s = F.grid_sample(d_img, grid, mode="bilinear", padding_mode="zeros", align_corners=True).view(-1)
                a_s = F.grid_sample(a_img, grid, mode="bilinear", padding_mode="zeros", align_corners=True).view(-1)
                sd = d_s - z
                valid = in_img & (a_s > 0.5) & (d_s > 1e-4) & (sd > -self.trunc_dist)
                if valid.any():
                    sdf_val = (sd[valid] / self.trunc_dist).clamp(-1.0, 1.0)
                    tsdf_sum[s:e][valid] += sdf_val
                    w_sum[s:e][valid] += 1.0

        tsdf_flat = torch.where(w_sum > 0, tsdf_sum / w_sum.clamp_min(1.0), torch.ones_like(tsdf_sum))
        self.tsdf = tsdf_flat.view(r, r, r)
        self.weights = w_sum.view(r, r, r)
        self.initialized = bool((w_sum > 0).any().item())

    def query_sdf_and_weight(self, pts_norm: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Differentiably query signed distance (in normalized scene units) and observation weight."""
        n = pts_norm.shape[0]
        if not self.initialized or n == 0:
            return (
                torch.zeros(n, dtype=torch.float32, device=pts_norm.device),
                torch.zeros(n, dtype=torch.float32, device=pts_norm.device),
            )
        span = (self.bbox_max - self.bbox_min).clamp_min(1e-6)
        grid_xyz = 2.0 * (pts_norm - self.bbox_min) / span - 1.0
        grid = grid_xyz.view(1, 1, 1, n, 3)
        r = self.resolution
        sdf_n = F.grid_sample(
            self.tsdf.view(1, 1, r, r, r), grid, mode="bilinear", padding_mode="border", align_corners=True
        ).view(n)
        w_val = F.grid_sample(
            self.weights.view(1, 1, r, r, r), grid, mode="bilinear", padding_mode="zeros", align_corners=True
        ).view(n)
        return sdf_n * self.trunc_dist, w_val

    def band_loss(
        self,
        means_norm: torch.Tensor,
        opacities_prob: torch.Tensor,
        band_width_voxels: float = 2.5,
        freespace_weight: float = 2.0,
    ) -> torch.Tensor:
        """Pull opaque Gaussians into a narrow spatial band around the fused implicit TSDF surface."""
        if not self.initialized or len(means_norm) == 0:
            return torch.tensor(0.0, device=means_norm.device, dtype=torch.float32)
        sdf_val, w_val = self.query_sdf_and_weight(means_norm)
        in_box = torch.all((means_norm >= self.bbox_min) & (means_norm <= self.bbox_max), dim=-1)
        observed = in_box & (w_val > 1.0)
        if not observed.any():
            return torch.tensor(0.0, device=means_norm.device, dtype=torch.float32)
        tau = float(band_width_voxels) * self.voxel_size
        sd_obs = sdf_val[observed]
        # Asymmetric penalty: air floaters in front of observed surface (sd > +tau) get penalized harder
        excess = float(freespace_weight) * F.relu(sd_obs - tau) + F.relu(-sd_obs - tau)
        weights = opacities_prob.detach()[observed]
        return (weights * excess).sum() / (weights.sum() + 1e-6)

    @torch.no_grad()
    def get_out_of_band_mask(
        self,
        means_norm: torch.Tensor,
        band_width_voxels: float = 3.0,
        min_weight: float = 2.0,
        freespace_only: bool = True,
    ) -> torch.Tensor:
        """Return boolean mask of Gaussians sitting cleanly outside the observed TSDF surface band."""
        n = len(means_norm)
        if not self.initialized or n == 0:
            return torch.zeros(n, dtype=torch.bool, device=means_norm.device)
        sdf_val, w_val = self.query_sdf_and_weight(means_norm)
        in_box = torch.all((means_norm >= self.bbox_min) & (means_norm <= self.bbox_max), dim=-1)
        observed = in_box & (w_val >= float(min_weight))
        tau = float(band_width_voxels) * self.voxel_size
        if freespace_only:
            return observed & (sdf_val > tau)
        return observed & (sdf_val.abs() > tau)

    @torch.no_grad()
    def export_surface_points(
        self,
        scene_origin: np.ndarray,
        scene_scale: float,
        min_weight: float = 2.0,
        band_frac: float = 0.35,
    ) -> np.ndarray:
        """Extract zero-level TSDF surface voxel centers in original metric world coordinates."""
        if not self.initialized:
            return np.zeros((0, 3), dtype=np.float32)
        r = self.resolution
        ax_x = torch.linspace(self.bbox_min[0], self.bbox_max[0], r, device=self.device)
        ax_y = torch.linspace(self.bbox_min[1], self.bbox_max[1], r, device=self.device)
        ax_z = torch.linspace(self.bbox_min[2], self.bbox_max[2], r, device=self.device)
        gz, gy, gx = torch.meshgrid(ax_z, ax_y, ax_x, indexing="ij")
        mask = (self.weights >= min_weight) & (self.tsdf.abs() <= band_frac)
        if not mask.any():
            return np.zeros((0, 3), dtype=np.float32)
        pts_norm = torch.stack([gx[mask], gy[mask], gz[mask]], dim=-1).cpu().numpy().astype(np.float64)
        pts_world = pts_norm * float(scene_scale) + np.asarray(scene_origin, dtype=np.float64)
        return pts_world.astype(np.float32)
