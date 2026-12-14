#!/usr/bin/env python3
"""Extract PGSR-style multi-view depth-fused surface point cloud from a saved gaussians_final.pt."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from altcrop_3dgs.data.dataset import MultiViewCropDataset
from altcrop_3dgs.phenotyping.extract import extract_fused_surface_point_cloud, save_ply_xyz_rgb
from altcrop_3dgs.phenotyping.mask_lifting import compute_exg_vegetation_mask, lift_2d_masks_to_3d
from altcrop_3dgs.trainer import _rasterize_frame


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Extract fused surface PLY from a trained AltCrop-3DGS checkpoint")
    p.add_argument("--checkpoint", required=True, help="Path to gaussians_final.pt")
    p.add_argument("--scene-dir", required=True, help="Path to scene directory")
    p.add_argument("--out-ply", required=True, help="Output path for surface_fused_metric.ply")
    p.add_argument("--downscale", type=int, default=None)
    p.add_argument("--eval-every", type=int, default=None)
    p.add_argument("--num-views", type=int, default=36)
    p.add_argument("--voxel-mm", type=float, default=3.0)
    p.add_argument("--rel-depth-tol", type=float, default=0.03)
    p.add_argument("--min-consistent-views", type=int, default=2)
    p.add_argument("--auto-veg-mask", action="store_true")
    p.add_argument("--out-fg-ply", default=None, help="Optional output path for point_cloud_plant_fg.ply")
    return p.parse_args()


def main() -> None:
    a = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("extract_fused_surface.py requires a CUDA GPU for gsplat rasterization.")
    device = torch.device("cuda")

    ckpt_path = Path(a.checkpoint)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg_path = ckpt_path.parent / "config.json"
    saved_cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}

    downscale = a.downscale if a.downscale is not None else int(saved_cfg.get("downscale", 1))
    eval_every = a.eval_every if a.eval_every is not None else int(saved_cfg.get("eval_every", 8))
    undistort = bool(saved_cfg.get("undistort", False))
    mode = str(ckpt.get("mode", saved_cfg.get("mode", "3dgs")))
    sh_degree = int(ckpt.get("sh_degree", saved_cfg.get("sh_degree", 3)))

    dataset = MultiViewCropDataset(
        scene_dir=a.scene_dir,
        downscale=downscale,
        eval_every=eval_every,
        undistort=undistort,
    )
    params = {k: v.to(device) for k, v in ckpt["params"].items()}

    train_ids = dataset.train_indices if dataset.train_indices else list(range(len(dataset.frames)))
    n_sweep = min(max(1, a.num_views), len(train_ids))
    picks = np.linspace(0, len(train_ids) - 1, n_sweep, dtype=int)

    f_depths, f_alphas, f_rgbs, f_Ks, f_w2cs, f_c2ws = [], [], [], [], [], []
    m_masks_np, m_depths_np, m_Ks_np, m_w2cs_np = [], [], [], []
    has_any_mask = any(dataset.frames[i].mask_path is not None for i in train_ids)

    with torch.no_grad():
        for p_i in picks:
            t_idx = train_ids[int(p_i)]
            fr = dataset.frames[t_idx]
            K_t = torch.from_numpy(fr.K).to(device)
            w2c_t = torch.from_numpy(fr.w2c).to(device)
            c2w_t = torch.from_numpy(fr.c2w).to(device)
            rgb, d, a_map, _, _, _, _ = _rasterize_frame(
                params, K_t, w2c_t, fr.width, fr.height, sh_degree=sh_degree, mode=mode, absgrad=False, distloss=False
            )
            f_depths.append(d)
            f_alphas.append(a_map)
            f_rgbs.append(rgb)
            f_Ks.append(K_t)
            f_w2cs.append(w2c_t)
            f_c2ws.append(c2w_t)
            if has_any_mask or a.auto_veg_mask:
                gt_rgb_np, m_np, _ = dataset.load_frame_tensors(t_idx, cache=False)
                if m_np is None and a.auto_veg_mask:
                    m_np = compute_exg_vegetation_mask(gt_rgb_np)
                if m_np is not None:
                    m_masks_np.append(m_np)
                    m_depths_np.append(d.detach().cpu().numpy())
                    m_Ks_np.append(fr.K)
                    m_w2cs_np.append(fr.w2c)

    xyz, rgb = extract_fused_surface_point_cloud(
        f_depths,
        f_alphas,
        f_rgbs,
        f_Ks,
        f_w2cs,
        f_c2ws,
        scene_origin=dataset.scene_origin,
        scene_scale=dataset.scene_scale,
        rel_depth_tol=a.rel_depth_tol,
        min_consistent_views=a.min_consistent_views,
        voxel_size_m=float(a.voxel_mm) / 1000.0,
    )
    save_ply_xyz_rgb(a.out_ply, xyz, rgb)
    print(f"[FUSED] Saved {len(xyz)} points -> {a.out_ply}", flush=True)

    if a.out_fg_ply and len(xyz) > 0 and len(m_masks_np) >= 2:
        lift = lift_2d_masks_to_3d(
            xyz,
            m_masks_np,
            m_Ks_np,
            m_w2cs_np,
            scene_origin=dataset.scene_origin,
            scene_scale=dataset.scene_scale,
            rendered_depths=m_depths_np,
        )
        fg_mask = lift["fg_mask"]
        if int(fg_mask.sum()) >= 50:
            save_ply_xyz_rgb(a.out_fg_ply, xyz[fg_mask], rgb[fg_mask])
            print(f"[FG] Saved {int(fg_mask.sum())} plant foreground points -> {a.out_fg_ply}", flush=True)


if __name__ == "__main__":
    main()
