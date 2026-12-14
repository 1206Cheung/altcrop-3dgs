#!/usr/bin/env python3
"""Generate dense metric-aligned 3D anchor points from VGGT (CVPR 2025 Best Paper) for 3DGS init.

Typical Colab usage (after `pip install git+https://github.com/facebookresearch/vggt.git`):
    python scripts/init_vggt_anchors.py \
        --scene-dir /path/to/scene \
        --out-ply /path/to/vggt_anchors_metric.ply
"""

from __future__ import annotations

import argparse
from typing import Tuple

import numpy as np

from altcrop_3dgs.data.dataset import MultiViewCropDataset
from altcrop_3dgs.phenotyping.extract import save_ply_xyz_rgb, voxel_downsample_xyz_rgb
from altcrop_3dgs.phenotyping.traits import _as_4x4, _umeyama_4x4, apply_transform_4x4


def align_vggt_poses_to_metric(
    vggt_c2w: np.ndarray,
    metric_c2w: np.ndarray,
) -> Tuple[np.ndarray, float]:
    """Estimate Sim(3) transform mapping VGGT camera centers -> real-world metric camera centers.

    Returns (4x4 transform matrix, mean center alignment residual in metric units).
    """
    v_c2w = np.stack([_as_4x4(m) for m in vggt_c2w], axis=0)
    m_c2w = np.stack([_as_4x4(m) for m in metric_c2w], axis=0)
    if len(v_c2w) != len(m_c2w) or len(v_c2w) < 3:
        raise ValueError(f"Need >= 3 matched pose pairs to fit Sim(3), got {len(v_c2w)} and {len(m_c2w)}")

    src = v_c2w[:, :3, 3].astype(np.float64)
    dst = m_c2w[:, :3, 3].astype(np.float64)
    t_mat = _umeyama_4x4(src, dst, with_scale=True, scale_bounds=(1e-3, 1e3))
    aligned = apply_transform_4x4(src, t_mat).astype(np.float64)
    residual = float(np.linalg.norm(aligned - dst, axis=-1).mean())
    return t_mat, residual


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Extract metric-aligned dense VGGT point anchors for AltCrop-3DGS")
    p.add_argument("--scene-dir", required=True, help="Scene directory (transforms.json or COLMAP sparse/0)")
    p.add_argument("--out-ply", required=True, help="Output metric-world anchor .ply path")
    p.add_argument("--num-views", type=int, default=24, help="Number of training frames fed into VGGT-1B")
    p.add_argument("--downscale", type=int, default=1)
    p.add_argument("--conf-percentile", type=float, default=40.0, help="Drop bottom confidence percentile points")
    p.add_argument("--voxel-mm", type=float, default=5.0, help="Voxel downsampling size in mm (0 disables)")
    p.add_argument("--max-points", type=int, default=120_000)
    p.add_argument("--model-id", default="facebook/VGGT-1B")
    return p.parse_args()


def main() -> None:
    a = parse_args()
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("VGGT inference requires a CUDA GPU (use Google Colab L4).")

    try:
        from vggt.models.vggt import VGGT
        from vggt.utils.load_fn import load_and_preprocess_images
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri
    except ImportError as exc:
        raise ImportError(
            "VGGT package is not installed. Run: pip install git+https://github.com/facebookresearch/vggt.git"
        ) from exc

    dataset = MultiViewCropDataset(scene_dir=a.scene_dir, downscale=a.downscale, normalize_scene=True)
    train_ids = dataset.train_indices if dataset.train_indices else list(range(len(dataset.frames)))
    n_pick = min(max(3, a.num_views), len(train_ids))
    picks = np.linspace(0, len(train_ids) - 1, n_pick, dtype=int)
    sel_frames = [dataset.frames[train_ids[int(i)]] for i in picks]
    image_paths = [fr.image_path for fr in sel_frames]

    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    print(f"[VGGT] Loading {a.model_id} on {n_pick} views...", flush=True)
    model = VGGT.from_pretrained(a.model_id).to(device).eval()

    images = load_and_preprocess_images(image_paths).to(device)  # (S, 3, H, W)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=dtype):
        preds = model(images)

    extrinsic, _ = pose_encoding_to_extri_intri(preds["pose_enc"], images.shape[-2:])
    ext_np = extrinsic[0].float().cpu().numpy()  # (S, 3, 4) OpenCV w2c
    vggt_c2w = np.stack([np.linalg.inv(_as_4x4(ext_np[i])) for i in range(len(ext_np))], axis=0)
    metric_c2w = []
    for fr in sel_frames:
        c2w_m = fr.c2w.copy().astype(np.float64)
        c2w_m[:3, 3] = c2w_m[:3, 3] * float(dataset.scene_scale) + dataset.scene_origin
        metric_c2w.append(c2w_m)

    t_vggt_to_metric, res_m = align_vggt_poses_to_metric(vggt_c2w, np.stack(metric_c2w, axis=0))
    print(f"[VGGT] Sim(3) camera alignment residual = {res_m * 100.0:.2f} cm", flush=True)

    wp = preds["world_points"][0].float().cpu().numpy().reshape(-1, 3)
    conf = preds["world_points_conf"][0].float().cpu().numpy().reshape(-1)
    # images shape is (S, 3, H, W) in [0, 1]
    rgb = images.permute(0, 2, 3, 1).float().cpu().numpy().reshape(-1, 3)

    valid = np.isfinite(wp).all(axis=-1) & np.isfinite(conf)
    wp, conf, rgb = wp[valid], conf[valid], rgb[valid]
    if len(wp) == 0:
        raise RuntimeError("VGGT produced zero valid world points.")

    thr = float(np.percentile(conf, np.clip(a.conf_percentile, 0.0, 95.0)))
    keep = conf >= thr
    wp, rgb = wp[keep], rgb[keep]

    pts_metric = apply_transform_4x4(wp, t_vggt_to_metric)
    if a.voxel_mm > 0.0:
        pts_metric, rgb = voxel_downsample_xyz_rgb(pts_metric, rgb, voxel_size_m=float(a.voxel_mm) / 1000.0)

    if len(pts_metric) > a.max_points:
        rng = np.random.default_rng(42)
        idx = rng.choice(len(pts_metric), size=a.max_points, replace=False)
        pts_metric, rgb = pts_metric[idx], rgb[idx]

    save_ply_xyz_rgb(a.out_ply, pts_metric, rgb)
    print(f"[VGGT] Saved {len(pts_metric)} metric anchor points -> {a.out_ply}", flush=True)


if __name__ == "__main__":
    main()
