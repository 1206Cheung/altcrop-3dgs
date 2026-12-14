#!/usr/bin/env python3
"""Train and evaluate 3DGS / 2DGS / CropGS-Hybrid on a single multi-view crop scene."""

from __future__ import annotations

import argparse
from altcrop_3dgs.trainer import TrainConfig, train_and_evaluate


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train AltCrop-3DGS on a multi-view crop scene")
    p.add_argument("--scene-dir", required=True, help="Scene directory (transforms.json or COLMAP sparse/0)")
    p.add_argument("--output-dir", required=True, help="Output directory for metrics, renders, and point_cloud_metric.ply")
    p.add_argument("--method", choices=["baseline", "cropgs", "cropgs_v2", "cropgs_v3"], default="cropgs")
    p.add_argument("--mode", choices=["3dgs", "2dgs"], default="3dgs")
    p.add_argument("--steps", type=int, default=15000)
    p.add_argument("--downscale", type=int, default=1)
    p.add_argument("--eval-every", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--undistort", action="store_true")
    p.add_argument("--depth-dir", default=None, help="Optional directory containing metric depth maps")
    p.add_argument("--init-ply", default=None, help="Optional dense anchor PLY (e.g. VGGT output) in metric world coords")
    p.add_argument("--merge-init-ply", action="store_true", help="Merge --init-ply with sparse COLMAP points instead of replacing")
    p.add_argument("--mask-dir", default=None, help="Optional directory containing 2D plant/organ masks")
    p.add_argument("--auto-veg-mask", action="store_true", help="Auto-generate ExG 2D vegetation masks for 3D foreground lifting")
    p.add_argument("--lambda-monge-normal", type=float, default=0.05)
    p.add_argument("--lambda-depth-smooth", type=float, default=0.02)
    p.add_argument("--lambda-opacity-entropy", type=float, default=0.002)
    p.add_argument("--lambda-scale-aniso", type=float, default=0.005)
    p.add_argument("--prune-step", type=int, default=10500)
    p.add_argument("--prune-ratio", type=float, default=0.15)
    p.add_argument("--stop-densify-step", type=int, default=10000)
    p.add_argument("--log-every", type=int, default=250)
    p.add_argument("--val-every", type=int, default=1000)
    p.add_argument("--no-save-checkpoint", action="store_true")
    p.add_argument("--no-exposure-affine", action="store_true")
    p.add_argument("--exposure-warmup-steps", type=int, default=3000)
    p.add_argument("--no-tsdf-band", action="store_true")
    p.add_argument("--no-mv-geo", action="store_true")
    p.add_argument("--no-transient-robust", action="store_true")
    p.add_argument("--no-fused-surface", action="store_true")
    p.add_argument("--fused-voxel-mm", type=float, default=3.0)
    p.add_argument("--tsdf-res", type=int, default=128)
    return p.parse_args()


def main() -> None:
    a = parse_args()
    cfg = TrainConfig(
        scene_dir=a.scene_dir,
        output_dir=a.output_dir,
        method=a.method,
        mode=a.mode,
        steps=a.steps,
        downscale=a.downscale,
        eval_every=a.eval_every,
        seed=a.seed,
        undistort=a.undistort,
        depth_dir=a.depth_dir,
        init_ply=a.init_ply,
        merge_init_ply=a.merge_init_ply,
        mask_dir=a.mask_dir,
        auto_veg_mask=a.auto_veg_mask,
        lambda_monge_normal=a.lambda_monge_normal,
        lambda_depth_smooth=a.lambda_depth_smooth,
        lambda_opacity_entropy=a.lambda_opacity_entropy,
        lambda_scale_aniso=a.lambda_scale_aniso,
        prune_step=a.prune_step,
        prune_ratio=a.prune_ratio,
        stop_densify_step=a.stop_densify_step,
        log_every=a.log_every,
        val_every=a.val_every,
        save_checkpoint=not a.no_save_checkpoint,
        use_exposure_affine=not a.no_exposure_affine,
        exposure_warmup_steps=a.exposure_warmup_steps,
        use_tsdf_band=not a.no_tsdf_band,
        use_mv_geo=not a.no_mv_geo,
        use_transient_robust=not a.no_transient_robust,
        extract_fused_surface=not a.no_fused_surface,
        fused_voxel_mm=a.fused_voxel_mm,
        tsdf_resolution=a.tsdf_res,
    )
    train_and_evaluate(cfg)


if __name__ == "__main__":
    main()
