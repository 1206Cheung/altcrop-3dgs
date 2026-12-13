#!/usr/bin/env python3
"""Train and evaluate 3DGS / 2DGS / CropGS-Hybrid on a single multi-view crop scene."""

from __future__ import annotations

import argparse
from altcrop_3dgs.trainer import TrainConfig, train_and_evaluate


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train AltCrop-3DGS on a multi-view crop scene")
    p.add_argument("--scene-dir", required=True, help="Scene directory (transforms.json or COLMAP sparse/0)")
    p.add_argument("--output-dir", required=True, help="Output directory for metrics, renders, and point_cloud_metric.ply")
    p.add_argument("--method", choices=["baseline", "cropgs", "cropgs_v2"], default="cropgs")
    p.add_argument("--mode", choices=["3dgs", "2dgs"], default="3dgs")
    p.add_argument("--steps", type=int, default=15000)
    p.add_argument("--downscale", type=int, default=1)
    p.add_argument("--eval-every", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--undistort", action="store_true")
    p.add_argument("--depth-dir", default=None, help="Optional directory containing metric depth maps")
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
    p.add_argument("--no-tsdf-band", action="store_true")
    p.add_argument("--no-mv-geo", action="store_true")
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
        use_tsdf_band=not a.no_tsdf_band,
        use_mv_geo=not a.no_mv_geo,
        tsdf_resolution=a.tsdf_res,
    )
    train_and_evaluate(cfg)


if __name__ == "__main__":
    main()
