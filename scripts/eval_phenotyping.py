#!/usr/bin/env python3
"""Evaluate reconstructed metric point cloud against LiDAR/organ GT or UAV3DCrop centimeter canopy heights."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from altcrop_3dgs.data.dataset import load_ply_xyz_rgb
from altcrop_3dgs.phenotyping.traits import (
    apply_transform_4x4,
    compute_plant_traits_cm,
    evaluate_geometry_against_gt,
    evaluate_uav3dcrop_plots,
    load_transform_4x4,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate 3D geometry & centimeter-level crop phenotyping traits")
    p.add_argument("--pred-ply", required=True, help="Path to reconstructed point_cloud_metric.ply")
    p.add_argument("--out-json", required=True, help="Output JSON report path")
    p.add_argument("--mode", choices=["lidar", "uav3dcrop"], required=True)
    # LiDAR / GaussianPlant GT args
    p.add_argument("--gt-ply", default=None, help="Ground-truth LiDAR or branch/leaf .ply")
    p.add_argument("--trans-txt", default=None, help="Optional 4x4 alignment matrix (e.g. Plant-NeRFs *_trans.txt)")
    p.add_argument("--invert-trans", action="store_true", help="Invert 4x4 alignment matrix before applying to pred")
    p.add_argument("--unit-to-cm", type=float, default=100.0, help="Coordinate unit to cm multiplier (100 for meters)")
    p.add_argument("--up-axis", type=int, default=2, choices=[0, 1, 2])
    # UAV3DCrop args
    p.add_argument("--scene-name", default=None, help="UAV3DCrop scene name, e.g. 2025/Day019_Corn")
    p.add_argument("--ground-measurements-dir", default=None, help="Path to UAV3DCrop ground_measurements/")
    p.add_argument("--plot-radius-m", type=float, default=0.75)
    return p.parse_args()


def main() -> None:
    a = parse_args()
    pred_xyz, _ = load_ply_xyz_rgb(a.pred_ply)

    if a.mode == "lidar":
        if not a.gt_ply:
            raise ValueError("--gt-ply is required in lidar mode")
        gt_xyz, _ = load_ply_xyz_rgb(a.gt_ply)
        import numpy as np

        if a.trans_txt:
            mat = load_transform_4x4(a.trans_txt)
            if a.invert_trans:
                mat = np.linalg.inv(mat)
            pred_aligned = apply_transform_4x4(pred_xyz, mat)
        else:
            pred_aligned = pred_xyz

        geo = evaluate_geometry_against_gt(pred_aligned, gt_xyz, unit_to_cm=a.unit_to_cm)
        if len(gt_xyz) > 0 and len(pred_aligned) > 0:
            bmin = gt_xyz.min(axis=0) - 0.10
            bmax = gt_xyz.max(axis=0) + 0.10
            in_box = np.all((pred_aligned >= bmin) & (pred_aligned <= bmax), axis=1)
            pred_for_traits = pred_aligned[in_box] if int(in_box.sum()) >= 10 else pred_aligned
        else:
            pred_for_traits = pred_aligned
        gt_traits = compute_plant_traits_cm(gt_xyz, up_axis=a.up_axis, unit_to_cm=a.unit_to_cm)
        pred_traits = compute_plant_traits_cm(pred_for_traits, up_axis=a.up_axis, unit_to_cm=a.unit_to_cm)
        trait_errors = {
            "height_err_cm": pred_traits["plant_height_cm"] - gt_traits["plant_height_cm"],
            "height_abs_err_cm": abs(pred_traits["plant_height_cm"] - gt_traits["plant_height_cm"]),
            "crown_width_abs_err_cm": abs(pred_traits["crown_mean_width_cm"] - gt_traits["crown_mean_width_cm"]),
        }
        report = {
            "mode": "lidar",
            "pred_ply": a.pred_ply,
            "gt_ply": a.gt_ply,
            "geometry": geo,
            "gt_traits_cm": gt_traits,
            "pred_traits_cm": pred_traits,
            "trait_errors_cm": trait_errors,
        }
    else:
        if not a.scene_name or not a.ground_measurements_dir:
            raise ValueError("--scene-name and --ground-measurements-dir are required in uav3dcrop mode")
        report = evaluate_uav3dcrop_plots(
            pred_xyz_meters=pred_xyz,
            scene_name=a.scene_name,
            ground_measurements_dir=a.ground_measurements_dir,
            plot_radius_m=a.plot_radius_m,
        )

    out_p = Path(a.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
