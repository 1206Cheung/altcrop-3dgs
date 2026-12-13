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
    crop_with_selection_polygon,
    evaluate_geometry_against_gt,
    evaluate_uav3dcrop_plots,
    load_transform_4x4,
    select_and_align_to_gt,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate 3D geometry & centimeter-level crop phenotyping traits")
    p.add_argument("--pred-ply", required=True, help="Path to reconstructed point_cloud_metric.ply")
    p.add_argument("--out-json", required=True, help="Output JSON report path")
    p.add_argument("--mode", choices=["lidar", "uav3dcrop"], required=True)
    # LiDAR / GaussianPlant GT args
    p.add_argument("--gt-ply", default=None, help="Ground-truth LiDAR or branch/leaf .ply")
    p.add_argument("--trans-txt", default=None, help="Optional 4x4 alignment matrix (e.g. Plant-NeRFs *_trans.txt)")
    p.add_argument("--transforms-json", default=None, help="Optional transforms.json to read applied_transform & T_ns")
    p.add_argument("--crop-json", default=None, help="Optional Open3D SelectionPolygonVolume JSON (e.g. CCL-*.json)")
    p.add_argument("--invert-trans", action="store_true", help="Invert 4x4 alignment matrix before applying to pred")
    p.add_argument("--no-auto-align", action="store_true", help="Disable automatic orientation selection & ICP fallback")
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

        align_info = None
        if a.trans_txt:
            mat = load_transform_4x4(a.trans_txt)
            if a.invert_trans and a.no_auto_align:
                pred_aligned = apply_transform_4x4(pred_xyz, np.linalg.inv(mat))
                align_info = {"selected_candidate": "manual_inv_trans", "icp_refined": False}
            elif a.no_auto_align:
                pred_aligned = apply_transform_4x4(pred_xyz, mat)
                align_info = {"selected_candidate": "manual_trans", "icp_refined": False}
            else:
                applied_t = None
                if a.transforms_json and Path(a.transforms_json).exists():
                    meta = json.loads(Path(a.transforms_json).read_text(encoding="utf-8"))
                    if meta.get("applied_transform") is not None:
                        applied_t = np.asarray(meta["applied_transform"], dtype=np.float64)
                pred_aligned, _, align_info = select_and_align_to_gt(
                    pred_xyz,
                    gt_xyz,
                    trans_mat=mat,
                    applied_transform=applied_t,
                    transforms_json=a.transforms_json,
                    crop_json=a.crop_json,
                    auto_align=True,
                )
        else:
            pred_aligned = pred_xyz

        poly_cnt = None
        if a.crop_json and Path(a.crop_json).exists():
            pred_poly, _ = crop_with_selection_polygon(pred_aligned, a.crop_json)
            poly_cnt = int(len(pred_poly))
            pred_eval = pred_poly if poly_cnt >= 10 else pred_aligned
        else:
            pred_eval = pred_aligned

        geo = evaluate_geometry_against_gt(pred_eval, gt_xyz, unit_to_cm=a.unit_to_cm)
        if poly_cnt is not None and poly_cnt >= 10:
            pred_for_traits = pred_eval
        elif len(gt_xyz) > 0 and len(pred_eval) > 0:
            bmin = gt_xyz.min(axis=0) - 0.10
            bmax = gt_xyz.max(axis=0) + 0.10
            in_box = np.all((pred_eval >= bmin) & (pred_eval <= bmax), axis=1)
            pred_for_traits = pred_eval[in_box] if int(in_box.sum()) >= 10 else pred_eval
        else:
            pred_for_traits = pred_eval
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
            "polygon_cropped_points": poly_cnt,
            "alignment": align_info,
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
