"""Centimeter-level 3D crop phenotyping and metric LiDAR/organ geometry evaluation."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
from scipy.spatial import ConvexHull, cKDTree

from altcrop_3dgs.data.dataset import load_ply_xyz_rgb


def load_transform_4x4(path: str | Path) -> np.ndarray:
    """Load a whitespace-separated 4x4 alignment matrix (e.g., Plant-NeRFs *_trans.txt)."""
    mat = np.loadtxt(str(path), dtype=np.float64)
    if mat.shape != (4, 4):
        raise ValueError(f"Expected 4x4 matrix in {path}, got {mat.shape}")
    return mat


def apply_transform_4x4(xyz: np.ndarray, mat: np.ndarray) -> np.ndarray:
    """Apply 4x4 affine/similarity transform to (N, 3) points."""
    pts_h = np.concatenate([xyz.astype(np.float64), np.ones((len(xyz), 1), dtype=np.float64)], axis=1)
    out = (pts_h @ mat.T)[:, :3]
    return out.astype(np.float32)


def evaluate_geometry_against_gt(
    pred_xyz: np.ndarray,
    gt_xyz: np.ndarray,
    unit_to_cm: float = 100.0,
    thresholds_cm: Iterable[float] = (0.5, 1.0, 2.0, 5.0),
    crop_to_gt_bbox_margin: Optional[float] = 0.15,
    max_points: int = 300_000,
) -> Dict[str, float]:
    """Evaluate reconstructed 3D geometry against LiDAR or branch/leaf GT point cloud.

    Args:
        pred_xyz: Reconstructed points in the same coordinate frame as `gt_xyz`.
        gt_xyz: Ground-truth LiDAR or scanner points.
        unit_to_cm: Multiplier converting coordinate units to centimeters (100.0 if meters, 0.1 if mm).
        thresholds_cm: Distance thresholds (cm) for Precision / Recall / F1.
        crop_to_gt_bbox_margin: Optional margin (in scene units) around GT bounding box to exclude distant background.
    """
    pred = pred_xyz.astype(np.float64)
    gt = gt_xyz.astype(np.float64)
    num_pred_total = len(pred)
    in_box_count = num_pred_total

    if crop_to_gt_bbox_margin is not None and len(gt) > 0:
        bmin = gt.min(axis=0) - crop_to_gt_bbox_margin
        bmax = gt.max(axis=0) + crop_to_gt_bbox_margin
        in_box = np.all((pred >= bmin) & (pred <= bmax), axis=1)
        in_box_count = int(in_box.sum())
        if in_box_count > 0:
            pred = pred[in_box]

    rng = np.random.default_rng(42)
    if len(pred) > max_points:
        pred = pred[rng.choice(len(pred), max_points, replace=False)]
    if len(gt) > max_points:
        gt = gt[rng.choice(len(gt), max_points, replace=False)]

    if len(pred) == 0 or len(gt) == 0:
        return {"error": 1.0, "num_pred": float(len(pred)), "num_gt": float(len(gt))}

    tree_gt = cKDTree(gt)
    tree_pred = cKDTree(pred)
    d_p2g, _ = tree_gt.query(pred, k=1, workers=-1)
    d_g2p, _ = tree_pred.query(gt, k=1, workers=-1)

    d_p2g_cm = d_p2g * unit_to_cm
    d_g2p_cm = d_g2p * unit_to_cm

    metrics: Dict[str, float] = {
        "num_pred_total": float(num_pred_total),
        "in_box_count": float(in_box_count),
        "in_box_ratio": float(in_box_count / max(num_pred_total, 1)),
        "num_pred_eval": float(len(pred)),
        "num_gt_eval": float(len(gt)),
        "acc_pred_to_gt_cm": float(d_p2g_cm.mean()),
        "comp_gt_to_pred_cm": float(d_g2p_cm.mean()),
        "chamfer_mean_cm": float(0.5 * (d_p2g_cm.mean() + d_g2p_cm.mean())),
        "chamfer_median_cm": float(0.5 * (np.median(d_p2g_cm) + np.median(d_g2p_cm))),
        "chamfer_rms_cm": float(np.sqrt(0.5 * (np.mean(d_p2g_cm ** 2) + np.mean(d_g2p_cm ** 2)))),
    }

    for thr in thresholds_cm:
        prec = float((d_p2g_cm <= thr).mean())
        rec = float((d_g2p_cm <= thr).mean())
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        tag = f"{thr:g}cm".replace(".", "p")
        metrics[f"precision_{tag}"] = prec
        metrics[f"recall_{tag}"] = rec
        metrics[f"f1_{tag}"] = f1

    return metrics


def compute_plant_traits_cm(
    xyz: np.ndarray,
    up_axis: int = 2,
    unit_to_cm: float = 100.0,
    grid_res_cm: float = 0.5,
) -> Dict[str, float]:
    """Compute core centimeter-level architectural traits from a plant/canopy point cloud.

    Returns plant height (cm), crown width X/Y (cm), max crown diameter (cm),
    2D projected canopy area (cm^2), and 3D convex hull canopy volume (cm^3).
    """
    pts = xyz.astype(np.float64) * unit_to_cm
    if len(pts) < 10:
        return {
            "plant_height_cm": 0.0,
            "crown_width_1_cm": 0.0,
            "crown_width_2_cm": 0.0,
            "projected_area_cm2": 0.0,
            "convex_volume_cm3": 0.0,
        }

    horiz_axes = [a for a in (0, 1, 2) if a != up_axis]
    z = pts[:, up_axis]
    x = pts[:, horiz_axes[0]]
    y = pts[:, horiz_axes[1]]

    # Robust 0.5% - 99.5% bounds suppress residual outlier points
    z_low, z_high = np.percentile(z, [0.5, 99.5])
    x_low, x_high = np.percentile(x, [0.5, 99.5])
    y_low, y_high = np.percentile(y, [0.5, 99.5])

    height_cm = float(max(0.0, z_high - z_low))
    w1_cm = float(max(0.0, x_high - x_low))
    w2_cm = float(max(0.0, y_high - y_low))

    # 2D projected canopy cover area via occupied grid cells
    gx = np.floor((x - x.min()) / grid_res_cm).astype(np.int64)
    gy = np.floor((y - y.min()) / grid_res_cm).astype(np.int64)
    occ = len(set(zip(gx.tolist(), gy.tolist())))
    proj_area_cm2 = float(occ * (grid_res_cm ** 2))

    # 3D convex hull canopy volume (subsample if huge for speed)
    sub = pts
    if len(sub) > 50_000:
        rng = np.random.default_rng(42)
        sub = sub[rng.choice(len(sub), 50_000, replace=False)]
    try:
        hull_vol_cm3 = float(ConvexHull(sub).volume)
    except Exception:
        hull_vol_cm3 = 0.0

    return {
        "plant_height_cm": height_cm,
        "crown_width_1_cm": w1_cm,
        "crown_width_2_cm": w2_cm,
        "crown_mean_width_cm": 0.5 * (w1_cm + w2_cm),
        "projected_area_cm2": proj_area_cm2,
        "convex_volume_cm3": hull_vol_cm3,
        "num_points": float(len(pts)),
    }


def evaluate_uav3dcrop_plots(
    pred_xyz_meters: np.ndarray,
    scene_name: str,
    ground_measurements_dir: str | Path,
    plot_radius_m: float = 0.75,
    height_percentile: float = 95.0,
) -> Dict[str, object]:
    """Evaluate UAV3DCrop plot-level canopy height (cm) against field ground_measurements.csv & bare_ground_points.

    Args:
        pred_xyz_meters: Reconstructed scene point cloud in original RTK metric frame (x east, y north, z up, in meters).
        scene_name: e.g. '2025/Day019_Corn' or '2025/Day019_soybean'.
        ground_measurements_dir: Folder containing ground_plots.csv, ground_measurements.csv, and bare_ground_points/.
    """
    gm_dir = Path(ground_measurements_dir)
    plots_csv = gm_dir / "ground_plots.csv"
    meas_csv = gm_dir / "ground_measurements.csv"
    bare_dir = gm_dir / "bare_ground_points"

    plot_coords: Dict[Tuple[str, str], Tuple[float, float]] = {}
    with open(plots_csv, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            plot_coords[(row["group"], row["plot_id"])] = (float(row["x_m"]), float(row["y_m"]))

    gt_rows = []
    with open(meas_csv, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["matched_scene"] == scene_name and row["variable"] == "canopy_height":
                gt_rows.append(row)

    if not gt_rows:
        return {"scene": scene_name, "num_plots": 0, "note": "No canopy_height measurements matched this scene."}

    # Try locating matching bare-ground point cloud for z_ground reference (prefer revised/)
    group_name = gt_rows[0]["group"]  # e.g. 2025/Corn
    bare_xyz = None
    if bare_dir.exists():
        crop_key = group_name.split("/")[-1].lower()
        search_roots = [bare_dir / "revised", bare_dir] if (bare_dir / "revised").exists() else [bare_dir]
        for s_root in search_roots:
            for p in s_root.rglob("*.ply"):
                if crop_key in p.name.lower():
                    bare_xyz, _ = load_ply_xyz_rgb(p)
                    break
            if bare_xyz is not None:
                break

    pred_xy = pred_xyz_meters[:, :2]
    pred_z = pred_xyz_meters[:, 2]

    per_plot: List[dict] = []
    errs = []
    preds_cm, gts_cm = [], []

    for row in gt_rows:
        key = (row["group"], row["plot_id"])
        if key not in plot_coords:
            continue
        px, py = plot_coords[key]
        gt_cm = float(row["value"])

        d2 = (pred_xy[:, 0] - px) ** 2 + (pred_xy[:, 1] - py) ** 2
        in_plot = d2 <= (plot_radius_m ** 2)
        if in_plot.sum() < 20:
            continue

        z_canopy = float(np.percentile(pred_z[in_plot], height_percentile))
        if bare_xyz is not None:
            bd2 = (bare_xyz[:, 0] - px) ** 2 + (bare_xyz[:, 1] - py) ** 2
            in_bare = bd2 <= (plot_radius_m ** 2)
            z_ground = float(np.median(bare_xyz[in_bare, 2])) if in_bare.sum() >= 5 else float(np.percentile(pred_z[in_plot], 2.0))
        else:
            z_ground = float(np.percentile(pred_z[in_plot], 2.0))

        pred_cm = max(0.0, (z_canopy - z_ground) * 100.0)
        err_cm = pred_cm - gt_cm
        preds_cm.append(pred_cm)
        gts_cm.append(gt_cm)
        errs.append(err_cm)
        per_plot.append(
            {
                "plot_id": row["plot_id"],
                "gt_canopy_height_cm": gt_cm,
                "pred_canopy_height_cm": pred_cm,
                "error_cm": err_cm,
                "n_points": int(in_plot.sum()),
            }
        )

    if not errs:
        return {"scene": scene_name, "num_plots": 0, "note": "No reconstructed points overlapped plot coordinates."}

    errs_arr = np.asarray(errs, dtype=np.float64)
    preds_arr = np.asarray(preds_cm, dtype=np.float64)
    gts_arr = np.asarray(gts_cm, dtype=np.float64)
    ss_res = float(np.sum((preds_arr - gts_arr) ** 2))
    ss_tot = float(np.sum((gts_arr - gts_arr.mean()) ** 2)) + 1e-8

    return {
        "scene": scene_name,
        "num_plots": len(errs),
        "mae_cm": float(np.abs(errs_arr).mean()),
        "rmse_cm": float(np.sqrt(np.mean(errs_arr ** 2))),
        "bias_cm": float(errs_arr.mean()),
        "r2": float(1.0 - ss_res / ss_tot),
        "centimeter_kpi_pass": bool(np.abs(errs_arr).mean() <= 5.0),
        "plots": per_plot,
    }
