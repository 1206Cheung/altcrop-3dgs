"""Centimeter-level 3D crop phenotyping and metric LiDAR/organ geometry evaluation."""

from __future__ import annotations

import csv
import json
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


def _as_4x4(mat: np.ndarray) -> np.ndarray:
    m = np.asarray(mat, dtype=np.float64)
    if m.shape == (4, 4):
        return m
    if m.shape == (3, 4):
        out = np.eye(4, dtype=np.float64)
        out[:3, :] = m
        return out
    raise ValueError(f"Expected 3x4 or 4x4 matrix, got {m.shape}")


def _rodrigues_align_z(up: np.ndarray) -> np.ndarray:
    """Return 3x3 rotation mapping unit vector `up` to +Z [0, 0, 1]."""
    u = np.asarray(up, dtype=np.float64)
    nrm = float(np.linalg.norm(u))
    if nrm < 1e-8:
        return np.eye(3, dtype=np.float64)
    u = u / nrm
    target = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    v = np.cross(u, target)
    c = float(np.dot(u, target))
    if float(np.linalg.norm(v)) < 1e-8:
        return np.eye(3, dtype=np.float64) if c > 0.0 else np.diag([1.0, -1.0, -1.0])
    vx = np.array(
        [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]],
        dtype=np.float64,
    )
    return np.eye(3, dtype=np.float64) + vx + (vx @ vx) * (1.0 / (1.0 + c))


def compute_nerfstudio_norm_4x4(transforms_json_path: str | Path, orient_up: bool = True) -> np.ndarray:
    """Compute Nerfstudio's default dataparser pose normalization transform (world -> [-1, 1])."""
    meta = json.loads(Path(transforms_json_path).read_text(encoding="utf-8"))
    poses = np.stack([np.asarray(fr["transform_matrix"], dtype=np.float64) for fr in meta["frames"]], axis=0)
    translation = poses[:, :3, 3].mean(axis=0)
    if orient_up:
        up = poses[:, :3, 1].mean(axis=0)
        rot = _rodrigues_align_z(up)
    else:
        rot = np.eye(3, dtype=np.float64)
    oriented_t = (poses[:, :3, 3] - translation) @ rot.T
    scale_factor = 1.0 / max(float(np.max(np.abs(oriented_t))), 1e-6)
    t_ns = np.eye(4, dtype=np.float64)
    t_ns[:3, :3] = scale_factor * rot
    t_ns[:3, 3] = -scale_factor * (rot @ translation)
    return t_ns


def crop_with_selection_polygon(xyz: np.ndarray, crop_json_path: str | Path) -> Tuple[np.ndarray, np.ndarray]:
    """Crop (N, 3) points using an Open3D SelectionPolygonVolume JSON (e.g., Plant-NeRFs CCL-*.json)."""
    vol = json.loads(Path(crop_json_path).read_text(encoding="utf-8"))
    if len(xyz) == 0:
        return xyz, np.zeros(0, dtype=bool)
    axis_map = {"X": 0, "Y": 1, "Z": 2}
    orth_ax = axis_map.get(str(vol.get("orthogonal_axis", "Z")).upper(), 2)
    a_min = float(vol["axis_min"])
    a_max = float(vol["axis_max"])
    poly = np.asarray(vol["bounding_polygon"], dtype=np.float64)
    plane_axes = [i for i in (0, 1, 2) if i != orth_ax]

    pts = xyz.astype(np.float64)
    mask = (pts[:, orth_ax] >= a_min) & (pts[:, orth_ax] <= a_max)

    if len(poly) >= 3 and mask.any():
        px = pts[mask, plane_axes[0]]
        py = pts[mask, plane_axes[1]]
        poly_x = poly[:, plane_axes[0]]
        poly_y = poly[:, plane_axes[1]]
        inside = np.zeros(len(px), dtype=bool)
        n_v = len(poly)
        j = n_v - 1
        for i in range(n_v):
            xi, yi = poly_x[i], poly_y[i]
            xj, yj = poly_x[j], poly_y[j]
            cond = ((yi > py) != (yj > py)) & (px < (xj - xi) * (py - yi) / ((yj - yi) + 1e-12) + xi)
            inside ^= cond
            j = i
        idx_mask = np.flatnonzero(mask)
        mask[idx_mask[~inside]] = False

    return xyz[mask], mask


def _umeyama_4x4(
    src: np.ndarray,
    dst: np.ndarray,
    with_scale: bool = True,
    scale_bounds: Tuple[float, float] = (0.8, 1.25),
) -> np.ndarray:
    """Estimate 4x4 similarity (or rigid) transform mapping src -> dst."""
    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    sc = src - mu_s
    dc = dst - mu_d
    var_s = float(np.mean(np.sum(sc ** 2, axis=1)))
    cov = (dc.T @ sc) / max(len(src), 1)
    u, d_vals, vt = np.linalg.svd(cov)
    s_mat = np.eye(3, dtype=np.float64)
    if np.linalg.det(u @ vt) < 0.0:
        s_mat[2, 2] = -1.0
    rot = u @ s_mat @ vt
    if with_scale and var_s > 1e-12:
        scale = float(np.sum(d_vals * np.diag(s_mat)) / var_s)
        scale = float(np.clip(scale, scale_bounds[0], scale_bounds[1]))
    else:
        scale = 1.0
    trans = mu_d - scale * (rot @ mu_s)
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = scale * rot
    out[:3, 3] = trans
    return out


def select_and_align_to_gt(
    pred_xyz: np.ndarray,
    gt_xyz: np.ndarray,
    trans_mat: Optional[np.ndarray] = None,
    applied_transform: Optional[np.ndarray] = None,
    transforms_json: Optional[str | Path] = None,
    crop_json: Optional[str | Path] = None,
    auto_align: bool = True,
    icp_iters: int = 20,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    """Select the best candidate 4x4 alignment (including Nerfstudio T_ns + _trans.txt)
    and optionally refine via bounded-scale trimmed ICP without shrinking background rooms.
    """
    candidates: List[Tuple[str, np.ndarray]] = []
    if trans_mat is not None:
        m = _as_4x4(trans_mat)
        try:
            m_inv = np.linalg.inv(m)
        except np.linalg.LinAlgError:
            m_inv = None

        if transforms_json is not None and Path(transforms_json).exists():
            t_ns_up = compute_nerfstudio_norm_4x4(transforms_json, orient_up=True)
            t_ns_no = compute_nerfstudio_norm_4x4(transforms_json, orient_up=False)
            candidates.append(("trans_x_Tns_up", m @ t_ns_up))
            candidates.append(("trans_x_Tns_noorient", m @ t_ns_no))
            if m_inv is not None:
                candidates.append(("inv_trans_x_Tns_up", m_inv @ t_ns_up))

        candidates.append(("trans", m))
        if m_inv is not None:
            candidates.append(("inv_trans", m_inv))

        if applied_transform is not None:
            at = _as_4x4(applied_transform)
            try:
                at_inv = np.linalg.inv(at)
            except np.linalg.LinAlgError:
                at_inv = None
            if at_inv is not None:
                candidates.append(("trans_x_inv_AT", m @ at_inv))
                if m_inv is not None:
                    candidates.append(("inv_trans_x_inv_AT", m_inv @ at_inv))
            candidates.append(("trans_x_AT", m @ at))
            if m_inv is not None:
                candidates.append(("inv_trans_x_AT", m_inv @ at))
    candidates.append(("identity", np.eye(4, dtype=np.float64)))

    rng = np.random.default_rng(42)
    p_sub = pred_xyz[rng.choice(len(pred_xyz), min(20_000, len(pred_xyz)), replace=False)] if len(pred_xyz) > 0 else pred_xyz
    g_sub = gt_xyz[rng.choice(len(gt_xyz), min(10_000, len(gt_xyz)), replace=False)] if len(gt_xyz) > 0 else gt_xyz

    if len(p_sub) == 0 or len(g_sub) == 0:
        eye4 = np.eye(4, dtype=np.float64)
        return pred_xyz.astype(np.float32), eye4, {
            "selected_candidate": "identity",
            "candidate_in_box_ratio": 0.0,
            "candidate_in_region_count": 0,
            "icp_refined": False,
            "final_in_box_ratio": 0.0,
            "matrix_4x4": eye4.tolist(),
        }

    bmin = gt_xyz.astype(np.float64).min(axis=0) - 0.15
    bmax = gt_xyz.astype(np.float64).max(axis=0) + 0.15
    gt_tree = cKDTree(g_sub.astype(np.float64))
    use_poly = (crop_json is not None and Path(crop_json).exists())

    best_name, best_mat = candidates[0]
    best_score = (-1, -1e18)
    best_ratio = 0.0
    best_in_cnt = 0
    best_med_cd = 1e9

    for name, mat in candidates:
        pts_c = apply_transform_4x4(p_sub, mat).astype(np.float64)
        if use_poly:
            _, in_reg = crop_with_selection_polygon(pts_c, crop_json)
        else:
            in_reg = np.all((pts_c >= bmin) & (pts_c <= bmax), axis=1)
        in_cnt = int(in_reg.sum())
        ratio = float(in_cnt / max(len(pts_c), 1))
        if in_cnt >= 50:
            pts_in = pts_c[in_reg]
            d_p2g, _ = gt_tree.query(pts_in, k=1)
            pred_tree = cKDTree(pts_in)
            d_g2p, _ = pred_tree.query(g_sub.astype(np.float64), k=1)
            med_cd = float(np.median(d_p2g) + np.median(d_g2p))
            score = (1, -med_cd)
        else:
            d_p2g, _ = gt_tree.query(pts_c, k=1)
            med_cd = float(np.median(d_p2g)) if len(d_p2g) > 0 else 1e9
            score = (0, -med_cd)
        if score > best_score:
            best_score = score
            best_name, best_mat, best_ratio = name, mat.copy(), ratio
            best_in_cnt, best_med_cd = in_cnt, med_cd

    final_mat = best_mat
    icp_refined = False
    if auto_align and not (best_in_cnt >= 200 and best_med_cd < 0.30):
        icp_refined = True
        g_pts = g_sub.astype(np.float64)
        # Only refine on points near GT region (+0.5 m margin) if enough exist, preventing room-shrinking
        bmin_wide = gt_xyz.astype(np.float64).min(axis=0) - 0.50
        bmax_wide = gt_xyz.astype(np.float64).max(axis=0) + 0.50
        for _ in range(max(1, icp_iters)):
            pts_cur = apply_transform_4x4(p_sub, final_mat).astype(np.float64)
            near = np.all((pts_cur >= bmin_wide) & (pts_cur <= bmax_wide), axis=1)
            pts_fit = pts_cur[near] if int(near.sum()) >= 100 else pts_cur
            dists, nn_idx = gt_tree.query(pts_fit, k=1)
            cutoff = np.percentile(dists, 70.0)
            keep = dists <= cutoff
            if int(keep.sum()) < 16:
                break
            step_t = _umeyama_4x4(pts_fit[keep], g_pts[nn_idx[keep]], with_scale=True, scale_bounds=(0.8, 1.25))
            final_mat = step_t @ final_mat

    aligned_xyz = apply_transform_4x4(pred_xyz, final_mat)
    chk = apply_transform_4x4(p_sub, final_mat).astype(np.float64)
    if use_poly:
        _, chk_reg = crop_with_selection_polygon(chk, crop_json)
    else:
        chk_reg = np.all((chk >= bmin) & (chk <= bmax), axis=1)
    final_ratio = float(chk_reg.mean())
    info: Dict[str, object] = {
        "selected_candidate": best_name,
        "candidate_in_box_ratio": best_ratio,
        "candidate_in_region_count": best_in_cnt,
        "candidate_med_sum_m": best_med_cd,
        "icp_refined": icp_refined,
        "final_in_box_ratio": final_ratio,
        "matrix_4x4": final_mat.tolist(),
    }
    return aligned_xyz, final_mat, info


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
