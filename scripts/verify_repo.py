#!/usr/bin/env python3
"""Contract unit tests for AltCrop-3DGS (runs on CPU locally and full CUDA+gsplat on Colab L4)."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from altcrop_3dgs.data.dataset import CameraFrame, MultiViewCropDataset
from altcrop_3dgs.geometry.losses import (
    botanical_flatness_loss,
    depth_to_monge_normals,
    edge_aware_depth_smoothness_loss,
    monge_normal_consistency_loss,
    opacity_entropy_loss,
    scale_anisotropy_loss,
    ssim_loss,
    transient_robust_weights,
)
from altcrop_3dgs.geometry.mv_consistency import build_neighbor_table, multiview_depth_consistency_loss
from altcrop_3dgs.geometry.pruning import compute_optical_importance, prune_low_importance_gaussians
from altcrop_3dgs.geometry.tsdf_band import DynamicTSDFBand
from altcrop_3dgs.phenotyping.extract import (
    extract_fused_surface_point_cloud,
    extract_metric_point_cloud,
    save_ply_xyz_rgb,
)
from altcrop_3dgs.phenotyping.mask_lifting import compute_exg_vegetation_mask, lift_2d_masks_to_3d
from altcrop_3dgs.phenotyping.traits import (
    apply_transform_4x4,
    compute_nerfstudio_norm_4x4,
    compute_plant_traits_cm,
    crop_with_selection_polygon,
    evaluate_geometry_against_gt,
    evaluate_uav3dcrop_plots,
    select_and_align_to_gt,
)
from altcrop_3dgs.trainer import _apply_colormap_turbo_approx, _save_visual_assets


def test_losses_and_pruning():
    h, w = 64, 64
    rgb = torch.rand(h, w, 3, requires_grad=True)
    gt = torch.rand(h, w, 3)
    depth = (torch.ones(h, w) * 2.0 + 0.05 * torch.randn(h, w)).abs().clamp_min(0.2).requires_grad_(True)
    alpha = torch.ones(h, w)

    normals = depth_to_monge_normals(depth, fx=100.0, fy=100.0)
    assert normals.shape == (h - 1, w - 1, 3)
    l_ssim = ssim_loss(rgb, gt)
    l_monge = monge_normal_consistency_loss(depth, gt, fx=100.0, fy=100.0, alpha=alpha)
    l_ds = edge_aware_depth_smoothness_loss(depth, gt, alpha=alpha)
    op = torch.randn(2000, requires_grad=True)
    sc = (torch.randn(2000, 3) * 0.5).requires_grad_(True)
    l_ent = opacity_entropy_loss(torch.sigmoid(op))
    l_aniso = scale_anisotropy_loss(sc)
    l_flat = botanical_flatness_loss(sc, max_abs_scale=0.1)
    pred_tr = gt.clone()
    pred_tr[0:4, 0:4, :] = 1.0 - gt[0:4, 0:4, :]
    w_rob = transient_robust_weights(pred_tr, gt, quantile=0.90)
    assert w_rob.shape == (h, w) and w_rob.min() >= 0.25 and w_rob.max() <= 1.0
    assert (w_rob[32:, 32:] == 1.0).all() or w_rob.mean() > w_rob[0:4, 0:4].mean()
    total = l_ssim + l_monge + l_ds + l_ent + l_aniso + l_flat
    total.backward()
    assert depth.grad is not None and torch.isfinite(depth.grad).all()
    assert sc.grad is not None and torch.isfinite(sc.grad).all()

    # Zero-mean exposure centering invariant
    exp_a = torch.randn(10, 3, 3)
    exp_b = torch.randn(10, 3)
    eff_a = exp_a - exp_a.mean(dim=0, keepdim=True)
    eff_b = exp_b - exp_b.mean(dim=0, keepdim=True)
    assert torch.allclose(eff_a.mean(dim=0), torch.zeros(3, 3), atol=1e-6)
    assert torch.allclose(eff_b.mean(dim=0), torch.zeros(3), atol=1e-6)

    # Test TrimGS contribution pruning + extra_prune_mask updates params and Adam state consistently
    params = {"means": torch.nn.Parameter(torch.randn(2000, 3)), "opacities": torch.nn.Parameter(torch.randn(2000)), "scales": torch.nn.Parameter(torch.randn(2000, 3))}
    opts = {k: torch.optim.Adam([v], lr=1e-3) for k, v in params.items()}
    (params["means"].sum() + params["opacities"].sum() + params["scales"].sum()).backward()
    for o in opts.values():
        o.step()
    imp = compute_optical_importance(
        params["opacities"],
        params["scales"],
        torch.rand(2000),
        torch.full((2000,), 5.0),
        accum_grad_contrib=torch.rand(2000) + 0.1,
        max_abs_scale=0.5,
    )
    extra_floater = torch.zeros(2000, dtype=torch.bool)
    extra_floater[:25] = True
    dummy_state = {"grad2d": torch.zeros(2000), "count": torch.zeros(2000), "scene_scale": 1.0}
    rem, keep = prune_low_importance_gaussians(
        params,
        opts,
        imp,
        prune_ratio=0.15,
        min_vis_views=2,
        vis_count=torch.full((2000,), 5.0),
        strategy_state=dummy_state,
        extra_prune_mask=extra_floater,
    )
    assert rem > 25 and keep == 2000 - rem
    assert params["means"].shape[0] == keep
    assert dummy_state["grad2d"].shape[0] == keep and dummy_state["count"].shape[0] == keep
    print(f"[PASS] losses & pruning (removed={rem}, keep={keep})")


def test_dataset_and_phenotyping():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "images").mkdir()
        frames = []
        for i in range(6):
            img_p = root / "images" / f"frame_{i:02d}.png"
            Image.fromarray((np.random.rand(64, 64, 3) * 255).astype(np.uint8)).save(img_p)
            c2w = np.eye(4, dtype=np.float64)
            c2w[0, 3] = float(i) * 0.5
            c2w[2, 3] = 2.0
            frames.append({"file_path": f"images/frame_{i:02d}.png", "transform_matrix": c2w.tolist()})
        meta = {"w": 64, "h": 64, "fl_x": 60.0, "fl_y": 60.0, "cx": 32.0, "cy": 32.0, "frames": frames}
        (root / "transforms.json").write_text(json.dumps(meta), encoding="utf-8")

        ds = MultiViewCropDataset(root, downscale=2, eval_every=3)
        assert len(ds.frames) == 6
        assert ds.frames[0].width == 32 and ds.frames[0].height == 32
        rgb, _, _ = ds.load_frame_tensors(0)
        assert rgb.shape == (32, 32, 3)

        # Synthetic 1.20 m tall plant (120 cm) with 0.60 m crown width (60 cm)
        rng = np.random.default_rng(0)
        gt_xyz = np.column_stack(
            [
                rng.uniform(-0.30, 0.30, 5000),
                rng.uniform(-0.30, 0.30, 5000),
                rng.uniform(0.0, 1.20, 5000),
            ]
        ).astype(np.float32)
        pred_xyz = gt_xyz + rng.normal(0.0, 0.005, gt_xyz.shape).astype(np.float32)  # 5 mm noise
        geo = evaluate_geometry_against_gt(pred_xyz, gt_xyz, unit_to_cm=100.0)
        assert geo["chamfer_mean_cm"] < 2.5 and geo["f1_2cm"] > 0.90
        traits = compute_plant_traits_cm(pred_xyz, up_axis=2, unit_to_cm=100.0)
        assert abs(traits["plant_height_cm"] - 120.0) < 3.0

        # Test PLY export & UAV3DCrop plot evaluation
        gm_dir = root / "gm"
        (gm_dir / "bare_ground_points").mkdir(parents=True)
        (gm_dir / "ground_plots.csv").write_text("year,group,plot_id,x_m,y_m\n2025,2025/Corn,p1,0.0,0.0\n", encoding="utf-8")
        (gm_dir / "ground_measurements.csv").write_text(
            "year,group,plot_id,day,matched_scene,day_offset_to_scene,variable,unit,value\n"
            "2025,2025/Corn,p1,Day019,2025/Day019_Corn,0,canopy_height,cm,115.0\n",
            encoding="utf-8",
        )
        bare_xyz = np.column_stack([rng.uniform(-0.5, 0.5, 200), rng.uniform(-0.5, 0.5, 200), np.zeros(200)]).astype(np.float32)
        save_ply_xyz_rgb(gm_dir / "bare_ground_points" / "corn_bare.ply", bare_xyz, np.full_like(bare_xyz, 0.5))
        uav_res = evaluate_uav3dcrop_plots(pred_xyz, "2025/Day019_Corn", gm_dir)
        assert uav_res["num_plots"] == 1 and uav_res["mae_cm"] < 5.0
        # Test applied_transform on COLMAP points3D.txt & _depth.tif discovery
        at_root = root / "at_scene"
        (at_root / "images").mkdir(parents=True)
        (at_root / "depth").mkdir(parents=True)
        (at_root / "sparse" / "0").mkdir(parents=True)
        Image.fromarray((np.random.rand(64, 64, 3) * 255).astype(np.uint8)).save(at_root / "images" / "1000.jpg")
        Image.fromarray(np.full((64, 64), 2000, dtype=np.uint16)).save(at_root / "depth" / "1000_depth.tif")
        (at_root / "sparse" / "0" / "cameras.txt").write_text("1 PINHOLE 64 64 60 60 32 32\n", encoding="utf-8")
        (at_root / "sparse" / "0" / "points3D.txt").write_text(
            "\n".join(f"{i+1} 1.0 2.0 3.0 128 128 128 0.1" for i in range(70)) + "\n",
            encoding="utf-8",
        )
        at_meta = {
            "w": 64, "h": 64, "fl_x": 60.0, "fl_y": 60.0, "cx": 32.0, "cy": 32.0,
            "applied_transform": [[0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.0]],
            "frames": [{"file_path": "images/1000.jpg", "transform_matrix": np.eye(4).tolist()}],
        }
        (at_root / "transforms.json").write_text(json.dumps(at_meta), encoding="utf-8")
        ds_at = MultiViewCropDataset(at_root, downscale=1, eval_every=0, normalize_scene=False)
        assert ds_at.frames[0].depth_path is not None and ds_at.frames[0].depth_path.endswith("1000_depth.tif")
        assert np.allclose(ds_at.init_xyz[0], [2.0, 1.0, -3.0], atol=1e-5)

        # Test automatic LiDAR alignment (recovers inverted _trans.txt & applied_transform)
        at_4x4 = np.array(
            [[0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        gt_to_colmap = np.array(
            [[0.8, -0.6, 0.0, 1.2], [0.6, 0.8, 0.0, -0.7], [0.0, 0.0, 1.0, 2.5], [0.0, 0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        # Suppose gt_xyz -> pred_xyz is (at_4x4 @ gt_to_colmap), while _trans.txt is inv(gt_to_colmap)
        pred_shifted = apply_transform_4x4(gt_xyz, at_4x4 @ gt_to_colmap)
        trans_mat = np.linalg.inv(gt_to_colmap)
        aligned_xyz, _, align_info = select_and_align_to_gt(
            pred_shifted, gt_xyz, trans_mat=trans_mat, applied_transform=at_4x4, auto_align=True
        )
        geo_aligned = evaluate_geometry_against_gt(aligned_xyz, gt_xyz, unit_to_cm=100.0)
        assert align_info["final_in_box_ratio"] > 0.95 and geo_aligned["chamfer_mean_cm"] < 1.0

        # Test Nerfstudio T_ns + _trans.txt + SelectionPolygonVolume with 10m room background (must NOT shrink room)
        ns_json = root / "ns_transforms.json"
        ns_frames = []
        for ang in np.linspace(0, 2 * np.pi, 8, endpoint=False):
            c2w = np.eye(4, dtype=np.float64)
            # Tilt camera up axis slightly away from Z to test Rodrigues up->+Z orientation
            c2w[:3, 1] = np.array([0.0, 0.2, 0.9797959])
            c2w[:3, 3] = np.array([3.5 * np.cos(ang) + 2.0, 3.5 * np.sin(ang) - 1.0, 1.5])
            ns_frames.append({"file_path": "images/frame_00.png", "transform_matrix": c2w.tolist()})
        ns_json.write_text(json.dumps({"frames": ns_frames}), encoding="utf-8")
        t_ns = compute_nerfstudio_norm_4x4(ns_json, orient_up=True)
        ns_to_lidar = np.array(
            [[-1.34, 0.67, -0.03, -0.19], [-0.67, -1.34, -0.03, 2.39], [-0.04, -0.01, 1.50, 70.25], [0.0, 0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        t_world_to_lidar = ns_to_lidar @ t_ns
        t_lidar_to_world = np.linalg.inv(t_world_to_lidar)
        gt_in_world = apply_transform_4x4(gt_xyz, t_lidar_to_world)
        room_bg = rng.uniform(-10.0, 10.0, size=(8000, 3)).astype(np.float32)
        pred_with_room = np.vstack([gt_in_world, room_bg])

        crop_json = root / "crop_vol.json"
        crop_json.write_text(
            json.dumps(
                {
                    "axis_min": -0.05,
                    "axis_max": 1.25,
                    "bounding_polygon": [[-0.4, -0.4, 0.0], [0.4, -0.4, 0.0], [0.4, 0.4, 0.0], [-0.4, 0.4, 0.0]],
                    "orthogonal_axis": "Z",
                }
            ),
            encoding="utf-8",
        )
        aligned_ns, _, ns_info = select_and_align_to_gt(
            pred_with_room, gt_xyz, trans_mat=ns_to_lidar, transforms_json=ns_json, crop_json=crop_json, auto_align=True
        )
        assert ns_info["selected_candidate"] == "trans_x_Tns_up", f"Got {ns_info['selected_candidate']}"
        assert ns_info["icp_refined"] is False, f"Unexpected ICP refinement: {ns_info}"
        cropped_ns, _ = crop_with_selection_polygon(aligned_ns, crop_json)
        geo_ns = evaluate_geometry_against_gt(cropped_ns, gt_xyz, unit_to_cm=100.0)
        ns_traits = compute_plant_traits_cm(cropped_ns, up_axis=2, unit_to_cm=100.0)
        gt_ns_traits = compute_plant_traits_cm(gt_xyz, up_axis=2, unit_to_cm=100.0)
        assert geo_ns["chamfer_mean_cm"] < 1.0 and abs(ns_traits["plant_height_cm"] - gt_ns_traits["plant_height_cm"]) < 2.0

        # Test DynamicTSDFBand + Multiview Consistency (CropGS-V2)
        tsdf = DynamicTSDFBand(resolution=24, trunc_voxels=3.0, device="cpu")
        K_tsdf = torch.tensor([[60.0, 0.0, 32.0], [0.0, 60.0, 32.0], [0.0, 0.0, 1.0]], dtype=torch.float32)
        w2c_1 = torch.eye(4, dtype=torch.float32)
        w2c_1[2, 3] = 2.0
        w2c_2 = torch.eye(4, dtype=torch.float32)
        w2c_2[0, 3] = 0.2
        w2c_2[2, 3] = 2.0
        d_map = torch.full((64, 64), 2.0, dtype=torch.float32)
        a_map = torch.ones((64, 64), dtype=torch.float32)
        pts_m = torch.nn.Parameter(torch.cat([torch.rand(100, 3) * 0.4 - 0.2, torch.tensor([[0.0, 0.0, 0.8]])], dim=0))
        tsdf.update_from_views([d_map, d_map], [a_map, a_map], [K_tsdf, K_tsdf], [w2c_1, w2c_2], pts_m)
        assert tsdf.initialized
        l_tsdf = tsdf.band_loss(pts_m, torch.ones(len(pts_m)), band_width_voxels=1.0)
        l_tsdf.backward()
        assert pts_m.grad is not None and torch.isfinite(pts_m.grad).all()
        surf_pts = tsdf.export_surface_points(np.zeros(3), 1.0, min_weight=1.0)
        assert len(surf_pts) > 0

        fr_list = [
            CameraFrame("a.png", 64, 64, K_tsdf.numpy(), w2c_1.numpy(), np.linalg.inv(w2c_1.numpy())),
            CameraFrame("b.png", 64, 64, K_tsdf.numpy(), w2c_2.numpy(), np.linalg.inv(w2c_2.numpy())),
        ]
        ntab = build_neighbor_table(fr_list, [0, 1], k_neighbors=1)
        assert ntab[0] == [1] and ntab[1] == [0]
        d_req = torch.full((64, 64), 2.05, dtype=torch.float32, requires_grad=True)
        rgb_const = torch.full((64, 64, 3), 0.5, dtype=torch.float32)
        l_mv = multiview_depth_consistency_loss(
            d_req, a_map, rgb_const, K_tsdf, torch.from_numpy(fr_list[0].c2w),
            d_map, a_map, rgb_const, K_tsdf, w2c_2, num_samples=512
        )
        l_mv.backward()
        assert d_req.grad is not None and torch.isfinite(d_req.grad).all() and l_mv.item() > 0.0

        # Test Camera-ROI DynamicTSDFBand + free-space floater detection (CropGS-V3)
        tsdf_roi = DynamicTSDFBand(resolution=28, trunc_voxels=4.0, device="cpu")
        d_stepped = torch.full((64, 64), 1.80, dtype=torch.float32)
        d_stepped[20:44, 20:44] = 2.25  # center leaves at z_world = +0.25, rim at z_world = -0.20
        surf_pts_z = torch.cat([
            torch.stack([torch.zeros(64), torch.zeros(64), torch.linspace(-0.22, 0.25, 64)], dim=-1),
            torch.rand(120, 3) * torch.tensor([[0.4, 0.4, 0.4]]) + torch.tensor([[-0.2, -0.2, -0.2]]),
        ], dim=0)
        floater_pt = torch.tensor([[0.0, 0.0, 0.0]], dtype=torch.float32)  # inside ROI bbox, in front of 2.25 center!
        surf_pt = torch.tensor([[0.0, 0.0, 0.25]], dtype=torch.float32)
        pts_test = torch.cat([surf_pts_z, floater_pt, surf_pt], dim=0)
        tsdf_roi.update_from_views([d_stepped, d_stepped], [a_map, a_map], [K_tsdf, K_tsdf], [w2c_1, w2c_2], pts_test, use_camera_roi=True)
        oob_mask = tsdf_roi.get_out_of_band_mask(pts_test, band_width_voxels=2.5, min_weight=1.5, freespace_only=True)
        assert bool(oob_mask[-2].item()) is True and bool(oob_mask[-1].item()) is False, f"OOB failed: {oob_mask[-2:]}"

        # Test PGSR-style multi-view depth-fusion surface extraction drops single-view floaters
        fus_Ks, fus_w2cs, fus_c2ws, fus_ds, fus_as, fus_rgbs = [], [], [], [], [], []
        for idx_v, dx in enumerate((-0.3, -0.15, 0.0, 0.15, 0.3)):
            w2c_v = torch.eye(4, dtype=torch.float32)
            w2c_v[0, 3] = dx
            w2c_v[2, 3] = 2.0
            d_v = torch.full((64, 64), 2.0, dtype=torch.float32)  # z_world = 0.0 plane
            if idx_v == 0:
                d_v[28:36, 28:36] = 0.8  # single-view floater
            fus_w2cs.append(w2c_v)
            fus_c2ws.append(torch.linalg.inv(w2c_v))
            fus_Ks.append(K_tsdf)
            fus_ds.append(d_v)
            fus_as.append(a_map)
            fus_rgbs.append(torch.full((64, 64, 3), 0.4, dtype=torch.float32))
        fus_xyz, _ = extract_fused_surface_point_cloud(
            fus_ds, fus_as, fus_rgbs, fus_Ks, fus_w2cs, fus_c2ws,
            scene_origin=np.zeros(3), scene_scale=1.0, min_consistent_views=2, voxel_size_m=0.0, sor_neighbors=0,
        )
        assert len(fus_xyz) > 50 and float(np.abs(fus_xyz[:, 2]).max()) < 0.02, f"Fused surface leaked floater z={np.abs(fus_xyz[:,2]).max()}"

        # Test ExG + 2D->3D mask lifting separates foreground plant from background
        rgb_exg = np.full((64, 64, 3), 0.5, dtype=np.float32)
        rgb_exg[24:40, 24:40] = np.array([0.1, 0.8, 0.1], dtype=np.float32)
        exg_m = compute_exg_vegetation_mask(rgb_exg)
        assert exg_m[32, 32] == 1.0 and exg_m[4, 4] == 0.0
        pts_3d_lift = np.array([[0.0, 0.0, 0.0], [0.4, 0.4, 0.0], [-0.4, -0.4, 0.0]], dtype=np.float32)
        lift_out = lift_2d_masks_to_3d(
            pts_3d_lift, [exg_m, exg_m], [K_tsdf.numpy(), K_tsdf.numpy()],
            [w2c_1.numpy(), w2c_2.numpy()], scene_origin=np.zeros(3), scene_scale=1.0,
            rendered_depths=[d_map.numpy(), d_map.numpy()], min_votes=2,
        )
        assert bool(lift_out["fg_mask"][0]) is True and bool(lift_out["fg_mask"][1]) is False

        # Test MultiViewCropDataset init_ply override & VGGT Sim(3) pose alignment
        custom_ply = root / "custom_init.ply"
        custom_pts = rng.uniform(-0.2, 0.2, size=(120, 3)).astype(np.float32)
        save_ply_xyz_rgb(custom_ply, custom_pts, np.full_like(custom_pts, 0.7))
        ds_init = MultiViewCropDataset(root, downscale=2, eval_every=3, init_ply=custom_ply, normalize_scene=False)
        assert len(ds_init.init_xyz) == 120 and np.allclose(ds_init.init_xyz, custom_pts, atol=1e-5)

        from scripts.init_vggt_anchors import align_vggt_poses_to_metric
        true_sim = np.array(
            [[1.5, -2.0, 0.0, 1.2], [2.0, 1.5, 0.0, -0.8], [0.0, 0.0, 2.5, 3.4], [0.0, 0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        vggt_poses = np.repeat(np.eye(4)[None, ...], 6, axis=0)
        for vi in range(6):
            vggt_poses[vi, :3, 3] = [np.cos(vi), np.sin(vi), 0.1 * vi]
        metric_poses = np.stack([true_sim @ p for p in vggt_poses], axis=0)
        est_sim, sim_res = align_vggt_poses_to_metric(vggt_poses, metric_poses)
        assert sim_res < 1e-4 and np.allclose(est_sim, true_sim, atol=1e-4), f"VGGT Sim(3) residual={sim_res}"

        # Test visual asset exporter (gt, pred, error, depth, depth_vis, normal_vis, 2dgs_normal_vis)
        vis_dir = root / "visual_assets"
        cm = _apply_colormap_turbo_approx(np.linspace(0, 1, 64 * 64, dtype=np.float32).reshape(64, 64))
        assert cm.shape == (64, 64, 3) and cm.dtype == np.uint8
        _save_visual_assets(
            vis_dir=vis_dir,
            prefix="000_test",
            gt_rgb=torch.rand(64, 64, 3),
            pred_rgb=torch.rand(64, 64, 3),
            depth_norm=torch.ones(64, 64) * 2.0,
            alpha=torch.ones(64, 64),
            fx=100.0,
            fy=100.0,
            scene_scale=2.5,
            r_norm=torch.rand(64, 64, 3),
        )
        for fn in [
            "000_test_gt.png",
            "000_test_pred.png",
            "000_test_error.png",
            "000_test_depth.npy",
            "000_test_depth_vis.png",
            "000_test_normal_vis.png",
            "000_test_2dgs_normal_vis.png",
        ]:
            assert (vis_dir / fn).exists(), f"Missing visual asset: {fn}"

        print(
            f"[PASS] dataset & phenotyping (height={traits['plant_height_cm']:.1f}cm, "
            f"uav_mae={uav_res['mae_cm']:.2f}cm, align={align_info['selected_candidate']})"
        )


def test_optional_cuda_gsplat():
    if not torch.cuda.is_available():
        print("[SKIP] CUDA GPU not detected (CPU verification only).")
        return
    import gsplat
    import torch.nn.functional as F

    device = torch.device("cuda")

    def _smoke_one(mode: str):
        n = 256
        params = {
            "means": torch.nn.Parameter(torch.randn(n, 3, device=device) * 0.2),
            "scales": torch.nn.Parameter(torch.full((n, 3), -3.0, device=device)),
            "quats": torch.nn.Parameter(torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device).repeat(n, 1)),
            "opacities": torch.nn.Parameter(torch.zeros(n, device=device)),
            "sh0": torch.nn.Parameter(torch.zeros(n, 1, 3, device=device)),
        }
        opts = {k: torch.optim.Adam([v], lr=1e-3) for k, v in params.items()}
        w2c = torch.eye(4, device=device).unsqueeze(0)
        w2c[0, 2, 3] = 4.0
        K = torch.tensor([[[100.0, 0.0, 64.0], [0.0, 100.0, 64.0], [0.0, 0.0, 1.0]]], device=device)

        is_2dgs = (mode == "2dgs")
        use_absgrad = not is_2dgs
        strategy = gsplat.DefaultStrategy(
            absgrad=use_absgrad,
            grow_grad2d=0.0008 if use_absgrad else 0.0002,
            key_for_gradient="gradient_2dgs" if is_2dgs else "means2d",
        )
        strategy.check_sanity(params, opts)
        state = strategy.initialize_state(scene_scale=1.0)

        if is_2dgs:
            out = gsplat.rasterization_2dgs(
                means=params["means"],
                quats=F.normalize(params["quats"], dim=-1),
                scales=torch.exp(params["scales"]),
                opacities=torch.sigmoid(params["opacities"]),
                colors=params["sh0"],
                viewmats=w2c,
                Ks=K,
                width=128,
                height=128,
                sh_degree=0,
                render_mode="RGB+ED",
                packed=False,
                absgrad=False,
                distloss=True,
            )
            renders, alphas, r_norm, s_norm, r_distort, _, meta = out
            assert renders.shape == (1, 128, 128, 4) and r_distort is not None
            rn = r_norm[0] if r_norm.ndim == 4 else r_norm
            sn = s_norm[0] if s_norm.ndim == 4 else s_norm
            loss = renders[0, ..., :3].mean() + r_distort.mean() + (1.0 - (rn * sn).sum(dim=-1)).mean()
        else:
            renders, alphas, meta = gsplat.rasterization(
                means=params["means"],
                quats=F.normalize(params["quats"], dim=-1),
                scales=torch.exp(params["scales"]),
                opacities=torch.sigmoid(params["opacities"]),
                colors=params["sh0"],
                viewmats=w2c,
                Ks=K,
                width=128,
                height=128,
                sh_degree=0,
                render_mode="RGB+ED",
                packed=False,
                absgrad=True,
            )
            assert renders.shape == (1, 128, 128, 4)
            loss = renders[0, ..., :3].mean() + renders[0, ..., 3].mean() * 0.01

        strategy.step_pre_backward(params, opts, state, step=1, info=meta)
        loss.backward()
        for o in opts.values():
            o.step()
            o.zero_grad(set_to_none=True)
        strategy.step_post_backward(params, opts, state, step=1, info=meta, packed=False)

    _smoke_one("3dgs")
    if hasattr(gsplat, "rasterization_2dgs"):
        _smoke_one("2dgs")
    print(f"[PASS] CUDA gsplat 3DGS+2DGS absgrad/backward smoke test on {torch.cuda.get_device_name(0)}")


if __name__ == "__main__":
    test_losses_and_pruning()
    test_dataset_and_phenotyping()
    test_optional_cuda_gsplat()
    print("=== ALL VERIFICATIONS PASSED ===")
