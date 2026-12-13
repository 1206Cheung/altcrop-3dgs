#!/usr/bin/env python3
"""Contract unit tests for AltCrop-3DGS (runs on CPU locally and full CUDA+gsplat on Colab L4)."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from altcrop_3dgs.data.dataset import MultiViewCropDataset
from altcrop_3dgs.geometry.losses import (
    depth_to_monge_normals,
    edge_aware_depth_smoothness_loss,
    monge_normal_consistency_loss,
    opacity_entropy_loss,
    scale_anisotropy_loss,
    ssim_loss,
)
from altcrop_3dgs.geometry.pruning import compute_optical_importance, prune_low_importance_gaussians
from altcrop_3dgs.phenotyping.extract import extract_metric_point_cloud, save_ply_xyz_rgb
from altcrop_3dgs.phenotyping.traits import (
    apply_transform_4x4,
    compute_plant_traits_cm,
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
    sc = torch.randn(2000, 3, requires_grad=True) * 0.5
    l_ent = opacity_entropy_loss(torch.sigmoid(op))
    l_aniso = scale_anisotropy_loss(sc)
    total = l_ssim + l_monge + l_ds + l_ent + l_aniso
    total.backward()
    assert depth.grad is not None and torch.isfinite(depth.grad).all()

    # Test pruning updates params and Adam state consistently
    params = {"means": torch.nn.Parameter(torch.randn(2000, 3)), "opacities": torch.nn.Parameter(torch.randn(2000)), "scales": torch.nn.Parameter(torch.randn(2000, 3))}
    opts = {k: torch.optim.Adam([v], lr=1e-3) for k, v in params.items()}
    (params["means"].sum() + params["opacities"].sum() + params["scales"].sum()).backward()
    for o in opts.values():
        o.step()
    imp = compute_optical_importance(params["opacities"], params["scales"], torch.rand(2000), torch.full((2000,), 5.0))
    dummy_state = {"grad2d": torch.zeros(2000), "count": torch.zeros(2000), "scene_scale": 1.0}
    rem, keep = prune_low_importance_gaussians(
        params,
        opts,
        imp,
        prune_ratio=0.15,
        min_vis_views=2,
        vis_count=torch.full((2000,), 5.0),
        strategy_state=dummy_state,
    )
    assert rem > 0 and keep == 2000 - rem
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
