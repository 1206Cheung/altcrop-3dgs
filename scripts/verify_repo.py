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
    compute_plant_traits_cm,
    evaluate_geometry_against_gt,
    evaluate_uav3dcrop_plots,
)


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
    rem, keep = prune_low_importance_gaussians(params, opts, imp, prune_ratio=0.15, min_vis_views=2, vis_count=torch.full((2000,), 5.0))
    assert rem > 0 and keep == 2000 - rem
    assert params["means"].shape[0] == keep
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
        print(f"[PASS] dataset & phenotyping (height={traits['plant_height_cm']:.1f}cm, uav_mae={uav_res['mae_cm']:.2f}cm)")


def test_optional_cuda_gsplat():
    if not torch.cuda.is_available():
        print("[SKIP] CUDA GPU not detected (CPU verification only).")
        return
    import gsplat

    device = torch.device("cuda")
    means = torch.randn(256, 3, device=device)
    quats = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device).repeat(256, 1)
    scales = torch.full((256, 3), 0.05, device=device)
    opacities = torch.full((256,), 0.8, device=device)
    colors = torch.rand(256, 3, device=device)
    w2c = torch.eye(4, device=device).unsqueeze(0)
    w2c[0, 2, 3] = 4.0
    K = torch.tensor([[[100.0, 0.0, 64.0], [0.0, 100.0, 64.0], [0.0, 0.0, 1.0]]], device=device)
    renders, alphas, _ = gsplat.rasterization(
        means, quats, scales, opacities, colors, w2c, K, 128, 128, render_mode="RGB+ED", packed=False
    )
    assert renders.shape == (1, 128, 128, 4)
    print(f"[PASS] CUDA gsplat RGB+ED smoke test on {torch.cuda.get_device_name(0)}")


if __name__ == "__main__":
    test_losses_and_pruning()
    test_dataset_and_phenotyping()
    test_optional_cuda_gsplat()
    print("=== ALL VERIFICATIONS PASSED ===")
