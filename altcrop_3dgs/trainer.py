"""Core gsplat 3DGS / 2DGS-Hybrid trainer for multi-view crop reconstruction & phenotyping."""

from __future__ import annotations

import csv
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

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
from altcrop_3dgs.phenotyping.traits import compute_plant_traits_cm


@dataclass
class TrainConfig:
    scene_dir: str
    output_dir: str
    method: str = "cropgs"  # 'baseline' or 'cropgs'
    mode: str = "3dgs"  # '3dgs' or '2dgs'
    steps: int = 15_000
    downscale: int = 1
    eval_every: int = 8
    seed: int = 42
    sh_degree: int = 3
    undistort: bool = False
    depth_dir: Optional[str] = None
    # Photometric weights
    lambda_ssim: float = 0.2
    # CropGS geometric regularization weights (disabled automatically when method == 'baseline')
    geo_warmup_steps: int = 2000
    lambda_monge_normal: float = 0.05
    lambda_depth_smooth: float = 0.02
    lambda_opacity_entropy: float = 0.002
    lambda_scale_aniso: float = 0.005
    lambda_depth_sup: float = 0.05  # Used only when ground-truth/prior depth maps exist
    lambda_2dgs_normal: float = 0.05
    lambda_2dgs_distort: float = 0.01
    # Optical-importance pruning (controls floaters & guarantees <200ms render latency)
    prune_step: int = 10_500
    prune_ratio: float = 0.15
    min_vis_views: int = 2
    stop_densify_step: int = 10_000
    # Export & evaluation
    save_renders: int = 6
    export_min_opacity: float = 0.25
    log_every: int = 250
    val_every: int = 1000
    val_num_views: int = 4
    save_checkpoint: bool = True


_TURBO_STOPS = np.array(
    [
        [0.18995, 0.07176, 0.23217],
        [0.25107, 0.25237, 0.63374],
        [0.14573, 0.56625, 0.90376],
        [0.13199, 0.80586, 0.68065],
        [0.54192, 0.96094, 0.27848],
        [0.95887, 0.82297, 0.14767],
        [0.95603, 0.42228, 0.09562],
        [0.47960, 0.01583, 0.01055],
    ],
    dtype=np.float32,
)


def _apply_colormap_turbo_approx(x01: np.ndarray) -> np.ndarray:
    """Map [0, 1] float array (H, W) -> perceptual RGB uint8 (H, W, 3) without matplotlib."""
    x = np.clip(x01.astype(np.float32), 0.0, 1.0) * (len(_TURBO_STOPS) - 1)
    idx0 = np.floor(x).astype(np.int32)
    idx1 = np.minimum(idx0 + 1, len(_TURBO_STOPS) - 1)
    frac = (x - idx0)[..., None]
    rgb = _TURBO_STOPS[idx0] * (1.0 - frac) + _TURBO_STOPS[idx1] * frac
    return np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)


@torch.no_grad()
def _save_visual_assets(
    vis_dir: Path,
    prefix: str,
    gt_rgb: torch.Tensor,
    pred_rgb: torch.Tensor,
    depth_norm: torch.Tensor,
    alpha: torch.Tensor,
    fx: float,
    fy: float,
    scene_scale: float,
    r_norm: Optional[torch.Tensor] = None,
) -> None:
    """Save separate publication-ready GT, Pred, L1 error, metric depth, and normal renders."""
    vis_dir.mkdir(parents=True, exist_ok=True)
    gt_np = gt_rgb.clamp(0.0, 1.0).detach().cpu().numpy()
    pred_np = pred_rgb.clamp(0.0, 1.0).detach().cpu().numpy()
    Image.fromarray((gt_np * 255.0).astype(np.uint8)).save(vis_dir / f"{prefix}_gt.png")
    Image.fromarray((pred_np * 255.0).astype(np.uint8)).save(vis_dir / f"{prefix}_pred.png")

    # Amplified L1 residual heatmap (5x error scale)
    err_l1 = np.abs(gt_np - pred_np).mean(axis=-1)
    err_vis = _apply_colormap_turbo_approx(np.clip(err_l1 * 5.0, 0.0, 1.0))
    Image.fromarray(err_vis).save(vis_dir / f"{prefix}_error.png")

    # Metric depth (.npy) + robust 2%-98% colormap visualization
    depth_m = (depth_norm.detach().cpu().numpy() * float(scene_scale)).astype(np.float32)
    np.save(vis_dir / f"{prefix}_depth.npy", depth_m)
    alpha_np = alpha.detach().cpu().numpy()
    fg = (alpha_np > 0.1) & np.isfinite(depth_m) & (depth_m > 0.0)
    if fg.any():
        d_lo, d_hi = np.percentile(depth_m[fg], [2.0, 98.0])
        d_norm = np.clip((depth_m - d_lo) / max(float(d_hi - d_lo), 1e-6), 0.0, 1.0)
        d_vis = _apply_colormap_turbo_approx(d_norm)
        d_vis[~fg] = 0
    else:
        d_vis = np.zeros((*depth_m.shape, 3), dtype=np.uint8)
    Image.fromarray(d_vis).save(vis_dir / f"{prefix}_depth_vis.png")

    # Monge surface normals from expected depth
    monge_n = depth_to_monge_normals(depth_norm.detach(), fx=fx, fy=fy)
    monge_np = ((monge_n.cpu().numpy() * 0.5 + 0.5).clip(0.0, 1.0) * 255.0).astype(np.uint8)
    Image.fromarray(monge_np).save(vis_dir / f"{prefix}_normal_vis.png")

    if r_norm is not None:
        rn = r_norm[0] if r_norm.ndim == 4 else r_norm
        rn_norm = F.normalize(rn.detach(), dim=-1)
        rn_np = ((rn_norm.cpu().numpy() * 0.5 + 0.5).clip(0.0, 1.0) * 255.0).astype(np.uint8)
        Image.fromarray(rn_np).save(vis_dir / f"{prefix}_2dgs_normal_vis.png")


def _rgb_to_sh0(rgb: torch.Tensor) -> torch.Tensor:
    C0 = 0.28209479177387814
    return (rgb - 0.5) / C0


def _knn_init_log_scales(xyz: np.ndarray) -> np.ndarray:
    from scipy.spatial import cKDTree

    tree = cKDTree(xyz)
    dists, _ = tree.query(xyz, k=min(4, len(xyz)), workers=-1)
    if dists.ndim == 2 and dists.shape[1] > 1:
        mean_d = dists[:, 1:].mean(axis=1)
    else:
        mean_d = np.full(len(xyz), 0.01, dtype=np.float64)
    scales = np.clip(mean_d, 1e-4, 0.25).astype(np.float32)
    return np.log(np.repeat(scales[:, None], 3, axis=1))


def _psnr(pred: torch.Tensor, target: torch.Tensor) -> float:
    mse = F.mse_loss(pred, target).item()
    return float(-10.0 * math.log10(max(mse, 1e-10)))


def _init_gaussians(dataset: MultiViewCropDataset, sh_degree: int, device: torch.device) -> Dict[str, torch.nn.Parameter]:
    xyz = dataset.init_xyz
    rgb = dataset.init_rgb
    n = len(xyz)
    means = torch.tensor(xyz, dtype=torch.float32, device=device)
    log_scales = torch.tensor(_knn_init_log_scales(xyz), dtype=torch.float32, device=device)
    quats = torch.zeros((n, 4), dtype=torch.float32, device=device)
    quats[:, 0] = 1.0
    opacities = torch.logit(torch.full((n,), 0.1, dtype=torch.float32, device=device))

    sh_dim = (sh_degree + 1) ** 2
    sh0 = _rgb_to_sh0(torch.tensor(rgb, dtype=torch.float32, device=device)).unsqueeze(1)  # (N, 1, 3)
    shN = torch.zeros((n, sh_dim - 1, 3), dtype=torch.float32, device=device)

    return {
        "means": torch.nn.Parameter(means),
        "scales": torch.nn.Parameter(log_scales),
        "quats": torch.nn.Parameter(quats),
        "opacities": torch.nn.Parameter(opacities),
        "sh0": torch.nn.Parameter(sh0),
        "shN": torch.nn.Parameter(shN),
    }


def _build_optimizers(params: Dict[str, torch.nn.Parameter], scene_extent: float) -> Dict[str, torch.optim.Optimizer]:
    lrs = {
        "means": 1.6e-4 * scene_extent,
        "scales": 5e-3,
        "quats": 1e-3,
        "opacities": 5e-2,
        "sh0": 2.5e-3,
        "shN": 2.5e-3 / 20.0,
    }
    return {k: torch.optim.Adam([v], lr=lrs[k], eps=1e-15) for k, v in params.items()}


def _rasterize_frame(
    params: Dict[str, torch.nn.Parameter],
    K: torch.Tensor,
    w2c: torch.Tensor,
    width: int,
    height: int,
    sh_degree: int,
    mode: str = "3dgs",
    absgrad: bool = False,
    distloss: bool = False,
):
    """Render RGB, expected depth, alpha, and optional 2DGS normals/distortion using gsplat."""
    import gsplat

    means = params["means"]
    quats = F.normalize(params["quats"], dim=-1)
    scales = torch.exp(params["scales"])
    opacities = torch.sigmoid(params["opacities"])
    colors = torch.cat([params["sh0"], params["shN"]], dim=1)  # (N, K, 3)

    viewmats = w2c.unsqueeze(0)
    Ks = K.unsqueeze(0)

    if mode == "2dgs" and hasattr(gsplat, "rasterization_2dgs"):
        out = gsplat.rasterization_2dgs(
            means=means,
            quats=quats,
            scales=scales,
            opacities=opacities,
            colors=colors,
            viewmats=viewmats,
            Ks=Ks,
            width=width,
            height=height,
            sh_degree=sh_degree,
            render_mode="RGB+ED",
            packed=False,
            absgrad=absgrad,
            distloss=distloss,
        )
        # gsplat 1.4/1.5 returns (render_colors, render_alphas, render_normals, normals_from_depth, render_distort, render_median, meta)
        def _sq(t):
            return t[0] if (t is not None and t.ndim == 4) else t

        render_colors = out[0][0]
        render_alphas = out[1][0, ..., 0]
        render_normals = _sq(out[2]) if len(out) > 2 else None
        surf_normals = _sq(out[3]) if len(out) > 3 else None
        render_distort = _sq(out[4]) if len(out) > 4 else None
        meta = out[-1]
        rgb = render_colors[..., :3].clamp(0.0, 1.0)
        depth = render_colors[..., 3]
        return rgb, depth, render_alphas, meta, render_normals, surf_normals, render_distort

    # Default 3DGS with expected depth (RGB+ED)
    render_colors, render_alphas, meta = gsplat.rasterization(
        means=means,
        quats=quats,
        scales=scales,
        opacities=opacities,
        colors=colors,
        viewmats=viewmats,
        Ks=Ks,
        width=width,
        height=height,
        sh_degree=sh_degree,
        render_mode="RGB+ED",
        packed=False,
        absgrad=absgrad,
    )
    rgb = render_colors[0, ..., :3].clamp(0.0, 1.0)
    depth = render_colors[0, ..., 3]
    alpha = render_alphas[0, ..., 0]
    return rgb, depth, alpha, meta, None, None, None


def train_and_evaluate(cfg: TrainConfig) -> Dict[str, object]:
    """Run full training, optical-importance pruning, speed/VRAM profiling, evaluation, and metric export."""
    import gsplat

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("gsplat training requires a CUDA GPU (use Google Colab L4).")

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")

    dataset = MultiViewCropDataset(
        scene_dir=cfg.scene_dir,
        downscale=cfg.downscale,
        eval_every=cfg.eval_every,
        undistort=cfg.undistort,
        depth_dir=cfg.depth_dir,
    )
    print(
        f"[Dataset] {cfg.scene_dir} | frames={len(dataset.frames)} "
        f"(train={len(dataset.train_indices)}, test={len(dataset.test_indices)}) | "
        f"init_pts={len(dataset.init_xyz)} | scene_scale={dataset.scene_scale:.4f}",
        flush=True,
    )

    params = _init_gaussians(dataset, cfg.sh_degree, device)
    optimizers = _build_optimizers(params, dataset.scene_extent)

    # Exponential LR decay on means
    lr_init = optimizers["means"].param_groups[0]["lr"]
    lr_final = lr_init * 0.01

    use_2dgs = (cfg.mode == "2dgs" and hasattr(gsplat, "rasterization_2dgs"))
    use_absgrad = (cfg.method == "cropgs" and not use_2dgs)
    strategy = gsplat.DefaultStrategy(
        refine_start_iter=500,
        refine_stop_iter=cfg.stop_densify_step,
        refine_every=100,
        reset_every=3000,
        absgrad=use_absgrad,
        grow_grad2d=0.0008 if use_absgrad else 0.0002,
        key_for_gradient="gradient_2dgs" if use_2dgs else "means2d",
    )
    strategy.check_sanity(params, optimizers)
    strategy_state = strategy.initialize_state(scene_scale=dataset.scene_extent)

    # Track multi-view visibility statistics for optical-importance pruning
    accum_vis_weight = torch.zeros(len(params["means"]), dtype=torch.float32, device=device)
    vis_count = torch.zeros(len(params["means"]), dtype=torch.float32, device=device)
    vis_start = cfg.stop_densify_step if cfg.prune_step > cfg.stop_densify_step else max(cfg.prune_step - 500, 1)

    torch.cuda.reset_peak_memory_stats(device)
    t_start = time.time()
    rng = np.random.default_rng(cfg.seed)
    train_ids = dataset.train_indices
    eval_ids = dataset.test_indices if dataset.test_indices else dataset.train_indices[:8]
    if cfg.val_num_views > 0 and len(eval_ids) > cfg.val_num_views:
        val_pick = np.linspace(0, len(eval_ids) - 1, cfg.val_num_views, dtype=int)
        val_ids = [eval_ids[i] for i in val_pick]
    else:
        val_ids = list(eval_ids)

    history_path = out_dir / "train_history.csv"
    history_fields = [
        "step",
        "elapsed_sec",
        "num_gaussians",
        "lr_means",
        "loss_total",
        "loss_l1",
        "loss_ssim",
        "loss_mask",
        "loss_monge",
        "loss_depth_smooth",
        "loss_opacity_ent",
        "loss_scale_aniso",
        "loss_depth_sup",
        "loss_2dgs_normal",
        "loss_2dgs_distort",
        "val_psnr",
        "val_ssim",
    ]
    history_f = open(history_path, "w", newline="", encoding="utf-8")
    history_writer = csv.DictWriter(history_f, fieldnames=history_fields)
    history_writer.writeheader()
    history_f.flush()

    try:
        for step in range(1, cfg.steps + 1):
            # Update means learning rate
            t_frac = step / float(cfg.steps)
            lr_cur = lr_init * ((lr_final / lr_init) ** t_frac)
            optimizers["means"].param_groups[0]["lr"] = lr_cur
            active_sh = min(cfg.sh_degree, step // 1000)

            idx = int(rng.choice(train_ids))
            fr = dataset.frames[idx]
            gt_rgb_np, mask_np, gt_depth_np = dataset.load_frame_tensors(idx, cache=True)

            gt_rgb = torch.from_numpy(gt_rgb_np).to(device)
            K_t = torch.from_numpy(fr.K).to(device)
            w2c_t = torch.from_numpy(fr.w2c).to(device)

            densifying = step < cfg.stop_densify_step
            use_distloss = use_2dgs and cfg.method == "cropgs" and cfg.lambda_2dgs_distort > 0
            rgb, depth, alpha, meta, r_norm, s_norm, r_distort = _rasterize_frame(
                params,
                K_t,
                w2c_t,
                fr.width,
                fr.height,
                sh_degree=active_sh,
                mode=cfg.mode,
                absgrad=(use_absgrad and densifying),
                distloss=use_distloss,
            )
            if densifying:
                strategy.step_pre_backward(params=params, optimizers=optimizers, state=strategy_state, step=step, info=meta)

            # Photometric loss (foreground masked if masks exist)
            v_mask = 0.0
            if mask_np is not None:
                mask_t = torch.from_numpy(mask_np).to(device)
                l1 = (rgb - gt_rgb).abs().mean(dim=-1)
                loss_l1 = (l1 * mask_t).sum() / (mask_t.sum() + 1e-6)
                loss_ssim = ssim_loss(rgb * mask_t[..., None], gt_rgb * mask_t[..., None])
                # Encourage clean alpha silhouette against mask
                loss_mask = F.l1_loss(alpha, mask_t)
                v_mask = float(loss_mask.item())
                loss = (1.0 - cfg.lambda_ssim) * loss_l1 + cfg.lambda_ssim * loss_ssim + 0.1 * loss_mask
            else:
                loss_l1 = F.l1_loss(rgb, gt_rgb)
                loss_ssim = ssim_loss(rgb, gt_rgb)
                loss = (1.0 - cfg.lambda_ssim) * loss_l1 + cfg.lambda_ssim * loss_ssim

            v_l1 = float(loss_l1.item())
            v_ssim = float(loss_ssim.item())
            v_monge = 0.0
            v_ds = 0.0
            v_ent = 0.0
            v_aniso = 0.0
            v_dsup = 0.0
            v_2d_n = 0.0
            v_2d_d = 0.0

            # CropGS geometric & occlusion-aware regularizers
            if cfg.method == "cropgs" and step >= cfg.geo_warmup_steps:
                ramp = min(1.0, (step - cfg.geo_warmup_steps) / 1000.0)
                if cfg.lambda_monge_normal > 0:
                    l_monge = monge_normal_consistency_loss(
                        depth, gt_rgb, fx=float(fr.K[0, 0]), fy=float(fr.K[1, 1]), alpha=alpha
                    )
                    v_monge = float(l_monge.item())
                    loss = loss + ramp * cfg.lambda_monge_normal * l_monge
                if cfg.lambda_depth_smooth > 0:
                    l_ds = edge_aware_depth_smoothness_loss(depth, gt_rgb, alpha=alpha)
                    v_ds = float(l_ds.item())
                    loss = loss + ramp * cfg.lambda_depth_smooth * l_ds
                if cfg.lambda_opacity_entropy > 0:
                    l_ent = opacity_entropy_loss(torch.sigmoid(params["opacities"]))
                    v_ent = float(l_ent.item())
                    loss = loss + ramp * cfg.lambda_opacity_entropy * l_ent
                if cfg.lambda_scale_aniso > 0:
                    l_aniso = scale_anisotropy_loss(params["scales"])
                    v_aniso = float(l_aniso.item())
                    loss = loss + ramp * cfg.lambda_scale_aniso * l_aniso
                if gt_depth_np is not None and cfg.lambda_depth_sup > 0:
                    gt_d = torch.from_numpy(gt_depth_np).to(device)
                    valid = torch.isfinite(gt_d) & (gt_d > 1e-4) & (gt_d < 1e4) & (alpha.detach() > 0.5)
                    if valid.any():
                        l_dsup = F.l1_loss(depth[valid], gt_d[valid])
                        v_dsup = float(l_dsup.item())
                        loss = loss + ramp * cfg.lambda_depth_sup * l_dsup
                if cfg.mode == "2dgs" and r_norm is not None and s_norm is not None:
                    a_w = alpha.detach()
                    n_align = ((1.0 - (r_norm * s_norm).sum(dim=-1)) * a_w).sum() / (a_w.sum() + 1e-6)
                    v_2d_n = float(n_align.item())
                    loss = loss + ramp * cfg.lambda_2dgs_normal * n_align
                if cfg.mode == "2dgs" and r_distort is not None:
                    l_2d_d = r_distort.mean()
                    v_2d_d = float(l_2d_d.item())
                    loss = loss + ramp * cfg.lambda_2dgs_distort * l_2d_d

            loss.backward()

            for opt in optimizers.values():
                opt.step()
                opt.zero_grad(set_to_none=True)

            # Accumulate multi-view visibility for optical-importance pruning
            if cfg.method == "cropgs" and vis_start <= step <= cfg.prune_step:
                n_cur = len(params["means"])
                if len(accum_vis_weight) != n_cur:
                    accum_vis_weight = torch.zeros(n_cur, dtype=torch.float32, device=device)
                    vis_count = torch.zeros(n_cur, dtype=torch.float32, device=device)
                radii = meta.get("radii", None)
                if radii is not None:
                    r_max = radii[0].max(dim=-1).values if radii.ndim == 3 else radii[0]
                    visible = r_max > 0
                    accum_vis_weight[visible] += r_max[visible].float().clamp_max(64.0) / 64.0
                    vis_count[visible] += 1.0

            if densifying:
                strategy.step_post_backward(
                    params=params, optimizers=optimizers, state=strategy_state, step=step, info=meta, packed=False
                )

            # One-shot optical-importance pruning right after densification finishes
            if cfg.method == "cropgs" and step == cfg.prune_step and cfg.prune_ratio > 0:
                if len(accum_vis_weight) == len(params["means"]):
                    imp = compute_optical_importance(params["opacities"], params["scales"], accum_vis_weight, vis_count)
                    n_rem, n_keep = prune_low_importance_gaussians(
                        params,
                        optimizers,
                        imp,
                        prune_ratio=cfg.prune_ratio,
                        min_vis_views=cfg.min_vis_views,
                        vis_count=vis_count,
                        strategy_state=strategy_state,
                    )
                    print(f"[Step {step}] Optical-importance pruning: removed {n_rem}, remaining {n_keep}", flush=True)

            do_val = (
                (cfg.val_every > 0 and step % cfg.val_every == 0)
                or step == cfg.prune_step
                or step == cfg.steps
            )
            do_log = (
                step == 1
                or (cfg.log_every > 0 and step % cfg.log_every == 0)
                or step == cfg.prune_step - 1
                or step == cfg.prune_step
                or step == cfg.steps
                or do_val
            )
            if do_log:
                val_psnr_str, val_ssim_str = "", ""
                if do_val and val_ids:
                    vps, vss = [], []
                    with torch.no_grad():
                        for v_idx in val_ids:
                            vfr = dataset.frames[v_idx]
                            vgt_np, _, _ = dataset.load_frame_tensors(v_idx, cache=False)
                            vgt = torch.from_numpy(vgt_np).to(device)
                            vK = torch.from_numpy(vfr.K).to(device)
                            vw2c = torch.from_numpy(vfr.w2c).to(device)
                            vrgb, _, _, _, _, _, _ = _rasterize_frame(
                                params, vK, vw2c, vfr.width, vfr.height, sh_degree=active_sh, mode=cfg.mode, absgrad=False, distloss=False
                            )
                            vps.append(_psnr(vrgb, vgt))
                            vss.append(float(1.0 - ssim_loss(vrgb, vgt).item()))
                    val_psnr_str = f"{float(np.mean(vps)):.4f}"
                    val_ssim_str = f"{float(np.mean(vss)):.5f}"

                history_writer.writerow(
                    {
                        "step": step,
                        "elapsed_sec": f"{time.time() - t_start:.2f}",
                        "num_gaussians": len(params["means"]),
                        "lr_means": f"{lr_cur:.8e}",
                        "loss_total": f"{loss.item():.6f}",
                        "loss_l1": f"{v_l1:.6f}",
                        "loss_ssim": f"{v_ssim:.6f}",
                        "loss_mask": f"{v_mask:.6f}",
                        "loss_monge": f"{v_monge:.6f}",
                        "loss_depth_smooth": f"{v_ds:.6f}",
                        "loss_opacity_ent": f"{v_ent:.6f}",
                        "loss_scale_aniso": f"{v_aniso:.6f}",
                        "loss_depth_sup": f"{v_dsup:.6f}",
                        "loss_2dgs_normal": f"{v_2d_n:.6f}",
                        "loss_2dgs_distort": f"{v_2d_d:.6f}",
                        "val_psnr": val_psnr_str,
                        "val_ssim": val_ssim_str,
                    }
                )
                history_f.flush()

            if step % 1000 == 0 or step == 1 or step == cfg.steps:
                print(
                    f"[Step {step:5d}/{cfg.steps}] loss={loss.item():.4f} | l1={v_l1:.4f} | #GS={len(params['means'])}",
                    flush=True,
                )
    finally:
        history_f.close()

    train_time_sec = time.time() - t_start
    peak_train_vram_mb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)

    # Evaluate on held-out test views + measure inference latency (<200ms KPI!)
    lpips_fn = None
    try:
        import lpips as lpips_lib

        lpips_fn = lpips_lib.LPIPS(net="alex").to(device).eval()
    except Exception:
        pass

    psnrs, ssims, lpipss, render_ms_list = [], [], [], []
    per_view_metrics: List[Dict[str, object]] = []
    render_dir = out_dir / "test_renders"
    vis_dir = out_dir / "visual_assets"
    render_dir.mkdir(exist_ok=True)
    vis_dir.mkdir(exist_ok=True)

    torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad():
        for k_idx, idx in enumerate(eval_ids):
            fr = dataset.frames[idx]
            gt_rgb_np, _, _ = dataset.load_frame_tensors(idx, cache=False)
            gt_rgb = torch.from_numpy(gt_rgb_np).to(device)
            K_t = torch.from_numpy(fr.K).to(device)
            w2c_t = torch.from_numpy(fr.w2c).to(device)

            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            rgb, depth, alpha, _, r_norm, _, _ = _rasterize_frame(
                params,
                K_t,
                w2c_t,
                fr.width,
                fr.height,
                sh_degree=cfg.sh_degree,
                mode=cfg.mode,
                absgrad=False,
                distloss=False,
            )
            torch.cuda.synchronize(device)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if k_idx > 0:  # skip first warmup render
                render_ms_list.append(dt_ms)

            v_psnr = _psnr(rgb, gt_rgb)
            v_ssim_val = float(1.0 - ssim_loss(rgb, gt_rgb).item())
            v_lpips_val = None
            psnrs.append(v_psnr)
            ssims.append(v_ssim_val)
            if lpips_fn is not None:
                p_in = rgb.permute(2, 0, 1).unsqueeze(0) * 2.0 - 1.0
                g_in = gt_rgb.permute(2, 0, 1).unsqueeze(0) * 2.0 - 1.0
                v_lpips_val = float(lpips_fn(p_in, g_in).item())
                lpipss.append(v_lpips_val)

            per_view_metrics.append(
                {
                    "view_idx": int(idx),
                    "name": fr.name,
                    "width": int(fr.width),
                    "height": int(fr.height),
                    "psnr": v_psnr,
                    "ssim": v_ssim_val,
                    "lpips": v_lpips_val,
                    "render_ms": dt_ms,
                }
            )

            if k_idx < cfg.save_renders:
                side = torch.cat([gt_rgb, rgb], dim=1).clamp(0, 1).cpu().numpy()
                Image.fromarray((side * 255).astype(np.uint8)).save(render_dir / f"{k_idx:03d}_{fr.name}.png")
                _save_visual_assets(
                    vis_dir=vis_dir,
                    prefix=f"{k_idx:03d}_{Path(fr.name).stem}",
                    gt_rgb=gt_rgb,
                    pred_rgb=rgb,
                    depth_norm=depth,
                    alpha=alpha,
                    fx=float(fr.K[0, 0]),
                    fy=float(fr.K[1, 1]),
                    scene_scale=float(dataset.scene_scale),
                    r_norm=r_norm,
                )

    (out_dir / "per_view_metrics.json").write_text(json.dumps(per_view_metrics, indent=2), encoding="utf-8")

    peak_infer_vram_mb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
    mean_render_ms = float(np.mean(render_ms_list)) if render_ms_list else 0.0
    fps = (1000.0 / mean_render_ms) if mean_render_ms > 0 else 0.0

    # Export clean metric-scale 3D point cloud & basic architectural traits
    xyz_metric, rgb_metric = extract_metric_point_cloud(
        means_norm=params["means"],
        opacities_logit=params["opacities"],
        log_scales=params["scales"],
        sh0=params["sh0"],
        scene_origin=dataset.scene_origin,
        scene_scale=dataset.scene_scale,
        min_opacity=cfg.export_min_opacity,
    )
    ply_path = out_dir / "point_cloud_metric.ply"
    save_ply_xyz_rgb(ply_path, xyz_metric, rgb_metric)
    traits = compute_plant_traits_cm(xyz_metric, up_axis=2, unit_to_cm=100.0)

    ckpt_path = None
    if cfg.save_checkpoint:
        ckpt_path = out_dir / "gaussians_final.pt"
        torch.save(
            {
                "params": {k: v.detach().cpu() for k, v in params.items()},
                "scene_origin": dataset.scene_origin.tolist(),
                "scene_scale": float(dataset.scene_scale),
                "mode": cfg.mode,
                "method": cfg.method,
                "sh_degree": cfg.sh_degree,
                "steps": cfg.steps,
            },
            ckpt_path,
        )

    metrics = {
        "scene_dir": str(cfg.scene_dir),
        "method": cfg.method,
        "mode": cfg.mode,
        "steps": cfg.steps,
        "downscale": cfg.downscale,
        "seed": cfg.seed,
        "psnr": float(np.mean(psnrs)),
        "ssim": float(np.mean(ssims)),
        "lpips": float(np.mean(lpipss)) if lpipss else None,
        "num_gaussians": int(len(params["means"])),
        "num_exported_points": int(len(xyz_metric)),
        "mean_render_ms": mean_render_ms,
        "fps": fps,
        "realtime_200ms_kpi_pass": bool(mean_render_ms < 200.0),
        "train_time_sec": train_time_sec,
        "peak_train_vram_mb": peak_train_vram_mb,
        "peak_infer_vram_mb": peak_infer_vram_mb,
        "scene_origin": dataset.scene_origin.tolist(),
        "scene_scale": float(dataset.scene_scale),
        "traits_raw_scene_frame": traits,
        "artifacts": {
            "train_history_csv": "train_history.csv",
            "per_view_metrics_json": "per_view_metrics.json",
            "visual_assets_dir": "visual_assets",
            "point_cloud_metric_ply": "point_cloud_metric.ply",
            "checkpoint_pt": "gaussians_final.pt" if ckpt_path is not None else None,
        },
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(
        f"[DONE] PSNR={metrics['psnr']:.2f} dB | SSIM={metrics['ssim']:.4f} | "
        f"#GS={metrics['num_gaussians']} | {mean_render_ms:.2f} ms ({fps:.1f} FPS) | "
        f"VRAM(train/infer)={peak_train_vram_mb:.0f}/{peak_infer_vram_mb:.0f} MB",
        flush=True,
    )
    return metrics
