# Google Colab L4 实验运行手册（AltCrop-3DGS）

继承自前期 `uw-3dgs-paper` 的 Colab L4 实战避坑规则，适配全新的 `gsplat` 轻量化架构（无需编译 `tiny-cuda-nn`，1 分钟配好环境）。

## 1. 必守铁律
1. **严格锁定 NVIDIA L4**：Cell 1 必须看到 `NVIDIA L4, 23034 MiB, 8.9`，若自动降级为 T4 立刻断开重连，保证全篇论文速度（`<200 ms`）与显存口径一致。
2. **永远保持干净笔记本**：长训练日志统一通过 `2>&1 | tee -a "$SYNC_DIR/colab_console.log"` 写入 Google Drive，避免浏览器卡死。
3. **GitHub 公开 vs 私有同步策略**：
   - 若 `https://github.com/1206Cheung/altcrop-3dgs` 设为 **Public**，Colab Cell 2 直接 `git clone` 零配置秒拉最新代码；
   - 若设为 **Private**，本地修改后只需一行打包传 Drive 覆盖 `AltCrop_3DGS_Datasets/altcrop_3dgs_code.tar.gz`，Cell 2 会自动回退解压：
     ```powershell
     git archive --format=tar.gz --prefix=altcrop-3dgs/ -o altcrop_3dgs_code.tar.gz HEAD
     ```
4. **自动断点续跑**：`run_baseline_suite_colab.sh` 每跑完 1 组场景立刻把 `metrics.json`、`lidar_eval.json`、`point_cloud_metric.ply` 与 `test_renders/` 同步至 `MyDrive/AltCrop_3DGS_Outputs/baseline_suite/`；12h 断连后重跑即可自动 `[SKIP]` 已完成场景。

## 2. 快速验证（冒烟测试 3 分钟）
在 Cell 3 中把 `STEPS=15000` 临时改为 `STEPS=3000` 跑一轮即可验证端到端训练、点云导出、LiDAR 对齐与厘米级株高误差计算全链路无报错，随后改回 `STEPS=15000` 跑正式基准。
