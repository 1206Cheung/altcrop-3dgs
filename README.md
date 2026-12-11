# AltCrop-3DGS: Multi-View 3D/2D Gaussian Splatting & Centimeter-Level Crop Phenotyping

面向老缅泰地区替代种植智能监管（路线 1）的多视角替代作物三维重建与厘米级表型性状计算框架：
- **核心痛点**：野外作物冠层严重遮挡、相似叶片纹理误匹配、漂浮物噪点、单目尺度漂移以及企业平台 `<200 ms` 实时推理约束。
- **核心架构（`CropGS-Hybrid`）**：
  1. **统一多视角数据引擎 (`altcrop_3dgs/data/dataset.py`)**：原生兼容 Nerfstudio `transforms.json`（`Plant-NeRFs`、`UAV3DCrop` RTK 米制坐标）与 COLMAP `sparse/0`（`GaussianPlant`、`Plant3D`、自采 ArUco 标定作物），完整保留可逆物理尺度映射 `(scene_origin, scene_scale)`。
  2. **遮挡与几何耦合正则 (`altcrop_3dgs/geometry/losses.py`)**：融合尺度与分辨率不变的针孔 **Monge 表面法向平滑**、边缘感知对数深度平滑、不透明度二值熵去漂浮物约束及尺度各向异性抑制，并支持原生 **3DGS (`RGB+ED`)** 与 **2DGS Surfel** 双模式切换。
  3. **光学重要性剪枝 (`altcrop_3dgs/geometry/pruning.py`)**：基于多视角可见性与有效不透明度的一次性底端剪枝，清除冠层内部漂浮物并将渲染延迟稳定控制在 **`<200 ms`** 指标以内。
  4. **显式混合点云导出与厘米级表型量化 (`altcrop_3dgs/phenotyping/`)**：自动导出去噪后的真实物理尺度 `.ply` 点云，计算株高/冠幅/投影叶面积/凸包体积（`cm`），并支持与 **LiDAR / 枝叶器官真值（Chamfer / F1@1–5cm）** 及 **`UAV3DCrop` 小区实测厘米级株高** 自动交叉评测。

---

## 仓库目录结构

```text
altcrop-3dgs/
├── altcrop_3dgs/
│   ├── data/dataset.py            # 统一多视角加载器（Nerfstudio + COLMAP + 可逆米制归一化）
│   ├── geometry/losses.py         # Monge 法向、边缘深度平滑、不透明度熵、尺度各向异性正则
│   ├── geometry/pruning.py        # 多视角光学重要性一次性剪枝
│   ├── phenotyping/extract.py     # 高斯到真实尺度显式点云提取 + SOR 统计去噪
│   ├── phenotyping/traits.py      # 厘米级株高/冠幅/体积 + LiDAR Chamfer/F1 + UAV3DCrop 小区评测
│   └── trainer.py                 # gsplat 3DGS / 2DGS 训练、速度/显存剖析与评测闭环
├── scripts/
│   ├── setup_colab.sh             # Colab L4 1 分钟一键环境安装与自检
│   ├── train_scene.py             # 单场景训练与评测 CLI
│   ├── eval_phenotyping.py        # LiDAR/器官真值与 UAV3DCrop 厘米级表型评测 CLI
│   ├── run_baseline_suite_colab.sh# 断点续跑多场景批量实验脚本（自动同步 Google Drive）
│   └── verify_repo.py             # CPU/GPU 契约单元测试
├── notebooks/
│   └── Colab_L4_AltCrop_3DGS_Baseline.ipynb  # 3-Cell 一键启动 Colab L4 实验笔记本
└── docs/
    └── COLAB_L4_RUNBOOK.md        # Colab L4 运行与避坑手册
```

---

## 快速开始（Google Colab L4）

1. 在 Google Drive 中已就绪的 `MyDrive/AltCrop_3DGS_Datasets/` 下双击打开 `Colab_L4_AltCrop_3DGS_Baseline.ipynb`（或从本仓库 `notebooks/` 直接在 Colab 打开）。
2. 按顺序运行 3 个 Cell：
   - **Cell 1**：挂载 Drive + 校验 `NVIDIA L4`；
   - **Cell 2**：拉取本仓库、解压 `Plant-NeRFs`（玉米 + LiDAR 真值）、挂载 `GaussianPlant`、`setup_colab.sh` 秒装 `gsplat` 并跑通 `verify_repo.py`；
   - **Cell 3**：启动 `Plant-NeRFs` Baseline vs `CropGS (3DGS / 2DGS)` 自动实验队列并实时同步结果至 Google Drive。

### 本地单元测试（无需 GPU）
```bash
pip install -e .
python scripts/verify_repo.py
```
