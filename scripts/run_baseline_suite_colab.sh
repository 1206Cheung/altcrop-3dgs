#!/usr/bin/env bash
# Resumable Google Colab L4 benchmark runner for AltCrop-3DGS (Route 1).
# Runs Baseline (3DGS) vs CropGS (3DGS) vs CropGS-2DGS on Plant-NeRFs (Maize + LiDAR GT)
# and GaussianPlant (Organ Branch/Leaf GT), syncing every completed run to Google Drive.
#
# Usage:
#   bash scripts/run_baseline_suite_colab.sh \
#     /content/data \
#     /content/outputs \
#     /content/drive/MyDrive/AltCrop_3DGS_Outputs/baseline_suite
set -euo pipefail

DATA_ROOT="${1:-/content/data}"
LOCAL_OUT="${2:-/content/outputs}"
SYNC_DIR="${3:-/content/drive/MyDrive/AltCrop_3DGS_Outputs/baseline_suite}"
STEPS="${STEPS:-15000}"
SEED="${SEED:-42}"
SUITE="${SUITE:-plantnerfs}"  # plantnerfs | gaussianplant | all

mkdir -p "$LOCAL_OUT" "$SYNC_DIR"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-/content/torch_extensions}"
mkdir -p "$TORCH_EXTENSIONS_DIR"
if [ -z "$(ls -A "$TORCH_EXTENSIONS_DIR" 2>/dev/null)" ] && command -v nvidia-smi >/dev/null 2>&1; then
    GPU_CAP="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d '[:space:]')"
    PY_TAG="$(python -c 'import sys; print(f"py{sys.version_info.major}{sys.version_info.minor}")')"
    TORCH_TAG="$(python -c 'import torch; print(torch.__version__.replace("+","_"))')"
    EXT_TAR="$(dirname "$SYNC_DIR")/torch_extensions/sm_${GPU_CAP//./}_${PY_TAG}_${TORCH_TAG}/gsplat_ext.tar"
    if [ -f "$EXT_TAR" ]; then
        echo "[CACHE] Restoring gsplat torch_extensions from $EXT_TAR..."
        tar -xf "$EXT_TAR" -C "$TORCH_EXTENSIONS_DIR"
    fi
fi

run_one_plantnerf() {
    local scene="$1"
    local method="$2"
    local mode="$3"
    local tag="${scene}__${method}_${mode}_s${SEED}"
    local sync_run="$SYNC_DIR/plantnerfs/$tag"
    local local_run="$LOCAL_OUT/plantnerfs/$tag"

    if [ -f "$sync_run/metrics.json" ] && [ -f "$sync_run/lidar_eval.json" ]; then
        echo "[SKIP] Already completed & synced: $tag"
        return 0
    fi

    local img_dir="$DATA_ROOT/Plant-NeRFs/Dataset/Images and Poses/$scene"
    local gt_dir="$DATA_ROOT/Plant-NeRFs/Dataset/Ground Truth Point Clouds And Alignment Matrices/$scene"
    if [ ! -d "$img_dir" ]; then
        echo "[WARN] Missing scene dir: $img_dir — skipping."
        return 0
    fi

    echo "============================================================"
    echo "[RUN] Plant-NeRFs | $scene | method=$method | mode=$mode | steps=$STEPS"
    echo "============================================================"
    mkdir -p "$local_run" "$sync_run"

    python scripts/train_scene.py \
        --scene-dir "$img_dir" \
        --output-dir "$local_run" \
        --method "$method" \
        --mode "$mode" \
        --steps "$STEPS" \
        --downscale 1 \
        --seed "$SEED"

    # Evaluate against LiDAR ground truth + alignment matrix
    local gt_ply="$gt_dir/${scene}.ply"
    local trans_txt="$gt_dir/${scene}_trans.txt"
    if [ -f "$gt_ply" ] && [ -f "$trans_txt" ]; then
        python scripts/eval_phenotyping.py \
            --mode lidar \
            --pred-ply "$local_run/point_cloud_metric.ply" \
            --gt-ply "$gt_ply" \
            --trans-txt "$trans_txt" \
            --transforms-json "$img_dir/transforms.json" \
            --unit-to-cm 100.0 \
            --out-json "$local_run/lidar_eval.json"
    fi

    # Sync compact artifacts + point cloud to Google Drive
    cp -rf "$local_run"/* "$sync_run/"
    echo "[SYNCED] $sync_run"
}

run_one_gaussianplant() {
    local plant="$1"
    local method="$2"
    local mode="$3"
    local tag="${plant}__${method}_${mode}_s${SEED}"
    local sync_run="$SYNC_DIR/gaussianplant/$tag"
    local local_run="$LOCAL_OUT/gaussianplant/$tag"

    if [ -f "$sync_run/metrics.json" ]; then
        echo "[SKIP] Already completed & synced: $tag"
        return 0
    fi

    local scene_dir="$DATA_ROOT/gaussianplant/$plant"
    if [ ! -d "$scene_dir" ]; then
        echo "[WARN] Missing GaussianPlant scene: $scene_dir — skipping."
        return 0
    fi

    echo "============================================================"
    echo "[RUN] GaussianPlant | $plant | method=$method | mode=$mode | steps=$STEPS"
    echo "============================================================"
    mkdir -p "$local_run" "$sync_run"

    python scripts/train_scene.py \
        --scene-dir "$scene_dir" \
        --output-dir "$local_run" \
        --method "$method" \
        --mode "$mode" \
        --steps "$STEPS" \
        --downscale 2 \
        --seed "$SEED"

    # Evaluate separately against GT branch & GT leaf point clouds if present
    for organ in branch leaf; do
        local gt_ply="$scene_dir/point_cloud_${organ}.ply"
        if [ -f "$gt_ply" ]; then
            python scripts/eval_phenotyping.py \
                --mode lidar \
                --pred-ply "$local_run/point_cloud_metric.ply" \
                --gt-ply "$gt_ply" \
                --unit-to-cm 100.0 \
                --out-json "$local_run/eval_${organ}.json"
        fi
    done

    cp -rf "$local_run"/* "$sync_run/"
    echo "[SYNCED] $sync_run"
}

if [ "$SUITE" = "plantnerfs" ] || [ "$SUITE" = "all" ]; then
    # Note: original Plant-NeRFs repo spells single-plant folder with triple 'n' (scannned)
    for sc in \
        "CCL-scannned-data-single-img-50-qual-90-processed" \
        "CCL-scanned-data-outdoor-stage2-low-height-processed" \
        "CCL-scanned-data-multiple-polycam-images-processed"; do
        run_one_plantnerf "$sc" baseline 3dgs
        run_one_plantnerf "$sc" cropgs 3dgs
        run_one_plantnerf "$sc" cropgs 2dgs
    done
fi

if [ "$SUITE" = "gaussianplant" ] || [ "$SUITE" = "all" ]; then
    for pl in newplant1 newplant2 newplant3; do
        run_one_gaussianplant "$pl" baseline 3dgs
        run_one_gaussianplant "$pl" cropgs 3dgs
    done
fi

echo "=== Baseline suite finished! Results synced to: $SYNC_DIR ==="
