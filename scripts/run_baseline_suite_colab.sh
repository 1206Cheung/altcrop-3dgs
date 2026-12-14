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
    local extra_tag="${4:-}"
    shift $(( $# >= 4 ? 4 : $# )) || true
    local tag="${scene}__${method}_${mode}${extra_tag}_s${SEED}"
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
    echo "[RUN] Plant-NeRFs | $scene | method=$method | mode=$mode | steps=$STEPS | extra=${extra_tag:-none}"
    echo "============================================================"
    mkdir -p "$local_run" "$sync_run"

    python scripts/train_scene.py \
        --scene-dir "$img_dir" \
        --output-dir "$local_run" \
        --method "$method" \
        --mode "$mode" \
        --steps "$STEPS" \
        --downscale 1 \
        --seed "$SEED" \
        "$@"

    # Evaluate against LiDAR ground truth + alignment matrix + official polygon crop
    local gt_ply="$gt_dir/${scene}.ply"
    local trans_txt="$gt_dir/${scene}_trans.txt"
    local crop_json="$gt_dir/${scene}.json"
    if [ -f "$gt_ply" ] && [ -f "$trans_txt" ]; then
        local crop_args=()
        [ -f "$crop_json" ] && crop_args+=(--crop-json "$crop_json")
        python scripts/eval_phenotyping.py \
            --mode lidar \
            --pred-ply "$local_run/point_cloud_metric.ply" \
            --gt-ply "$gt_ply" \
            --trans-txt "$trans_txt" \
            --transforms-json "$img_dir/transforms.json" \
            "${crop_args[@]}" \
            --unit-to-cm 100.0 \
            --out-json "$local_run/lidar_eval.json"

        if [ -f "$local_run/surface_fused_metric.ply" ]; then
            python scripts/eval_phenotyping.py \
                --mode lidar \
                --pred-ply "$local_run/surface_fused_metric.ply" \
                --gt-ply "$gt_ply" \
                --trans-txt "$trans_txt" \
                --transforms-json "$img_dir/transforms.json" \
                "${crop_args[@]}" \
                --unit-to-cm 100.0 \
                --out-json "$local_run/lidar_eval_fused.json"
        fi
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
            if [ -f "$local_run/surface_fused_metric.ply" ]; then
                python scripts/eval_phenotyping.py \
                    --mode lidar \
                    --pred-ply "$local_run/surface_fused_metric.ply" \
                    --gt-ply "$gt_ply" \
                    --unit-to-cm 100.0 \
                    --out-json "$local_run/eval_${organ}_fused.json"
            fi
            if [ -f "$local_run/point_cloud_plant_fg.ply" ]; then
                python scripts/eval_phenotyping.py \
                    --mode lidar \
                    --pred-ply "$local_run/point_cloud_plant_fg.ply" \
                    --gt-ply "$gt_ply" \
                    --unit-to-cm 100.0 \
                    --out-json "$local_run/eval_${organ}_fg.json"
            fi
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

if [ "$SUITE" = "v2" ]; then
    for sc in \
        "CCL-scannned-data-single-img-50-qual-90-processed" \
        "CCL-scanned-data-outdoor-stage2-low-height-processed" \
        "CCL-scanned-data-multiple-polycam-images-processed"; do
        run_one_plantnerf "$sc" cropgs_v2 3dgs
    done
fi

if [ "$SUITE" = "re_eval" ]; then
    echo ">>> Re-evaluating all existing Plant-NeRFs PLYs with official T_ns + polygon crop..."
    for sc in \
        "CCL-scannned-data-single-img-50-qual-90-processed" \
        "CCL-scanned-data-outdoor-stage2-low-height-processed" \
        "CCL-scanned-data-multiple-polycam-images-processed"; do
        gt_dir="$DATA_ROOT/Plant-NeRFs/Dataset/Ground Truth Point Clouds And Alignment Matrices/$sc"
        img_dir="$DATA_ROOT/Plant-NeRFs/Dataset/Images and Poses/$sc"
        for run_dir in "$SYNC_DIR/plantnerfs/${sc}__"*; do
            [ -f "$run_dir/point_cloud_metric.ply" ] || continue
            echo ">>> Official eval: $(basename "$run_dir")"
            crop_args=()
            [ -f "$gt_dir/${sc}.json" ] && crop_args+=(--crop-json "$gt_dir/${sc}.json")
            python scripts/eval_phenotyping.py \
                --mode lidar \
                --pred-ply "$run_dir/point_cloud_metric.ply" \
                --gt-ply "$gt_dir/${sc}.ply" \
                --trans-txt "$gt_dir/${sc}_trans.txt" \
                --transforms-json "$img_dir/transforms.json" \
                "${crop_args[@]}" \
                --unit-to-cm 100.0 \
                --out-json "$run_dir/lidar_eval_official.json" >/dev/null
        done
    done
    python -c "
import glob, json, os
sync = '$SYNC_DIR/plantnerfs'
print(f'{\"Run\":<75} | {\"Align\":<20} | {\"PolyPts\":>8} | {\"CD(cm)\":>6} | {\"F1@2cm\":>6} | {\"F1@5cm\":>6} | {\"H_err(cm)\":>9}')
print('-'*145)
for p in sorted(glob.glob(f'{sync}/*/lidar_eval_official.json')):
    d = json.load(open(p))
    tag = os.path.basename(os.path.dirname(p))
    al = (d.get('alignment') or {}).get('selected_candidate', '-')
    pp = d.get('polygon_cropped_points') or 0
    cd = d['geometry'].get('chamfer_mean_cm', -1)
    f2 = d['geometry'].get('f1_2cm', 0)*100
    f5 = d['geometry'].get('f1_5cm', 0)*100
    he = d['trait_errors_cm'].get('height_abs_err_cm', -1)
    print(f'{tag:<75} | {al:<20} | {pp:8d} | {cd:6.2f} | {f2:5.1f}% | {f5:5.1f}% | {he:9.2f}')
"
fi

if [ "$SUITE" = "v3" ]; then
    for sc in \
        "CCL-scannned-data-single-img-50-qual-90-processed" \
        "CCL-scanned-data-outdoor-stage2-low-height-processed" \
        "CCL-scanned-data-multiple-polycam-images-processed"; do
        run_one_plantnerf "$sc" cropgs_v3 3dgs "" --auto-veg-mask
    done
    python -c "
import glob, json, os
sync = '$SYNC_DIR/plantnerfs'
print(f'{\"Run\":<68} | {\"Type\":<5} | {\"PSNR(exp)\":<12} | {\"CD(cm)\":>6} | {\"F1@2cm\":>6} | {\"F1@5cm\":>6} | {\"H_err(cm)\":>9}')
print('-'*130)
for p in sorted(glob.glob(f'{sync}/*cropgs_v3*/lidar_eval*.json')):
    d = json.load(open(p))
    rdir = os.path.dirname(p)
    tag = os.path.basename(rdir)
    kind = 'fused' if p.endswith('_fused.json') else 'raw'
    m = json.load(open(os.path.join(rdir, 'metrics.json')))
    ps = f\"{m['psnr']:.2f}\" + (f\"({m['psnr_exposure_aligned']:.2f})\" if m.get('psnr_exposure_aligned') else '')
    cd = d['geometry'].get('chamfer_mean_cm', -1)
    f2 = d['geometry'].get('f1_2cm', 0)*100
    f5 = d['geometry'].get('f1_5cm', 0)*100
    he = d['trait_errors_cm'].get('height_abs_err_cm', -1)
    print(f'{tag:<68} | {kind:<5} | {ps:<12} | {cd:6.2f} | {f2:5.1f}% | {f5:5.1f}% | {he:9.2f}')
"
fi

if [ "$SUITE" = "re_eval_fused" ]; then
    echo ">>> Extracting PGSR fused surfaces (if checkpoint present) & evaluating with official T_ns + polygon..."
    for sc in \
        "CCL-scannned-data-single-img-50-qual-90-processed" \
        "CCL-scanned-data-outdoor-stage2-low-height-processed" \
        "CCL-scanned-data-multiple-polycam-images-processed"; do
        gt_dir="$DATA_ROOT/Plant-NeRFs/Dataset/Ground Truth Point Clouds And Alignment Matrices/$sc"
        img_dir="$DATA_ROOT/Plant-NeRFs/Dataset/Images and Poses/$sc"
        for run_dir in "$SYNC_DIR/plantnerfs/${sc}__"*; do
            [ -d "$run_dir" ] || continue
            if [ ! -f "$run_dir/surface_fused_metric.ply" ] && [ -f "$run_dir/gaussians_final.pt" ]; then
                echo ">>> Extracting fused surface: $(basename "$run_dir")"
                python scripts/extract_fused_surface.py \
                    --checkpoint "$run_dir/gaussians_final.pt" \
                    --scene-dir "$img_dir" \
                    --out-ply "$run_dir/surface_fused_metric.ply" \
                    --auto-veg-mask \
                    --out-fg-ply "$run_dir/point_cloud_plant_fg.ply" >/dev/null
            fi
            if [ -f "$run_dir/surface_fused_metric.ply" ]; then
                crop_args=()
                [ -f "$gt_dir/${sc}.json" ] && crop_args+=(--crop-json "$gt_dir/${sc}.json")
                python scripts/eval_phenotyping.py \
                    --mode lidar \
                    --pred-ply "$run_dir/surface_fused_metric.ply" \
                    --gt-ply "$gt_dir/${sc}.ply" \
                    --trans-txt "$gt_dir/${sc}_trans.txt" \
                    --transforms-json "$img_dir/transforms.json" \
                    "${crop_args[@]}" \
                    --unit-to-cm 100.0 \
                    --out-json "$run_dir/lidar_eval_fused.json" >/dev/null
            fi
        done
    done
    python -c "
import glob, json, os
sync = '$SYNC_DIR/plantnerfs'
print(f'{\"Run\":<75} | {\"Type\":<5} | {\"CD(cm)\":>6} | {\"F1@2cm\":>6} | {\"F1@5cm\":>6} | {\"H_err(cm)\":>9}')
print('-'*122)
for p in sorted(glob.glob(f'{sync}/*/lidar_eval*.json')):
    if not (p.endswith('lidar_eval_official.json') or p.endswith('lidar_eval_fused.json')):
        continue
    d = json.load(open(p))
    tag = os.path.basename(os.path.dirname(p))
    kind = 'fused' if p.endswith('fused.json') else 'raw'
    cd = d['geometry'].get('chamfer_mean_cm', -1)
    f2 = d['geometry'].get('f1_2cm', 0)*100
    f5 = d['geometry'].get('f1_5cm', 0)*100
    he = d['trait_errors_cm'].get('height_abs_err_cm', -1)
    print(f'{tag:<75} | {kind:<5} | {cd:6.2f} | {f2:5.1f}% | {f5:5.1f}% | {he:9.2f}')
"
fi

if [ "$SUITE" = "gaussianplant" ] || [ "$SUITE" = "all" ]; then
    for pl in newplant1 newplant2 newplant3; do
        run_one_gaussianplant "$pl" baseline 3dgs
        run_one_gaussianplant "$pl" cropgs 3dgs
    done
fi

if [ "$SUITE" = "gaussianplant_v3" ]; then
    for pl in newplant1 newplant2 newplant3; do
        run_one_gaussianplant "$pl" baseline 3dgs
        run_one_gaussianplant "$pl" cropgs 3dgs
        run_one_gaussianplant "$pl" cropgs_v3 3dgs
    done
fi

if [ "$SUITE" = "ablation_v3" ]; then
    sc="CCL-scanned-data-outdoor-stage2-low-height-processed"
    run_one_plantnerf "$sc" cropgs_v3 3dgs "_full"
    run_one_plantnerf "$sc" cropgs_v3 3dgs "_no_exp" --no-exposure-affine
    run_one_plantnerf "$sc" cropgs_v3 3dgs "_no_tsdf" --no-tsdf-band
    run_one_plantnerf "$sc" cropgs_v3 3dgs "_no_mv" --no-mv-geo
    run_one_plantnerf "$sc" cropgs_v3 3dgs "_no_trans" --no-transient-robust
fi

if [ "$SUITE" = "fix_single_baseline" ]; then
    sc="CCL-scannned-data-single-img-50-qual-90-processed"
    stale="$SYNC_DIR/plantnerfs/${sc}__baseline_3dgs_s${SEED}"
    rm -f "$stale/metrics.json" "$stale/lidar_eval.json" "$stale/lidar_eval_official.json"
    run_one_plantnerf "$sc" baseline 3dgs
fi

echo "=== Baseline suite finished! Results synced to: $SYNC_DIR ==="
