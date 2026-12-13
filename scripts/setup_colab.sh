#!/usr/bin/env bash
# Fast Google Colab L4 environment setup for AltCrop-3DGS (gsplat + PyTorch CUDA).
# Usage: bash scripts/setup_colab.sh [/content/drive/MyDrive/AltCrop_3DGS_Outputs/wheels]
set -euo pipefail

WHEEL_CACHE_BASE="${1:-}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

GPU_CAP="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d '[:space:]')"
GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)"
if [ -z "$GPU_CAP" ]; then
    echo "[ERROR] No CUDA GPU detected! Switch Colab runtime to NVIDIA L4." >&2
    exit 1
fi
echo "============================================================"
echo "Colab GPU: $GPU_NAME (compute_cap=$GPU_CAP)"
python --version
python -c "import torch; print('PyTorch:', torch.__version__, '| CUDA:', torch.version.cuda)"
echo "============================================================"

export TORCH_CUDA_ARCH_LIST="$GPU_CAP"
export MAX_JOBS="${MAX_JOBS:-4}"

PY_TAG="$(python -c 'import sys; print(f"py{sys.version_info.major}{sys.version_info.minor}")')"
TORCH_TAG="$(python -c 'import torch; print(torch.__version__.replace("+","_"))')"
ARCH_TAG="sm_${GPU_CAP//./}_${PY_TAG}_${TORCH_TAG}"

export TORCH_EXTENSIONS_DIR="/content/torch_extensions"
mkdir -p "$TORCH_EXTENSIONS_DIR"

EXT_TAR=""
if [ -n "$WHEEL_CACHE_BASE" ]; then
    EXT_CACHE_DIR="$(dirname "$WHEEL_CACHE_BASE")/torch_extensions/${ARCH_TAG}"
    mkdir -p "$EXT_CACHE_DIR"
    EXT_TAR="$EXT_CACHE_DIR/gsplat_ext.tar"
    if [ -f "$EXT_TAR" ] && [ -z "$(ls -A "$TORCH_EXTENSIONS_DIR" 2>/dev/null)" ]; then
        echo "Restoring torch_extensions JIT cache from Drive ($EXT_TAR)..."
        tar -xf "$EXT_TAR" -C "$TORCH_EXTENSIONS_DIR"
    fi
fi

echo "[1/3] Installing Python dependencies (gsplat, plyfile, lpips, opencv, scipy)..."
python -m pip install -q --upgrade pip
python -m pip install -q plyfile scipy Pillow tqdm opencv-python-headless lpips

if python -c "import gsplat; print('gsplat already installed:', gsplat.__version__)" 2>/dev/null; then
    echo "[2/3] gsplat already present."
else
    WHEEL_DIR=""
    if [ -n "$WHEEL_CACHE_BASE" ]; then
        WHEEL_DIR="$WHEEL_CACHE_BASE/${ARCH_TAG}"
        mkdir -p "$WHEEL_DIR"
    fi

    if [ -n "$WHEEL_DIR" ] && ls "$WHEEL_DIR"/gsplat-*.whl >/dev/null 2>&1; then
        echo "[2/3] Restoring gsplat from Drive wheel cache ($WHEEL_DIR)..."
        python -m pip install -q --no-deps "$WHEEL_DIR"/gsplat-*.whl
    else
        echo "[2/3] Installing gsplat (prebuilt wheel preferred; falls back to CUDA compile)..."
        python -m pip install -q gsplat || {
            echo "      Building gsplat wheel and caching to Drive..."
            TMP_W="$(mktemp -d)"
            python -m pip wheel --no-build-isolation -w "$TMP_W" gsplat
            [ -n "$WHEEL_DIR" ] && cp -f "$TMP_W"/gsplat-*.whl "$WHEEL_DIR/" || true
            python -m pip install -q "$TMP_W"/gsplat-*.whl
            rm -rf "$TMP_W"
        }
    fi
fi

echo "[3/3] Installing altcrop-3dgs editable package & running self-tests..."
python -m pip install -q --no-deps -e "$ROOT_DIR"
python "$SCRIPT_DIR/verify_repo.py"
if [ -n "$EXT_TAR" ] && [ ! -f "$EXT_TAR" ] && [ -n "$(ls -A "$TORCH_EXTENSIONS_DIR" 2>/dev/null)" ]; then
    echo "Caching compiled torch_extensions to Drive ($EXT_TAR)..."
    tar -cf "$EXT_TAR.tmp" -C "$TORCH_EXTENSIONS_DIR" . && mv -f "$EXT_TAR.tmp" "$EXT_TAR"
fi
echo "=== AltCrop-3DGS Colab L4 Setup Complete ==="
