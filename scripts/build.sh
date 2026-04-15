#!/bin/bash
# Build ViT-B/16 with custom dispatch kernels
#
# Usage:
#   bash scripts/build.sh              # GPU: torch export → CUDA PTX substitutions
#   bash scripts/build.sh --linked     # GPU: flow IR → CUDA PTX substitutions
#   bash scripts/build.sh --cpu        # CPU: torch export → O3 dispatch substitutions
#   bash scripts/build.sh --cpu --linked  # CPU: flow IR → O3 dispatch substitutions
#
# GPU: all 14 dispatches → custom WMMA CUDA kernels
# CPU: all 14 dispatches → IREE O3 codegen (dumped as external, replaceable)
set -e
cd "$(dirname "$0")/.."

NVCC=/usr/local/cuda/bin/nvcc
CLANG=/home/bourram/iree-install/bin/clang
IREE_COMPILE=/home/bourram/iree-install/bin/iree-compile
CUTLASS=/home/bourram/cutlass
GPU=kernels/gpu
CPU=kernels/cpu

NVCC_FLAGS="-ptx --gpu-architecture=compute_87 -std=c++14 -I $CUTLASS/include"

USE_LINKED=false
USE_CPU=false
for arg in "$@"; do
    [ "$arg" = "--linked" ] && USE_LINKED=true
    [ "$arg" = "--cpu" ] && USE_CPU=true
done

if $USE_CPU; then
    echo "Target: CPU (O3 dispatches as external substitutions)"
else
    echo "Target: GPU (custom WMMA CUDA kernels)"
fi
$USE_LINKED && echo "Source: inspectable flow IR" || echo "Source: torch export"

# ── Step 1: Generate input ──────────────────────────────────────
mkdir -p input
if [ ! -f input/x.npy ]; then
    echo "[1/4] Generating input..."
    python3.8 -c "
import numpy as np
x = np.random.randn(1, 3, 224, 224).astype(np.float32)
np.save('input/x.npy', x)
print('  Saved input/x.npy')
"
else
    echo "[1/4] input/x.npy exists"
fi

# ── Step 2: Export MLIR from PyTorch ────────────────────────────
if [ ! -f export/vit_b_16.mlir ]; then
    echo "[2/4] Exporting MLIR from PyTorch (aot.export)..."
    mkdir -p export
    python3.11 -c "
import torch, torchvision, iree.turbine.aot as aot
model = torchvision.models.vit_b_16(weights='DEFAULT').eval()
exported = aot.export(model, torch.randn(1, 3, 224, 224))
exported.save_mlir('export/vit_b_16.mlir')
print('  Saved export/vit_b_16.mlir')
"
else
    echo "[2/4] export/vit_b_16.mlir exists"
fi

# Export flow-level IR (both compilable bytecode and readable text)
if [ ! -f vit_flow_full.mlirbc ]; then
    echo "  Exporting flow IR (compilable)..."
    $IREE_COMPILE export/vit_b_16.mlir \
        --iree-hal-target-device=cuda --iree-cuda-target=sm_87 --iree-cuda-target-features=+ptx74 \
        --iree-opt-level=O0 --compile-to=flow --emit-mlir-bytecode \
        -o vit_flow_full.mlirbc
    echo "  Saved vit_flow_full.mlirbc ($(du -h vit_flow_full.mlirbc | cut -f1))"
fi
if [ ! -f vit_flow_readable.mlir ]; then
    echo "  Exporting flow IR (readable, weights stripped)..."
    $IREE_COMPILE export/vit_b_16.mlir \
        --iree-hal-target-device=cuda --iree-cuda-target=sm_87 --iree-cuda-target-features=+ptx74 \
        --iree-opt-level=O0 --compile-to=flow \
        --iree-parameter-export=/dev/null --iree-parameter-export-minimum-size=256 \
        -o vit_flow_readable.mlir 2>/dev/null
    echo "  Saved vit_flow_readable.mlir ($(du -h vit_flow_readable.mlir | cut -f1))"
fi

# ── Step 3: Compile CUDA kernels to PTX ─────────────────────────
echo "[3/4] Compiling CUDA kernels to PTX..."
mkdir -p $GPU/ptx

compile_cu() {
    local src=$1 dst=$2
    if [ ! -f "$GPU/ptx/$dst" ] || [ "$GPU/$src" -nt "$GPU/ptx/$dst" ]; then
        echo "  $src → $dst"
        $NVCC $NVCC_FLAGS "$GPU/$src" -o "$GPU/ptx/$dst" 2>&1 | grep -v warning || true
    fi
}

compile_cu conv_patch_embed.cu    dispatch_0.ptx
compile_cu add_pos_embed.cu       dispatch_1.ptx
compile_cu mean_center.cu         dispatch_2.ptx
compile_cu rms_norm_scale.cu      dispatch_3.ptx
compile_cu qkv_broadcast.cu       dispatch_4.ptx
compile_cu wmma_gemm.cu           wmma_gemm.ptx
compile_cu qkv_transpose_bias.cu  dispatch_6.ptx
compile_cu flash_attention_wmma.cu dispatch_7.ptx
compile_cu sum_of_squares.cu      dispatch_135.ptx
compile_cu cls_norm.cu            dispatch_136.ptx
compile_cu classifier_gemv.cu     dispatch_137.ptx

# ── Step 4: Compile VMFB ────────────────────────────────────────

if $USE_CPU; then
    # ── CPU path ─────────────────────────────────────────────────
    echo "[4/4] Compiling CPU VMFB (14 dispatches → O3 external substitutions)..."

    # Build substitution flags for CPU dispatch IDs (different from GPU!)
    SUBS=""
    for d in 0 1 2 3 4 5 6 7 8 9 86 87 88 89; do
        SUBS="$SUBS --iree-hal-substitute-executable-source=main\$async_dispatch_${d}=${CPU}/dispatches/dispatch_${d}.mlir"
    done

    if $USE_LINKED; then
        # CPU doesn't have a flow-level IR yet (flow is target-agnostic but
        # dispatch numbering changes between GPU and CPU O3). Compile from export.
        echo "  NOTE: --linked not yet supported for CPU (dispatch IDs differ). Using export."
    fi

    $IREE_COMPILE export/vit_b_16.mlir \
        --iree-hal-target-backends=llvm-cpu \
        --iree-opt-level=O3 \
        --iree-hal-executable-object-search-path=$CPU \
        $SUBS \
        -o vit_cpu.vmfb

    echo ""
    echo "=== Done ==="
    ls -lh vit_cpu.vmfb
    echo ""
    echo "Benchmark:  iree-benchmark-module --module=vit_cpu.vmfb --device=local-task --task_topology_group_count=12 --function=main --input=1x3x224x224xf32=@input/x.npy --benchmark_repetitions=5"
    echo ""
    echo "To replace a dispatch with your own kernel:"
    echo "  1. Edit kernels/cpu/dispatches/dispatch_4.mlir (attention)"
    echo "  2. Re-run: bash scripts/build.sh --cpu"

else
    # ── GPU path ─────────────────────────────────────────────────
    echo "[4/4] Compiling GPU VMFB (14 dispatches → custom CUDA)..."

    SUBS=""
    for d in 0 1 2 3 4 5 6 7 8 11 12 135 136 137; do
        SUBS="$SUBS --iree-hal-substitute-executable-source=main\$async_dispatch_${d}=${GPU}/dispatch_${d}.mlir"
    done

    if $USE_LINKED; then
        echo "  Source: vit_flow_full.mlirbc (flow IR)"
        $IREE_COMPILE vit_flow_full.mlirbc \
            --compile-from=flow --iree-opt-level=O0 \
            --iree-hal-executable-object-search-path=$GPU \
            $SUBS \
            -o vit_cuda.vmfb 2>&1 | grep -c "substituted"
    else
        echo "  Source: export/vit_b_16.mlir (torch export)"
        $IREE_COMPILE export/vit_b_16.mlir \
            --iree-hal-target-device=cuda --iree-cuda-target=sm_87 --iree-cuda-target-features=+ptx74 \
            --iree-opt-level=O0 \
            --iree-hal-executable-object-search-path=$GPU \
            $SUBS \
            -o vit_cuda.vmfb 2>&1 | grep -c "substituted"
    fi

    echo ""
    echo "=== Done ==="
    ls -lh vit_cuda.vmfb
    echo ""
    echo "Inspect:    less vit_flow_readable.mlir"
    echo "Benchmark:  bash scripts/bench_gpu.sh 10"
fi
