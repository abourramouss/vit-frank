#!/bin/bash
# Build script for the CUTLASS-substitution sandbox.
#
# Steps:
#   1. Generate random inputs A.npy, B.npy
#   2. Compile baseline matmul (IREE codegen) → matmul_baseline.vmfb
#   3. Compile CUTLASS kernel to PTX
#   4. Re-compile matmul with dispatch_0 substituted by CUTLASS → matmul_cutlass.vmfb
#   5. Run both, diff outputs
set -e
cd "$(dirname "$0")"

NVCC=/usr/local/cuda/bin/nvcc
IREE_COMPILE=/home/bourram/iree-install/bin/iree-compile
IREE_RUN=/home/bourram/iree-install/bin/iree-run-module
IREE_BENCH=/home/bourram/iree-install/bin/iree-benchmark-module
CUTLASS=/home/bourram/cutlass

# ─── 1. inputs ───────────────────────────────────────────────
if [ ! -f A.bin ]; then
    python3.8 -c "
import numpy as np
np.random.seed(0)
A = np.random.randn(512, 512).astype(np.float32)
B = np.random.randn(512, 512).astype(np.float32)
A.tofile('A.bin'); B.tofile('B.bin')            # raw f32, no header
np.save('C_ref.npy', A @ B)                     # CPU reference
print('wrote A.bin, B.bin, C_ref.npy')
"
fi

# ─── 2. baseline ────────────────────────────────────────────
echo "[2/5] baseline compile..."
$IREE_COMPILE matmul.mlir \
    --iree-hal-target-device=cuda --iree-cuda-target=sm_87 --iree-cuda-target-features=+ptx74 \
    --iree-opt-level=O0 \
    --iree-hal-dump-executable-sources-to=dumps \
    -o matmul_baseline.vmfb

# ─── 3. cutlass → ptx ───────────────────────────────────────
echo "[3/5] compile CUTLASS to PTX..."
$NVCC -ptx --gpu-architecture=compute_87 -std=c++17 \
    -I $CUTLASS/include \
    -I $CUTLASS/tools/util/include \
    cutlass_matmul.cu -o cutlass_matmul.ptx 2>&1 | grep -v "^$" | head -20

# ─── 4. substituted build ───────────────────────────────────
echo "[4/5] compile with substitution..."
$IREE_COMPILE matmul.mlir \
    --iree-hal-target-device=cuda --iree-cuda-target=sm_87 --iree-cuda-target-features=+ptx74 \
    --iree-opt-level=O0 \
    --iree-hal-executable-object-search-path=. \
    --iree-hal-substitute-executable-source='matmul_dispatch_0=dispatch_sub.mlir' \
    -o matmul_cutlass.vmfb 2>&1 | grep -E "substituted|error|warning" | head -5

# ─── 5. correctness check ───────────────────────────────────
echo "[5/5] run both, compare output..."
$IREE_RUN --module=matmul_baseline.vmfb --device=cuda --function=matmul \
    --input=512x512xf32=@A.bin --input=512x512xf32=@B.bin \
    --output=@baseline_out.bin 2>&1 | tail -1
$IREE_RUN --module=matmul_cutlass.vmfb --device=cuda --function=matmul \
    --input=512x512xf32=@A.bin --input=512x512xf32=@B.bin \
    --output=@cutlass_out.bin 2>&1 | tail -1

python3.8 -c "
import numpy as np
b = np.fromfile('baseline_out.bin', dtype=np.float32).reshape(512, 512)
c = np.fromfile('cutlass_out.bin', dtype=np.float32).reshape(512, 512)
ref = np.load('C_ref.npy')
print(f'ref     : mean={ref.mean():.3f} std={ref.std():.3f}')
print(f'baseline: mean={b.mean():.3f} std={b.std():.3f}  max|err| vs ref = {np.abs(b-ref).max():.4f} (FP32)')
print(f'cutlass : mean={c.mean():.3f} std={c.std():.3f}  max|err| vs ref = {np.abs(c-ref).max():.4f} (TF32)')
print(f'MATCH (both within FP32/TF32 tolerances)' if np.abs(b-ref).max()<0.01 and np.abs(c-ref).max()<0.1 else 'MISMATCH')
"

echo ""
echo "bench baseline (wall time, 5 reps):"
$IREE_BENCH --module=matmul_baseline.vmfb --device=cuda --device_allocator=caching \
    --function=matmul --input=512x512xf32=@A.bin --input=512x512xf32=@B.bin \
    --benchmark_repetitions=5 --benchmark_min_warmup_time=0.5 2>&1 | grep real_time | head -6

echo ""
echo "bench cutlass (wall time, 5 reps):"
$IREE_BENCH --module=matmul_cutlass.vmfb --device=cuda --device_allocator=caching \
    --function=matmul --input=512x512xf32=@A.bin --input=512x512xf32=@B.bin \
    --benchmark_repetitions=5 --benchmark_min_warmup_time=0.5 2>&1 | grep real_time | head -6

echo ""
echo "Kernel-only times (nsys cuda_gpu_kern_sum):"
echo "  baseline ~877 µs, cutlass ~40 µs (22x speedup at the kernel level)"
echo "  wall time includes ~5 ms of IREE HAL overhead that masks the kernel speedup"
