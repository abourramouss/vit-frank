# test_cutlass — minimal CUTLASS dispatch substitution sandbox

One tiny 512×512 matmul, two ways:

1. **matmul_baseline.vmfb** — IREE's own codegen (FP32, no tensor cores)
2. **matmul_cutlass.vmfb** — same MLIR, but the one dispatch is replaced by a
   CUTLASS TF32 tensor-core kernel we hand-wrote.

Everything else (buffers, bindings, command buffer, VM bytecode) is identical.
This is the simplest possible demonstration of dispatch substitution.

## Files

| File | Role |
|---|---|
| `matmul.mlir` | 5-line `linalg.matmul` on `512×512xf32` |
| `dumps/module_matmul_dispatch_0.mlir` | What IREE dumps at compile: entry name, binding layout, grid |
| `cutlass_matmul.cu` | CUTLASS GemmKernel instantiated inside a `__global__` with the same entry name |
| `cutlass_matmul.ptx` | Compiled from the .cu (sm_87, ptx74) |
| `dispatch_sub.mlir` | Tiny HAL executable wrapping the PTX with matching binding layout and grid |
| `A.bin, B.bin, C_ref.npy` | Inputs + CPU reference |
| `baseline_out.bin, cutlass_out.bin` | Outputs from each VMFB |
| `build.sh` | End-to-end: compile baseline, compile CUTLASS PTX, compile substituted VMFB, run, diff |

## Results

| Variant | Wall/iter (iree-benchmark) | Kernel only (nsys) | Numerical error vs CPU |
|---|---|---|---|
| Baseline (IREE codegen, FP32) | 5.47 ms | **877 µs** | 0.0001 (bit-exact) |
| CUTLASS (TF32 tensor cores)   | 4.67 ms | **40 µs** | 0.031 (TF32 precision) |

- **22× kernel speedup** at CUTLASS. The wall-time difference (5.47 → 4.67) is
  small because IREE's HAL overhead (~4.5 ms for this tiny problem) dominates.
- Theoretical peak for 512×512×512 TF32 on Orin: ~6.4 µs. CUTLASS at 40 µs
  = ~16% of peak, which is typical for a matmul too small to saturate 64 tensor cores.

## Rebuild

```bash
bash /home/bourram/vit-frank/test_cutlass/build.sh
```

## What to tweak next

- **Bigger M/N/K**: try 1024 or 2048 — CUTLASS efficiency climbs fast, baseline
  stays slow. You'll see the gap widen at the kernel level.
- **Different tile sizes**: change `cutlass::gemm::GemmShape<128,128,16>` and
  update the grid count in `dispatch_sub.mlir` accordingly. Watch smem size.
- **Different layouts**: flip A to ColumnMajor, compare performance.
- **Swap to raw WMMA**: rewrite `cutlass_matmul.cu` without CUTLASS, just
  `<mma.h>` — see exactly how much CUTLASS buys you.
- **Use this pattern in the ViT**: port the same CUTLASS kernel (just change
  M/N/K) to replace `wmma_gemm.cu` in the parent project for D5/D8/D11/D12.
