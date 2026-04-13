# CLAUDE.md — vit-frank

## Quick start

```bash
cd /home/bourram/vit-frank
bash scripts/build.sh          # exports MLIR, compiles PTX, builds all VMFBs
bash scripts/bench_gpu.sh 10   # benchmark GPU (10 reps)
python3.8 scripts/bench_compare.py 100  # PyTorch vs IREE comparison + plot
```

Build produces: `vit_gpu_custom.vmfb`, `vit_cpu_custom.vmfb`, `vit_cpu_baseline.vmfb`

## What's incomplete

The **component path** (iree-link) compiles and runs:
- `models/vitb16/params.mlir` — 152 weight accessor functions using `#flow.parameter.named`
- `models/vitb16/vit_b_16.irpa` — parameter archive (217MB), loaded at runtime via `--parameters=model=...`
- `components/*/` — layernorm, attention, mlp, patch_embed, classifier MLIR modules
- `architectures/vit_inference.mlir` — auto-generated 12-block architecture (399 lines)
- `vit_linked.vmfb` — 261KB (vs 332MB for export path, weights loaded externally)

Both paths produce correct results (top-1 class 21, top-5 5/5 match vs PyTorch).

**Important**: The linked path produces different dispatches (17 vs 14, different names/numbering)
than the export path because IREE makes different fusion decisions on different MLIR inputs.
Custom CUDA kernels are tied to the export path's dispatch names and ABIs. The linked path
uses IREE codegen for all dispatches — it's for correctness testing and understanding, not
for running with custom CUDA kernels.

**Gotcha fixed**: `flow.tensor.reshape` is NOT a transpose — it only reinterprets flat memory. The QKV `[197,3,768] → [3,197,768]` MUST use `linalg.generic` with transposed indexing maps. Same for attention output `[12,197,64] → [197,12,64]`.

## What this is

ViT-B/16 inference on Jetson AGX Orin (sm_87), with custom dispatch kernels replacing IREE's codegen. Two paths to the same model:

1. **Export path** (production): `aot.export()` → `vit_b_16.mlir` → `iree-compile` with `--iree-hal-substitute-executable-source` per dispatch
2. **Component path** (understanding/testing): Decomposed MLIR modules linked via `iree-link`

The export path is the source of truth. Components mirror it for transparency.

## File layout

```
vit-frank/
├── export/                              # Step 1: PyTorch → MLIR
│   ├── export_and_compile.sh            # aot.export() → vit_b_16.mlir
│   └── gen_input.py
├── input/                               # Generated: test input (1x3x224x224)
│   └── x.npy
├── kernels/
│   ├── gpu/                             # Custom CUDA kernels
│   │   ├── wmma_gemm.cu                 # TF32 WMMA for D5,D8,D11,D12
│   │   ├── flash_attention_wmma.cu      # WMMA flash attention for D7
│   │   ├── *.cu                         # Per-dispatch kernels
│   │   ├── ptx/                         # Compiled PTX (built by scripts/build.sh)
│   │   └── dispatch_*.mlir              # HAL substitution descriptors
│   └── cpu/                             # Custom C kernels (NEON via LLVM bitcode)
│       ├── attention_neon.c             # → attention_neon.bc
│       └── attention_sub.mlir
├── architectures/
│   └── vit_inference.mlir               # Readable dispatch graph (frank-models style)
├── models/vitb16/
│   └── hparams.mlir                     # Scalar hyperparameters
├── scripts/
│   ├── build.sh                         # THE BUILD SCRIPT — run this first
│   ├── bench_gpu.sh                     # GPU benchmark
│   └── bench_compare.py                 # PyTorch vs IREE + plot
├── vit_gpu_custom.vmfb                  # Built: GPU with all 14 custom dispatches
├── vit_cpu_custom.vmfb                  # Built: CPU with custom attention
└── vit_cpu_baseline.vmfb                # Built: CPU O3 baseline
```

## .cu → dispatch mapping

| .cu source file | PTX output | Dispatches | Notes |
|----------------|------------|------------|-------|
| conv_patch_embed.cu | dispatch_0.ptx | D0 | Naive conv, slower than IREE codegen |
| add_pos_embed.cu | dispatch_1.ptx | D1 | Simple elementwise add |
| mean_center.cu | dispatch_2.ptx | D2 | Warp-reduction + subtract mean |
| rms_norm_scale.cu | dispatch_3.ptx | D3 | Sum-of-squares + rsqrt + scale + bias |
| qkv_broadcast.cu | dispatch_4.ptx | D4 | Only writes batch 0 (197x less traffic) |
| **wmma_gemm.cu** | **wmma_gemm.ptx** | **D5, D8, D11, D12** | Single file, 4 entry points |
| qkv_transpose_bias.cu | dispatch_6.ptx | D6 | Transpose [197,3,768] → [3,197,768] + bias |
| **flash_attention_wmma.cu** | **dispatch_7.ptx** | **D7** | Flash-style: tile queries, stream K/V |
| sum_of_squares.cu | dispatch_135.ptx | D135 | Warp-reduction for final LN |
| cls_norm.cu | dispatch_136.ptx | D136 | Single CLS token normalize |
| classifier_gemv.cu | dispatch_137.ptx | D137 | GEMV (M=1) for classification |

## Environment

- **Device**: Jetson AGX Orin (12x A78AE cores @ 2.2GHz, 2048 CUDA cores, 64 tensor cores)
- **GPU**: sm_87 Ampere, supports WMMA TF32 16x16x8, FP16 16x16x16
- **CUDA**: 11.4 (nvcc V11.4.315) — means CUTLASS 2.x only, NOT 3.x
- **PTX**: ptx74 (`--iree-cuda-target-features=+ptx74`)
- **Python**: `python3.8` for torch, `python3.11` for iree-turbine export
- **IREE**: built from source at `/home/bourram/iree-install/bin/`
- **IREE source**: `/home/bourram/iree/` (with Tracy tracing enabled)
- **CUTLASS**: 2.11.0 at `/home/bourram/cutlass/` (header-only)
- **GCC-12**: installed for C++20 (needed for Tracy tools)
- **frank-models-hetero**: reference project at `/home/bourram/frank-models-hetero/`

## Critical: IREE benchmarking rules

- **Always use `iree-benchmark-module`** with `--benchmark_repetitions` and `--benchmark_min_warmup_time`. Never python timing loops for IREE.
- **Always add `--device_allocator=caching`** for GPU benchmarks. Without it, IREE allocates/frees pinned host memory per inference (~180ms overhead). With it: 212ms → 35ms.
- **Torch benchmarks**: python `time.perf_counter` loop with `torch.cuda.synchronize()` is fine.
- **CPU threading**: Default `local-task` groups by socket (4 cores). Use `--task_topology_group_count=12` to use all 12 cores. Without this: 3200ms → 1122ms.

## GPU custom dispatch (CUDA PTX)

### ABI

The kernel receives flat args: `(binding0_ptr, binding1_ptr, ..., push_const0_i32, push_const1_i32, ...)`

- Binding pointers are `CUdeviceptr` (8 bytes on aarch64)
- Push constants are `uint32_t` (byte offsets into shared bindings)
- Static byte offsets (from the MLIR dump) are hardcoded in the kernel
- Dynamic offsets come via push constants (vary per transformer block)

### Name mangling

IREE's `sanitizeSymbolName()` replaces `$` with `_`:
- MLIR: `main$async_dispatch_8_matmul_197x768x768_f32`
- PTX entry: `main_async_dispatch_8_matmul_197x768x768_f32`

### WMMA constraints

- TF32 16x16x8: shared memory stride must be **multiple of 4** for `wmma::load_matrix_sync`. SMEM_PAD=1 (stride 33) silently produces wrong results. Use SMEM_PAD=4 (stride 36).
- CUTLASS header-only compiles into PTX: `nvcc -ptx --gpu-architecture=compute_87 -std=c++14 -I ~/cutlass/include`
- Max shared memory per block: 48KB default (163KB with opt-in, but IREE doesn't set it). Keep smem under 48KB.

### Substitution mechanism

```bash
iree-compile vit_b_16.mlir \
    --iree-hal-executable-object-search-path=kernels/gpu \
    --iree-hal-substitute-executable-source='main$async_dispatch_8=kernels/gpu/dispatch_8.mlir'
```

The substitution `.mlir` must have:
- Matching `hal.executable` name (e.g., `@main$async_dispatch_8`)
- `objects([#hal.executable.object<{path = "file.ptx"}>])` referencing the PTX
- No `builtin.module` (external dispatch) — IREE skips codegen and uses the PTX
- Explicit `workgroup_size` and `count()` returning grid dimensions
- Layout matching the original dispatch (same bindings, push constants, flags)

### Optimization discoveries

- **Broadcast elimination**: Dispatch D4 broadcasts [2304,768] → [197,768,2304] (1.3GB writes). Our D5 WMMA kernel only reads batch 0 since all slices are identical. Writing only batch 0 reduced D4 from 101ms → 2ms (197x less memory traffic).
- **Flash attention via WMMA**: Tile queries (16 per block), stream K/V through shared memory. Grid: (12 heads, 13 query tiles). Reduced attention from 20ms → 1.7ms.
- **Naive conv is slow**: Our hand-written conv (D0) is 6ms vs IREE's 0.7ms. Don't bother replacing dispatches where IREE codegen is already good.

## CPU custom dispatch (LLVM bitcode)

### The critical lesson: use `hal.import.bitcode`, NOT `hal.import.static`

- **`.o` files + `hal.import.static`**: SEGFAULTS. The embedded ELF linker cannot resolve external function imports from object files.
- **`.bc` files + `hal.import.bitcode`**: WORKS. Compile C to LLVM bitcode with `clang -emit-llvm`, IREE links at IR level and inlines before native codegen.

```bash
# Compile to bitcode (NOT .o!)
~/iree-install/bin/clang --target=aarch64-none-elf \
    -emit-llvm -c -O3 -ffreestanding -nostdlib \
    attention_neon.c -o attention_neon.bc
```

The MLIR substitution uses:
```mlir
func.func private @attention_head(...) attributes { hal.import.bitcode = true, llvm.bareptr = true }
```

### CPU target attributes

Must include `iree.encoding.resolver = #iree_cpu.cpu_encoding_resolver<>` in the target attribute or compilation fails. Copy the exact target string from the CPU O3 dispatch dump.

### NEON in bitcode

Can't use `#include <arm_neon.h>` with freestanding clang for bare-metal target. Use GCC vector extensions instead:
```c
typedef float float32x4_t __attribute__((vector_size(16)));
```
LLVM auto-vectorizes these to NEON instructions.

### Freestanding constraints

No libc, no `expf()`, no `sqrtf()`. Write your own approximations:
- `fast_expf()`: Schraudolph-style with polynomial refinement
- Use `__builtin_memcpy` for aligned loads

## GOTCHA: Tracy tracing kills performance

IREE was rebuilt with `-DIREE_ENABLE_RUNTIME_TRACING=ON` for profiling. This adds **~165ms overhead** per inference (35ms → 200ms). To get real performance numbers, rebuild without tracing:

```bash
cd /home/bourram/iree/build
cmake -DIREE_ENABLE_RUNTIME_TRACING=OFF .
cmake --build . --target iree-run-module iree-benchmark-module -- -j$(nproc)
cp tools/iree-run-module tools/iree-benchmark-module /home/bourram/iree-install/bin/
```

## Tracy profiling

- IREE built with `-DIREE_ENABLE_RUNTIME_TRACING=ON` (`IREE_TRACING_MODE=2`)
- `tracy-capture` at `/home/bourram/bin/tracy-capture`
- `tracy-csvexport` must be built from IREE's pinned Tracy (v0.11.2, protocol 72): `cd ~/iree/third_party/tracy && cmake -B csvexport/build -S csvexport -DNO_FILESELECTOR=ON -DCMAKE_C_COMPILER=gcc-12 -DCMAKE_CXX_COMPILER=gcc-12`
- Tracy profiler GUI needs matching protocol version. Desktop tracy-profiler may segfault on version mismatch.
- Traces are large (~275MB for 142K zones). Single-inference traces via `iree-run-module` are ~2MB.

## nsys profiling

- GPU: `nsys profile` + `nsys stats --report cuda_gpu_kern_sum` gives per-kernel timing
- CPU: `nsys profile -t osrt,nvtx --sample=cpu` gives sampling data, but IREE's zones are Tracy-based not NVTX-based, so `nvtx_sum` report is empty
- CPU kernel hotspots show up in `SAMPLING_CALLCHAINS` table in the sqlite export

## The 14 dispatches

See `DISPATCH_FLOW.md` for the visual graph. Summary:

**Prologue** (1x): D0 conv → D1 pos_embed add
**Transformer block** (×12): D2 mean_center → D3 rms_norm → D4 broadcast → D5 QKV matmul → D6 transpose+bias → D7 attention → D8 output_proj → D2 mean_center → D3 rms_norm → D11 MLP_FC1+GELU → D12 MLP_FC2+residual
**Epilogue** (1x): D2 mean_center → D135 sum_sq → D136 cls_norm → D137 classifier

GPU and CPU compile to the same dispatch structure (same numbering at O0). CPU O3 renumbers and fuses differently (e.g., broadcast+matmul fused, different dispatch IDs).

## Performance summary

| Variant | Total latency | GPU kernel time |
|---------|--------------|-----------------|
| PyTorch (cuBLAS) | 20 ms | ~20 ms |
| IREE GPU + WMMA custom | ~220 ms | ~37 ms |
| IREE CPU O3 + custom attention | 348 ms | — |
| IREE CPU O3 baseline (12 threads) | 1,122 ms | — |
| IREE GPU O0 (no custom) | 4,831 ms | ~708 ms |

Note: IREE's ~220ms includes ~180ms of HAL runtime overhead (buffer management,
event sync, dispatch scheduling). The GPU kernels themselves are 37ms (1.85x of
PyTorch). The gap to PyTorch is IREE's dispatch model, not kernel quality.
