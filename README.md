# vit-frank: ViT-B/16 with Modular MLIR Components

Two paths to the same model:

1. **Export path** (production): `PyTorch → iree-turbine aot.export() → vit_b_16.mlir → iree-compile + kernel substitutions → vmfb`
2. **Component path** (understanding/testing): Decomposed MLIR modules linked via `iree-link`, matching the same dispatch structure

The export path is the source of truth. The component path is a transparent mirror for reading, testing, and developing individual pieces.

## Project Structure

```
vit-frank/
├── export/
│   ├── export_and_compile.sh      # aot.export() → vit_b_16.mlir → iree-compile
│   └── gen_input.py               # Generate test input (1x3x224x224)
├── architectures/
│   └── vit_inference.mlir         # Readable mirror of the dispatch graph
├── components/
│   ├── patch_embed/               # Conv patch embedding + CLS + pos embed
│   ├── attention/                 # Multi-head self-attention
│   ├── layernorm/                 # Mean-center + RMS norm
│   ├── mlp/                       # FC1+GELU, FC2+residual
│   └── classifier/                # Final LN + classification head
├── models/
│   └── vitb16/
│       ├── hparams.mlir           # Scalar hyperparameters (768 hidden, 12 heads, etc.)
│       └── params.mlir            # Weight accessors via #flow.parameter.named
├── kernels/
│   ├── gpu/                       # Custom CUDA kernels (WMMA tensor cores)
│   │   ├── wmma_gemm.cu           # TF32 WMMA GEMMs for D5,D8,D11,D12
│   │   ├── flash_attention_wmma.cu # WMMA flash attention for D7
│   │   ├── *.ptx                  # Compiled PTX for sm_87
│   │   └── dispatch_*.mlir        # HAL executable substitution MLIRs
│   └── cpu/                       # Custom C kernels (NEON via LLVM bitcode)
│       ├── attention_neon.c       # NEON attention (compiled to .bc)
│       └── attention_sub.mlir     # CPU dispatch substitution
├── scripts/
│   ├── bench_gpu.sh               # GPU benchmark (needs --device_allocator=caching)
│   └── bench_compare.py           # PyTorch vs IREE comparison with plots
├── tests/
└── DISPATCH_FLOW.md               # Visual dispatch graph documentation
```

## Dispatch Map

14 dispatches, each replaceable independently:

| ID | Operation | GPU kernel | CPU kernel |
|----|-----------|-----------|------------|
| D0 | Patch embedding conv | conv_patch_embed.cu | IREE codegen |
| D1 | Position embed add | add_pos_embed.cu | IREE codegen |
| D2 | Mean-center | mean_center.cu | IREE codegen |
| D3 | RMS norm + scale | rms_norm_scale.cu | IREE codegen |
| D4 | QKV weight broadcast | qkv_broadcast.cu | (fused on CPU) |
| D5 | QKV projection | **wmma_gemm.cu (TF32)** | IREE codegen |
| D6 | QKV transpose + bias | qkv_transpose_bias.cu | (fused on CPU) |
| D7 | Multi-head attention | **flash_attention_wmma.cu** | **attention_neon.c** |
| D8 | Output projection | **wmma_gemm.cu (TF32)** | IREE codegen |
| D11 | MLP FC1 + GELU | **wmma_gemm.cu (TF32)** | IREE codegen |
| D12 | MLP FC2 + residual | **wmma_gemm.cu (TF32)** | IREE codegen |
| D135 | Sum of squares | sum_of_squares.cu | IREE codegen |
| D136 | CLS token norm | cls_norm.cu | IREE codegen |
| D137 | Classifier GEMV | classifier_gemv.cu | IREE codegen |

## Performance (Jetson AGX Orin, sm_87)

| Variant | Latency | GPU kernel time |
|---------|---------|----------------|
| PyTorch (cuBLAS) | 20 ms | ~20 ms |
| IREE + WMMA custom GPU | 35 ms | 34 ms |
| IREE + custom CPU attention | 348 ms | — |
| IREE CPU O3 baseline | 1,122 ms | — |
| IREE GPU O0 (no custom) | 4,831 ms | ~708 ms |

## Key Findings

- **GPU**: Custom WMMA kernels brought IREE within 1.7x of PyTorch cuBLAS (from 245x)
- **CPU**: Attention is 82% of CPU time; custom NEON kernel gave 4x speedup
- **Runtime overhead**: `--device_allocator=caching` is critical (6x speedup from buffer reuse)
- **CPU external dispatch**: Use LLVM bitcode (`hal.import.bitcode`), NOT object files (`hal.import.static`)

## Build

### Export path (default)

```bash
# 1. Export from PyTorch (produces 661MB vit_b_16.mlir)
cd export && bash export_and_compile.sh

# 2. Compile with custom GPU kernels substituted
nvcc -ptx --gpu-architecture=compute_87 -std=c++14 kernels/gpu/wmma_gemm.cu -o kernels/gpu/wmma_gemm.ptx

iree-compile export/vit_b_16.mlir \
    --iree-hal-target-device=cuda --iree-cuda-target=sm_87 \
    --iree-hal-executable-object-search-path=kernels/gpu \
    --iree-hal-substitute-executable-source='main$async_dispatch_8=kernels/gpu/dispatch_8.mlir' \
    ... (all 14 dispatches) \
    -o vit.vmfb

# 3. Benchmark
iree-benchmark-module --module=vit.vmfb --device=cuda \
    --device_allocator=caching --benchmark_repetitions=100
```

### Component path (for understanding/testing)

```bash
# Link components into a single MLIR
iree-link architectures/vit_inference.mlir \
    --link-module models/vitb16/hparams.mlir \
    --link-module models/vitb16/params.mlir \
    --link-module components/attention/self_attention.mlir \
    --link-module components/layernorm/layernorm.mlir \
    --link-module components/mlp/mlp_block.mlir \
    --link-module components/patch_embed/patch_embed.mlir \
    --link-module components/classifier/classify.mlir \
    -o linked_vit.mlir

# Compile (same substitutions apply)
iree-compile linked_vit.mlir --iree-hal-target-device=cuda ... -o vit.vmfb
```

## Build (CPU with custom attention)

```bash
# Compile attention to LLVM bitcode (NOT .o!)
clang --target=aarch64-none-elf -emit-llvm -c -O3 -ffreestanding \
    kernels/cpu/attention_neon.c -o kernels/cpu/attention_neon.bc

# Compile model
iree-compile model.mlir \
    --iree-hal-target-backends=llvm-cpu --iree-opt-level=O3 \
    --iree-hal-executable-object-search-path=kernels/cpu \
    --iree-hal-substitute-executable-source='main$async_dispatch_4=kernels/cpu/attention_sub.mlir' \
    -o vit_cpu.vmfb
```
