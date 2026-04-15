# GPU dispatch ↔ source lookup

When you see a kernel name like `main_async_dispatch_11_batch_matmul_...` in
Tracy or nsys, use the dispatch number to find the source.

| Dispatch | Kernel symbol                                                   | .cu source              | PTX object           | Role                |
|----------|-----------------------------------------------------------------|-------------------------|----------------------|---------------------|
| D0       | main_async_dispatch_0_conv_768x14x14x3x16x16_f32                | conv_patch_embed.cu     | ptx/dispatch_0.ptx   | Patch embed conv    |
| D1       | main_async_dispatch_1_elementwise_151296_f32                    | add_pos_embed.cu        | ptx/dispatch_1.ptx   | Position embed add  |
| D2       | main_async_dispatch_2_reduction_197x768_f32                     | mean_center.cu          | ptx/dispatch_2.ptx   | LN: subtract mean   |
| D3       | main_async_dispatch_3_reduction_197x768_f32                     | rms_norm_scale.cu       | ptx/dispatch_3.ptx   | LN: rsqrt + scale   |
| D4       | main_async_dispatch_4_elementwise_broadcast_197x768x2304_f32    | qkv_broadcast.cu        | ptx/dispatch_4.ptx   | QKV broadcast       |
| **D5**   | main_async_dispatch_5_batch_matmul_197x1x2304x768_f32           | **wmma_gemm.cu**        | **ptx/wmma_gemm.ptx**| QKV projection      |
| D6       | main_async_dispatch_6_elementwise_transpose_197x3x768_f32       | qkv_transpose_bias.cu   | ptx/dispatch_6.ptx   | QKV transpose+bias  |
| D7       | main_async_dispatch_7_attention_12x197x64x64x197                | flash_attention_wmma.cu | ptx/dispatch_7.ptx   | Flash attention     |
| **D8**   | main_async_dispatch_8_matmul_197x768x768_f32                    | **wmma_gemm.cu**        | **ptx/wmma_gemm.ptx**| Output projection   |
| **D11**  | main_async_dispatch_11_batch_matmul_1x197x3072x768_f32          | **wmma_gemm.cu**        | **ptx/wmma_gemm.ptx**| MLP FC1 + GELU      |
| **D12**  | main_async_dispatch_12_batch_matmul_1x197x768x3072_f32          | **wmma_gemm.cu**        | **ptx/wmma_gemm.ptx**| MLP FC2 + bias+resid|
| D135     | main_async_dispatch_135_reduction_197x768_f32                   | sum_of_squares.cu       | ptx/dispatch_135.ptx | Final LN: sum_sq    |
| D136     | main_async_dispatch_136_elementwise_1x768_f32                   | cls_norm.cu             | ptx/dispatch_136.ptx | Final LN: normalize |
| D137     | main_async_dispatch_137_matmul_1x1000x768_f32                   | classifier_gemv.cu      | ptx/dispatch_137.ptx | Classifier head     |

## Quick rule

- Kernel name contains `dispatch_N` → N is the dispatch ID.
- For N ∈ {5, 8, 11, 12}: source is **wmma_gemm.cu** (4 entry points share one .cu file).
- For all other N: source is the .cu file whose PTX is `dispatch_N.ptx`.

## One-liner lookup

```bash
# What .cu file implements a given dispatch N?
grep -l "main_async_dispatch_N_" kernels/gpu/*.cu      # replace N
```

For example, dispatch 7:

```bash
$ grep -l "main_async_dispatch_7_" kernels/gpu/*.cu
kernels/gpu/flash_attention_wmma.cu
```
