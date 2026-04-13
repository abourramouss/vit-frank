# ViT-B/16 Dispatch Flow Graph

14 unique dispatches, 168 total kernel launches (most dispatches run 12x, once per transformer block).

## Prologue (1x)

```
Input: [1, 3, 224, 224]
    │
    ▼ reshape → [3, 224, 224]
┌─────────────────────────────────────────────┐
│ D0: conv 768x14x14x3x16x16                 │  Patch embedding (stride-16 conv)
│     [3,224,224] * W[768,3,16,16] + bias     │  → [14, 14, 768]
└─────────────────────────────────────────────┘
    │ reshape → [1, 196, 768]
    │ tensor.update (prepend CLS token) → [1, 197, 768]
    │ reshape → [151296]
    ▼
┌─────────────────────────────────────────────┐
│ D1: elementwise_151296                      │  Add position embeddings
│     patches + pos_embed → [151296]          │
└─────────────────────────────────────────────┘
    │ reshape → [197, 768]
    ▼
```

## Transformer Block (×12)

```
    ┌──────────── residual ────────────────────────────────────┐
    │                                                          │
    ▼                                                          │
┌─────────────────────────────────────────────┐                │
│ D2: reduction_197x768 (mean-center)         │  LayerNorm     │
│     out[r,c] = x[r,c] - mean(x[r,:])       │  part 1        │
└─────────────────────────────────────────────┘                │
    ▼                                                          │
┌─────────────────────────────────────────────┐                │
│ D3: reduction_197x768 (RMS norm + scale)    │  LayerNorm     │
│     out = x * rsqrt(var+ε) * γ + β         │  part 2        │
└─────────────────────────────────────────────┘                │
    │ reshape → [197, 1, 768]                                  │
    ▼                                                          │
┌─────────────────────────────────────────────┐                │
│ D4: broadcast [2304,768] → [197,768,2304]   │  QKV weight    │
│     (we only write batch 0)                 │  broadcast     │
└─────────────────────────────────────────────┘                │
    ▼                                                          │
┌─────────────────────────────────────────────┐                │
│ D5: batch_matmul 197×1×2304×768 (WMMA)      │  QKV project   │
│     [197,1,768] @ [197,768,2304]            │  → [197,1,2304]│
└─────────────────────────────────────────────┘                │
    │ reshape → [197, 3, 768]                                  │
    ▼                                                          │
┌─────────────────────────────────────────────┐                │
│ D6: transpose_197x3x768 + bias             │  Split Q,K,V   │
│     [197,3,768] → [3,197,768] + bias        │  + QKV bias    │
└─────────────────────────────────────────────┘                │
    │ reshape → [3, 197, 1, 12, 64]                            │
    ▼                                                          │
┌─────────────────────────────────────────────┐                │
│ D7: attention 12×197×64 (WMMA flash-style)  │  Multi-head    │
│     Q@K^T*scale → softmax → @V              │  attention     │
│     → [197, 12, 64]                         │                │
└─────────────────────────────────────────────┘                │
    │ reshape → [197, 768]                                     │
    ▼                                                          │
┌─────────────────────────────────────────────┐                │
│ D8: matmul 197×768×768 (WMMA) + bias + res  │  Output proj   │
│     out = x @ W^T + bias + residual ────────┼────────────────┘
│     → [197, 768]                            │
└─────────────────────────────────────────────┘
    │
    ┌──────────── residual ────────────────────────────────────┐
    │                                                          │
    ▼                                                          │
┌─────────────────────────────────────────────┐                │
│ D2: reduction_197x768 (mean-center)         │  LayerNorm     │
└─────────────────────────────────────────────┘                │
    ▼                                                          │
┌─────────────────────────────────────────────┐                │
│ D3: reduction_197x768 (RMS norm + scale)    │  LayerNorm     │
└─────────────────────────────────────────────┘                │
    ▼                                                          │
┌─────────────────────────────────────────────┐                │
│ D11: matmul 1×197×3072×768 (WMMA) + GELU   │  MLP FC1       │
│      x @ W + bias → GELU → [1,197,3072]    │                │
└─────────────────────────────────────────────┘                │
    ▼                                                          │
┌─────────────────────────────────────────────┐                │
│ D12: matmul 1×197×768×3072 (WMMA) + res    │  MLP FC2       │
│      x @ W + bias + residual ───────────────┼────────────────┘
│      → [1, 197, 768]                        │
└─────────────────────────────────────────────┘
    │
    ▼ (feed into next block's D2)
```

## Epilogue (1x)

```
    │ [197, 768] (output of block 12)
    ▼
┌─────────────────────────────────────────────┐
│ D2: reduction_197x768 (mean-center)         │  Final
│     (last invocation)                       │  LayerNorm
└─────────────────────────────────────────────┘
    ▼
┌─────────────────────────────────────────────┐
│ D135: reduction_197x768 (sum of squares)    │  Variance for
│       → [197] (one per token)               │  final norm
└─────────────────────────────────────────────┘
    ▼
┌─────────────────────────────────────────────┐
│ D136: elementwise_1x768 (normalize CLS)     │  Final norm on
│       CLS token: x * rsqrt(var/768+ε)*γ+β  │  CLS token only
│       → [1, 768]                            │
└─────────────────────────────────────────────┘
    ▼
┌─────────────────────────────────────────────┐
│ D137: matmul 1×1000×768 + bias              │  Classification
│       [1,768] @ W^T[768,1000] + bias        │  head
│       → [1, 1000]                           │
└─────────────────────────────────────────────┘
    │
    ▼
Output: [1, 1000] logits
```

## Dispatch Invocation Counts

| Dispatch | Name | Calls | Kernel type |
|----------|------|-------|-------------|
| D0 | Patch embedding conv | 1 | Custom CUDA |
| D1 | Position embed add | 1 | Custom CUDA |
| D2 | Mean-center | 25 (12×2+1) | Custom CUDA |
| D3 | LayerNorm | 24 (12×2) | Custom CUDA |
| D4 | Weight broadcast | 12 | Custom CUDA |
| D5 | QKV matmul | 12 | **WMMA TF32** |
| D6 | Transpose + QKV bias | 12 | Custom CUDA |
| D7 | Multi-head attention | 12 | **WMMA TF32** |
| D8 | Output projection | 12 | **WMMA TF32** |
| D11 | MLP FC1 + GELU | 12 | **WMMA TF32** |
| D12 | MLP FC2 + residual | 12 | **WMMA TF32** |
| D135 | Sum of squares | 1 | Custom CUDA |
| D136 | Final CLS norm | 1 | Custom CUDA |
| D137 | Classifier head | 1 | Custom CUDA (GEMV) |
| **Total** | | **168** | |
