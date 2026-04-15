# Per-dispatch wall time — ViT-B/16 on Jetson AGX Orin

Measured:
- CPU: `vit_cpu.vmfb` with custom NEON classifier — tracy trace, 5 reps + 1 warmup, `--task_topology_group_count=12`
- GPU: `vit_cuda.vmfb` (14 custom WMMA dispatches) — nsys trace, 22 inferences (5 reps × 3 benchmark iters + warmup), `--device_allocator=caching`
- Torch: `torchvision.models.vit_b_16(weights='DEFAULT')`, PyTorch `time.perf_counter` loop with `cuda.synchronize`, 100 iters after 20 warmup

Methodology:
- CPU wall-per-dispatch: tracy unwrapped events, grouped into bursts per transformer-block firing (1 ms gap), summed across all bursts in one inference.
- GPU wall-per-dispatch: nsys `cuda_gpu_kern_sum` total_ns ÷ 22 iterations. GPU kernels are serial on the stream so total = wall contribution.

## End-to-end

### Steady-state inference (after warmup, hot cache)

| Runtime | Wall per inference | Kernel time per inference | Other |
|---|---|---|---|
| **PyTorch CUDA (cuBLAS)** | **19.55 ms** (median of 100) | ~20 ms | — |
| IREE GPU (14 custom WMMA) | 211 ms | 37 ms | ~174 ms HAL overhead |
| IREE CPU (12 threads, O3 + custom NEON classifier) | 1441 ms | — | — |

### One-shot real wall clock (cold process, `time`)

Single forward pass starting from nothing — includes interpreter startup, imports,
weight loading, device setup. This is what you actually wait for in a script.

| Command | `real` | `user` | `sys` |
|---|---|---|---|
| `python3.8 torch_one_shot.py` (torchvision + weights cache) | **9.17 s** | 24.0 s | 61.2 s |
| `iree-run-module … --device=cuda … vit_cuda.vmfb` | **0.99 s** | 0.15 s | 0.84 s |
| `iree-run-module … --device=local-task … vit_cpu.vmfb` | **1.89 s** | 12.8 s | 0.69 s |

Once you pay the startup cost, Torch dominates on per-inference latency — but if you
*only need one result*, IREE-CUDA gets there 9× faster because there's no Python,
no torchvision import, no `.cuda()` transfer, and weights are baked into the VMFB.

## CPU vs GPU per dispatch (IREE, matched by logical role)

| Op | CPU disp | CPU wall/iter | GPU disp | GPU wall/iter | CPU / GPU |
|---|---|---|---|---|---|
| Conv patch_embed | D0 | 24.8 ms | D0 | 6.06 ms | 4.1× |
| Pos-embed add | D1 | 77 µs | D1 | 12.6 µs | 6.1× |
| LayerNorm (25 instances) | D2 + D6 + D9 | 0.34 + 4.1 + 3.8 = 8.2 ms | D2 + D3 | 0.23 + 0.26 = 485 µs | 17× |
| QKV projection (12 blocks) | D3 | 97.6 ms | D4 + D5 | 2.11 + 5.26 = 7.37 ms | 13× |
| QKV transpose+bias | — (fused) | — | D6 | 310 µs | — |
| **Attention** (12 blocks) | D4 | **1105 ms** | D7 | **1.27 ms** | **871×** |
| Output projection (12 blocks) | D5 | 21.9 ms | D8 | 3.75 ms | 5.8× |
| MLP1 FC+GELU (12 blocks) | D7 | 94.8 ms | D11 | 8.18 ms | 12× |
| MLP2 FC+bias+resid (12 blocks) | D8 | 84.6 ms | D12 | 9.43 ms | 9.0× |
| Final LayerNorm | D86 + D87 | 377 + 333 = 0.71 ms | D135 + D136 | 6.8 + 4.1 = 11 µs | 65× |
| Final elementwise | D88 | 1.4 µs | — (folded) | — | — |
| **Classifier** (batch-1 GEMV) | D89 (custom NEON) | **86 µs** | D137 | **163 µs** | **0.53× ← CPU wins** |
| **Kernel total** | | **1437 ms** | | **37.0 ms** | 39× |
| **Wall total (inc. runtime overhead)** | | **1441 ms** | | **211 ms** (174 ms HAL) | 6.8× |
| **Torch wall (reference)** | | **19.55 ms** | | **19.55 ms** | — |

## CPU detail (raw tracy per dispatch)

| Disp | Wall/iter | Calls/iter | Wgs/call | Notes |
|---|---|---|---|---|
| D0  | 24,821 µs | 1   | 24   | conv patch_embed |
| D1  |     77 µs | 1   | 37   | pos_embed elementwise |
| D2  |    342 µs | 1   | 197  | final-LN reduction |
| D3  | 97,645 µs | 12  | 48   | QKV matmul (per block) |
| D4  |1,104,774 µs| 12 | 2364 | attention (per block) — the killer |
| D5  | 21,864 µs | 12  | 48   | OutProj matmul |
| D6  |  4,116 µs | 12  | 197  | pre-attn LN reduction |
| D7  | 94,800 µs | 12  | 192  | MLP1 matmul |
| D8  | 84,584 µs | 12  | 48   | MLP2 matmul |
| D9  |  3,773 µs | 11  | 197  | post-MLP LN reduction |
| D86 |    378 µs | 1   | 197  | final-LN reduction |
| D87 |    333 µs | 1   | 197  | final-LN reduction |
| D88 |      1 µs | 1   | 1    | final elementwise |
| D89 |     86 µs | 1   | 10   | **classifier (custom NEON)** |

## GPU detail (raw nsys per dispatch)

| Disp | Wall/iter | Calls/iter | Notes |
|---|---|---|---|
| D0   | 6,059 µs | 1  | conv patch_embed (our naive, IREE codegen does 700 µs) |
| D1   |    13 µs | 1  | pos_embed add |
| D2   |   228 µs | 25 | LN mean_center |
| D3   |   257 µs | 24 | LN rms+scale |
| D4   | 2,111 µs | 12 | QKV broadcast (batch-0-only write) |
| D5   | 5,259 µs | 12 | QKV matmul (WMMA) |
| D6   |   310 µs | 12 | QKV transpose+bias |
| D7   | 1,267 µs | 12 | flash attention (WMMA) |
| D8   | 3,750 µs | 12 | OutProj matmul (WMMA) |
| D11  | 8,181 µs | 12 | MLP1 matmul (WMMA) |
| D12  | 9,432 µs | 12 | MLP2 matmul (WMMA) |
| D135 |   6.8 µs | 1  | final LN sum_sq |
| D136 |   4.1 µs | 1  | final LN scale |
| D137 |   163 µs | 1  | classifier GEMV (CPU beats this) |

## PyTorch op-level breakdown

From `torch.profiler` over 10 iterations (op × CUDA time):

| Op | Self CUDA/iter | Calls/iter | Avg µs/call | Covers |
|---|---|---|---|---|
| `aten::addmm` | 13.5 ms | 37 | 373 | linear+bias (QKV, OutProj, MLP1, MLP2 — 3 per block + classifier) |
| `aten::mm` | 3.9 ms | 12 | 321 | linear no bias (possibly attention output merge) |
| `aten::bmm` | 1.4 ms | 24 | 58 | attention Q@K, attn@V (2 per block) |
| `aten::native_layer_norm` | 1.2 ms | 25 | 73 | all 25 LN ops |
| `aten::_native_multi_head_attention` | 0.86 ms | 12 | 865 | fused MHA wrapper overhead |
| `aten::empty` | 0.76 ms | 79 | 10 | tensor allocation |
| `aten::gelu` | 0.25 ms | 12 | 21 | MLP activation |
| `aten::_softmax` | 0.24 ms | 12 | 20 | attention softmax |
| `aten::cudnn_convolution` | 0.33 ms | 1 | 333 | patch_embed conv |
| Everything else | ~0.3 ms | — | — | transpose, view, copy_, narrow, ... |
| **Total CUDA (profiler)** | **~22 ms** | | | (~10% overhead vs true 20 ms wall) |

PyTorch hides individual MLP1/MLP2/QKV/OutProj matmuls under `addmm`; they aren't separable from the profile without per-layer `record_function` annotations.
