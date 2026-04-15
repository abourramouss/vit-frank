// WMMA tensor-core GEMM kernels for ViT-B/16 dispatches on sm_87
// Uses TF32 (16x16x8) WMMA instructions
//
// Block tile: 32x32 (2x2 warps, each warp handles 16x16 via WMMA)
// K blocking: 32 (4 WMMA K-steps of 8 per shared memory load)
// Threads: 128 (4 warps)
//
// Entry points (4 dispatches, all from this file → wmma_gemm.ptx):
//   Dispatch 5  → main_async_dispatch_5_batch_matmul_197x1x2304x768_f32   (QKV projection)
//   Dispatch 8  → main_async_dispatch_8_matmul_197x768x768_f32            (output projection)
//   Dispatch 11 → main_async_dispatch_11_batch_matmul_1x197x3072x768_f32  (MLP FC1)
//   Dispatch 12 → main_async_dispatch_12_batch_matmul_1x197x768x3072_f32  (MLP FC2)

#include <mma.h>
using namespace nvcuda;

#define WMMA_M 16
#define WMMA_N 16
#define WMMA_K 8

#define BLOCK_M 32
#define BLOCK_N 32
#define K_BLOCK 32  // 4 WMMA K-steps per smem load

// Shared memory with padding to avoid bank conflicts
#define SMEM_PAD 4  // stride must be multiple of 4 for tf32 WMMA

// ============================================================
// Common WMMA GEMM core
// ============================================================
// Each warp in a 2x2 layout computes one 16x16 output tile
// warp_id = threadIdx.x / 32
// warp_row = warp_id / 2, warp_col = warp_id % 2

// ============================================================
// Dispatch 8: C[197,768] = A[197,768] @ B^T[768,768] + bias[768] + residual[197,768]
// B stored as [768,768] row-major, accessed as B^T -> col_major for WMMA
// ============================================================
extern "C" __global__ void main_async_dispatch_8_matmul_197x768x768_f32(
    const float* __restrict__ binding0,
    const float* __restrict__ binding1,
    float* __restrict__ binding2,
    int push_const0,
    int push_const1
) {
    const int M = 197, N = 768, K = 768;

    const float* A        = (const float*)((const char*)binding0 + 2420736);
    const float* residual = (const float*)((const char*)binding0 + 0);
    const float* B        = (const float*)((const char*)binding1 + push_const0);
    const float* bias     = (const float*)((const char*)binding1 + push_const1);
    float*       C        = (float*)((const char*)binding2 + 605184);

    int bm = blockIdx.y * BLOCK_M;
    int bn = blockIdx.x * BLOCK_N;

    int warp_id = threadIdx.x / 32;
    int lane_id = threadIdx.x % 32;
    int warp_row = warp_id / 2;
    int warp_col = warp_id % 2;

    __shared__ float As[BLOCK_M][K_BLOCK + SMEM_PAD];
    __shared__ float Bs[K_BLOCK][BLOCK_N + SMEM_PAD];

    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);

    for (int k = 0; k < K; k += K_BLOCK) {
        // Cooperative load A[BLOCK_M, K_BLOCK] - 128 threads load 32*32=1024 floats
        for (int i = threadIdx.x; i < BLOCK_M * K_BLOCK; i += 128) {
            int r = i / K_BLOCK, c_idx = i % K_BLOCK;
            int gr = bm + r, gk = k + c_idx;
            As[r][c_idx] = (gr < M && gk < K) ? A[gr * K + gk] : 0.0f;
        }
        // Cooperative load B^T: B stored [N,K] row-major
        // We load B[K_BLOCK, BLOCK_N] where B_loaded[kk][nn] = B_stored[bn+nn][k+kk]
        for (int i = threadIdx.x; i < K_BLOCK * BLOCK_N; i += 128) {
            int kk = i / BLOCK_N, nn = i % BLOCK_N;
            int gk = k + kk, gn = bn + nn;
            Bs[kk][nn] = (gk < K && gn < N) ? B[gn * K + gk] : 0.0f;
        }
        __syncthreads();

        // 4 WMMA steps per K_BLOCK
        #pragma unroll
        for (int kk = 0; kk < K_BLOCK; kk += WMMA_K) {
            wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, wmma::precision::tf32, wmma::row_major> a_frag;
            wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, wmma::precision::tf32, wmma::row_major> b_frag;

            wmma::load_matrix_sync(a_frag, &As[warp_row * WMMA_M][kk], K_BLOCK + SMEM_PAD);
            wmma::load_matrix_sync(b_frag, &Bs[kk][warp_col * WMMA_N], BLOCK_N + SMEM_PAD);
            wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
        }
        __syncthreads();
    }

    // Store accumulator to shared memory, apply epilogue, write to global
    __shared__ float Cs[BLOCK_M][BLOCK_N + SMEM_PAD];
    wmma::store_matrix_sync(&Cs[warp_row * WMMA_M][warp_col * WMMA_N],
                            c_frag, BLOCK_N + SMEM_PAD, wmma::mem_row_major);
    __syncthreads();

    // Each thread writes multiple elements with epilogue
    for (int i = threadIdx.x; i < BLOCK_M * BLOCK_N; i += 128) {
        int r = i / BLOCK_N, c_idx = i % BLOCK_N;
        int gr = bm + r, gc = bn + c_idx;
        if (gr < M && gc < N) {
            C[gr * N + gc] = Cs[r][c_idx] + bias[gc] + residual[gr * N + gc];
        }
    }
}

// ============================================================
// Dispatch 11: C[197,3072] = GELU(A[197,768] @ B[768,3072] + bias[3072])
// B is [768,3072] row-major (no transpose)
// ============================================================
extern "C" __global__ void main_async_dispatch_11_batch_matmul_1x197x3072x768_f32(
    const float* __restrict__ binding0,
    const float* __restrict__ binding1,
    float* __restrict__ binding2,
    int push_const0,
    int push_const1
) {
    const int M = 197, N = 3072, K = 768;

    const float* A    = (const float*)((const char*)binding0 + 1210368);
    const float* B    = (const float*)((const char*)binding1 + push_const0);
    const float* bias = (const float*)((const char*)binding1 + push_const1);
    float*       C    = (float*)((const char*)binding2 + 1815552);

    int bm = blockIdx.y * BLOCK_M;
    int bn = blockIdx.x * BLOCK_N;

    int warp_id = threadIdx.x / 32;
    int warp_row = warp_id / 2;
    int warp_col = warp_id % 2;

    __shared__ float As[BLOCK_M][K_BLOCK + SMEM_PAD];
    __shared__ float Bs[K_BLOCK][BLOCK_N + SMEM_PAD];

    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);

    for (int k = 0; k < K; k += K_BLOCK) {
        for (int i = threadIdx.x; i < BLOCK_M * K_BLOCK; i += 128) {
            int r = i / K_BLOCK, c_idx = i % K_BLOCK;
            int gr = bm + r, gk = k + c_idx;
            As[r][c_idx] = (gr < M && gk < K) ? A[gr * K + gk] : 0.0f;
        }
        for (int i = threadIdx.x; i < K_BLOCK * BLOCK_N; i += 128) {
            int kk = i / BLOCK_N, nn = i % BLOCK_N;
            int gk = k + kk, gn = bn + nn;
            Bs[kk][nn] = (gk < K && gn < N) ? B[gk * N + gn] : 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < K_BLOCK; kk += WMMA_K) {
            wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, wmma::precision::tf32, wmma::row_major> a_frag;
            wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, wmma::precision::tf32, wmma::row_major> b_frag;

            wmma::load_matrix_sync(a_frag, &As[warp_row * WMMA_M][kk], K_BLOCK + SMEM_PAD);
            wmma::load_matrix_sync(b_frag, &Bs[kk][warp_col * WMMA_N], BLOCK_N + SMEM_PAD);
            wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
        }
        __syncthreads();
    }

    __shared__ float Cs[BLOCK_M][BLOCK_N + SMEM_PAD];
    wmma::store_matrix_sync(&Cs[warp_row * WMMA_M][warp_col * WMMA_N],
                            c_frag, BLOCK_N + SMEM_PAD, wmma::mem_row_major);
    __syncthreads();

    for (int i = threadIdx.x; i < BLOCK_M * BLOCK_N; i += 128) {
        int r = i / BLOCK_N, c_idx = i % BLOCK_N;
        int gr = bm + r, gc = bn + c_idx;
        if (gr < M && gc < N) {
            float val = Cs[r][c_idx] + bias[gc];
            // GELU: x * 0.5 * (1 + erf(x / sqrt(2)))
            C[gr * N + gc] = val * 0.5f * (1.0f + erff(val * 0.70710678118f));
        }
    }
}

// ============================================================
// Dispatch 12: C[197,768] = A[197,3072] @ B[3072,768] + bias[768] + residual[197,768]
// B is [3072,768] row-major (no transpose)
// ============================================================
extern "C" __global__ void main_async_dispatch_12_batch_matmul_1x197x768x3072_f32(
    const float* __restrict__ binding0,
    const float* __restrict__ binding1,
    float* __restrict__ binding2,
    int push_const0,
    int push_const1
) {
    const int M = 197, N = 768, K = 3072;

    const float* A        = (const float*)((const char*)binding0 + 1815552);
    const float* residual = (const float*)((const char*)binding0 + 605184);
    const float* B        = (const float*)((const char*)binding1 + push_const0);
    const float* bias     = (const float*)((const char*)binding1 + push_const1);
    float*       C        = (float*)((const char*)binding2 + 0);

    int bm = blockIdx.y * BLOCK_M;
    int bn = blockIdx.x * BLOCK_N;

    int warp_id = threadIdx.x / 32;
    int warp_row = warp_id / 2;
    int warp_col = warp_id % 2;

    __shared__ float As[BLOCK_M][K_BLOCK + SMEM_PAD];
    __shared__ float Bs[K_BLOCK][BLOCK_N + SMEM_PAD];

    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);

    for (int k = 0; k < K; k += K_BLOCK) {
        for (int i = threadIdx.x; i < BLOCK_M * K_BLOCK; i += 128) {
            int r = i / K_BLOCK, c_idx = i % K_BLOCK;
            int gr = bm + r, gk = k + c_idx;
            As[r][c_idx] = (gr < M && gk < K) ? A[gr * K + gk] : 0.0f;
        }
        for (int i = threadIdx.x; i < K_BLOCK * BLOCK_N; i += 128) {
            int kk = i / BLOCK_N, nn = i % BLOCK_N;
            int gk = k + kk, gn = bn + nn;
            Bs[kk][nn] = (gk < K && gn < N) ? B[gk * N + gn] : 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < K_BLOCK; kk += WMMA_K) {
            wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, wmma::precision::tf32, wmma::row_major> a_frag;
            wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, wmma::precision::tf32, wmma::row_major> b_frag;

            wmma::load_matrix_sync(a_frag, &As[warp_row * WMMA_M][kk], K_BLOCK + SMEM_PAD);
            wmma::load_matrix_sync(b_frag, &Bs[kk][warp_col * WMMA_N], BLOCK_N + SMEM_PAD);
            wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
        }
        __syncthreads();
    }

    __shared__ float Cs[BLOCK_M][BLOCK_N + SMEM_PAD];
    wmma::store_matrix_sync(&Cs[warp_row * WMMA_M][warp_col * WMMA_N],
                            c_frag, BLOCK_N + SMEM_PAD, wmma::mem_row_major);
    __syncthreads();

    for (int i = threadIdx.x; i < BLOCK_M * BLOCK_N; i += 128) {
        int r = i / BLOCK_N, c_idx = i % BLOCK_N;
        int gr = bm + r, gc = bn + c_idx;
        if (gr < M && gc < N) {
            C[gr * N + gc] = Cs[r][c_idx] + bias[gc] + residual[gr * N + gc];
        }
    }
}

// ============================================================
// Dispatch 5: C[197,2304] = A[197,768] @ B[768,2304]
// B is [768,2304] row-major (no transpose), no epilogue
// Reads B from broadcast buffer (first slice only, all identical)
// ============================================================
extern "C" __global__ void main_async_dispatch_5_batch_matmul_197x1x2304x768_f32(
    const float* __restrict__ binding0,
    float* __restrict__ binding1
) {
    const int M = 197, N = 2304, K = 768;

    const float* A = (const float*)((const char*)binding0 + 1210368);
    const float* B = (const float*)((const char*)binding0 + 1815552);
    float*       C = (float*)((const char*)binding1 + 1396159488);

    int bm = blockIdx.y * BLOCK_M;
    int bn = blockIdx.x * BLOCK_N;

    int warp_id = threadIdx.x / 32;
    int warp_row = warp_id / 2;
    int warp_col = warp_id % 2;

    __shared__ float As[BLOCK_M][K_BLOCK + SMEM_PAD];
    __shared__ float Bs[K_BLOCK][BLOCK_N + SMEM_PAD];

    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);

    for (int k = 0; k < K; k += K_BLOCK) {
        for (int i = threadIdx.x; i < BLOCK_M * K_BLOCK; i += 128) {
            int r = i / K_BLOCK, c_idx = i % K_BLOCK;
            int gr = bm + r, gk = k + c_idx;
            As[r][c_idx] = (gr < M && gk < K) ? A[gr * K + gk] : 0.0f;
        }
        for (int i = threadIdx.x; i < K_BLOCK * BLOCK_N; i += 128) {
            int kk = i / BLOCK_N, nn = i % BLOCK_N;
            int gk = k + kk, gn = bn + nn;
            Bs[kk][nn] = (gk < K && gn < N) ? B[gk * N + gn] : 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < K_BLOCK; kk += WMMA_K) {
            wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, wmma::precision::tf32, wmma::row_major> a_frag;
            wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, wmma::precision::tf32, wmma::row_major> b_frag;

            wmma::load_matrix_sync(a_frag, &As[warp_row * WMMA_M][kk], K_BLOCK + SMEM_PAD);
            wmma::load_matrix_sync(b_frag, &Bs[kk][warp_col * WMMA_N], BLOCK_N + SMEM_PAD);
            wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
        }
        __syncthreads();
    }

    // No epilogue - direct store
    __shared__ float Cs[BLOCK_M][BLOCK_N + SMEM_PAD];
    wmma::store_matrix_sync(&Cs[warp_row * WMMA_M][warp_col * WMMA_N],
                            c_frag, BLOCK_N + SMEM_PAD, wmma::mem_row_major);
    __syncthreads();

    for (int i = threadIdx.x; i < BLOCK_M * BLOCK_N; i += 128) {
        int r = i / BLOCK_N, c_idx = i % BLOCK_N;
        int gr = bm + r, gc = bn + c_idx;
        if (gr < M && gc < N) {
            C[gr * N + gc] = Cs[r][c_idx];
        }
    }
}
