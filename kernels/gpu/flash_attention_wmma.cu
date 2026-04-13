// Dispatch 7: Multi-head attention with WMMA tensor cores
// Flash-style: tile queries AND keys, stream K/V through shared memory.
//
// Grid: (12 heads, ceil(197/16)=13 query tiles) = 156 blocks
// Block: 128 threads (4 warps)
//
// Phase 1: Stream K tiles through smem, accumulate Scores in smem
//   For each K_tile of 16:
//     Load K_tile[16, 64] into smem
//     Scores[:, k_tile*16 : k_tile*16+16] += Q[16,64] @ K_tile^T[64,16]
// Phase 2: Softmax per row
// Phase 3: Stream V tiles through smem, accumulate Output in fragments
//   For each V_tile of 16:
//     Load V_tile[16, 64] into smem
//     Out[16,64] += Scores[:, v_tile*16 : v_tile*16+16] @ V_tile[16,64]
//
// Shared memory: Q(4KB) + KV_tile(4.25KB) + Scores(13KB) ≈ 21KB (fits in 48KB)

#include <mma.h>
using namespace nvcuda;

#define SEQ     197
#define SEQ_PAD 208
#define HEADS   12
#define DIM     64
#define SCALE   0.125f
#define Q_TILE  16
#define KV_TILE 16
#define N_SEQ_TILES 13  // SEQ_PAD / 16

#define QKV_IDX(qkv, s, h, d) ((qkv)*SEQ*HEADS*DIM + (s)*HEADS*DIM + (h)*DIM + (d))

#define KV_STRIDE (DIM + 4)  // 68, multiple of 4 for tf32

extern "C" __global__ void main_async_dispatch_7_attention_12x197x64x64x197(
    const float* __restrict__ binding0,
    float* __restrict__ binding1
) {
    const float* QKV = (const float*)((const char*)binding0 + 605184);
    float*       out_g = (float*)((const char*)binding1 + 2420736);

    int head    = blockIdx.x;
    int q_tile  = blockIdx.y;
    int q_start = q_tile * Q_TILE;
    int tid     = threadIdx.x;
    int warp_id = tid / 32;

    // Shared memory: fits in 48KB
    __shared__ float Q_smem[Q_TILE][DIM];           // 16*64*4 = 4,096B
    __shared__ float KV_tile[KV_TILE][KV_STRIDE];   // 16*68*4 = 4,352B
    __shared__ float scores[Q_TILE][SEQ_PAD];        // 16*208*4 = 13,312B
    // Total: ~21KB

    // ======== Load Q tile [16, 64] ========
    for (int i = tid; i < Q_TILE * DIM; i += 128) {
        int qr = i / DIM, qd = i % DIM;
        int gq = q_start + qr;
        Q_smem[qr][qd] = (gq < SEQ) ? QKV[QKV_IDX(0, gq, head, qd)] : 0.0f;
    }

    // Init scores to 0
    for (int i = tid; i < Q_TILE * SEQ_PAD; i += 128) {
        scores[i / SEQ_PAD][i % SEQ_PAD] = 0.0f;
    }
    __syncthreads();

    // ======== Phase 1: Scores = Q @ K^T, streaming K tiles ========
    for (int kt = 0; kt < N_SEQ_TILES; kt++) {
        // Load K_tile[16, 64]
        for (int i = tid; i < KV_TILE * DIM; i += 128) {
            int kr = i / DIM, kd = i % DIM;
            int gs = kt * KV_TILE + kr;
            KV_tile[kr][kd] = (gs < SEQ) ? QKV[QKV_IDX(1, gs, head, kd)] : 0.0f;
        }
        __syncthreads();

        // WMMA: scores[:, kt*16:(kt+1)*16] = Q[16,64] @ K_tile^T[64,16]
        // Only 1 output tile (16x16). Use warp 0 for compute.
        // All 4 warps can contribute since they all compute the same tile.
        // Actually, with one 16x16 output tile, one warp suffices.
        if (warp_id == 0) {
            wmma::fragment<wmma::accumulator, 16, 16, 8, float> score_frag;
            wmma::fill_fragment(score_frag, 0.0f);

            for (int kk = 0; kk < DIM; kk += 8) {
                wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::row_major> q_frag;
                wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::col_major> k_frag;

                wmma::load_matrix_sync(q_frag, &Q_smem[0][kk], DIM);
                wmma::load_matrix_sync(k_frag, &KV_tile[0][kk], KV_STRIDE);

                wmma::mma_sync(score_frag, q_frag, k_frag, score_frag);
            }

            for (int i = 0; i < score_frag.num_elements; i++)
                score_frag.x[i] *= SCALE;

            wmma::store_matrix_sync(&scores[0][kt * 16], score_frag, SEQ_PAD, wmma::mem_row_major);
        }
        __syncthreads();
    }

    // ======== Phase 2: Softmax (8 threads per row, warp-shuffle reduce) ========
    int row = tid / 8;
    int col_grp = tid % 8;

    if (row < Q_TILE) {
        // Max
        float local_max = -1e30f;
        for (int k = col_grp; k < SEQ; k += 8)
            local_max = fmaxf(local_max, scores[row][k]);
        for (int off = 4; off > 0; off >>= 1)
            local_max = fmaxf(local_max, __shfl_xor_sync(0xff, local_max, off));

        // Exp + sum
        float local_sum = 0.0f;
        for (int k = col_grp; k < SEQ; k += 8) {
            float val = expf(scores[row][k] - local_max);
            scores[row][k] = val;
            local_sum += val;
        }
        // Zero padding
        for (int k = SEQ + col_grp; k < SEQ_PAD; k += 8)
            scores[row][k] = 0.0f;

        for (int off = 4; off > 0; off >>= 1)
            local_sum += __shfl_xor_sync(0xff, local_sum, off);

        // Normalize
        float inv_sum = 1.0f / local_sum;
        for (int k = col_grp; k < SEQ; k += 8)
            scores[row][k] *= inv_sum;
    }
    __syncthreads();

    // ======== Phase 3: Output = Scores @ V, streaming V tiles ========
    // Output[16, 64]: 4 warps each own one 16x16 output-dim tile (DIM/16 = 4)
    int d_tile = warp_id;

    wmma::fragment<wmma::accumulator, 16, 16, 8, float> out_frag;
    wmma::fill_fragment(out_frag, 0.0f);

    for (int vt = 0; vt < N_SEQ_TILES; vt++) {
        // Load V_tile[16, 64]
        for (int i = tid; i < KV_TILE * DIM; i += 128) {
            int vr = i / DIM, vd = i % DIM;
            int gs = vt * KV_TILE + vr;
            KV_tile[vr][vd] = (gs < SEQ) ? QKV[QKV_IDX(2, gs, head, vd)] : 0.0f;
        }
        __syncthreads();

        // WMMA: out[:, d_tile*16:(d_tile+1)*16] += scores[:, vt*16:(vt+1)*16] @ V_tile[:, d_tile*16:(d_tile+1)*16]
        // But WMMA_K = 8, and we have 16 seq positions per V tile.
        // Process in 2 sub-steps of 8.
        for (int sk = 0; sk < KV_TILE; sk += 8) {
            wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::row_major> s_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::row_major> v_frag;

            wmma::load_matrix_sync(s_frag, &scores[0][vt * 16 + sk], SEQ_PAD);
            wmma::load_matrix_sync(v_frag, &KV_tile[sk][d_tile * 16], KV_STRIDE);

            wmma::mma_sync(out_frag, s_frag, v_frag, out_frag);
        }
        __syncthreads();
    }

    // Store output via shared memory (reuse KV_tile area isn't big enough, use scores)
    // Actually store directly: out_smem overlaps with scores (safe, we're done with scores)
    float* out_smem = (float*)scores;  // reuse scores memory (13KB > 16*68*4=4.3KB needed)
    #define OUT_STRIDE2 SEQ_PAD  // stride 208, multiple of 4

    wmma::store_matrix_sync(&out_smem[0 * OUT_STRIDE2 + d_tile * 16], out_frag, OUT_STRIDE2, wmma::mem_row_major);
    __syncthreads();

    // Write to global: output[query, head, dim]
    for (int i = tid; i < Q_TILE * DIM; i += 128) {
        int qr = i / DIM, qd = i % DIM;
        int gq = q_start + qr;
        if (gq < SEQ) {
            out_g[gq * HEADS * DIM + head * DIM + qd] = out_smem[qr * OUT_STRIDE2 + qd];
        }
    }
}
