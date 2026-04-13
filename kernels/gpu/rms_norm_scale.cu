// Dispatch 3: RMS-style layer normalization (applied to mean-centered input)
// sum_sq = sum(x[r,:]^2) for each row r
// output[r,c] = x[r,c] * rsqrt(sum_sq/768 + 1e-6) * gamma[c] + beta[c]
//
// IREE ABI: (binding0, binding1, binding2, push_const0, push_const1, push_const2)
//   binding0 + push_const0 -> input [197, 768] f32 (mean-centered)
//   binding1 + push_const1 -> gamma [768] f32
//   binding1 + push_const2 -> beta [768] f32
//   binding2 + 1210368     -> output [197, 768] f32
//
// Grid: (197, 1)  Block: 256

#define ROWS 197
#define COLS 768

extern "C" __global__ void main_async_dispatch_3_reduction_197x768_f32(
    const float* __restrict__ binding0,
    const float* __restrict__ binding1,
    float* __restrict__ binding2,
    int push_const0,
    int push_const1,
    int push_const2
) {
    const float* input = (const float*)((const char*)binding0 + push_const0);
    const float* gamma = (const float*)((const char*)binding1 + push_const1);
    const float* beta  = (const float*)((const char*)binding1 + push_const2);
    float*       output = (float*)((const char*)binding2 + 1210368);

    int row = blockIdx.x;
    if (row >= ROWS) return;
    int tid = threadIdx.x;

    const float* in_row = input + row * COLS;
    float* out_row = output + row * COLS;

    // Sum of squares
    float local_ss = 0.0f;
    for (int c = tid; c < COLS; c += 256) {
        float v = in_row[c];
        local_ss += v * v;
    }

    for (int off = 16; off > 0; off >>= 1)
        local_ss += __shfl_down_sync(0xffffffff, local_ss, off);

    __shared__ float warp_sums[8];
    if (tid % 32 == 0) warp_sums[tid / 32] = local_ss;
    __syncthreads();

    if (tid == 0) {
        float s = 0.0f;
        for (int w = 0; w < 8; w++) s += warp_sums[w];
        warp_sums[0] = s;
    }
    __syncthreads();

    float inv_std = rsqrtf(warp_sums[0] / (float)COLS + 9.99999997e-7f);

    // Normalize, scale, shift
    for (int c = tid; c < COLS; c += 256)
        out_row[c] = in_row[c] * inv_std * gamma[c] + beta[c];
}
