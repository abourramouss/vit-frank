// Dispatch 136: Final layer norm for CLS token
// variance = sum_sq[0] (from dispatch 135, first element of [1,197])
// output[d] = input[0,0,0,d] * rsqrt(variance/768 + 1e-6) * gamma[d] + beta[d]
//
// IREE ABI: (binding0, binding1, binding2)
//   binding0 + 0       -> sum_sq [1, 197] f32 (read [0,0] only)
//   binding0 + 605184  -> input [1, 197, 1, 768] f32 (read [0,0,0,:])
//   binding1 + 346645440 -> gamma [1, 768] f32
//   binding1 + 346642368 -> beta [1, 768] f32
//   binding2 + 832     -> output [1, 768] f32
//
// Grid: (1, 1)  Block: 256 (768/256 ≈ 3 iterations per thread)

#define DIM 768

extern "C" __global__ void main_async_dispatch_136_elementwise_1x768_f32(
    const float* __restrict__ binding0,
    const float* __restrict__ binding1,
    float* __restrict__ binding2
) {
    const float* sum_sq = (const float*)((const char*)binding0 + 0);
    const float* input  = (const float*)((const char*)binding0 + 605184);
    const float* gamma  = (const float*)((const char*)binding1 + 346645440);
    const float* beta   = (const float*)((const char*)binding1 + 346642368);
    float*       output = (float*)((const char*)binding2 + 832);

    // variance = sum_sq[0] / 768
    float inv_std = rsqrtf(sum_sq[0] / 768.0f + 9.99999997e-7f);

    int tid = threadIdx.x;
    for (int d = tid; d < DIM; d += 256) {
        output[d] = input[d] * inv_std * gamma[d] + beta[d];
    }
}
