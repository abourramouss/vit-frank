// Dispatch 6: Transpose [197,3,768] -> [3,197,768] with bias add
// output[q, s, d] = input[s, q, d] + bias[q, d]
// where q in [0,3), s in [0,197), d in [0,768)
//
// IREE ABI: (binding0, binding1, binding2, push_const0)
//   binding0 + 1396159488 -> input [197, 3, 768] f32
//   binding1 + push_const0 -> bias [3, 768] f32
//   binding2 + 605184     -> output [3, 197, 768] f32
//
// Total elements: 3 * 197 * 768 = 454,272
// Grid: ceil(454272/256) = 1775  Block: 256

#define S 197
#define Q 3
#define D 768
#define TOTAL (S * Q * D)

extern "C" __global__ void main_async_dispatch_6_elementwise_transpose_197x3x768_f32(
    const float* __restrict__ binding0,
    const float* __restrict__ binding1,
    float* __restrict__ binding2,
    int push_const0
) {
    const float* input = (const float*)((const char*)binding0 + 1396159488);
    const float* bias  = (const float*)((const char*)binding1 + push_const0);
    float*       output = (float*)((const char*)binding2 + 605184);

    int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= TOTAL) return;

    // output layout: [3, 197, 768] -> output[q * S*D + s * D + d]
    int d = idx % D;
    int tmp = idx / D;
    int s = tmp % S;
    int q = tmp / S;

    // input layout: [197, 3, 768] -> input[s * Q*D + q * D + d]
    float val = input[s * Q * D + q * D + d];
    // bias layout: [3, 768] -> bias[q * D + d]
    output[idx] = val + bias[q * D + d];
}
