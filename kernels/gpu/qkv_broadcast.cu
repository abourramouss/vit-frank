// Dispatch 4: Elementwise broadcast [2304,768] -> [197,768,2304]
// output[batch, j, k] = input[k, j]
//
// IREE ABI: (binding0, binding1, push_const0)
//   binding0 + push_const0  -> input [2304, 768] f32 (ReadOnly)
//   binding1 + 1815552      -> output [197, 768, 2304] f32 (WriteOnly)
//
// Optimization: dispatch_5 (WMMA GEMM) only reads B from the first
// batch slice (all slices are identical after broadcast). So we only
// need to write batch 0: a 2D transpose copy [2304,768] -> [768,2304].
//
// Total elements: 768 * 2304 = 1,769,472 (6.75MB vs 1.3GB before)
// Grid: (ceil(2304/256), 768) = (9, 768)
// Block: 256 threads

#define H 768
#define W 2304

extern "C" __global__ void main_async_dispatch_4_elementwise_broadcast_197x768x2304_f32(
    const float* __restrict__ binding0,
    float* __restrict__ binding1,
    int push_const0
) {
    const float* input  = (const float*)((const char*)binding0 + push_const0);
    float*       output = (float*)((const char*)binding1 + 1815552);

    int k = blockIdx.x * 256 + threadIdx.x;  // 0..2303
    int j = blockIdx.y;                        // 0..767

    if (k < W) {
        // Only write batch 0: output[0, j, k] = input[k, j]
        output[j * W + k] = input[k * H + j];
    }
}
