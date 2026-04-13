// Dispatch 1: Elementwise add of 151296 elements (patch embeddings + position embeddings)
// output[i] = a[i] + b[i]
//
// IREE ABI: (binding0, binding1, binding2)
//   binding0 + 0           -> a [151296] f32
//   binding1 + 343673856   -> b [151296] f32
//   binding2 + 0           -> output [151296] f32
//
// Grid: ceil(151296/256) = 591  Block: 256

#define N 151296

extern "C" __global__ void main_async_dispatch_1_elementwise_151296_f32(
    const float* __restrict__ binding0,
    const float* __restrict__ binding1,
    float* __restrict__ binding2
) {
    const float* a   = (const float*)((const char*)binding0 + 0);
    const float* b   = (const float*)((const char*)binding1 + 343673856);
    float*       out = (float*)((const char*)binding2 + 0);

    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < N) {
        out[i] = a[i] + b[i];
    }
}
