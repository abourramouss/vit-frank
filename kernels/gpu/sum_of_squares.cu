// Dispatch 135: Sum of squares reduction [197,768] -> [197]
// output[r] = sum_c(input[r,c]^2)
//
// IREE ABI: (binding0, binding1)
//   binding0 + 605184 -> input [197, 768] f32
//   binding1 + 0      -> output [197] f32
//
// Grid: (197, 1)  Block: 256

#define ROWS 197
#define COLS 768

extern "C" __global__ void main_async_dispatch_135_reduction_197x768_f32(
    const float* __restrict__ binding0,
    float* __restrict__ binding1
) {
    const float* input = (const float*)((const char*)binding0 + 605184);
    float*       output = (float*)((const char*)binding1 + 0);

    int row = blockIdx.x;
    if (row >= ROWS) return;
    int tid = threadIdx.x;

    const float* in_row = input + row * COLS;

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
        output[row] = s;
    }
}
