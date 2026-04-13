// Dispatch 2: Mean-center (subtract row mean from each element)
// For each row r in [0,197): mean = sum(input[r,:]) / 768; output[r,c] = input[r,c] - mean
//
// IREE ABI: (binding0, binding1, push_const0, push_const1)
//   binding0 + push_const0 -> input [197, 768] f32
//   binding1 + push_const1 -> output [197, 768] f32
//
// Grid: (197, 1)  Block: 256 (threads cooperate on one row's reduction)

#define ROWS 197
#define COLS 768

extern "C" __global__ void main_async_dispatch_2_reduction_197x768_f32(
    const float* __restrict__ binding0,
    float* __restrict__ binding1,
    int push_const0,
    int push_const1
) {
    const float* input = (const float*)((const char*)binding0 + push_const0);
    float*       output = (float*)((const char*)binding1 + push_const1);

    int row = blockIdx.x;
    if (row >= ROWS) return;
    int tid = threadIdx.x;

    const float* in_row = input + row * COLS;
    float* out_row = output + row * COLS;

    // Parallel sum reduction
    float local_sum = 0.0f;
    for (int c = tid; c < COLS; c += 256)
        local_sum += in_row[c];

    // Warp reduce
    for (int off = 16; off > 0; off >>= 1)
        local_sum += __shfl_down_sync(0xffffffff, local_sum, off);

    __shared__ float warp_sums[8];
    if (tid % 32 == 0) warp_sums[tid / 32] = local_sum;
    __syncthreads();

    if (tid == 0) {
        float s = 0.0f;
        for (int w = 0; w < 8; w++) s += warp_sums[w];
        warp_sums[0] = s / (float)COLS;  // mean
    }
    __syncthreads();

    float mean = warp_sums[0];

    // Subtract mean
    for (int c = tid; c < COLS; c += 256)
        out_row[c] = in_row[c] - mean;
}
