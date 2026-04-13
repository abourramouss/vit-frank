// Dispatch 137: Classifier head
// C[1,1000] = A[1,768] @ B^T[1000,768] + bias[1,1000]
//
// IREE ABI: (binding0, binding1, binding2)
//   binding0 + 832 bytes     -> A [1, 768] f32 (ReadOnly)
//   binding1 + 227097600     -> B [1000, 768] f32 (ReadOnly)
//   binding1 + 346638336     -> bias [1, 1000] f32 (ReadOnly)
//   binding2 + 0             -> C [1, 1000] f32 (WriteOnly)
//
// B is stored as [N=1000, K=768] row-major. The matmul uses indexing
// (d1, d2) for B, so element B[n,k] is at B[n*768 + k].
// C[n] = sum_k A[k] * B[n, k] + bias[n]
//
// This is a GEMV (M=1), so we use one thread per output element.
// Each thread computes a dot product of length 768.

#define A_BYTE_OFFSET    832
#define B_BYTE_OFFSET    227097600
#define BIAS_BYTE_OFFSET 346638336
#define C_BYTE_OFFSET    0

#define M 1
#define N 1000
#define K 768

extern "C" __global__ void main_async_dispatch_137_matmul_1x1000x768_f32(
    const float* __restrict__ binding0,
    const float* __restrict__ binding1,
    float* __restrict__ binding2
) {
    // Decode pointers using byte offsets from IREE's dispatch MLIR
    const float* A    = (const float*)((const char*)binding0 + A_BYTE_OFFSET);
    const float* B    = (const float*)((const char*)binding1 + B_BYTE_OFFSET);
    const float* bias = (const float*)((const char*)binding1 + BIAS_BYTE_OFFSET);
    float*       C    = (float*)((const char*)binding2 + C_BYTE_OFFSET);

    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n < N) {
        float acc = 0.0f;
        const float* B_row = B + n * K;
        // Unrolled dot product for K=768 (divisible by 4)
        for (int k = 0; k < K; k += 4) {
            acc += A[k]     * B_row[k];
            acc += A[k + 1] * B_row[k + 1];
            acc += A[k + 2] * B_row[k + 2];
            acc += A[k + 3] * B_row[k + 3];
        }
        C[n] = acc + bias[n];
    }
}
