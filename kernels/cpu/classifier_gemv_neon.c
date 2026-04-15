// Classifier GEMV: out[1000] = weight[1000x768] @ input[768] + bias[1000]
// 10 workgroups x 100 rows each. NEON via GCC vector extensions.

typedef unsigned long size_t;
typedef float float32x4_t __attribute__((vector_size(16)));

#define K 768
#define M_PER_WG 100

void classifier_gemv(
    const float* in_base,  size_t in_off,
    const float* w_base,   size_t w_off,
    const float* b_base,   size_t b_off,
    float* out_base,       size_t out_off,
    size_t wg
) {
    const float* input  = in_base  + in_off;
    const float* weight = w_base   + w_off;
    const float* bias   = b_base   + b_off;
    float* output       = out_base + out_off;

    size_t row_start = wg * M_PER_WG;

    for (size_t i = 0; i < M_PER_WG; i++) {
        const float* w_row = weight + (row_start + i) * K;

        float32x4_t s0 = {0,0,0,0}, s1 = {0,0,0,0};
        float32x4_t s2 = {0,0,0,0}, s3 = {0,0,0,0};

        for (int j = 0; j < K; j += 16) {
            float32x4_t a0, a1, a2, a3, b0, b1, b2, b3;
            __builtin_memcpy(&a0, input + j,      16);
            __builtin_memcpy(&a1, input + j + 4,  16);
            __builtin_memcpy(&a2, input + j + 8,  16);
            __builtin_memcpy(&a3, input + j + 12, 16);
            __builtin_memcpy(&b0, w_row + j,      16);
            __builtin_memcpy(&b1, w_row + j + 4,  16);
            __builtin_memcpy(&b2, w_row + j + 8,  16);
            __builtin_memcpy(&b3, w_row + j + 12, 16);
            s0 += a0 * b0;
            s1 += a1 * b1;
            s2 += a2 * b2;
            s3 += a3 * b3;
        }
        float32x4_t sum = (s0 + s1) + (s2 + s3);
        output[row_start + i] = sum[0] + sum[1] + sum[2] + sum[3]
                              + bias[row_start + i];
    }
}
