// NEON attention for LLVM bitcode linking into IREE CPU dispatch
// Uses compiler builtins instead of arm_neon.h for freestanding build

typedef unsigned long size_t;
typedef float float32x4_t __attribute__((vector_size(16)));

#define SEQ    197
#define HEADS  12
#define DIM    64
#define SCALE  0.125f
#define QKV_STRIDE (SEQ * HEADS * DIM)
#define SEQ_STRIDE (HEADS * DIM)

static inline float hsum(float32x4_t v) {
    // Horizontal sum of 4 floats
    float r = v[0] + v[1] + v[2] + v[3];
    return r;
}

static float dot64(const float* a, const float* b) {
    float32x4_t s0 = {0,0,0,0}, s1 = {0,0,0,0};
    float32x4_t s2 = {0,0,0,0}, s3 = {0,0,0,0};
    for (int i = 0; i < 64; i += 16) {
        float32x4_t a0, a1, a2, a3, b0, b1, b2, b3;
        __builtin_memcpy(&a0, a+i,    16);
        __builtin_memcpy(&a1, a+i+4,  16);
        __builtin_memcpy(&a2, a+i+8,  16);
        __builtin_memcpy(&a3, a+i+12, 16);
        __builtin_memcpy(&b0, b+i,    16);
        __builtin_memcpy(&b1, b+i+4,  16);
        __builtin_memcpy(&b2, b+i+8,  16);
        __builtin_memcpy(&b3, b+i+12, 16);
        s0 += a0 * b0;
        s1 += a1 * b1;
        s2 += a2 * b2;
        s3 += a3 * b3;
    }
    return hsum(s0 + s1 + s2 + s3);
}

// Simple exp approximation
static float fast_expf(float x) {
    if (x < -20.0f) return 0.0f;
    // Cephes-style: exp(x) = 2^(x/ln2) = 2^k * 2^f
    float t = x * 1.4426950408889634f;
    int ki = (int)t;
    if (t < 0.0f && t != (float)ki) ki--;
    float f = t - (float)ki;
    float p = 1.0f + f * (0.6931471805599453f + f * (0.2402265069591007f +
              f * (0.05550410866482158f + f * 0.009618129107628477f)));
    union { float fl; int i; } u;
    u.i = (ki + 127) << 23;
    return p * u.fl;
}

void attention_head(
    const float* qkv_base, size_t qkv_offset,
    float* out_base, size_t out_offset,
    size_t head
) {
    const float* qkv = qkv_base + qkv_offset;
    float* output = out_base + out_offset;

    const float* Q = qkv;
    const float* K = qkv + QKV_STRIDE;
    const float* V = qkv + 2 * QKV_STRIDE;

    float scores[SEQ];

    for (size_t q = 0; q < SEQ; q++) {
        const float* q_vec = Q + q * SEQ_STRIDE + head * DIM;
        float max_score = -1e30f;
        for (size_t k = 0; k < SEQ; k++) {
            const float* k_vec = K + k * SEQ_STRIDE + head * DIM;
            float score = dot64(q_vec, k_vec) * SCALE;
            scores[k] = score;
            if (score > max_score) max_score = score;
        }
        float sum = 0.0f;
        for (size_t k = 0; k < SEQ; k++) {
            float e = fast_expf(scores[k] - max_score);
            scores[k] = e;
            sum += e;
        }
        float inv_sum = 1.0f / sum;

        float* out_vec = output + q * SEQ_STRIDE + head * DIM;
        for (int d = 0; d < DIM; d++) out_vec[d] = 0.0f;

        for (size_t k = 0; k < SEQ; k++) {
            float attn = scores[k] * inv_sum;
            const float* v_vec = V + k * SEQ_STRIDE + head * DIM;
            for (int d = 0; d < DIM; d++) {
                out_vec[d] += attn * v_vec[d];
            }
        }
    }
}
