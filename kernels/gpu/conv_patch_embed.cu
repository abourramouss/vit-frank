// Dispatch 0: Patch embedding convolution + bias + transpose
// conv: input[3,224,224] * filters[768,3,16,16] -> tmp[768,14,14]
// output[h,w,c] = tmp[c,h,w] + bias[c]
//
// This is a stride-16 conv with 16x16 kernels = no overlap between patches.
// Equivalent to: for each of 14x14 patches, compute 768-dim dot product with 3x16x16=768 elements.
// i.e., a matmul: patches[196, 768] @ filters[768, 768]^T ... but simpler to just implement as conv.
//
// IREE ABI: (binding0, binding1, binding2)
//   binding0 + 0           -> input [3, 224, 224] f32
//   binding1 + 344279040   -> filters [768, 3, 16, 16] f32
//   binding1 + 346869696   -> bias [768] f32
//   binding2 + 3072        -> output [14, 14, 768] f32
//
// Grid: (14*14, ceil(768/256)) = (196, 3)  Block: 256

#define IN_C 3
#define IN_H 224
#define IN_W 224
#define OUT_C 768
#define KH 16
#define KW 16
#define STRIDE 16
#define OUT_H 14
#define OUT_W 14

extern "C" __global__ void main_async_dispatch_0_conv_768x14x14x3x16x16_f32(
    const float* __restrict__ binding0,
    const float* __restrict__ binding1,
    float* __restrict__ binding2
) {
    const float* input   = (const float*)((const char*)binding0 + 0);
    const float* filters = (const float*)((const char*)binding1 + 344279040);
    const float* bias    = (const float*)((const char*)binding1 + 346869696);
    float*       output  = (float*)((const char*)binding2 + 3072);

    int patch = blockIdx.x;            // 0..195 (14*14 patches)
    int c = blockIdx.y * 256 + threadIdx.x;  // output channel
    if (c >= OUT_C) return;

    int oh = patch / OUT_W;  // 0..13
    int ow = patch % OUT_W;  // 0..13

    float acc = 0.0f;
    int ih_base = oh * STRIDE;
    int iw_base = ow * STRIDE;

    // filters layout: [OUT_C, IN_C, KH, KW] row-major
    // filters[c, ic, kh, kw] = filters[c * IN_C*KH*KW + ic * KH*KW + kh * KW + kw]
    const float* filt = filters + c * (IN_C * KH * KW);

    for (int ic = 0; ic < IN_C; ic++) {
        for (int kh = 0; kh < KH; kh++) {
            int ih = ih_base + kh;
            for (int kw = 0; kw < KW; kw++) {
                int iw = iw_base + kw;
                // input[ic, ih, iw]
                acc += input[ic * IN_H * IN_W + ih * IN_W + iw]
                     * filt[ic * KH * KW + kh * KW + kw];
            }
        }
    }

    // output[oh, ow, c] = acc + bias[c]  (transposed from [c, oh, ow])
    output[oh * OUT_W * OUT_C + ow * OUT_C + c] = acc + bias[c];
}
