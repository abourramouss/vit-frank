// CUTLASS-based GEMM kernel, substituted into IREE's matmul_dispatch_0.
//
// We use CUTLASS's device-level GemmKernel from inside our own __global__
// so that compilation to PTX works — no host-side launcher involved.

#include <cutlass/gemm/device/gemm.h>
#include <cutlass/gemm/kernel/gemm.h>

using ElementA = float;  using LayoutA = cutlass::layout::RowMajor;
using ElementB = float;  using LayoutB = cutlass::layout::RowMajor;
using ElementC = float;  using LayoutC = cutlass::layout::RowMajor;

// Reuse CUTLASS's DefaultGemm machinery to pick the right iterators,
// shared-memory layout, and MMA instructions.
using Gemm = cutlass::gemm::device::Gemm<
    ElementA, LayoutA,
    ElementB, LayoutB,
    ElementC, LayoutC,
    float,                                     // accumulator type
    cutlass::arch::OpClassTensorOp,            // use tensor cores (TF32 MMA)
    cutlass::arch::Sm80,                       // sm_87 inherits sm_80 codegen
    cutlass::gemm::GemmShape<128, 128, 16>,    // CTA tile
    cutlass::gemm::GemmShape< 64,  64, 16>,    // warp tile
    cutlass::gemm::GemmShape< 16,   8,  8>     // TF32 MMA instruction shape
>;

using GemmKernel = typename Gemm::GemmKernel;

// These are the non-const TensorRef types the Params constructor wants
using IterARef = typename GemmKernel::Mma::IteratorA::TensorRef;
using IterBRef = typename GemmKernel::Mma::IteratorB::TensorRef;
using OutRef   = typename GemmKernel::Epilogue::OutputTileIterator::TensorRef;

extern "C" __global__
__launch_bounds__(GemmKernel::kThreadCount, 1)
void matmul_dispatch_0_matmul_512x512x512_f32(
    const float* __restrict__ A,    // binding 0 : [512, 512] row-major
    const float* __restrict__ B,    // binding 1 : [512, 512] row-major
    float*       __restrict__ C     // binding 2 : [512, 512] row-major
) {
    constexpr int M = 512, N = 512, K = 512;

    __shared__ typename GemmKernel::SharedStorage smem;

    typename GemmKernel::Params params(
        cutlass::gemm::GemmCoord(M, N, K),
        cutlass::gemm::GemmCoord(
            (M + 128 - 1) / 128,
            (N + 128 - 1) / 128,
            1
        ),
        IterARef(const_cast<float*>(A), LayoutA(K)),
        IterBRef(const_cast<float*>(B), LayoutB(N)),
        OutRef(C, LayoutC(N)),
        OutRef(C, LayoutC(N)),
        typename GemmKernel::Epilogue::OutputOp::Params(1.0f, 0.0f)
    );

    GemmKernel op;
    op(params, smem);
}
