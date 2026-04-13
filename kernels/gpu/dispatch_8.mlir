// Replacement for dispatch 8: output projection matmul 197x768x768
// C = A @ B^T + bias + residual
//
// Grid: ceil(768/32) x ceil(197/32) = 24 x 7 = 168 blocks
// Block: 32 x 8 = 256 threads

#nvptx_sm_87_target = #hal.executable.target<"cuda", "cuda-nvptx-fb", {
  target_arch = "sm_87"
}>

hal.executable public @main$async_dispatch_8 {
  hal.executable.variant public @cuda_nvptx_fb target(#nvptx_sm_87_target)
      objects([#hal.executable.object<{
        path = "ptx/wmma_gemm.ptx"
      }>]) {
    hal.executable.export public @main$async_dispatch_8_matmul_197x768x768_f32 ordinal(0)
        layout(#hal.pipeline.layout<constants = 2, bindings = [
          #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">,
          #hal.pipeline.binding<storage_buffer, ReadOnly>,
          #hal.pipeline.binding<storage_buffer, Indirect>
        ], flags = Indirect>)
        count(%device: !hal.device) -> (index, index, index) {
      // Grid: ceil(768/32) x ceil(197/32) = 24 x 7
      %c24 = arith.constant 24 : index
      %c7 = arith.constant 7 : index
      %c1 = arith.constant 1 : index
      hal.return %c24, %c7, %c1 : index, index, index
    } attributes {
      workgroup_size = [128 : index, 1 : index, 1 : index]
    }
  }
}
