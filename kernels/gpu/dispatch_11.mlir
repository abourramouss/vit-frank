// Dispatch 11: MLP FC1 197x3072x768 + GELU
// Grid: ceil(3072/32) x ceil(197/32) = 96 x 7 = 672 blocks
// Block: 32 x 8 = 256 threads

#nvptx_sm_87_target = #hal.executable.target<"cuda", "cuda-nvptx-fb", {
  target_arch = "sm_87"
}>

hal.executable public @main$async_dispatch_11 {
  hal.executable.variant public @cuda_nvptx_fb target(#nvptx_sm_87_target)
      objects([#hal.executable.object<{
        path = "ptx/wmma_gemm.ptx"
      }>]) {
    hal.executable.export public @main$async_dispatch_11_batch_matmul_1x197x3072x768_f32 ordinal(0)
        layout(#hal.pipeline.layout<constants = 2, bindings = [
          #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">,
          #hal.pipeline.binding<storage_buffer, ReadOnly>,
          #hal.pipeline.binding<storage_buffer, Indirect>
        ], flags = Indirect>)
        count(%device: !hal.device) -> (index, index, index) {
      %c96 = arith.constant 96 : index
      %c7 = arith.constant 7 : index
      %c1 = arith.constant 1 : index
      hal.return %c96, %c7, %c1 : index, index, index
    } attributes {
      workgroup_size = [128 : index, 1 : index, 1 : index]
    }
  }
}
