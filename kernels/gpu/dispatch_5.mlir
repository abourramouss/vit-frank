// Dispatch 5: QKV projection as tiled GEMM 197x2304x768
// Grid: ceil(2304/32) x ceil(197/32) = 72 x 7 = 504 blocks
// Block: 32 x 8 = 256 threads

#nvptx_sm_87_target = #hal.executable.target<"cuda", "cuda-nvptx-fb", {
  target_arch = "sm_87"
}>

hal.executable public @main$async_dispatch_5 {
  hal.executable.variant public @cuda_nvptx_fb target(#nvptx_sm_87_target)
      objects([#hal.executable.object<{
        path = "ptx/wmma_gemm.ptx"
      }>]) {
    hal.executable.export public @main$async_dispatch_5_batch_matmul_197x1x2304x768_f32 ordinal(0)
        layout(#hal.pipeline.layout<bindings = [
          #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">,
          #hal.pipeline.binding<storage_buffer, Indirect>
        ], flags = Indirect>)
        count(%device: !hal.device) -> (index, index, index) {
      %c72 = arith.constant 72 : index
      %c7 = arith.constant 7 : index
      %c1 = arith.constant 1 : index
      hal.return %c72, %c7, %c1 : index, index, index
    } attributes {
      workgroup_size = [128 : index, 1 : index, 1 : index]
    }
  }
}
