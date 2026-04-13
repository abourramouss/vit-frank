// Dispatch 7: Multi-head attention 12x197x64
// Grid: 12 blocks (one per head)
// Block: 256 threads

#nvptx_sm_87_target = #hal.executable.target<"cuda", "cuda-nvptx-fb", {
  target_arch = "sm_87"
}>

hal.executable public @main$async_dispatch_7 {
  hal.executable.variant public @cuda_nvptx_fb target(#nvptx_sm_87_target)
      objects([#hal.executable.object<{
        path = "ptx/dispatch_7.ptx"
      }>]) {
    hal.executable.export public @main$async_dispatch_7_attention_12x197x64x64x197 ordinal(0)
        layout(#hal.pipeline.layout<bindings = [
          #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">,
          #hal.pipeline.binding<storage_buffer, Indirect>
        ], flags = Indirect>)
        count(%device: !hal.device) -> (index, index, index) {
      // Grid: (12, 13, 1) = heads x query_tiles
      %c12 = arith.constant 12 : index
      %c13 = arith.constant 13 : index
      %c1 = arith.constant 1 : index
      hal.return %c12, %c13, %c1 : index, index, index
    } attributes {
      workgroup_size = [128 : index, 1 : index, 1 : index]
    }
  }
}
