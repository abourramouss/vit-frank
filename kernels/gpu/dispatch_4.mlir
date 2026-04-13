// Dispatch 4: broadcast [2304,768] -> [197,768,2304]
// Total elements: 348,364,800. Use large grid.
// Grid: ceil(348364800 / 256) = 1360800, but cap at 65535 (grid-stride loop handles rest)
// Block: 256 threads

#nvptx_sm_87_target = #hal.executable.target<"cuda", "cuda-nvptx-fb", {
  target_arch = "sm_87"
}>

hal.executable public @main$async_dispatch_4 {
  hal.executable.variant public @cuda_nvptx_fb target(#nvptx_sm_87_target)
      objects([#hal.executable.object<{
        path = "ptx/dispatch_4.ptx"
      }>]) {
    hal.executable.export public @main$async_dispatch_4_elementwise_broadcast_197x768x2304_f32 ordinal(0)
        layout(#hal.pipeline.layout<constants = 1, bindings = [
          #hal.pipeline.binding<storage_buffer, ReadOnly>,
          #hal.pipeline.binding<storage_buffer, Indirect>
        ], flags = Indirect>)
        count(%device: !hal.device) -> (index, index, index) {
      // Grid: (9, 768) = ceil(2304/256) x H
      %c9 = arith.constant 9 : index
      %c768 = arith.constant 768 : index
      %c1 = arith.constant 1 : index
      hal.return %c9, %c768, %c1 : index, index, index
    } attributes {
      workgroup_size = [256 : index, 1 : index, 1 : index]
    }
  }
}
