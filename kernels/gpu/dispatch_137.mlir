// Replacement for dispatch 137: classifier head matmul 1x1000x768
// Uses our custom GEMV kernel compiled to PTX.
//
// Original: module_main$async_dispatch_137
// Layout:  3 bindings (ReadOnly|Indirect, ReadOnly, Indirect), 0 push constants
// Grid:    ceil(1000/256) = 4 blocks of 256 threads

#nvptx_sm_87_target = #hal.executable.target<"cuda", "cuda-nvptx-fb", {
  target_arch = "sm_87"
}>

hal.executable public @main$async_dispatch_137 {
  hal.executable.variant public @cuda_nvptx_fb target(#nvptx_sm_87_target)
      objects([#hal.executable.object<{
        path = "ptx/dispatch_137.ptx"
      }>]) {
    hal.executable.export public @main$async_dispatch_137_matmul_1x1000x768_f32 ordinal(0)
        layout(#hal.pipeline.layout<bindings = [
          #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">,
          #hal.pipeline.binding<storage_buffer, ReadOnly>,
          #hal.pipeline.binding<storage_buffer, Indirect>
        ], flags = Indirect>)
        count(%device: !hal.device) -> (index, index, index) {
      %c4 = arith.constant 4 : index
      %c1 = arith.constant 1 : index
      hal.return %c4, %c1, %c1 : index, index, index
    } attributes {
      workgroup_size = [256 : index, 1 : index, 1 : index]
    }
  }
}
