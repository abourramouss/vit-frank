#t = #hal.executable.target<"cuda", "cuda-nvptx-fb", {target_arch = "sm_87"}>
hal.executable public @main$async_dispatch_3 {
  hal.executable.variant public @cuda_nvptx_fb target(#t)
      objects([#hal.executable.object<{path = "ptx/dispatch_3.ptx"}>]) {
    hal.executable.export public @main$async_dispatch_3_reduction_197x768_f32 ordinal(0)
        layout(#hal.pipeline.layout<constants = 3, bindings = [
          #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">,
          #hal.pipeline.binding<storage_buffer, ReadOnly>,
          #hal.pipeline.binding<storage_buffer, Indirect>
        ], flags = Indirect>)
        count(%d: !hal.device) -> (index, index, index) {
      %c197 = arith.constant 197 : index
      %c1 = arith.constant 1 : index
      hal.return %c197, %c1, %c1 : index, index, index
    } attributes { workgroup_size = [256 : index, 1 : index, 1 : index] }
  }
}
