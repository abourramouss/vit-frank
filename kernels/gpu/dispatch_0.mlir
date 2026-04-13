#t = #hal.executable.target<"cuda", "cuda-nvptx-fb", {target_arch = "sm_87"}>
hal.executable public @main$async_dispatch_0 {
  hal.executable.variant public @cuda_nvptx_fb target(#t)
      objects([#hal.executable.object<{path = "ptx/dispatch_0.ptx"}>]) {
    hal.executable.export public @main$async_dispatch_0_conv_768x14x14x3x16x16_f32 ordinal(0)
        layout(#hal.pipeline.layout<bindings = [
          #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">,
          #hal.pipeline.binding<storage_buffer, ReadOnly>,
          #hal.pipeline.binding<storage_buffer, Indirect>
        ], flags = Indirect>)
        count(%d: !hal.device) -> (index, index, index) {
      %c196 = arith.constant 196 : index
      %c3 = arith.constant 3 : index
      %c1 = arith.constant 1 : index
      hal.return %c196, %c3, %c1 : index, index, index
    } attributes { workgroup_size = [256 : index, 1 : index, 1 : index] }
  }
}
