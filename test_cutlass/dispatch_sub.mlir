// Substitution: replace matmul_dispatch_0 codegen with external CUTLASS PTX.
//
// ABI matches what IREE dumped in dumps/module_matmul_dispatch_0.mlir:
// 3 bindings (A, B, C), all at offset 0, no push constants.

#nvptx_sm_87 = #hal.executable.target<"cuda", "cuda-nvptx-fb", {
  target_arch = "sm_87"
}>

hal.executable public @matmul_dispatch_0 {
  hal.executable.variant public @cuda_nvptx_fb target(#nvptx_sm_87) objects([
    #hal.executable.object<{path = "cutlass_matmul.ptx"}>
  ]) {
    hal.executable.export public @matmul_dispatch_0_matmul_512x512x512_f32 ordinal(0)
        layout(#hal.pipeline.layout<bindings = [
          #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">,
          #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">,
          #hal.pipeline.binding<storage_buffer, Indirect>
        ], flags = Indirect>)
        count(%device: !hal.device) -> (index, index, index) {
      // Grid = ceil(M/128) × ceil(N/128) × 1 = 4 × 4 × 1
      %c4 = arith.constant 4 : index
      %c1 = arith.constant 1 : index
      hal.return %c4, %c4, %c1 : index, index, index
    } attributes {
      workgroup_size = [128 : index, 1 : index, 1 : index]
    }
  }
}
