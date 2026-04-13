hal.executable public @main$async_dispatch_4 {
  hal.executable.variant public @embedded_elf_arm_64 target(<"llvm-cpu", "embedded-elf-arm_64", {cpu = "", cpu_features = "+reserve-x18", data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128-Fn32", iree.encoding.resolver = #iree_cpu.cpu_encoding_resolver<>, max_stack_allocation_size = 32768 : i64, native_vector_size = 16 : i64, target_triple = "aarch64-unknown-unknown-eabi-elf"}>) {
    hal.executable.export public @main$async_dispatch_4_attention_12x197x64x64x197 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main$async_dispatch_4_attention_12x197x64x64x197() {
        %cst = arith.constant 1.250000e-01 : f32
        %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = arith.index_castui %0 : i32 to index
        %3 = arith.index_castui %1 : i32 to index
        %4:2 = util.assume.int 
            %2[<umin = 1210368, umax = 1210368, udiv = 1210368>, <umin = 2420736, umax = 2420736, udiv = 2420736>, <umin = 2420736, umax = 2420736, udiv = 2420736>, <umin = 2420736, umax = 2420736, udiv = 2420736>, <umin = 2420736, umax = 2420736, udiv = 2420736>, <umin = 2420736, umax = 2420736, udiv = 2420736>, <umin = 2420736, umax = 2420736, udiv = 2420736>, <umin = 2420736, umax = 2420736, udiv = 2420736>, <umin = 2420736, umax = 2420736, udiv = 2420736>, <umin = 2420736, umax = 2420736, udiv = 2420736>, <umin = 2420736, umax = 2420736, udiv = 2420736>, <umin = 2420736, umax = 2420736, udiv = 2420736>], 
            %3[<umin = 605184, umax = 605184, udiv = 605184>, <umin = 1815552, umax = 1815552, udiv = 1815552>, <umin = 1815552, umax = 1815552, udiv = 1815552>, <umin = 1815552, umax = 1815552, udiv = 1815552>, <umin = 1815552, umax = 1815552, udiv = 1815552>, <umin = 1815552, umax = 1815552, udiv = 1815552>, <umin = 1815552, umax = 1815552, udiv = 1815552>, <umin = 1815552, umax = 1815552, udiv = 1815552>, <umin = 1815552, umax = 1815552, udiv = 1815552>, <umin = 1815552, umax = 1815552, udiv = 1815552>, <umin = 1815552, umax = 1815552, udiv = 1815552>, <umin = 1815552, umax = 1815552, udiv = 1815552>]
          : index, index
        %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x197x1x12x64xf32>>
        %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<197x12x64xf32>>
        %7 = tensor.empty() : tensor<197x12x64xf32>
        %8 = tensor.empty() : tensor<12x197x64xf32>
        %9 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [2, 0, 0, 0, 0], sizes = [1, 197, 1, 12, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x197x1x12x64xf32>> -> tensor<197x12x64xf32>
        %10 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [1, 0, 0, 0, 0], sizes = [1, 197, 1, 12, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x197x1x12x64xf32>> -> tensor<197x12x64xf32>
        %11 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0, 0, 0, 0], sizes = [1, 197, 1, 12, 64], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x197x1x12x64xf32>> -> tensor<197x12x64xf32>
        %12 = iree_linalg_ext.attention {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d1, d0, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d4, d0, d3)>, affine_map<(d0, d1, d2, d3, d4) -> (d4, d0, d2)>, affine_map<(d0, d1, d2, d3, d4) -> ()>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2)>]} ins(%11, %10, %9, %cst : tensor<197x12x64xf32>, tensor<197x12x64xf32>, tensor<197x12x64xf32>, f32) outs(%8 : tensor<12x197x64xf32>) {
        ^bb0(%arg0: f32):
          iree_linalg_ext.yield %arg0 : f32
        } -> tensor<12x197x64xf32>
        %13 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d1, d0, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%12 : tensor<12x197x64xf32>) outs(%7 : tensor<197x12x64xf32>) {
        ^bb0(%in: f32, %out: f32):
          linalg.yield %in : f32
        } -> tensor<197x12x64xf32>
        iree_tensor_ext.dispatch.tensor.store %13, %6, offsets = [0, 0, 0], sizes = [197, 12, 64], strides = [1, 1, 1] : tensor<197x12x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<197x12x64xf32>>
        return
      }
    }
  }
}
