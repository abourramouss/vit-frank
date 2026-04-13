hal.executable public @main$async_dispatch_5 {
  hal.executable.variant public @embedded_elf_arm_64 target(<"llvm-cpu", "embedded-elf-arm_64", {cpu = "", cpu_features = "+reserve-x18", data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128-Fn32", iree.encoding.resolver = #iree_cpu.cpu_encoding_resolver<>, max_stack_allocation_size = 32768 : i64, native_vector_size = 16 : i64, target_triple = "aarch64-unknown-unknown-eabi-elf"}>) {
    hal.executable.export public @main$async_dispatch_5_matmul_like_197x768x768_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main$async_dispatch_5_matmul_like_197x768x768_f32() {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
        %3 = arith.index_castui %0 : i32 to index
        %4 = arith.index_castui %1 : i32 to index
        %5 = arith.index_castui %2 : i32 to index
        %6:3 = util.assume.int 
            %3[<umin = 605184, umax = 605184, udiv = 605184>, <umin = 1815552, umax = 1815552, udiv = 1815552>, <umin = 1815552, umax = 1815552, udiv = 1815552>, <umin = 1815552, umax = 1815552, udiv = 1815552>, <umin = 1815552, umax = 1815552, udiv = 1815552>, <umin = 1815552, umax = 1815552, udiv = 1815552>, <umin = 1815552, umax = 1815552, udiv = 1815552>, <umin = 1815552, umax = 1815552, udiv = 1815552>, <umin = 1815552, umax = 1815552, udiv = 1815552>, <umin = 1815552, umax = 1815552, udiv = 1815552>, <umin = 1815552, umax = 1815552, udiv = 1815552>, <umin = 1815552, umax = 1815552, udiv = 1815552>], 
            %4[<umin = 334227456, umax = 334227456, udiv = 334227456>, <umin = 305894400, umax = 305894400, udiv = 305894400>, <umin = 277561344, umax = 277561344, udiv = 277561344>, <umin = 249228288, umax = 249228288, udiv = 249228288>, <umin = 220895232, umax = 220895232, udiv = 220895232>, <umin = 192562176, umax = 192562176, udiv = 192562176>, <umin = 164229120, umax = 164229120, udiv = 164229120>, <umin = 135896064, umax = 135896064, udiv = 135896064>, <umin = 107563008, umax = 107563008, udiv = 107563008>, <umin = 79229952, umax = 79229952, udiv = 79229952>, <umin = 50896896, umax = 50896896, udiv = 50896896>, <umin = 22563840, umax = 22563840, udiv = 22563840>], 
            %5[<umin = 1210368, umax = 1210368, udiv = 1210368>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>]
          : index, index, index
        %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<197x768xf32>>
        %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#1) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<768x768xf32>>
        %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<197x768xf32>>
        %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [197, 768], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<197x768xf32>> -> tensor<197x768xf32>
        %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0], sizes = [768, 768], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<768x768xf32>> -> tensor<768x768xf32>
        %12 = tensor.empty() : tensor<197x768xf32>
        %13 = linalg.fill ins(%cst : f32) outs(%12 : tensor<197x768xf32>) -> tensor<197x768xf32>
        %14 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%10, %11 : tensor<197x768xf32>, tensor<768x768xf32>) outs(%13 : tensor<197x768xf32>) {
        ^bb0(%in: f32, %in_0: f32, %out: f32):
          %15 = arith.mulf %in, %in_0 : f32
          %16 = arith.addf %out, %15 : f32
          linalg.yield %16 : f32
        } -> tensor<197x768xf32>
        iree_tensor_ext.dispatch.tensor.store %14, %9, offsets = [0, 0], sizes = [197, 768], strides = [1, 1] : tensor<197x768xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<197x768xf32>>
        return
      }
    }
  }
}
