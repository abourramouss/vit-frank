hal.executable public @main$async_dispatch_8 {
  hal.executable.variant public @embedded_elf_arm_64 target(<"llvm-cpu", "embedded-elf-arm_64", {cpu = "", cpu_features = "+reserve-x18", data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128-Fn32", iree.encoding.resolver = #iree_cpu.cpu_encoding_resolver<>, max_stack_allocation_size = 32768 : i64, native_vector_size = 16 : i64, target_triple = "aarch64-unknown-unknown-eabi-elf"}>) {
    hal.executable.export public @main$async_dispatch_8_matmul_like_197x768x3072_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main$async_dispatch_8_matmul_like_197x768x3072_f32() {
        %cst = arith.constant 0.000000e+00 : f32
        %c2420736 = arith.constant 2420736 : index
        %c0 = arith.constant 0 : index
        %0 = hal.interface.constant.load layout(<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = arith.index_castui %0 : i32 to index
        %2 = util.assume.int %1[<umin = 315340800, umax = 315340800, udiv = 315340800>, <umin = 287007744, umax = 287007744, udiv = 287007744>, <umin = 258674688, umax = 258674688, udiv = 258674688>, <umin = 230341632, umax = 230341632, udiv = 230341632>, <umin = 202008576, umax = 202008576, udiv = 202008576>, <umin = 173675520, umax = 173675520, udiv = 173675520>, <umin = 145342464, umax = 145342464, udiv = 145342464>, <umin = 117009408, umax = 117009408, udiv = 117009408>, <umin = 88676352, umax = 88676352, udiv = 88676352>, <umin = 60343296, umax = 60343296, udiv = 60343296>, <umin = 32010240, umax = 32010240, udiv = 32010240>, <umin = 3677184, umax = 3677184, udiv = 3677184>] : index
        %3 = hal.interface.binding.subspan layout(<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c2420736) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<197x3072xf32>>
        %4 = hal.interface.binding.subspan layout(<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%2) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<768x3072xf32>>
        %5 = hal.interface.binding.subspan layout(<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c0) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<197x768xf32>>
        %6 = iree_tensor_ext.dispatch.tensor.load %3, offsets = [0, 0], sizes = [197, 3072], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<197x3072xf32>> -> tensor<197x3072xf32>
        %7 = iree_tensor_ext.dispatch.tensor.load %4, offsets = [0, 0], sizes = [768, 3072], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<768x3072xf32>> -> tensor<768x3072xf32>
        %8 = tensor.empty() : tensor<197x768xf32>
        %9 = linalg.fill ins(%cst : f32) outs(%8 : tensor<197x768xf32>) -> tensor<197x768xf32>
        %10 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%6, %7 : tensor<197x3072xf32>, tensor<768x3072xf32>) outs(%9 : tensor<197x768xf32>) {
        ^bb0(%in: f32, %in_0: f32, %out: f32):
          %11 = arith.mulf %in, %in_0 : f32
          %12 = arith.addf %out, %11 : f32
          linalg.yield %12 : f32
        } -> tensor<197x768xf32>
        iree_tensor_ext.dispatch.tensor.store %10, %5, offsets = [0, 0], sizes = [197, 768], strides = [1, 1] : tensor<197x768xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<197x768xf32>>
        return
      }
    }
  }
}
