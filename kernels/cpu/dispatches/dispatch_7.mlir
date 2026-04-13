hal.executable public @main$async_dispatch_7 {
  hal.executable.variant public @embedded_elf_arm_64 target(<"llvm-cpu", "embedded-elf-arm_64", {cpu = "", cpu_features = "+reserve-x18", data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128-Fn32", iree.encoding.resolver = #iree_cpu.cpu_encoding_resolver<>, max_stack_allocation_size = 32768 : i64, native_vector_size = 16 : i64, target_triple = "aarch64-unknown-unknown-eabi-elf"}>) {
    hal.executable.export public @main$async_dispatch_7_matmul_like_197x3072x768_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main$async_dispatch_7_matmul_like_197x3072x768_f32() {
        %cst = arith.constant 5.000000e-01 : f32
        %cst_0 = arith.constant 1.000000e+00 : f32
        %cst_1 = arith.constant 1.41421354 : f32
        %cst_2 = arith.constant 0.000000e+00 : f32
        %c1815552 = arith.constant 1815552 : index
        %c2420736 = arith.constant 2420736 : index
        %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = arith.index_castui %0 : i32 to index
        %3 = arith.index_castui %1 : i32 to index
        %4:2 = util.assume.int 
            %2[<umin = 324790272, umax = 324790272, udiv = 324790272>, <umin = 296457216, umax = 296457216, udiv = 296457216>, <umin = 268124160, umax = 268124160, udiv = 268124160>, <umin = 239791104, umax = 239791104, udiv = 239791104>, <umin = 211458048, umax = 211458048, udiv = 211458048>, <umin = 183124992, umax = 183124992, udiv = 183124992>, <umin = 154791936, umax = 154791936, udiv = 154791936>, <umin = 126458880, umax = 126458880, udiv = 126458880>, <umin = 98125824, umax = 98125824, udiv = 98125824>, <umin = 69792768, umax = 69792768, udiv = 69792768>, <umin = 41459712, umax = 41459712, udiv = 41459712>, <umin = 13126656, umax = 13126656, udiv = 13126656>], 
            %3[<umin = 324777984, umax = 324777984, udiv = 324777984>, <umin = 296444928, umax = 296444928, udiv = 296444928>, <umin = 268111872, umax = 268111872, udiv = 268111872>, <umin = 239778816, umax = 239778816, udiv = 239778816>, <umin = 211445760, umax = 211445760, udiv = 211445760>, <umin = 183112704, umax = 183112704, udiv = 183112704>, <umin = 154779648, umax = 154779648, udiv = 154779648>, <umin = 126446592, umax = 126446592, udiv = 126446592>, <umin = 98113536, umax = 98113536, udiv = 98113536>, <umin = 69780480, umax = 69780480, udiv = 69780480>, <umin = 41447424, umax = 41447424, udiv = 41447424>, <umin = 13114368, umax = 13114368, udiv = 13114368>]
          : index, index
        %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c1815552) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<197x768xf32>>
        %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%4#0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3072x768xf32>>
        %7 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%4#1) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3072xf32>>
        %8 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c2420736) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<197x3072xf32>>
        %9 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0], sizes = [197, 768], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<197x768xf32>> -> tensor<197x768xf32>
        %10 = iree_tensor_ext.dispatch.tensor.load %6, offsets = [0, 0], sizes = [3072, 768], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3072x768xf32>> -> tensor<3072x768xf32>
        %11 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0], sizes = [3072], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3072xf32>> -> tensor<3072xf32>
        %12 = tensor.empty() : tensor<197x3072xf32>
        %13 = linalg.fill ins(%cst_2 : f32) outs(%12 : tensor<197x3072xf32>) -> tensor<197x3072xf32>
        %14 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%9, %10 : tensor<197x768xf32>, tensor<3072x768xf32>) outs(%13 : tensor<197x3072xf32>) {
        ^bb0(%in: f32, %in_3: f32, %out: f32):
          %16 = arith.mulf %in, %in_3 : f32
          %17 = arith.addf %out, %16 : f32
          linalg.yield %17 : f32
        } -> tensor<197x3072xf32>
        %15 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%14, %11 : tensor<197x3072xf32>, tensor<3072xf32>) outs(%12 : tensor<197x3072xf32>) {
        ^bb0(%in: f32, %in_3: f32, %out: f32):
          %16 = arith.addf %in, %in_3 : f32
          %17 = arith.divf %16, %cst_1 : f32
          %18 = math.erf %17 : f32
          %19 = arith.addf %18, %cst_0 : f32
          %20 = arith.mulf %19, %cst : f32
          %21 = arith.mulf %16, %20 : f32
          linalg.yield %21 : f32
        } -> tensor<197x3072xf32>
        iree_tensor_ext.dispatch.tensor.store %15, %8, offsets = [0, 0], sizes = [197, 3072], strides = [1, 1] : tensor<197x3072xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<197x3072xf32>>
        return
      }
    }
  }
}
