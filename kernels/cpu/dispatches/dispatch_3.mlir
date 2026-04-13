hal.executable public @main$async_dispatch_3 {
  hal.executable.variant public @embedded_elf_arm_64 target(<"llvm-cpu", "embedded-elf-arm_64", {cpu = "", cpu_features = "+reserve-x18", data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128-Fn32", iree.encoding.resolver = #iree_cpu.cpu_encoding_resolver<>, max_stack_allocation_size = 32768 : i64, native_vector_size = 16 : i64, target_triple = "aarch64-unknown-unknown-eabi-elf"}>) {
    hal.executable.export public @main$async_dispatch_3_matmul_like_3x197x768x768_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main$async_dispatch_3_matmul_like_3x197x768x768_f32() {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
        %3 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(3) : i32
        %4 = arith.index_castui %0 : i32 to index
        %5 = arith.index_castui %1 : i32 to index
        %6 = arith.index_castui %2 : i32 to index
        %7 = arith.index_castui %3 : i32 to index
        %8:4 = util.assume.int 
            %4[<umin = 605184, umax = 605184, udiv = 605184>, <umin = 1815552, umax = 1815552, udiv = 1815552>, <umin = 1815552, umax = 1815552, udiv = 1815552>, <umin = 1815552, umax = 1815552, udiv = 1815552>, <umin = 1815552, umax = 1815552, udiv = 1815552>, <umin = 1815552, umax = 1815552, udiv = 1815552>, <umin = 1815552, umax = 1815552, udiv = 1815552>, <umin = 1815552, umax = 1815552, udiv = 1815552>, <umin = 1815552, umax = 1815552, udiv = 1815552>, <umin = 1815552, umax = 1815552, udiv = 1815552>, <umin = 1815552, umax = 1815552, udiv = 1815552>, <umin = 1815552, umax = 1815552, udiv = 1815552>], 
            %5[<umin = 336595968, umax = 336595968, udiv = 336595968>, <umin = 308262912, umax = 308262912, udiv = 308262912>, <umin = 279929856, umax = 279929856, udiv = 279929856>, <umin = 251596800, umax = 251596800, udiv = 251596800>, <umin = 223263744, umax = 223263744, udiv = 223263744>, <umin = 194930688, umax = 194930688, udiv = 194930688>, <umin = 166597632, umax = 166597632, udiv = 166597632>, <umin = 138264576, umax = 138264576, udiv = 138264576>, <umin = 109931520, umax = 109931520, udiv = 109931520>, <umin = 81598464, umax = 81598464, udiv = 81598464>, <umin = 53265408, umax = 53265408, udiv = 53265408>, <umin = 24932352, umax = 24932352, udiv = 24932352>], 
            %6[<umin = 336586752, umax = 336586752, udiv = 336586752>, <umin = 308253696, umax = 308253696, udiv = 308253696>, <umin = 279920640, umax = 279920640, udiv = 279920640>, <umin = 251587584, umax = 251587584, udiv = 251587584>, <umin = 223254528, umax = 223254528, udiv = 223254528>, <umin = 194921472, umax = 194921472, udiv = 194921472>, <umin = 166588416, umax = 166588416, udiv = 166588416>, <umin = 138255360, umax = 138255360, udiv = 138255360>, <umin = 109922304, umax = 109922304, udiv = 109922304>, <umin = 81589248, umax = 81589248, udiv = 81589248>, <umin = 53256192, umax = 53256192, udiv = 53256192>, <umin = 24923136, umax = 24923136, udiv = 24923136>], 
            %7[<umin = 1210368, umax = 1210368, udiv = 1210368>, <umin = 2420736, umax = 2420736, udiv = 2420736>, <umin = 2420736, umax = 2420736, udiv = 2420736>, <umin = 2420736, umax = 2420736, udiv = 2420736>, <umin = 2420736, umax = 2420736, udiv = 2420736>, <umin = 2420736, umax = 2420736, udiv = 2420736>, <umin = 2420736, umax = 2420736, udiv = 2420736>, <umin = 2420736, umax = 2420736, udiv = 2420736>, <umin = 2420736, umax = 2420736, udiv = 2420736>, <umin = 2420736, umax = 2420736, udiv = 2420736>, <umin = 2420736, umax = 2420736, udiv = 2420736>, <umin = 2420736, umax = 2420736, udiv = 2420736>]
          : index, index, index, index
        %9 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%8#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<197x768xf32>>
        %10 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%8#1) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x768x768xf32>>
        %11 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%8#2) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x768xf32>>
        %12 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%8#3) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<3x197x768xf32>>
        %13 = iree_tensor_ext.dispatch.tensor.load %9, offsets = [0, 0], sizes = [197, 768], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<197x768xf32>> -> tensor<197x768xf32>
        %14 = iree_tensor_ext.dispatch.tensor.load %10, offsets = [0, 0, 0], sizes = [3, 768, 768], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x768x768xf32>> -> tensor<3x768x768xf32>
        %15 = iree_tensor_ext.dispatch.tensor.load %11, offsets = [0, 0], sizes = [3, 768], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x768xf32>> -> tensor<3x768xf32>
        %16 = tensor.empty() : tensor<3x197x768xf32>
        %17 = linalg.fill ins(%cst : f32) outs(%16 : tensor<3x197x768xf32>) -> tensor<3x197x768xf32>
        %18 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d1, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%13, %14 : tensor<197x768xf32>, tensor<3x768x768xf32>) outs(%17 : tensor<3x197x768xf32>) {
        ^bb0(%in: f32, %in_0: f32, %out: f32):
          %20 = arith.mulf %in, %in_0 : f32
          %21 = arith.addf %out, %20 : f32
          linalg.yield %21 : f32
        } -> tensor<3x197x768xf32>
        %19 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%18, %15 : tensor<3x197x768xf32>, tensor<3x768xf32>) outs(%16 : tensor<3x197x768xf32>) {
        ^bb0(%in: f32, %in_0: f32, %out: f32):
          %20 = arith.addf %in, %in_0 : f32
          linalg.yield %20 : f32
        } -> tensor<3x197x768xf32>
        iree_tensor_ext.dispatch.tensor.store %19, %12, offsets = [0, 0, 0], sizes = [3, 197, 768], strides = [1, 1, 1] : tensor<3x197x768xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<3x197x768xf32>>
        return
      }
    }
  }
}
