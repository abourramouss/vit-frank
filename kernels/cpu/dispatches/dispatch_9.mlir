hal.executable public @main$async_dispatch_9 {
  hal.executable.variant public @embedded_elf_arm_64 target(<"llvm-cpu", "embedded-elf-arm_64", {cpu = "", cpu_features = "+reserve-x18", data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128-Fn32", iree.encoding.resolver = #iree_cpu.cpu_encoding_resolver<>, max_stack_allocation_size = 32768 : i64, native_vector_size = 16 : i64, target_triple = "aarch64-unknown-unknown-eabi-elf"}>) {
    hal.executable.export public @main$async_dispatch_9_reduction_197x768_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main$async_dispatch_9_reduction_197x768_f32() {
        %cst = arith.constant 9.99999997E-7 : f32
        %cst_0 = arith.constant 7.680000e+02 : f32
        %cst_1 = arith.constant 0.000000e+00 : f32
        %c605184 = arith.constant 605184 : index
        %c0 = arith.constant 0 : index
        %c1210368 = arith.constant 1210368 : index
        %c1815552 = arith.constant 1815552 : index
        %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
        %3 = arith.index_castui %0 : i32 to index
        %4 = arith.index_castui %1 : i32 to index
        %5 = arith.index_castui %2 : i32 to index
        %6:3 = util.assume.int 
            %3[<umin = 346851264, umax = 346851264, udiv = 346851264>, <umin = 346832832, umax = 346832832, udiv = 346832832>, <umin = 346814400, umax = 346814400, udiv = 346814400>, <umin = 346795968, umax = 346795968, udiv = 346795968>, <umin = 346777536, umax = 346777536, udiv = 346777536>, <umin = 346759104, umax = 346759104, udiv = 346759104>, <umin = 346740672, umax = 346740672, udiv = 346740672>, <umin = 346722240, umax = 346722240, udiv = 346722240>, <umin = 346703808, umax = 346703808, udiv = 346703808>, <umin = 346685376, umax = 346685376, udiv = 346685376>, <umin = 346666944, umax = 346666944, udiv = 346666944>], 
            %4[<umin = 346848192, umax = 346848192, udiv = 346848192>, <umin = 346829760, umax = 346829760, udiv = 346829760>, <umin = 346811328, umax = 346811328, udiv = 346811328>, <umin = 346792896, umax = 346792896, udiv = 346792896>, <umin = 346774464, umax = 346774464, udiv = 346774464>, <umin = 346756032, umax = 346756032, udiv = 346756032>, <umin = 346737600, umax = 346737600, udiv = 346737600>, <umin = 346719168, umax = 346719168, udiv = 346719168>, <umin = 346700736, umax = 346700736, udiv = 346700736>, <umin = 346682304, umax = 346682304, udiv = 346682304>, <umin = 346663872, umax = 346663872, udiv = 346663872>], 
            %5[<umin = 346845120, umax = 346845120, udiv = 346845120>, <umin = 346826688, umax = 346826688, udiv = 346826688>, <umin = 346808256, umax = 346808256, udiv = 346808256>, <umin = 346789824, umax = 346789824, udiv = 346789824>, <umin = 346771392, umax = 346771392, udiv = 346771392>, <umin = 346752960, umax = 346752960, udiv = 346752960>, <umin = 346734528, umax = 346734528, udiv = 346734528>, <umin = 346716096, umax = 346716096, udiv = 346716096>, <umin = 346697664, umax = 346697664, udiv = 346697664>, <umin = 346679232, umax = 346679232, udiv = 346679232>, <umin = 346660800, umax = 346660800, udiv = 346660800>]
          : index, index, index
        %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c605184) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<197x768xf32>>
        %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<197x768xf32>>
        %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<768xf32>>
        %10 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#1) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<768xf32>>
        %11 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#2) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<768xf32>>
        %12 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c1210368) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<197x768xf32>>
        %13 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%c1815552) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<197x768xf32>>
        %14 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [197, 768], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<197x768xf32>> -> tensor<197x768xf32>
        %15 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0], sizes = [197, 768], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<197x768xf32>> -> tensor<197x768xf32>
        %16 = iree_tensor_ext.dispatch.tensor.load %9, offsets = [0], sizes = [768], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<768xf32>> -> tensor<768xf32>
        %17 = iree_tensor_ext.dispatch.tensor.load %10, offsets = [0], sizes = [768], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<768xf32>> -> tensor<768xf32>
        %18 = iree_tensor_ext.dispatch.tensor.load %11, offsets = [0], sizes = [768], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<768xf32>> -> tensor<768xf32>
        %19 = tensor.empty() : tensor<197xf32>
        %20 = tensor.empty() : tensor<197x768xf32>
        %21 = linalg.fill ins(%cst_1 : f32) outs(%19 : tensor<197xf32>) -> tensor<197xf32>
        %22 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%14, %15, %16 : tensor<197x768xf32>, tensor<197x768xf32>, tensor<768xf32>) outs(%20 : tensor<197x768xf32>) {
        ^bb0(%in: f32, %in_2: f32, %in_3: f32, %out: f32):
          %27 = arith.addf %in_2, %in_3 : f32
          %28 = arith.addf %in, %27 : f32
          linalg.yield %28 : f32
        } -> tensor<197x768xf32>
        %23 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%22 : tensor<197x768xf32>) outs(%21 : tensor<197xf32>) {
        ^bb0(%in: f32, %out: f32):
          %27 = arith.addf %in, %out : f32
          linalg.yield %27 : f32
        } -> tensor<197xf32>
        %24 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%22, %23 : tensor<197x768xf32>, tensor<197xf32>) outs(%20 : tensor<197x768xf32>) {
        ^bb0(%in: f32, %in_2: f32, %out: f32):
          %27 = arith.divf %in_2, %cst_0 : f32
          %28 = arith.subf %in, %27 : f32
          linalg.yield %28 : f32
        } -> tensor<197x768xf32>
        %25 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%24 : tensor<197x768xf32>) outs(%21 : tensor<197xf32>) {
        ^bb0(%in: f32, %out: f32):
          %27 = arith.mulf %in, %in : f32
          %28 = arith.addf %27, %out : f32
          linalg.yield %28 : f32
        } -> tensor<197xf32>
        %26 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%24, %25, %17, %18 : tensor<197x768xf32>, tensor<197xf32>, tensor<768xf32>, tensor<768xf32>) outs(%20 : tensor<197x768xf32>) {
        ^bb0(%in: f32, %in_2: f32, %in_3: f32, %in_4: f32, %out: f32):
          %27 = arith.divf %in_2, %cst_0 : f32
          %28 = arith.addf %27, %cst : f32
          %29 = math.rsqrt %28 : f32
          %30 = arith.mulf %in, %29 : f32
          %31 = arith.mulf %30, %in_3 : f32
          %32 = arith.addf %31, %in_4 : f32
          linalg.yield %32 : f32
        } -> tensor<197x768xf32>
        iree_tensor_ext.dispatch.tensor.store %22, %12, offsets = [0, 0], sizes = [197, 768], strides = [1, 1] : tensor<197x768xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<197x768xf32>>
        iree_tensor_ext.dispatch.tensor.store %26, %13, offsets = [0, 0], sizes = [197, 768], strides = [1, 1] : tensor<197x768xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<197x768xf32>>
        return
      }
    }
  }
}
