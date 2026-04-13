hal.executable public @main$async_dispatch_6 {
  hal.executable.variant public @embedded_elf_arm_64 target(<"llvm-cpu", "embedded-elf-arm_64", {cpu = "", cpu_features = "+reserve-x18", data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128-Fn32", iree.encoding.resolver = #iree_cpu.cpu_encoding_resolver<>, max_stack_allocation_size = 32768 : i64, native_vector_size = 16 : i64, target_triple = "aarch64-unknown-unknown-eabi-elf"}>) {
    hal.executable.export public @main$async_dispatch_6_reduction_197x768_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main$async_dispatch_6_reduction_197x768_f32() {
        %cst = arith.constant 9.99999997E-7 : f32
        %cst_0 = arith.constant 7.680000e+02 : f32
        %cst_1 = arith.constant 0.000000e+00 : f32
        %c605184 = arith.constant 605184 : index
        %c1815552 = arith.constant 1815552 : index
        %0 = hal.interface.constant.load layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %2 = hal.interface.constant.load layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
        %3 = hal.interface.constant.load layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(3) : i32
        %4 = hal.interface.constant.load layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(4) : i32
        %5 = arith.index_castui %0 : i32 to index
        %6 = arith.index_castui %1 : i32 to index
        %7 = arith.index_castui %2 : i32 to index
        %8 = arith.index_castui %3 : i32 to index
        %9 = arith.index_castui %4 : i32 to index
        %10:5 = util.assume.int 
            %5[<umin = 1210368, umax = 1210368, udiv = 1210368>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>, <umin = 0, umax = 0>], 
            %6[<umin = 0, umax = 0>, <umin = 1210368, umax = 1210368, udiv = 1210368>, <umin = 1210368, umax = 1210368, udiv = 1210368>, <umin = 1210368, umax = 1210368, udiv = 1210368>, <umin = 1210368, umax = 1210368, udiv = 1210368>, <umin = 1210368, umax = 1210368, udiv = 1210368>, <umin = 1210368, umax = 1210368, udiv = 1210368>, <umin = 1210368, umax = 1210368, udiv = 1210368>, <umin = 1210368, umax = 1210368, udiv = 1210368>, <umin = 1210368, umax = 1210368, udiv = 1210368>, <umin = 1210368, umax = 1210368, udiv = 1210368>, <umin = 1210368, umax = 1210368, udiv = 1210368>], 
            %7[<umin = 346860480, umax = 346860480, udiv = 346860480>, <umin = 346842048, umax = 346842048, udiv = 346842048>, <umin = 346823616, umax = 346823616, udiv = 346823616>, <umin = 346805184, umax = 346805184, udiv = 346805184>, <umin = 346786752, umax = 346786752, udiv = 346786752>, <umin = 346768320, umax = 346768320, udiv = 346768320>, <umin = 346749888, umax = 346749888, udiv = 346749888>, <umin = 346731456, umax = 346731456, udiv = 346731456>, <umin = 346713024, umax = 346713024, udiv = 346713024>, <umin = 346694592, umax = 346694592, udiv = 346694592>, <umin = 346676160, umax = 346676160, udiv = 346676160>, <umin = 346657728, umax = 346657728, udiv = 346657728>], 
            %8[<umin = 346857408, umax = 346857408, udiv = 346857408>, <umin = 346838976, umax = 346838976, udiv = 346838976>, <umin = 346820544, umax = 346820544, udiv = 346820544>, <umin = 346802112, umax = 346802112, udiv = 346802112>, <umin = 346783680, umax = 346783680, udiv = 346783680>, <umin = 346765248, umax = 346765248, udiv = 346765248>, <umin = 346746816, umax = 346746816, udiv = 346746816>, <umin = 346728384, umax = 346728384, udiv = 346728384>, <umin = 346709952, umax = 346709952, udiv = 346709952>, <umin = 346691520, umax = 346691520, udiv = 346691520>, <umin = 346673088, umax = 346673088, udiv = 346673088>, <umin = 346654656, umax = 346654656, udiv = 346654656>], 
            %9[<umin = 346854336, umax = 346854336, udiv = 346854336>, <umin = 346835904, umax = 346835904, udiv = 346835904>, <umin = 346817472, umax = 346817472, udiv = 346817472>, <umin = 346799040, umax = 346799040, udiv = 346799040>, <umin = 346780608, umax = 346780608, udiv = 346780608>, <umin = 346762176, umax = 346762176, udiv = 346762176>, <umin = 346743744, umax = 346743744, udiv = 346743744>, <umin = 346725312, umax = 346725312, udiv = 346725312>, <umin = 346706880, umax = 346706880, udiv = 346706880>, <umin = 346688448, umax = 346688448, udiv = 346688448>, <umin = 346670016, umax = 346670016, udiv = 346670016>, <umin = 346651584, umax = 346651584, udiv = 346651584>]
          : index, index, index, index, index
        %11 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%10#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<197x768xf32>>
        %12 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%10#2) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<768xf32>>
        %13 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%10#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<197x768xf32>>
        %14 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%10#3) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<768xf32>>
        %15 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%10#4) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<768xf32>>
        %16 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c605184) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<197x768xf32>>
        %17 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%c1815552) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<197x768xf32>>
        %18 = iree_tensor_ext.dispatch.tensor.load %11, offsets = [0, 0], sizes = [197, 768], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<197x768xf32>> -> tensor<197x768xf32>
        %19 = iree_tensor_ext.dispatch.tensor.load %12, offsets = [0], sizes = [768], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<768xf32>> -> tensor<768xf32>
        %20 = iree_tensor_ext.dispatch.tensor.load %13, offsets = [0, 0], sizes = [197, 768], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<197x768xf32>> -> tensor<197x768xf32>
        %21 = iree_tensor_ext.dispatch.tensor.load %14, offsets = [0], sizes = [768], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<768xf32>> -> tensor<768xf32>
        %22 = iree_tensor_ext.dispatch.tensor.load %15, offsets = [0], sizes = [768], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<768xf32>> -> tensor<768xf32>
        %23 = tensor.empty() : tensor<197xf32>
        %24 = tensor.empty() : tensor<197x768xf32>
        %25 = linalg.fill ins(%cst_1 : f32) outs(%23 : tensor<197xf32>) -> tensor<197xf32>
        %26 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%18, %19, %20 : tensor<197x768xf32>, tensor<768xf32>, tensor<197x768xf32>) outs(%24 : tensor<197x768xf32>) {
        ^bb0(%in: f32, %in_2: f32, %in_3: f32, %out: f32):
          %31 = arith.addf %in, %in_2 : f32
          %32 = arith.addf %31, %in_3 : f32
          linalg.yield %32 : f32
        } -> tensor<197x768xf32>
        %27 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%26 : tensor<197x768xf32>) outs(%25 : tensor<197xf32>) {
        ^bb0(%in: f32, %out: f32):
          %31 = arith.addf %in, %out : f32
          linalg.yield %31 : f32
        } -> tensor<197xf32>
        %28 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%26, %27 : tensor<197x768xf32>, tensor<197xf32>) outs(%24 : tensor<197x768xf32>) {
        ^bb0(%in: f32, %in_2: f32, %out: f32):
          %31 = arith.divf %in_2, %cst_0 : f32
          %32 = arith.subf %in, %31 : f32
          linalg.yield %32 : f32
        } -> tensor<197x768xf32>
        %29 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%28 : tensor<197x768xf32>) outs(%25 : tensor<197xf32>) {
        ^bb0(%in: f32, %out: f32):
          %31 = arith.mulf %in, %in : f32
          %32 = arith.addf %31, %out : f32
          linalg.yield %32 : f32
        } -> tensor<197xf32>
        %30 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%28, %29, %21, %22 : tensor<197x768xf32>, tensor<197xf32>, tensor<768xf32>, tensor<768xf32>) outs(%24 : tensor<197x768xf32>) {
        ^bb0(%in: f32, %in_2: f32, %in_3: f32, %in_4: f32, %out: f32):
          %31 = arith.divf %in_2, %cst_0 : f32
          %32 = arith.addf %31, %cst : f32
          %33 = math.rsqrt %32 : f32
          %34 = arith.mulf %in, %33 : f32
          %35 = arith.mulf %34, %in_3 : f32
          %36 = arith.addf %35, %in_4 : f32
          linalg.yield %36 : f32
        } -> tensor<197x768xf32>
        iree_tensor_ext.dispatch.tensor.store %26, %16, offsets = [0, 0], sizes = [197, 768], strides = [1, 1] : tensor<197x768xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<197x768xf32>>
        iree_tensor_ext.dispatch.tensor.store %30, %17, offsets = [0, 0], sizes = [197, 768], strides = [1, 1] : tensor<197x768xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<197x768xf32>>
        return
      }
    }
  }
}
