hal.executable public @main$async_dispatch_2 {
  hal.executable.variant public @embedded_elf_arm_64 target(<"llvm-cpu", "embedded-elf-arm_64", {cpu = "", cpu_features = "+reserve-x18", data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128-Fn32", iree.encoding.resolver = #iree_cpu.cpu_encoding_resolver<>, max_stack_allocation_size = 32768 : i64, native_vector_size = 16 : i64, target_triple = "aarch64-unknown-unknown-eabi-elf"}>) {
    hal.executable.export public @main$async_dispatch_2_reduction_197x768_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main$async_dispatch_2_reduction_197x768_f32() {
        %cst = arith.constant 0.000000e+00 : f32
        %cst_0 = arith.constant 7.680000e+02 : f32
        %cst_1 = arith.constant 9.99999997E-7 : f32
        %c0 = arith.constant 0 : index
        %c346866624 = arith.constant 346866624 : index
        %c346863552 = arith.constant 346863552 : index
        %c605184 = arith.constant 605184 : index
        %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<197x768xf32>>
        %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c346866624) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<768xf32>>
        %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c346863552) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<768xf32>>
        %3 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c605184) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<197x768xf32>>
        %4 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [197, 768], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<197x768xf32>> -> tensor<197x768xf32>
        %5 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0], sizes = [768], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<768xf32>> -> tensor<768xf32>
        %6 = iree_tensor_ext.dispatch.tensor.load %2, offsets = [0], sizes = [768], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<768xf32>> -> tensor<768xf32>
        %7 = tensor.empty() : tensor<197x768xf32>
        %8 = tensor.empty() : tensor<197xf32>
        %9 = linalg.fill ins(%cst : f32) outs(%8 : tensor<197xf32>) -> tensor<197xf32>
        %10 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%4 : tensor<197x768xf32>) outs(%9 : tensor<197xf32>) {
        ^bb0(%in: f32, %out: f32):
          %14 = arith.addf %in, %out : f32
          linalg.yield %14 : f32
        } -> tensor<197xf32>
        %11 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%4, %10 : tensor<197x768xf32>, tensor<197xf32>) outs(%7 : tensor<197x768xf32>) {
        ^bb0(%in: f32, %in_2: f32, %out: f32):
          %14 = arith.divf %in_2, %cst_0 : f32
          %15 = arith.subf %in, %14 : f32
          linalg.yield %15 : f32
        } -> tensor<197x768xf32>
        %12 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%11 : tensor<197x768xf32>) outs(%9 : tensor<197xf32>) {
        ^bb0(%in: f32, %out: f32):
          %14 = arith.mulf %in, %in : f32
          %15 = arith.addf %14, %out : f32
          linalg.yield %15 : f32
        } -> tensor<197xf32>
        %13 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%11, %12, %5, %6 : tensor<197x768xf32>, tensor<197xf32>, tensor<768xf32>, tensor<768xf32>) outs(%7 : tensor<197x768xf32>) {
        ^bb0(%in: f32, %in_2: f32, %in_3: f32, %in_4: f32, %out: f32):
          %14 = arith.divf %in_2, %cst_0 : f32
          %15 = arith.addf %14, %cst_1 : f32
          %16 = math.rsqrt %15 : f32
          %17 = arith.mulf %in, %16 : f32
          %18 = arith.mulf %17, %in_3 : f32
          %19 = arith.addf %18, %in_4 : f32
          linalg.yield %19 : f32
        } -> tensor<197x768xf32>
        iree_tensor_ext.dispatch.tensor.store %13, %3, offsets = [0, 0], sizes = [197, 768], strides = [1, 1] : tensor<197x768xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<197x768xf32>>
        return
      }
    }
  }
}
