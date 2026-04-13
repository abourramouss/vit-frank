hal.executable public @main$async_dispatch_4 {
  hal.executable.variant public @embedded_elf_arm_64 target(<"llvm-cpu", "embedded-elf-arm_64", {cpu = "", cpu_features = "+reserve-x18", data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128-Fn32", iree.encoding.resolver = #iree_cpu.cpu_encoding_resolver<>, max_stack_allocation_size = 32768 : i64, native_vector_size = 16 : i64, target_triple = "aarch64-unknown-unknown-eabi-elf"}>) objects([
    #hal.executable.object<{path = "obj/attention_neon.bc"}>
  ]) {
    hal.executable.export public @main$async_dispatch_4_attention_12x197x64x64x197 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %c12 = arith.constant 12 : index
      %c1 = arith.constant 1 : index
      hal.return %c12, %c1, %c1 : index, index, index
    }
    builtin.module {
      func.func private @attention_head(
          memref<f32>, index, memref<f32>, index, index
      ) attributes { hal.import.bitcode = true, llvm.bareptr = true }

      func.func @main$async_dispatch_4_attention_12x197x64x64x197() {
        %c151296 = arith.constant 151296 : index
        %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
        %pc0 = arith.index_castui %0 : i32 to index
        %pc1 = arith.index_castui %1 : i32 to index
        %head = hal.interface.workgroup.id[0] : index

        %qkv = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%pc0) flags("ReadOnly|Indirect") : memref<?xf32>{%c151296}
        %out = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%pc1) flags(Indirect) : memref<?xf32>{%c151296}

        %qkv_base, %qkv_off, %qkv_sz, %qkv_st = iree_codegen.extract_strided_metadata %qkv
            : memref<?xf32> -> memref<f32>, index, index, index
        %out_base, %out_off, %out_sz, %out_st = iree_codegen.extract_strided_metadata %out
            : memref<?xf32> -> memref<f32>, index, index, index

        func.call @attention_head(%qkv_base, %qkv_off, %out_base, %out_off, %head)
            : (memref<f32>, index, memref<f32>, index, index) -> ()
        return
      }
    }
  }
}
