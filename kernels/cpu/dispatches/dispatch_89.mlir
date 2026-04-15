hal.executable public @main$async_dispatch_89 {
  hal.executable.variant public @embedded_elf_arm_64 target(<"llvm-cpu", "embedded-elf-arm_64", {cpu = "", cpu_features = "+reserve-x18", data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128-Fn32", iree.encoding.resolver = #iree_cpu.cpu_encoding_resolver<>, max_stack_allocation_size = 32768 : i64, native_vector_size = 16 : i64, target_triple = "aarch64-unknown-unknown-eabi-elf"}>) objects([
    #hal.executable.object<{path = "obj/classifier_gemv_neon.bc"}>
  ]) {
    hal.executable.export public @main$async_dispatch_89_matvec_like_1000x768_f32 ordinal(0)
        layout(#hal.pipeline.layout<bindings = [
          #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">,
          #hal.pipeline.binding<storage_buffer, ReadOnly>,
          #hal.pipeline.binding<storage_buffer, Indirect>
        ], flags = Indirect>)
        count(%arg0: !hal.device) -> (index, index, index) {
      %c10 = arith.constant 10 : index
      %c1 = arith.constant 1 : index
      hal.return %c10, %c1, %c1 : index, index, index
    }
    builtin.module {
      func.func private @classifier_gemv(
          memref<f32>, index,
          memref<f32>, index,
          memref<f32>, index,
          memref<f32>, index,
          index
      ) attributes { hal.import.bitcode = true, llvm.bareptr = true }

      func.func @main$async_dispatch_89_matvec_like_1000x768_f32() {
        %c768      = arith.constant 768 : index
        %c768000   = arith.constant 768000 : index
        %c1000     = arith.constant 1000 : index
        %c832      = arith.constant 832 : index
        %c605184   = arith.constant 605184 : index
        %c346638336 = arith.constant 346638336 : index
        %c0        = arith.constant 0 : index
        %wg = hal.interface.workgroup.id[0] : index

        %in  = hal.interface.binding.subspan layout(<bindings = [
            #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">,
            #hal.pipeline.binding<storage_buffer, ReadOnly>,
            #hal.pipeline.binding<storage_buffer, Indirect>
          ], flags = Indirect>) binding(0) alignment(64) offset(%c832)
            flags("ReadOnly|Indirect") : memref<?xf32>{%c768}
        %w   = hal.interface.binding.subspan layout(<bindings = [
            #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">,
            #hal.pipeline.binding<storage_buffer, ReadOnly>,
            #hal.pipeline.binding<storage_buffer, Indirect>
          ], flags = Indirect>) binding(1) alignment(64) offset(%c605184)
            flags(ReadOnly) : memref<?xf32>{%c768000}
        %b   = hal.interface.binding.subspan layout(<bindings = [
            #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">,
            #hal.pipeline.binding<storage_buffer, ReadOnly>,
            #hal.pipeline.binding<storage_buffer, Indirect>
          ], flags = Indirect>) binding(1) alignment(64) offset(%c346638336)
            flags(ReadOnly) : memref<?xf32>{%c1000}
        %out = hal.interface.binding.subspan layout(<bindings = [
            #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">,
            #hal.pipeline.binding<storage_buffer, ReadOnly>,
            #hal.pipeline.binding<storage_buffer, Indirect>
          ], flags = Indirect>) binding(2) alignment(64) offset(%c0)
            flags(Indirect) : memref<?xf32>{%c1000}

        %in_base,  %in_off,  %is,  %ist  = iree_codegen.extract_strided_metadata %in  : memref<?xf32> -> memref<f32>, index, index, index
        %w_base,   %w_off,   %ws,  %wst  = iree_codegen.extract_strided_metadata %w   : memref<?xf32> -> memref<f32>, index, index, index
        %b_base,   %b_off,   %bs,  %bst  = iree_codegen.extract_strided_metadata %b   : memref<?xf32> -> memref<f32>, index, index, index
        %out_base, %out_off, %os,  %ost  = iree_codegen.extract_strided_metadata %out : memref<?xf32> -> memref<f32>, index, index, index

        func.call @classifier_gemv(
            %in_base,  %in_off,
            %w_base,   %w_off,
            %b_base,   %b_off,
            %out_base, %out_off,
            %wg)
          : (memref<f32>, index, memref<f32>, index, memref<f32>, index, memref<f32>, index, index) -> ()
        return
      }
    }
  }
}
