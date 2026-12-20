; Hand-written, AIR-shaped: simdgroup_matrix<bfloat,8,8> A,B with an f32 accumulator C = A*B + C.
; Equivalent MSL:
;   kernel void k(device bfloat *a [[buffer(0)]], device float *o [[buffer(1)]]) {
;     simdgroup_matrix<bfloat,8,8> A, B; simdgroup_matrix<float,8,8> C;
;     simdgroup_load(A, a, 8); simdgroup_load(B, a + 64, 8);
;     simdgroup_multiply_accumulate(C, A, B, C);
;     simdgroup_store(C, o, 8); }
; Without AIR2AMDGPU_S8 a lone 8x8 multiply is the shuffle lowering (simdMatrix): the matrix spread over the lanes as Apple's GPU does, the
; multiply as wave shuffles and FMAs. It is a wave of 32 (a SIMD group's lane arithmetic) and uses no v_wmma.
; EXPECT: v_fma|v_fmac
; EXPECT: v_mbcnt_lo_u32_b32
; EXPECT: wavefront_size: 32
; NOT: v_wmma
; NOT: s_swappc
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.7.0"

define void @k(ptr addrspace(1) noundef "air-buffer-no-alias" %a, ptr addrspace(1) noundef "air-buffer-no-alias" %o) local_unnamed_addr #0 {
entry:
  %ma = tail call <64 x bfloat> @air.simdgroup_matrix_8x8_load.v64bf16.p1bf16(ptr addrspace(1) %a, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  %pb = getelementptr bfloat, ptr addrspace(1) %a, i64 64
  %mb = tail call <64 x bfloat> @air.simdgroup_matrix_8x8_load.v64bf16.p1bf16(ptr addrspace(1) %pb, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  %mc0 = tail call <64 x float> @air.simdgroup_matrix_8x8_init_filled.v64f32.f32(float 0.000000e+00)
  %mc = tail call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64bf16.v64bf16.v64f32(<64 x bfloat> %ma, <64 x bfloat> %mb, <64 x float> %mc0)
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %mc, ptr addrspace(1) %o, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer)
  ret void
}

declare <64 x bfloat> @air.simdgroup_matrix_8x8_load.v64bf16.p1bf16(ptr addrspace(1), <2 x i64>, <2 x i64>, <2 x i64>) #2
declare <64 x float> @air.simdgroup_matrix_8x8_init_filled.v64f32.f32(float) #1
declare <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64bf16.v64bf16.v64f32(<64 x bfloat>, <64 x bfloat>, <64 x float>) #1
declare void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float>, ptr addrspace(1), <2 x i64>, <2 x i64>, <2 x i64>) #2

attributes #0 = { mustprogress nounwind "no-builtins" }
attributes #1 = { mustprogress nounwind willreturn memory(none) }
attributes #2 = { mustprogress nounwind }

!llvm.module.flags = !{!0, !1}
!air.version = !{!2}
!air.language_version = !{!3}
!air.kernel = !{!4}

!0 = !{i32 1, !"wchar_size", i32 4}
!1 = !{i32 7, !"air.max_device_buffers", i32 31}
!2 = !{i32 2, i32 8, i32 0}
!3 = !{!"Metal", i32 4, i32 0, i32 0}
!4 = !{ptr @k, !5, !6}
!5 = !{}
!6 = !{!7, !8}
!7 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 2, !"air.arg_type_align_size", i32 2, !"air.arg_type_name", !"bfloat", !"air.arg_name", !"a"}
!8 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"o"}