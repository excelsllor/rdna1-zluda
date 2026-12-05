	.amdgcn_target "amdgcn-amd-amdhsa-unknown-gfx1010"
	.amdhsa_code_object_version 6
	.text
	.protected	_Z7k_storePKvP6__half   ; -- Begin function _Z7k_storePKvP6__half
	.globl	_Z7k_storePKvP6__half
	.p2align	8
	.type	_Z7k_storePKvP6__half,@function
_Z7k_storePKvP6__half:                  ; @_Z7k_storePKvP6__half
	.cfi_startproc
; %bb.0:
	.cfi_escape 0x0f, 0x04, 0x30, 0x36, 0xe9, 0x02 ; CFA is 0 in private_wave aspace
	.cfi_undefined 16
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	s_mov_b32 s7, 0
	v_mov_b32_e32 v1, 0
	s_lshl_b64 s[4:5], s[6:7], 9
	s_lshl_b64 s[6:7], s[6:7], 8
	v_lshlrev_b32_e32 v2, 4, v0
	v_lshlrev_b32_e32 v0, 3, v0
	v_and_b32_e32 v2, 0x3f80, v2
	v_and_b32_e32 v0, 56, v0
	s_waitcnt lgkmcnt(0)
	s_add_u32 s2, s2, s4
	s_addc_u32 s3, s3, s5
	s_add_u32 s0, s0, s6
	s_addc_u32 s1, s1, s7
	global_load_ubyte v1, v1, s[0:1]
	v_add_co_u32 v2, s0, s2, v2
	v_add_co_ci_u32_e64 v3, s0, s3, 0, s0
	v_add_co_u32 v5, vcc_lo, v2, v0
	v_add_co_ci_u32_e32 v6, vcc_lo, 0, v3, vcc_lo
	s_waitcnt vmcnt(0)
	v_mov_b32_e32 v2, v1
	v_mov_b32_e32 v3, v1
	v_mov_b32_e32 v4, v1
	global_store_dwordx4 v[5:6], v[1:4], off
	global_store_dwordx4 v[5:6], v[1:4], off offset:256
	s_endpgm
.Lfunc_end0:
	.size	_Z7k_storePKvP6__half, .Lfunc_end0-_Z7k_storePKvP6__half
	.cfi_endproc
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel _Z7k_storePKvP6__half
		.amdhsa_group_segment_fixed_size 0
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 16
		.amdhsa_user_sgpr_count 6
		.amdhsa_user_sgpr_private_segment_buffer 1
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_flat_scratch_init 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_wavefront_size32 1
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_system_sgpr_private_segment_wavefront_offset 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 7
		.amdhsa_next_free_sgpr 8
		.amdhsa_reserve_vcc 1
		.amdhsa_reserve_flat_scratch 0
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0
		.amdhsa_workgroup_processor_mode 1
		.amdhsa_memory_ordered 1
		.amdhsa_forward_progress 1
		.amdhsa_shared_vgpr_count 0
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel
	.text
                                        ; -- End function
	.set .L_Z7k_storePKvP6__half.num_vgpr, 7
	.set .L_Z7k_storePKvP6__half.num_agpr, 0
	.set .L_Z7k_storePKvP6__half.numbered_sgpr, 8
	.set .L_Z7k_storePKvP6__half.num_named_barrier, 0
	.set .L_Z7k_storePKvP6__half.private_seg_size, 0
	.set .L_Z7k_storePKvP6__half.uses_vcc, 1
	.set .L_Z7k_storePKvP6__half.uses_flat_scratch, 0
	.set .L_Z7k_storePKvP6__half.has_dyn_sized_stack, 0
	.set .L_Z7k_storePKvP6__half.has_recursion, 0
	.set .L_Z7k_storePKvP6__half.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 136
; TotalNumSgprs: 10
; NumVgprs: 7
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 0
; NumSGPRsForWavesPerEU: 10
; NumVGPRsForWavesPerEU: 7
; Occupancy: 20
; WaveLimiterHint : 1
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 6
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
	.section	.text._Z5k_refI6__halfEvPKvPT_,"axG",@progbits,_Z5k_refI6__halfEvPKvPT_,comdat
	.protected	_Z5k_refI6__halfEvPKvPT_ ; -- Begin function _Z5k_refI6__halfEvPKvPT_
	.globl	_Z5k_refI6__halfEvPKvPT_
	.p2align	8
	.type	_Z5k_refI6__halfEvPKvPT_,@function
_Z5k_refI6__halfEvPKvPT_:               ; @_Z5k_refI6__halfEvPKvPT_
	.cfi_startproc
; %bb.0:
	.cfi_escape 0x0f, 0x04, 0x30, 0x36, 0xe9, 0x02 ; CFA is 0 in private_wave aspace
	.cfi_undefined 16
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	s_mul_i32 s4, s6, 0x90
	s_mul_hi_u32 s5, s6, 0x90
	v_lshrrev_b32_e32 v3, 3, v0
	v_cmp_lt_u32_e32 vcc_lo, 15, v0
                                        ; implicit-def: $vgpr5
                                        ; implicit-def: $vgpr4
	v_lshlrev_b32_e32 v1, 1, v3
	s_waitcnt lgkmcnt(0)
	s_add_u32 s0, s0, s4
	s_addc_u32 s1, s1, s5
	v_add_co_u32 v1, s5, s0, v1
	s_load_dword s4, s[0:1], 0x0
	v_add_co_ci_u32_e64 v2, s5, s1, 0, s5
	s_and_saveexec_b32 s5, vcc_lo
	s_xor_b32 s5, exec_lo, s5
	s_cbranch_execz .LBB1_2
; %bb.1:
	s_clause 0x2
	global_load_ubyte v4, v[1:2], off
	global_load_ubyte v5, v[1:2], off offset:4
	global_load_ubyte v6, v[1:2], off offset:8
	s_waitcnt vmcnt(2)
	v_lshrrev_b16 v4, 2, v4
	s_waitcnt vmcnt(1)
	v_lshrrev_b16 v5, 2, v5
	s_waitcnt vmcnt(0)
	v_and_b32_e32 v7, 15, v6
	v_lshrrev_b16 v6, 4, v6
	v_and_b32_e32 v4, 48, v4
	v_and_b32_e32 v5, 48, v5
	v_or_b32_e32 v4, v4, v7
	v_or_b32_e32 v5, v5, v6
	s_andn2_saveexec_b32 s5, s5
	s_cbranch_execz .LBB1_4
	s_branch .LBB1_3
.LBB1_2:
	s_andn2_saveexec_b32 s5, s5
	s_cbranch_execz .LBB1_4
.LBB1_3:
	s_clause 0x1
	global_load_ubyte v4, v[1:2], off offset:4
	global_load_ubyte v5, v[1:2], off offset:8
	s_waitcnt vmcnt(1)
	v_and_b32_e32 v4, 63, v4
	s_waitcnt vmcnt(0)
	v_and_b32_e32 v5, 63, v5
.LBB1_4:
	s_or_b32 exec_lo, exec_lo, s5
                                        ; implicit-def: $vgpr7
                                        ; implicit-def: $vgpr6
	s_and_saveexec_b32 s5, vcc_lo
	s_xor_b32 s5, exec_lo, s5
	s_cbranch_execz .LBB1_6
; %bb.5:
	s_clause 0x2
	global_load_ubyte v6, v[1:2], off offset:1
	global_load_ubyte v7, v[1:2], off offset:5
	global_load_ubyte v8, v[1:2], off offset:9
	s_waitcnt vmcnt(2)
	v_lshrrev_b16 v1, 2, v6
	s_waitcnt vmcnt(1)
	v_lshrrev_b16 v2, 2, v7
	s_waitcnt vmcnt(0)
	v_and_b32_e32 v6, 15, v8
	v_lshrrev_b16 v7, 4, v8
	v_and_b32_e32 v1, 48, v1
	v_and_b32_e32 v2, 48, v2
	v_or_b32_e32 v6, v1, v6
	v_or_b32_e32 v7, v2, v7
                                        ; implicit-def: $vgpr1_vgpr2
	s_andn2_saveexec_b32 s5, s5
	s_cbranch_execnz .LBB1_7
	s_branch .LBB1_8
.LBB1_6:
	s_andn2_saveexec_b32 s5, s5
	s_cbranch_execz .LBB1_8
.LBB1_7:
	s_clause 0x1
	global_load_ubyte v6, v[1:2], off offset:5
	global_load_ubyte v7, v[1:2], off offset:9
	s_waitcnt vmcnt(1)
	v_and_b32_e32 v6, 63, v6
	s_waitcnt vmcnt(0)
	v_and_b32_e32 v7, 63, v7
.LBB1_8:
	s_or_b32 exec_lo, exec_lo, s5
	v_lshlrev_b32_e32 v0, 2, v0
	v_lshlrev_b32_e32 v1, 5, v3
	v_lshlrev_b32_e32 v3, 7, v3
	v_cvt_f32_ubyte0_e32 v5, v5
	v_cvt_f32_ubyte0_e32 v4, v4
	v_and_b32_e32 v2, 28, v0
	v_add_co_u32 v0, s0, s0, v1
	v_add_co_ci_u32_e64 v1, s0, s1, 0, s0
	s_lshl_b32 s0, s6, 8
	v_add_co_u32 v0, vcc_lo, v0, v2
	v_add_co_ci_u32_e32 v1, vcc_lo, 0, v1, vcc_lo
	s_mov_b32 s1, 0
	v_lshlrev_b32_e32 v2, 1, v2
	s_lshl_b64 s[0:1], s[0:1], 1
	global_load_ubyte v8, v[0:1], off offset:16
	s_add_u32 s0, s2, s0
	s_addc_u32 s1, s3, s1
	v_add_co_u32 v3, s0, s0, v3
	s_waitcnt lgkmcnt(0)
	v_fma_mix_f32 v5, s4, v5, neg(0) op_sel:[1,0,0] op_sel_hi:[1,0,0]
	v_fma_mix_f32 v4, s4, v4, neg(0) op_sel_hi:[1,0,0]
	v_add_co_ci_u32_e64 v9, s0, s1, 0, s0
	v_add_co_u32 v2, vcc_lo, v3, v2
	v_cvt_f32_ubyte0_e32 v6, v6
	v_add_co_ci_u32_e32 v3, vcc_lo, 0, v9, vcc_lo
	v_cvt_f32_ubyte0_e32 v7, v7
	v_fma_mix_f32 v6, s4, v6, neg(0) op_sel_hi:[1,0,0]
	v_fma_mix_f32 v7, s4, v7, neg(0) op_sel:[1,0,0] op_sel_hi:[1,0,0]
	s_waitcnt vmcnt(0)
	v_and_b32_e32 v8, 15, v8
	v_cvt_f32_ubyte0_e32 v8, v8
	v_fma_mixlo_f16 v8, v4, v8, -v5
	global_store_short v[2:3], v8, off
	global_load_ubyte v8, v[0:1], off offset:16
	s_waitcnt vmcnt(0)
	v_lshrrev_b16 v8, 4, v8
	v_cvt_f32_ubyte0_e32 v8, v8
	v_fma_mixlo_f16 v8, v6, v8, -v7
	global_store_short v[2:3], v8, off offset:64
	global_load_ubyte v8, v[0:1], off offset:17
	s_waitcnt vmcnt(0)
	v_and_b32_e32 v8, 15, v8
	v_cvt_f32_ubyte0_e32 v8, v8
	v_fma_mixlo_f16 v8, v4, v8, -v5
	global_store_short v[2:3], v8, off offset:2
	global_load_ubyte v8, v[0:1], off offset:17
	s_waitcnt vmcnt(0)
	v_lshrrev_b16 v8, 4, v8
	v_cvt_f32_ubyte0_e32 v8, v8
	v_fma_mixlo_f16 v8, v6, v8, -v7
	global_store_short v[2:3], v8, off offset:66
	global_load_ubyte v8, v[0:1], off offset:18
	s_waitcnt vmcnt(0)
	v_and_b32_e32 v8, 15, v8
	v_cvt_f32_ubyte0_e32 v8, v8
	v_fma_mixlo_f16 v8, v4, v8, -v5
	global_store_short v[2:3], v8, off offset:4
	global_load_ubyte v8, v[0:1], off offset:18
	s_waitcnt vmcnt(0)
	v_lshrrev_b16 v8, 4, v8
	v_cvt_f32_ubyte0_e32 v8, v8
	v_fma_mixlo_f16 v8, v6, v8, -v7
	global_store_short v[2:3], v8, off offset:68
	global_load_ubyte v8, v[0:1], off offset:19
	s_waitcnt vmcnt(0)
	v_and_b32_e32 v8, 15, v8
	v_cvt_f32_ubyte0_e32 v8, v8
	v_fma_mixlo_f16 v4, v4, v8, -v5
	global_store_short v[2:3], v4, off offset:6
	global_load_ubyte v0, v[0:1], off offset:19
	s_waitcnt vmcnt(0)
	v_lshrrev_b16 v0, 4, v0
	v_cvt_f32_ubyte0_e32 v0, v0
	v_fma_mixlo_f16 v0, v6, v0, -v7
	global_store_short v[2:3], v0, off offset:70
	s_endpgm
.Lfunc_end1:
	.size	_Z5k_refI6__halfEvPKvPT_, .Lfunc_end1-_Z5k_refI6__halfEvPKvPT_
	.cfi_endproc
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel _Z5k_refI6__halfEvPKvPT_
		.amdhsa_group_segment_fixed_size 0
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 16
		.amdhsa_user_sgpr_count 6
		.amdhsa_user_sgpr_private_segment_buffer 1
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_flat_scratch_init 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_wavefront_size32 1
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_system_sgpr_private_segment_wavefront_offset 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 10
		.amdhsa_next_free_sgpr 7
		.amdhsa_reserve_vcc 1
		.amdhsa_reserve_flat_scratch 0
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0
		.amdhsa_workgroup_processor_mode 1
		.amdhsa_memory_ordered 1
		.amdhsa_forward_progress 1
		.amdhsa_shared_vgpr_count 0
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel
	.section	.text._Z5k_refI6__halfEvPKvPT_,"axG",@progbits,_Z5k_refI6__halfEvPKvPT_,comdat
                                        ; -- End function
	.set .L_Z5k_refI6__halfEvPKvPT_.num_vgpr, 10
	.set .L_Z5k_refI6__halfEvPKvPT_.num_agpr, 0
	.set .L_Z5k_refI6__halfEvPKvPT_.numbered_sgpr, 7
	.set .L_Z5k_refI6__halfEvPKvPT_.num_named_barrier, 0
	.set .L_Z5k_refI6__halfEvPKvPT_.private_seg_size, 0
	.set .L_Z5k_refI6__halfEvPKvPT_.uses_vcc, 1
	.set .L_Z5k_refI6__halfEvPKvPT_.uses_flat_scratch, 0
	.set .L_Z5k_refI6__halfEvPKvPT_.has_dyn_sized_stack, 0
	.set .L_Z5k_refI6__halfEvPKvPT_.has_recursion, 0
	.set .L_Z5k_refI6__halfEvPKvPT_.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 872
; TotalNumSgprs: 9
; NumVgprs: 10
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 1
; NumSGPRsForWavesPerEU: 9
; NumVGPRsForWavesPerEU: 10
; Occupancy: 20
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 6
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
	.section	.text._Z7k_exactILi1EEvPKvP6__halfx,"axG",@progbits,_Z7k_exactILi1EEvPKvP6__halfx,comdat
	.protected	_Z7k_exactILi1EEvPKvP6__halfx ; -- Begin function _Z7k_exactILi1EEvPKvP6__halfx
	.globl	_Z7k_exactILi1EEvPKvP6__halfx
	.p2align	8
	.type	_Z7k_exactILi1EEvPKvP6__halfx,@function
_Z7k_exactILi1EEvPKvP6__halfx:          ; @_Z7k_exactILi1EEvPKvP6__halfx
	.cfi_startproc
; %bb.0:
	.cfi_escape 0x0f, 0x04, 0x30, 0x36, 0xe9, 0x02 ; CFA is 0 in private_wave aspace
	.cfi_undefined 16
	s_load_dwordx2 s[0:1], s[4:5], 0x10
	v_lshrrev_b32_e32 v1, 5, v0
	v_add_co_u32 v1, s2, v1, s6
	v_add_co_ci_u32_e64 v2, s2, 0, 0, s2
	s_waitcnt lgkmcnt(0)
	v_cmp_gt_i64_e32 vcc_lo, s[0:1], v[1:2]
	s_and_saveexec_b32 s0, vcc_lo
	s_cbranch_execz .LBB2_2
; %bb.1:
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	v_bfe_u32 v9, v0, 3, 2
	v_lshlrev_b32_e32 v10, 2, v0
	v_lshlrev_b32_e32 v11, 5, v9
	v_and_b32_e32 v10, 28, v10
	v_lshlrev_b32_e32 v9, 7, v9
	s_waitcnt lgkmcnt(0)
	v_mad_u64_u32 v[7:8], s0, 0x90, v1, s[0:1]
	v_mad_u32_u24 v8, 0x90, v2, v8
	v_lshlrev_b64 v[1:2], 9, v[1:2]
	global_load_dwordx4 v[3:6], v[7:8], off
	v_add_co_u32 v7, vcc_lo, v7, v11
	v_add_co_ci_u32_e32 v8, vcc_lo, 0, v8, vcc_lo
	v_add_co_u32 v7, vcc_lo, v7, v10
	v_add_co_ci_u32_e32 v8, vcc_lo, 0, v8, vcc_lo
	v_add_co_u32 v1, vcc_lo, s2, v1
	v_add_co_ci_u32_e32 v2, vcc_lo, s3, v2, vcc_lo
	global_load_dword v7, v[7:8], off offset:16
	v_lshlrev_b32_e32 v8, 1, v0
	v_add_co_u32 v1, vcc_lo, v1, v9
	v_and_b32_e32 v0, 31, v0
	v_add_co_ci_u32_e32 v2, vcc_lo, 0, v2, vcc_lo
	v_and_b32_e32 v8, 16, v8
	v_lshlrev_b32_e32 v10, 1, v10
	v_cmp_lt_u32_e32 vcc_lo, 15, v0
	v_or_b32_e32 v11, 8, v8
	s_waitcnt vmcnt(1)
	v_lshrrev_b32_e32 v9, v8, v4
	v_lshrrev_b32_e32 v12, v8, v5
	v_lshrrev_b32_e32 v14, v11, v4
	v_lshrrev_b32_e32 v15, v11, v5
	v_lshrrev_b32_e32 v13, v8, v6
	v_lshrrev_b32_e32 v9, 2, v9
	v_lshrrev_b32_e32 v12, 2, v12
	v_lshrrev_b32_e32 v6, v11, v6
	v_lshrrev_b32_e32 v14, 2, v14
	v_lshrrev_b32_e32 v15, 2, v15
	v_bfe_u32 v16, v4, v8, 6
	v_bfe_u32 v8, v5, v8, 6
	v_bfe_u32 v4, v4, v11, 6
	v_bfe_u32 v5, v5, v11, 6
	v_lshrrev_b32_e32 v11, 4, v13
	v_and_b32_e32 v9, 48, v9
	v_and_b32_e32 v12, 48, v12
	v_lshrrev_b32_e32 v17, 4, v6
	v_and_b32_e32 v14, 48, v14
	v_and_b32_e32 v15, 48, v15
	v_and_or_b32 v9, v13, 15, v9
	v_and_or_b32 v11, v11, 15, v12
	s_waitcnt vmcnt(0)
	v_and_b32_e32 v18, 15, v7
	v_and_or_b32 v6, v6, 15, v14
	v_and_or_b32 v12, v17, 15, v15
	v_cndmask_b32_e32 v9, v16, v9, vcc_lo
	v_cndmask_b32_e32 v8, v8, v11, vcc_lo
	v_bfe_u32 v19, v7, 8, 4
	v_cndmask_b32_e32 v4, v4, v6, vcc_lo
	v_cndmask_b32_e32 v5, v5, v12, vcc_lo
	v_bfe_u32 v20, v7, 16, 4
	v_bfe_u32 v21, v7, 24, 4
	v_cvt_f32_ubyte0_e32 v6, v9
	v_cvt_f32_ubyte0_e32 v8, v8
	v_bfe_u32 v22, v7, 4, 4
	v_bfe_u32 v23, v7, 12, 4
	v_bfe_u32 v24, v7, 20, 4
	v_lshrrev_b32_e32 v7, 28, v7
	v_cvt_f32_ubyte0_e32 v4, v4
	v_cvt_f32_ubyte0_e32 v5, v5
	v_cvt_f32_ubyte0_e32 v0, v18
	v_cvt_f32_ubyte0_e32 v13, v19
	v_cvt_f32_ubyte0_e32 v14, v20
	v_cvt_f32_ubyte0_e32 v15, v21
	v_fma_mix_f32 v6, v3, v6, neg(0) op_sel_hi:[1,0,0]
	v_fma_mix_f32 v8, v3, v8, neg(0) op_sel:[1,0,0] op_sel_hi:[1,0,0]
	v_cvt_f32_ubyte0_e32 v9, v23
	v_cvt_f32_ubyte0_e32 v7, v7
	v_fma_mix_f32 v4, v3, v4, neg(0) op_sel_hi:[1,0,0]
	v_fma_mix_f32 v3, v3, v5, neg(0) op_sel:[1,0,0] op_sel_hi:[1,0,0]
	v_cvt_f32_ubyte0_e32 v11, v22
	v_cvt_f32_ubyte0_e32 v12, v24
	v_fma_mixlo_f16 v5, v6, v0, -v8
	v_fma_mixlo_f16 v0, v6, v13, -v8
	v_fma_mixlo_f16 v13, v6, v14, -v8
	v_fma_mixlo_f16 v6, v6, v15, -v8
	v_fma_mixlo_f16 v9, v4, v9, -v3
	v_fma_mixlo_f16 v7, v4, v7, -v3
	v_fma_mixlo_f16 v8, v4, v11, -v3
	v_fma_mixlo_f16 v11, v4, v12, -v3
	v_lshlrev_b32_e32 v3, 16, v0
	v_lshlrev_b32_e32 v4, 16, v6
	v_lshlrev_b32_e32 v6, 16, v9
	v_lshlrev_b32_e32 v7, 16, v7
	v_add_co_u32 v0, vcc_lo, v1, v10
	v_add_co_ci_u32_e32 v1, vcc_lo, 0, v2, vcc_lo
	v_or_b32_sdwa v2, v3, v5 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:WORD_0
	v_or_b32_sdwa v3, v4, v13 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:WORD_0
	v_or_b32_sdwa v4, v6, v8 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:WORD_0
	v_or_b32_sdwa v5, v7, v11 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:WORD_0
	global_store_dwordx2 v[0:1], v[2:3], off
	global_store_dwordx2 v[0:1], v[4:5], off offset:64
.LBB2_2:
	s_endpgm
.Lfunc_end2:
	.size	_Z7k_exactILi1EEvPKvP6__halfx, .Lfunc_end2-_Z7k_exactILi1EEvPKvP6__halfx
	.cfi_endproc
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel _Z7k_exactILi1EEvPKvP6__halfx
		.amdhsa_group_segment_fixed_size 0
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 24
		.amdhsa_user_sgpr_count 6
		.amdhsa_user_sgpr_private_segment_buffer 1
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_flat_scratch_init 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_wavefront_size32 1
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_system_sgpr_private_segment_wavefront_offset 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 25
		.amdhsa_next_free_sgpr 7
		.amdhsa_reserve_vcc 1
		.amdhsa_reserve_flat_scratch 0
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0
		.amdhsa_workgroup_processor_mode 1
		.amdhsa_memory_ordered 1
		.amdhsa_forward_progress 1
		.amdhsa_shared_vgpr_count 0
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel
	.section	.text._Z7k_exactILi1EEvPKvP6__halfx,"axG",@progbits,_Z7k_exactILi1EEvPKvP6__halfx,comdat
                                        ; -- End function
	.set .L_Z7k_exactILi1EEvPKvP6__halfx.num_vgpr, 25
	.set .L_Z7k_exactILi1EEvPKvP6__halfx.num_agpr, 0
	.set .L_Z7k_exactILi1EEvPKvP6__halfx.numbered_sgpr, 7
	.set .L_Z7k_exactILi1EEvPKvP6__halfx.num_named_barrier, 0
	.set .L_Z7k_exactILi1EEvPKvP6__halfx.private_seg_size, 0
	.set .L_Z7k_exactILi1EEvPKvP6__halfx.uses_vcc, 1
	.set .L_Z7k_exactILi1EEvPKvP6__halfx.uses_flat_scratch, 0
	.set .L_Z7k_exactILi1EEvPKvP6__halfx.has_dyn_sized_stack, 0
	.set .L_Z7k_exactILi1EEvPKvP6__halfx.has_recursion, 0
	.set .L_Z7k_exactILi1EEvPKvP6__halfx.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 636
; TotalNumSgprs: 9
; NumVgprs: 25
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 3
; NumSGPRsForWavesPerEU: 9
; NumVGPRsForWavesPerEU: 25
; Occupancy: 20
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 6
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
	.section	.text._Z7k_exactILi4EEvPKvP6__halfx,"axG",@progbits,_Z7k_exactILi4EEvPKvP6__halfx,comdat
	.protected	_Z7k_exactILi4EEvPKvP6__halfx ; -- Begin function _Z7k_exactILi4EEvPKvP6__halfx
	.globl	_Z7k_exactILi4EEvPKvP6__halfx
	.p2align	8
	.type	_Z7k_exactILi4EEvPKvP6__halfx,@function
_Z7k_exactILi4EEvPKvP6__halfx:          ; @_Z7k_exactILi4EEvPKvP6__halfx
	.cfi_startproc
; %bb.0:
	.cfi_escape 0x0f, 0x04, 0x30, 0x36, 0xe9, 0x02 ; CFA is 0 in private_wave aspace
	.cfi_undefined 16
	s_load_dwordx2 s[0:1], s[4:5], 0x10
	v_lshrrev_b32_e32 v1, 5, v0
	s_mov_b32 s7, 0
	s_lshl_b64 s[2:3], s[6:7], 2
	v_add_co_u32 v1, s2, s2, v1
	v_add_co_ci_u32_e64 v2, s2, s3, 0, s2
	s_waitcnt lgkmcnt(0)
	v_cmp_gt_i64_e32 vcc_lo, s[0:1], v[1:2]
	s_and_saveexec_b32 s0, vcc_lo
	s_cbranch_execz .LBB3_2
; %bb.1:
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	v_bfe_u32 v9, v0, 3, 2
	v_lshlrev_b32_e32 v10, 2, v0
	v_lshlrev_b32_e32 v11, 5, v9
	v_and_b32_e32 v10, 28, v10
	v_lshlrev_b32_e32 v9, 7, v9
	s_waitcnt lgkmcnt(0)
	v_mad_u64_u32 v[7:8], s0, 0x90, v1, s[0:1]
	v_mad_u32_u24 v8, 0x90, v2, v8
	v_lshlrev_b64 v[1:2], 9, v[1:2]
	global_load_dwordx4 v[3:6], v[7:8], off
	v_add_co_u32 v7, vcc_lo, v7, v11
	v_add_co_ci_u32_e32 v8, vcc_lo, 0, v8, vcc_lo
	v_add_co_u32 v7, vcc_lo, v7, v10
	v_add_co_ci_u32_e32 v8, vcc_lo, 0, v8, vcc_lo
	v_add_co_u32 v1, vcc_lo, s2, v1
	v_add_co_ci_u32_e32 v2, vcc_lo, s3, v2, vcc_lo
	global_load_dword v7, v[7:8], off offset:16
	v_lshlrev_b32_e32 v8, 1, v0
	v_add_co_u32 v1, vcc_lo, v1, v9
	v_and_b32_e32 v0, 31, v0
	v_add_co_ci_u32_e32 v2, vcc_lo, 0, v2, vcc_lo
	v_and_b32_e32 v8, 16, v8
	v_lshlrev_b32_e32 v10, 1, v10
	v_cmp_lt_u32_e32 vcc_lo, 15, v0
	v_or_b32_e32 v11, 8, v8
	s_waitcnt vmcnt(1)
	v_lshrrev_b32_e32 v9, v8, v4
	v_lshrrev_b32_e32 v12, v8, v5
	v_lshrrev_b32_e32 v14, v11, v4
	v_lshrrev_b32_e32 v15, v11, v5
	v_lshrrev_b32_e32 v13, v8, v6
	v_lshrrev_b32_e32 v9, 2, v9
	v_lshrrev_b32_e32 v12, 2, v12
	v_lshrrev_b32_e32 v6, v11, v6
	v_lshrrev_b32_e32 v14, 2, v14
	v_lshrrev_b32_e32 v15, 2, v15
	v_bfe_u32 v16, v4, v8, 6
	v_bfe_u32 v8, v5, v8, 6
	v_bfe_u32 v4, v4, v11, 6
	v_bfe_u32 v5, v5, v11, 6
	v_lshrrev_b32_e32 v11, 4, v13
	v_and_b32_e32 v9, 48, v9
	v_and_b32_e32 v12, 48, v12
	v_lshrrev_b32_e32 v17, 4, v6
	v_and_b32_e32 v14, 48, v14
	v_and_b32_e32 v15, 48, v15
	v_and_or_b32 v9, v13, 15, v9
	v_and_or_b32 v11, v11, 15, v12
	s_waitcnt vmcnt(0)
	v_and_b32_e32 v18, 15, v7
	v_and_or_b32 v6, v6, 15, v14
	v_and_or_b32 v12, v17, 15, v15
	v_cndmask_b32_e32 v9, v16, v9, vcc_lo
	v_cndmask_b32_e32 v8, v8, v11, vcc_lo
	v_bfe_u32 v19, v7, 8, 4
	v_cndmask_b32_e32 v4, v4, v6, vcc_lo
	v_cndmask_b32_e32 v5, v5, v12, vcc_lo
	v_bfe_u32 v20, v7, 16, 4
	v_bfe_u32 v21, v7, 24, 4
	v_cvt_f32_ubyte0_e32 v6, v9
	v_cvt_f32_ubyte0_e32 v8, v8
	v_bfe_u32 v22, v7, 4, 4
	v_bfe_u32 v23, v7, 12, 4
	v_bfe_u32 v24, v7, 20, 4
	v_lshrrev_b32_e32 v7, 28, v7
	v_cvt_f32_ubyte0_e32 v4, v4
	v_cvt_f32_ubyte0_e32 v5, v5
	v_cvt_f32_ubyte0_e32 v0, v18
	v_cvt_f32_ubyte0_e32 v13, v19
	v_cvt_f32_ubyte0_e32 v14, v20
	v_cvt_f32_ubyte0_e32 v15, v21
	v_fma_mix_f32 v6, v3, v6, neg(0) op_sel_hi:[1,0,0]
	v_fma_mix_f32 v8, v3, v8, neg(0) op_sel:[1,0,0] op_sel_hi:[1,0,0]
	v_cvt_f32_ubyte0_e32 v9, v23
	v_cvt_f32_ubyte0_e32 v7, v7
	v_fma_mix_f32 v4, v3, v4, neg(0) op_sel_hi:[1,0,0]
	v_fma_mix_f32 v3, v3, v5, neg(0) op_sel:[1,0,0] op_sel_hi:[1,0,0]
	v_cvt_f32_ubyte0_e32 v11, v22
	v_cvt_f32_ubyte0_e32 v12, v24
	v_fma_mixlo_f16 v5, v6, v0, -v8
	v_fma_mixlo_f16 v0, v6, v13, -v8
	v_fma_mixlo_f16 v13, v6, v14, -v8
	v_fma_mixlo_f16 v6, v6, v15, -v8
	v_fma_mixlo_f16 v9, v4, v9, -v3
	v_fma_mixlo_f16 v7, v4, v7, -v3
	v_fma_mixlo_f16 v8, v4, v11, -v3
	v_fma_mixlo_f16 v11, v4, v12, -v3
	v_lshlrev_b32_e32 v3, 16, v0
	v_lshlrev_b32_e32 v4, 16, v6
	v_lshlrev_b32_e32 v6, 16, v9
	v_lshlrev_b32_e32 v7, 16, v7
	v_add_co_u32 v0, vcc_lo, v1, v10
	v_add_co_ci_u32_e32 v1, vcc_lo, 0, v2, vcc_lo
	v_or_b32_sdwa v2, v3, v5 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:WORD_0
	v_or_b32_sdwa v3, v4, v13 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:WORD_0
	v_or_b32_sdwa v4, v6, v8 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:WORD_0
	v_or_b32_sdwa v5, v7, v11 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:WORD_0
	global_store_dwordx2 v[0:1], v[2:3], off
	global_store_dwordx2 v[0:1], v[4:5], off offset:64
.LBB3_2:
	s_endpgm
.Lfunc_end3:
	.size	_Z7k_exactILi4EEvPKvP6__halfx, .Lfunc_end3-_Z7k_exactILi4EEvPKvP6__halfx
	.cfi_endproc
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel _Z7k_exactILi4EEvPKvP6__halfx
		.amdhsa_group_segment_fixed_size 0
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 24
		.amdhsa_user_sgpr_count 6
		.amdhsa_user_sgpr_private_segment_buffer 1
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_flat_scratch_init 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_wavefront_size32 1
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_system_sgpr_private_segment_wavefront_offset 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 25
		.amdhsa_next_free_sgpr 8
		.amdhsa_reserve_vcc 1
		.amdhsa_reserve_flat_scratch 0
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0
		.amdhsa_workgroup_processor_mode 1
		.amdhsa_memory_ordered 1
		.amdhsa_forward_progress 1
		.amdhsa_shared_vgpr_count 0
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel
	.section	.text._Z7k_exactILi4EEvPKvP6__halfx,"axG",@progbits,_Z7k_exactILi4EEvPKvP6__halfx,comdat
                                        ; -- End function
	.set .L_Z7k_exactILi4EEvPKvP6__halfx.num_vgpr, 25
	.set .L_Z7k_exactILi4EEvPKvP6__halfx.num_agpr, 0
	.set .L_Z7k_exactILi4EEvPKvP6__halfx.numbered_sgpr, 8
	.set .L_Z7k_exactILi4EEvPKvP6__halfx.num_named_barrier, 0
	.set .L_Z7k_exactILi4EEvPKvP6__halfx.private_seg_size, 0
	.set .L_Z7k_exactILi4EEvPKvP6__halfx.uses_vcc, 1
	.set .L_Z7k_exactILi4EEvPKvP6__halfx.uses_flat_scratch, 0
	.set .L_Z7k_exactILi4EEvPKvP6__halfx.has_dyn_sized_stack, 0
	.set .L_Z7k_exactILi4EEvPKvP6__halfx.has_recursion, 0
	.set .L_Z7k_exactILi4EEvPKvP6__halfx.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 644
; TotalNumSgprs: 10
; NumVgprs: 25
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 3
; NumSGPRsForWavesPerEU: 10
; NumVGPRsForWavesPerEU: 25
; Occupancy: 20
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 6
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
	.section	.text._Z4k_h2ILi1EEvPKvP6__halfx,"axG",@progbits,_Z4k_h2ILi1EEvPKvP6__halfx,comdat
	.protected	_Z4k_h2ILi1EEvPKvP6__halfx ; -- Begin function _Z4k_h2ILi1EEvPKvP6__halfx
	.globl	_Z4k_h2ILi1EEvPKvP6__halfx
	.p2align	8
	.type	_Z4k_h2ILi1EEvPKvP6__halfx,@function
_Z4k_h2ILi1EEvPKvP6__halfx:             ; @_Z4k_h2ILi1EEvPKvP6__halfx
	.cfi_startproc
; %bb.0:
	.cfi_escape 0x0f, 0x04, 0x30, 0x36, 0xe9, 0x02 ; CFA is 0 in private_wave aspace
	.cfi_undefined 16
	s_load_dwordx2 s[0:1], s[4:5], 0x10
	v_lshrrev_b32_e32 v1, 5, v0
	v_add_co_u32 v1, s2, v1, s6
	v_add_co_ci_u32_e64 v2, s2, 0, 0, s2
	s_waitcnt lgkmcnt(0)
	v_cmp_gt_i64_e32 vcc_lo, s[0:1], v[1:2]
	s_and_saveexec_b32 s0, vcc_lo
	s_cbranch_execz .LBB4_2
; %bb.1:
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	v_bfe_u32 v9, v0, 3, 2
	v_lshlrev_b32_e32 v10, 2, v0
	v_lshlrev_b32_e32 v11, 5, v9
	v_and_b32_e32 v10, 28, v10
	v_lshlrev_b32_e32 v9, 7, v9
	s_waitcnt lgkmcnt(0)
	v_mad_u64_u32 v[7:8], s0, 0x90, v1, s[0:1]
	s_mov_b32 s0, 0xf000f
	v_mad_u32_u24 v8, 0x90, v2, v8
	v_lshlrev_b64 v[1:2], 9, v[1:2]
	global_load_dwordx4 v[3:6], v[7:8], off
	v_add_co_u32 v7, vcc_lo, v7, v11
	v_add_co_ci_u32_e32 v8, vcc_lo, 0, v8, vcc_lo
	v_add_co_u32 v7, vcc_lo, v7, v10
	v_add_co_ci_u32_e32 v8, vcc_lo, 0, v8, vcc_lo
	v_add_co_u32 v1, vcc_lo, s2, v1
	v_add_co_ci_u32_e32 v2, vcc_lo, s3, v2, vcc_lo
	global_load_dword v7, v[7:8], off offset:16
	v_lshlrev_b32_e32 v8, 1, v0
	v_add_co_u32 v1, vcc_lo, v1, v9
	v_and_b32_e32 v0, 31, v0
	v_add_co_ci_u32_e32 v2, vcc_lo, 0, v2, vcc_lo
	v_and_b32_e32 v8, 16, v8
	v_lshlrev_b32_e32 v10, 1, v10
	v_cmp_lt_u32_e32 vcc_lo, 15, v0
	v_or_b32_e32 v11, 8, v8
	s_waitcnt vmcnt(1)
	v_lshrrev_b32_e32 v9, v8, v4
	v_lshrrev_b32_e32 v14, v11, v4
	v_lshrrev_b32_e32 v12, v8, v5
	v_lshrrev_b32_e32 v15, v11, v5
	v_lshrrev_b32_e32 v13, v8, v6
	v_lshrrev_b32_e32 v9, 2, v9
	v_lshrrev_b32_e32 v14, 2, v14
	v_lshrrev_b32_e32 v12, 2, v12
	v_lshrrev_b32_e32 v6, v11, v6
	v_lshrrev_b32_e32 v15, 2, v15
	v_and_b32_e32 v9, 48, v9
	v_and_b32_e32 v14, 48, v14
	v_bfe_u32 v16, v4, v8, 6
	v_bfe_u32 v8, v5, v8, 6
	v_bfe_u32 v4, v4, v11, 6
	v_bfe_u32 v5, v5, v11, 6
	v_lshrrev_b32_e32 v11, 4, v13
	v_and_b32_e32 v12, 48, v12
	v_and_or_b32 v9, v13, 15, v9
	v_lshrrev_b32_e32 v17, 4, v6
	v_and_b32_e32 v15, 48, v15
	s_waitcnt vmcnt(0)
	v_lshlrev_b32_e32 v18, 16, v7
	v_and_or_b32 v6, v6, 15, v14
	v_and_or_b32 v11, v11, 15, v12
	v_cndmask_b32_e32 v9, v16, v9, vcc_lo
	v_alignbit_b32 v19, v7, v7, 16
	v_and_or_b32 v12, v17, 15, v15
	v_perm_b32 v0, v18, v7, 0xc060100
	v_cndmask_b32_e32 v4, v4, v6, vcc_lo
	v_cndmask_b32_e32 v8, v8, v11, vcc_lo
	v_cvt_f32_ubyte0_e32 v9, v9
	v_lshrrev_b32_e32 v13, 4, v19
	v_cndmask_b32_e32 v5, v5, v12, vcc_lo
	v_and_or_b32 v6, v0, s0, 0x64006400
	v_lshrrev_b32_e32 v0, 4, v0
	v_cvt_f32_ubyte0_e32 v4, v4
	v_and_or_b32 v7, v19, s0, 0x64006400
	v_cvt_f32_ubyte0_e32 v8, v8
	v_cvt_f16_f32_e32 v9, v9
	v_and_or_b32 v11, v13, s0, 0x64006400
	v_cvt_f32_ubyte0_e32 v5, v5
	v_and_or_b32 v0, v0, s0, 0x64006400
	v_cvt_f16_f32_e32 v4, v4
	v_pk_add_f16 v7, 0xe400, v7 op_sel_hi:[0,1]
	v_pk_add_f16 v6, 0xe400, v6 op_sel_hi:[0,1]
	v_fma_mixlo_f16 v8, v3, -v8, 0 op_sel:[1,0,0] op_sel_hi:[1,0,0]
	v_mul_f16_e32 v9, v3, v9
	v_pk_add_f16 v11, 0xe400, v11 op_sel_hi:[0,1]
	v_fma_mixlo_f16 v5, v3, -v5, 0 op_sel:[1,0,0] op_sel_hi:[1,0,0]
	v_pk_add_f16 v12, 0xe400, v0 op_sel_hi:[0,1]
	v_mul_f16_e32 v13, v3, v4
	v_add_co_u32 v0, vcc_lo, v1, v10
	v_add_co_ci_u32_e32 v1, vcc_lo, 0, v2, vcc_lo
	v_pk_fma_f16 v2, v9, v6, v8 op_sel_hi:[0,1,0]
	v_pk_fma_f16 v3, v9, v7, v8 op_sel_hi:[0,1,0]
	v_pk_fma_f16 v4, v13, v12, v5 op_sel_hi:[0,1,0]
	v_pk_fma_f16 v5, v13, v11, v5 op_sel_hi:[0,1,0]
	global_store_dwordx2 v[0:1], v[2:3], off
	global_store_dwordx2 v[0:1], v[4:5], off offset:64
.LBB4_2:
	s_endpgm
.Lfunc_end4:
	.size	_Z4k_h2ILi1EEvPKvP6__halfx, .Lfunc_end4-_Z4k_h2ILi1EEvPKvP6__halfx
	.cfi_endproc
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel _Z4k_h2ILi1EEvPKvP6__halfx
		.amdhsa_group_segment_fixed_size 0
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 24
		.amdhsa_user_sgpr_count 6
		.amdhsa_user_sgpr_private_segment_buffer 1
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_flat_scratch_init 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_wavefront_size32 1
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_system_sgpr_private_segment_wavefront_offset 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 20
		.amdhsa_next_free_sgpr 7
		.amdhsa_reserve_vcc 1
		.amdhsa_reserve_flat_scratch 0
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0
		.amdhsa_workgroup_processor_mode 1
		.amdhsa_memory_ordered 1
		.amdhsa_forward_progress 1
		.amdhsa_shared_vgpr_count 0
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel
	.section	.text._Z4k_h2ILi1EEvPKvP6__halfx,"axG",@progbits,_Z4k_h2ILi1EEvPKvP6__halfx,comdat
                                        ; -- End function
	.set .L_Z4k_h2ILi1EEvPKvP6__halfx.num_vgpr, 20
	.set .L_Z4k_h2ILi1EEvPKvP6__halfx.num_agpr, 0
	.set .L_Z4k_h2ILi1EEvPKvP6__halfx.numbered_sgpr, 7
	.set .L_Z4k_h2ILi1EEvPKvP6__halfx.num_named_barrier, 0
	.set .L_Z4k_h2ILi1EEvPKvP6__halfx.private_seg_size, 0
	.set .L_Z4k_h2ILi1EEvPKvP6__halfx.uses_vcc, 1
	.set .L_Z4k_h2ILi1EEvPKvP6__halfx.uses_flat_scratch, 0
	.set .L_Z4k_h2ILi1EEvPKvP6__halfx.has_dyn_sized_stack, 0
	.set .L_Z4k_h2ILi1EEvPKvP6__halfx.has_recursion, 0
	.set .L_Z4k_h2ILi1EEvPKvP6__halfx.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 604
; TotalNumSgprs: 9
; NumVgprs: 20
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 2
; NumSGPRsForWavesPerEU: 9
; NumVGPRsForWavesPerEU: 20
; Occupancy: 20
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 6
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
	.section	.text._Z4k_h2ILi4EEvPKvP6__halfx,"axG",@progbits,_Z4k_h2ILi4EEvPKvP6__halfx,comdat
	.protected	_Z4k_h2ILi4EEvPKvP6__halfx ; -- Begin function _Z4k_h2ILi4EEvPKvP6__halfx
	.globl	_Z4k_h2ILi4EEvPKvP6__halfx
	.p2align	8
	.type	_Z4k_h2ILi4EEvPKvP6__halfx,@function
_Z4k_h2ILi4EEvPKvP6__halfx:             ; @_Z4k_h2ILi4EEvPKvP6__halfx
	.cfi_startproc
; %bb.0:
	.cfi_escape 0x0f, 0x04, 0x30, 0x36, 0xe9, 0x02 ; CFA is 0 in private_wave aspace
	.cfi_undefined 16
	s_load_dwordx2 s[0:1], s[4:5], 0x10
	v_lshrrev_b32_e32 v1, 5, v0
	s_mov_b32 s7, 0
	s_lshl_b64 s[2:3], s[6:7], 2
	v_add_co_u32 v1, s2, s2, v1
	v_add_co_ci_u32_e64 v2, s2, s3, 0, s2
	s_waitcnt lgkmcnt(0)
	v_cmp_gt_i64_e32 vcc_lo, s[0:1], v[1:2]
	s_and_saveexec_b32 s0, vcc_lo
	s_cbranch_execz .LBB5_2
; %bb.1:
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	v_bfe_u32 v9, v0, 3, 2
	v_lshlrev_b32_e32 v10, 2, v0
	v_lshlrev_b32_e32 v11, 5, v9
	v_and_b32_e32 v10, 28, v10
	v_lshlrev_b32_e32 v9, 7, v9
	s_waitcnt lgkmcnt(0)
	v_mad_u64_u32 v[7:8], s0, 0x90, v1, s[0:1]
	s_mov_b32 s0, 0xf000f
	v_mad_u32_u24 v8, 0x90, v2, v8
	v_lshlrev_b64 v[1:2], 9, v[1:2]
	global_load_dwordx4 v[3:6], v[7:8], off
	v_add_co_u32 v7, vcc_lo, v7, v11
	v_add_co_ci_u32_e32 v8, vcc_lo, 0, v8, vcc_lo
	v_add_co_u32 v7, vcc_lo, v7, v10
	v_add_co_ci_u32_e32 v8, vcc_lo, 0, v8, vcc_lo
	v_add_co_u32 v1, vcc_lo, s2, v1
	v_add_co_ci_u32_e32 v2, vcc_lo, s3, v2, vcc_lo
	global_load_dword v7, v[7:8], off offset:16
	v_lshlrev_b32_e32 v8, 1, v0
	v_add_co_u32 v1, vcc_lo, v1, v9
	v_and_b32_e32 v0, 31, v0
	v_add_co_ci_u32_e32 v2, vcc_lo, 0, v2, vcc_lo
	v_and_b32_e32 v8, 16, v8
	v_lshlrev_b32_e32 v10, 1, v10
	v_cmp_lt_u32_e32 vcc_lo, 15, v0
	v_or_b32_e32 v11, 8, v8
	s_waitcnt vmcnt(1)
	v_lshrrev_b32_e32 v9, v8, v4
	v_lshrrev_b32_e32 v14, v11, v4
	v_lshrrev_b32_e32 v12, v8, v5
	v_lshrrev_b32_e32 v15, v11, v5
	v_lshrrev_b32_e32 v13, v8, v6
	v_lshrrev_b32_e32 v9, 2, v9
	v_lshrrev_b32_e32 v14, 2, v14
	v_lshrrev_b32_e32 v12, 2, v12
	v_lshrrev_b32_e32 v6, v11, v6
	v_lshrrev_b32_e32 v15, 2, v15
	v_and_b32_e32 v9, 48, v9
	v_and_b32_e32 v14, 48, v14
	v_bfe_u32 v16, v4, v8, 6
	v_bfe_u32 v8, v5, v8, 6
	v_bfe_u32 v4, v4, v11, 6
	v_bfe_u32 v5, v5, v11, 6
	v_lshrrev_b32_e32 v11, 4, v13
	v_and_b32_e32 v12, 48, v12
	v_and_or_b32 v9, v13, 15, v9
	v_lshrrev_b32_e32 v17, 4, v6
	v_and_b32_e32 v15, 48, v15
	s_waitcnt vmcnt(0)
	v_lshlrev_b32_e32 v18, 16, v7
	v_and_or_b32 v6, v6, 15, v14
	v_and_or_b32 v11, v11, 15, v12
	v_cndmask_b32_e32 v9, v16, v9, vcc_lo
	v_alignbit_b32 v19, v7, v7, 16
	v_and_or_b32 v12, v17, 15, v15
	v_perm_b32 v0, v18, v7, 0xc060100
	v_cndmask_b32_e32 v4, v4, v6, vcc_lo
	v_cndmask_b32_e32 v8, v8, v11, vcc_lo
	v_cvt_f32_ubyte0_e32 v9, v9
	v_lshrrev_b32_e32 v13, 4, v19
	v_cndmask_b32_e32 v5, v5, v12, vcc_lo
	v_and_or_b32 v6, v0, s0, 0x64006400
	v_lshrrev_b32_e32 v0, 4, v0
	v_cvt_f32_ubyte0_e32 v4, v4
	v_and_or_b32 v7, v19, s0, 0x64006400
	v_cvt_f32_ubyte0_e32 v8, v8
	v_cvt_f16_f32_e32 v9, v9
	v_and_or_b32 v11, v13, s0, 0x64006400
	v_cvt_f32_ubyte0_e32 v5, v5
	v_and_or_b32 v0, v0, s0, 0x64006400
	v_cvt_f16_f32_e32 v4, v4
	v_pk_add_f16 v7, 0xe400, v7 op_sel_hi:[0,1]
	v_pk_add_f16 v6, 0xe400, v6 op_sel_hi:[0,1]
	v_fma_mixlo_f16 v8, v3, -v8, 0 op_sel:[1,0,0] op_sel_hi:[1,0,0]
	v_mul_f16_e32 v9, v3, v9
	v_pk_add_f16 v11, 0xe400, v11 op_sel_hi:[0,1]
	v_fma_mixlo_f16 v5, v3, -v5, 0 op_sel:[1,0,0] op_sel_hi:[1,0,0]
	v_pk_add_f16 v12, 0xe400, v0 op_sel_hi:[0,1]
	v_mul_f16_e32 v13, v3, v4
	v_add_co_u32 v0, vcc_lo, v1, v10
	v_add_co_ci_u32_e32 v1, vcc_lo, 0, v2, vcc_lo
	v_pk_fma_f16 v2, v9, v6, v8 op_sel_hi:[0,1,0]
	v_pk_fma_f16 v3, v9, v7, v8 op_sel_hi:[0,1,0]
	v_pk_fma_f16 v4, v13, v12, v5 op_sel_hi:[0,1,0]
	v_pk_fma_f16 v5, v13, v11, v5 op_sel_hi:[0,1,0]
	global_store_dwordx2 v[0:1], v[2:3], off
	global_store_dwordx2 v[0:1], v[4:5], off offset:64
.LBB5_2:
	s_endpgm
.Lfunc_end5:
	.size	_Z4k_h2ILi4EEvPKvP6__halfx, .Lfunc_end5-_Z4k_h2ILi4EEvPKvP6__halfx
	.cfi_endproc
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel _Z4k_h2ILi4EEvPKvP6__halfx
		.amdhsa_group_segment_fixed_size 0
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 24
		.amdhsa_user_sgpr_count 6
		.amdhsa_user_sgpr_private_segment_buffer 1
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_flat_scratch_init 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_wavefront_size32 1
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_system_sgpr_private_segment_wavefront_offset 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 20
		.amdhsa_next_free_sgpr 8
		.amdhsa_reserve_vcc 1
		.amdhsa_reserve_flat_scratch 0
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0
		.amdhsa_workgroup_processor_mode 1
		.amdhsa_memory_ordered 1
		.amdhsa_forward_progress 1
		.amdhsa_shared_vgpr_count 0
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel
	.section	.text._Z4k_h2ILi4EEvPKvP6__halfx,"axG",@progbits,_Z4k_h2ILi4EEvPKvP6__halfx,comdat
                                        ; -- End function
	.set .L_Z4k_h2ILi4EEvPKvP6__halfx.num_vgpr, 20
	.set .L_Z4k_h2ILi4EEvPKvP6__halfx.num_agpr, 0
	.set .L_Z4k_h2ILi4EEvPKvP6__halfx.numbered_sgpr, 8
	.set .L_Z4k_h2ILi4EEvPKvP6__halfx.num_named_barrier, 0
	.set .L_Z4k_h2ILi4EEvPKvP6__halfx.private_seg_size, 0
	.set .L_Z4k_h2ILi4EEvPKvP6__halfx.uses_vcc, 1
	.set .L_Z4k_h2ILi4EEvPKvP6__halfx.uses_flat_scratch, 0
	.set .L_Z4k_h2ILi4EEvPKvP6__halfx.has_dyn_sized_stack, 0
	.set .L_Z4k_h2ILi4EEvPKvP6__halfx.has_recursion, 0
	.set .L_Z4k_h2ILi4EEvPKvP6__halfx.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 612
; TotalNumSgprs: 10
; NumVgprs: 20
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 2
; NumSGPRsForWavesPerEU: 10
; NumVGPRsForWavesPerEU: 20
; Occupancy: 20
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 6
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
	.text
	.p2alignl 6, 3214868480
	.fill 48, 4, 3214868480
	.section	.AMDGPU.gpr_maximums,"",@progbits
	.set amdgpu.max_num_vgpr, 0
	.set amdgpu.max_num_agpr, 0
	.set amdgpu.max_num_sgpr, 0
	.set amdgpu.max_num_named_barrier, 0
	.text
	.type	__hip_cuid_72f591a0733e3ae2,@object ; @__hip_cuid_72f591a0733e3ae2
	.section	.bss,"aw",@nobits
	.globl	__hip_cuid_72f591a0733e3ae2
__hip_cuid_72f591a0733e3ae2:
	.byte	0                               ; 0x0
	.size	__hip_cuid_72f591a0733e3ae2, 1

	.ident	"AMD clang version 23.0.0git (https://github.com/ROCm/llvm-project.git 0bace1908348b840e6aa1b4b6e12151dae208158)"
	.section	".note.GNU-stack","",@progbits
	.addrsig
	.addrsig_sym __hip_cuid_72f591a0733e3ae2
	.amdgpu_metadata
---
amdhsa.kernels:
  - .args:
      - .actual_access:  read_only
        .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .actual_access:  write_only
        .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
    .gfx1250_revision: B0
    .group_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .kernarg_segment_size: 16
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 1024
    .name:           _Z7k_storePKvP6__half
    .private_segment_fixed_size: 0
    .sgpr_count:     10
    .sgpr_spill_count: 0
    .symbol:         _Z7k_storePKvP6__half.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     7
    .vgpr_spill_count: 0
    .wavefront_size: 32
    .workgroup_processor_mode: 1
  - .args:
      - .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
    .gfx1250_revision: B0
    .group_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .kernarg_segment_size: 16
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 1024
    .name:           _Z5k_refI6__halfEvPKvPT_
    .private_segment_fixed_size: 0
    .sgpr_count:     9
    .sgpr_spill_count: 0
    .symbol:         _Z5k_refI6__halfEvPKvPT_.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     10
    .vgpr_spill_count: 0
    .wavefront_size: 32
    .workgroup_processor_mode: 1
  - .args:
      - .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .offset:         16
        .size:           8
        .value_kind:     by_value
    .gfx1250_revision: B0
    .group_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .kernarg_segment_size: 24
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 1024
    .name:           _Z7k_exactILi1EEvPKvP6__halfx
    .private_segment_fixed_size: 0
    .sgpr_count:     9
    .sgpr_spill_count: 0
    .symbol:         _Z7k_exactILi1EEvPKvP6__halfx.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     25
    .vgpr_spill_count: 0
    .wavefront_size: 32
    .workgroup_processor_mode: 1
  - .args:
      - .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .offset:         16
        .size:           8
        .value_kind:     by_value
    .gfx1250_revision: B0
    .group_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .kernarg_segment_size: 24
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 1024
    .name:           _Z7k_exactILi4EEvPKvP6__halfx
    .private_segment_fixed_size: 0
    .sgpr_count:     10
    .sgpr_spill_count: 0
    .symbol:         _Z7k_exactILi4EEvPKvP6__halfx.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     25
    .vgpr_spill_count: 0
    .wavefront_size: 32
    .workgroup_processor_mode: 1
  - .args:
      - .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .offset:         16
        .size:           8
        .value_kind:     by_value
    .gfx1250_revision: B0
    .group_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .kernarg_segment_size: 24
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 1024
    .name:           _Z4k_h2ILi1EEvPKvP6__halfx
    .private_segment_fixed_size: 0
    .sgpr_count:     9
    .sgpr_spill_count: 0
    .symbol:         _Z4k_h2ILi1EEvPKvP6__halfx.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     20
    .vgpr_spill_count: 0
    .wavefront_size: 32
    .workgroup_processor_mode: 1
  - .args:
      - .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .offset:         16
        .size:           8
        .value_kind:     by_value
    .gfx1250_revision: B0
    .group_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .kernarg_segment_size: 24
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 1024
    .name:           _Z4k_h2ILi4EEvPKvP6__halfx
    .private_segment_fixed_size: 0
    .sgpr_count:     10
    .sgpr_spill_count: 0
    .symbol:         _Z4k_h2ILi4EEvPKvP6__halfx.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     20
    .vgpr_spill_count: 0
    .wavefront_size: 32
    .workgroup_processor_mode: 1
amdhsa.target:   amdgcn-amd-amdhsa-unknown-gfx1010
amdhsa.version:
  - 1
  - 2
...

	.end_amdgpu_metadata
