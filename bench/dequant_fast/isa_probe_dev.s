	.amdgcn_target "amdgcn-amd-amdhsa-unknown-gfx1010"
	.amdhsa_code_object_version 6
	.text
	.protected	_Z9fisa_q2_KPKvP6__halfx ; -- Begin function _Z9fisa_q2_KPKvP6__halfx
	.globl	_Z9fisa_q2_KPKvP6__halfx
	.p2align	8
	.type	_Z9fisa_q2_KPKvP6__halfx,@function
_Z9fisa_q2_KPKvP6__halfx:               ; @_Z9fisa_q2_KPKvP6__halfx
	.cfi_startproc
; %bb.0:
	.cfi_escape 0x0f, 0x04, 0x30, 0x36, 0xe9, 0x02 ; CFA is 0 in private_wave aspace
	.cfi_undefined 16
	s_load_dwordx2 s[0:1], s[4:5], 0x10
	v_lshrrev_b32_e32 v1, 6, v0
	s_mov_b32 s7, 0
	s_lshl_b64 s[2:3], s[6:7], 2
	v_add_co_u32 v1, s2, s2, v1
	v_add_co_ci_u32_e64 v2, s2, s3, 0, s2
	s_waitcnt lgkmcnt(0)
	v_cmp_gt_i64_e32 vcc_lo, s[0:1], v[1:2]
	s_and_saveexec_b32 s0, vcc_lo
	s_cbranch_execz .LBB0_2
; %bb.1:
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	v_bfe_u32 v11, v0, 5, 1
	v_and_b32_e32 v7, 63, v0
	v_lshlrev_b32_e32 v5, 3, v11
	s_waitcnt lgkmcnt(0)
	v_mad_u64_u32 v[3:4], s0, 0x54, v1, s[0:1]
	v_mad_u32_u24 v4, 0x54, v2, v4
	v_add_co_u32 v5, vcc_lo, v3, v5
	v_lshlrev_b64 v[1:2], 9, v[1:2]
	v_add_co_ci_u32_e32 v6, vcc_lo, 0, v4, vcc_lo
	v_add_co_u32 v7, vcc_lo, v3, v7
	v_add_co_ci_u32_e32 v8, vcc_lo, 0, v4, vcc_lo
	v_add_co_u32 v1, vcc_lo, s2, v1
	s_clause 0x2
	global_load_dwordx2 v[9:10], v[5:6], off
	global_load_ubyte v12, v[7:8], off offset:16
	global_load_dword v13, v[3:4], off offset:80
	v_lshrrev_b32_e32 v3, 1, v0
	v_lshlrev_b32_e32 v4, 8, v11
	v_add_co_ci_u32_e32 v2, vcc_lo, s3, v2, vcc_lo
	v_and_b32_e32 v0, 31, v0
	v_and_b32_e32 v3, 8, v3
	v_add_co_u32 v1, vcc_lo, v1, v4
	v_add_co_ci_u32_e32 v2, vcc_lo, 0, v2, vcc_lo
	v_lshlrev_b32_e32 v0, 1, v0
	v_add_co_u32 v0, vcc_lo, v1, v0
	v_add_co_ci_u32_e32 v1, vcc_lo, 0, v2, vcc_lo
	s_waitcnt vmcnt(2)
	v_lshrrev_b32_e32 v4, v3, v9
	v_lshrrev_b32_e32 v5, v3, v10
	v_bfe_u32 v6, v9, v3, 4
	v_bfe_u32 v3, v10, v3, 4
	s_waitcnt vmcnt(1)
	v_and_b32_e32 v7, 3, v12
	v_bfe_u32 v11, v4, 4, 4
	v_bfe_u32 v8, v12, 2, 2
	v_bfe_u32 v9, v12, 4, 2
	v_lshrrev_b32_e32 v10, 6, v12
	v_bfe_u32 v12, v4, 16, 4
	v_bfe_u32 v4, v4, 20, 4
	v_bfe_u32 v14, v5, 4, 4
	v_bfe_u32 v15, v5, 16, 4
	v_bfe_u32 v5, v5, 20, 4
	v_cvt_f32_ubyte0_e32 v6, v6
	v_cvt_f32_ubyte0_e32 v11, v11
	v_cvt_f32_ubyte0_e32 v12, v12
	v_cvt_f32_ubyte0_e32 v4, v4
	v_cvt_f32_ubyte0_e32 v3, v3
	v_cvt_f32_ubyte0_e32 v14, v14
	v_cvt_f32_ubyte0_e32 v15, v15
	v_cvt_f32_ubyte0_e32 v5, v5
	v_cvt_f32_ubyte0_e32 v7, v7
	s_waitcnt vmcnt(0)
	v_fma_mix_f32 v6, v13, v6, neg(0) op_sel_hi:[1,0,0]
	v_fma_mix_f32 v11, v13, v11, neg(0) op_sel:[1,0,0] op_sel_hi:[1,0,0]
	v_cvt_f32_ubyte0_e32 v8, v8
	v_fma_mix_f32 v12, v13, v12, neg(0) op_sel_hi:[1,0,0]
	v_fma_mix_f32 v4, v13, v4, neg(0) op_sel:[1,0,0] op_sel_hi:[1,0,0]
	v_cvt_f32_ubyte0_e32 v9, v9
	v_fma_mix_f32 v3, v13, v3, neg(0) op_sel_hi:[1,0,0]
	v_fma_mix_f32 v14, v13, v14, neg(0) op_sel:[1,0,0] op_sel_hi:[1,0,0]
	v_cvt_f32_ubyte0_e32 v10, v10
	v_fma_mix_f32 v15, v13, v15, neg(0) op_sel_hi:[1,0,0]
	v_fma_mix_f32 v5, v13, v5, neg(0) op_sel:[1,0,0] op_sel_hi:[1,0,0]
	v_fma_mixlo_f16 v2, v6, v7, -v11
	v_fma_mixlo_f16 v4, v12, v8, -v4
	v_fma_mixlo_f16 v3, v3, v9, -v14
	v_fma_mixlo_f16 v5, v15, v10, -v5
	global_store_short v[0:1], v2, off
	global_store_short v[0:1], v4, off offset:64
	global_store_short v[0:1], v3, off offset:128
	global_store_short v[0:1], v5, off offset:192
.LBB0_2:
	s_endpgm
.Lfunc_end0:
	.size	_Z9fisa_q2_KPKvP6__halfx, .Lfunc_end0-_Z9fisa_q2_KPKvP6__halfx
	.cfi_endproc
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel _Z9fisa_q2_KPKvP6__halfx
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
		.amdhsa_next_free_vgpr 16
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
	.set .L_Z9fisa_q2_KPKvP6__halfx.num_vgpr, 16
	.set .L_Z9fisa_q2_KPKvP6__halfx.num_agpr, 0
	.set .L_Z9fisa_q2_KPKvP6__halfx.numbered_sgpr, 8
	.set .L_Z9fisa_q2_KPKvP6__halfx.num_named_barrier, 0
	.set .L_Z9fisa_q2_KPKvP6__halfx.private_seg_size, 0
	.set .L_Z9fisa_q2_KPKvP6__halfx.uses_vcc, 1
	.set .L_Z9fisa_q2_KPKvP6__halfx.uses_flat_scratch, 0
	.set .L_Z9fisa_q2_KPKvP6__halfx.has_dyn_sized_stack, 0
	.set .L_Z9fisa_q2_KPKvP6__halfx.has_recursion, 0
	.set .L_Z9fisa_q2_KPKvP6__halfx.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 512
; TotalNumSgprs: 10
; NumVgprs: 16
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 1
; NumSGPRsForWavesPerEU: 10
; NumVGPRsForWavesPerEU: 16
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
	.protected	_Z9fisa_q3_KPKvP6__halfx ; -- Begin function _Z9fisa_q3_KPKvP6__halfx
	.globl	_Z9fisa_q3_KPKvP6__halfx
	.p2align	8
	.type	_Z9fisa_q3_KPKvP6__halfx,@function
_Z9fisa_q3_KPKvP6__halfx:               ; @_Z9fisa_q3_KPKvP6__halfx
	.cfi_startproc
; %bb.0:
	.cfi_escape 0x0f, 0x04, 0x30, 0x36, 0xe9, 0x02 ; CFA is 0 in private_wave aspace
	.cfi_undefined 16
	s_load_dwordx2 s[0:1], s[4:5], 0x10
	v_lshrrev_b32_e32 v1, 6, v0
	s_mov_b32 s7, 0
	s_lshl_b64 s[2:3], s[6:7], 2
	v_add_co_u32 v1, s2, s2, v1
	v_add_co_ci_u32_e64 v2, s2, s3, 0, s2
	s_waitcnt lgkmcnt(0)
	v_cmp_gt_i64_e32 vcc_lo, s[0:1], v[1:2]
	s_and_saveexec_b32 s0, vcc_lo
	s_cbranch_execz .LBB1_2
; %bb.1:
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	v_bfe_u32 v11, v0, 3, 2
	v_bfe_u32 v12, v0, 5, 1
	v_lshlrev_b32_e32 v5, 2, v0
	v_bfe_u32 v6, v0, 2, 1
	v_and_b32_e32 v0, 32, v0
	v_lshlrev_b32_e32 v13, 1, v11
	v_and_b32_e32 v5, 12, v5
	v_lshl_or_b32 v14, v12, 3, v13
	v_lshl_or_b32 v15, v6, 4, v5
	v_or_b32_e32 v5, v13, v6
	v_and_b32_e32 v7, 12, v14
	v_or_b32_e32 v8, v6, v14
	s_waitcnt lgkmcnt(0)
	v_mad_u64_u32 v[3:4], s0, 0x6e, v1, s[0:1]
	v_sub_co_u32 v7, s0, v8, v7
	v_sub_co_ci_u32_e64 v8, s0, 0, 0, s0
	v_mad_u32_u24 v4, 0x6e, v2, v4
	v_add_co_u32 v5, vcc_lo, v3, v5
	v_add_co_ci_u32_e32 v6, vcc_lo, 0, v4, vcc_lo
	v_add_co_u32 v7, vcc_lo, v3, v7
	v_add_co_ci_u32_e32 v8, vcc_lo, v4, v8, vcc_lo
	v_add_co_u32 v0, vcc_lo, v3, v0
	v_add_co_ci_u32_e32 v9, vcc_lo, 0, v4, vcc_lo
	global_load_ubyte v16, v[7:8], off offset:104
	v_add_co_u32 v7, vcc_lo, v0, v15
	v_add_co_ci_u32_e32 v8, vcc_lo, 0, v9, vcc_lo
	v_add_co_u32 v9, vcc_lo, v3, v15
	v_add_co_ci_u32_e32 v10, vcc_lo, 0, v4, vcc_lo
	s_clause 0x3
	global_load_ubyte v17, v[5:6], off offset:96
	global_load_dword v18, v[7:8], off offset:32
	global_load_dword v19, v[9:10], off
	global_load_ushort v20, v[3:4], off offset:108
	v_lshlrev_b32_e32 v4, 2, v12
	v_lshrrev_b32_e32 v3, 1, v14
	v_lshlrev_b64 v[0:1], 9, v[1:2]
	v_lshlrev_b32_e32 v2, 8, v12
	v_lshlrev_b32_e32 v5, 6, v11
	v_or_b32_e32 v6, v4, v11
	v_and_b32_e32 v3, 6, v3
	v_or_b32_e32 v7, 8, v13
	v_or_b32_e32 v8, 16, v13
	v_or_b32_e32 v9, 24, v13
	v_lshlrev_b32_e64 v6, v6, 1
	v_lshlrev_b32_e32 v10, 1, v15
	s_waitcnt vmcnt(4)
	v_lshrrev_b32_e32 v3, v3, v16
	v_lshlrev_b32_e32 v3, 4, v3
	s_waitcnt vmcnt(3)
	v_bfe_u32 v4, v17, v4, 4
	s_waitcnt vmcnt(2)
	v_lshrrev_b32_e32 v11, v13, v18
	s_waitcnt vmcnt(1)
	v_and_b32_e32 v12, v19, v6
	v_lshrrev_b32_e32 v13, 8, v19
	v_and_b32_sdwa v15, v19, v6 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_3 src1_sel:DWORD
	v_and_b32_sdwa v14, v19, v6 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:WORD_1 src1_sel:DWORD
	v_and_or_b32 v3, v3, 48, v4
	v_cmp_eq_u32_e32 vcc_lo, 0, v12
	v_and_b32_e32 v4, v13, v6
	v_lshrrev_b32_e32 v7, v7, v18
	v_lshrrev_b32_e32 v9, v9, v18
	v_subrev_nc_u32_e32 v3, 32, v3
	v_cndmask_b32_e64 v6, 0, -4, vcc_lo
	v_cmp_eq_u32_e32 vcc_lo, 0, v15
	v_lshrrev_b32_e32 v8, v8, v18
	v_cvt_f32_i32_e32 v3, v3
	v_and_or_b32 v6, v11, 3, v6
	v_cndmask_b32_e64 v12, 0, -4, vcc_lo
	v_cmp_eq_u32_e32 vcc_lo, 0, v4
	s_waitcnt vmcnt(0)
	v_fma_mix_f32 v3, v20, v3, neg(0) op_sel_hi:[1,0,0]
	v_cvt_f32_i32_e32 v6, v6
	v_and_or_b32 v9, v9, 3, v12
	v_cndmask_b32_e64 v4, 0, -4, vcc_lo
	v_cmp_eq_u32_e32 vcc_lo, 0, v14
	v_and_or_b32 v4, v7, 3, v4
	v_cndmask_b32_e64 v13, 0, -4, vcc_lo
	v_add_co_u32 v0, vcc_lo, s2, v0
	v_add_co_ci_u32_e32 v1, vcc_lo, s3, v1, vcc_lo
	v_cvt_f32_i32_e32 v4, v4
	v_and_or_b32 v7, v8, 3, v13
	v_cvt_f32_i32_e32 v8, v9
	v_add_co_u32 v0, vcc_lo, v0, v2
	v_fma_mixlo_f16 v4, v3, v4, 0
	v_cvt_f32_i32_e32 v7, v7
	v_fma_mixlo_f16 v8, v3, v8, 0
	v_add_co_ci_u32_e32 v1, vcc_lo, 0, v1, vcc_lo
	v_fma_mixlo_f16 v2, v3, v6, 0
	v_lshlrev_b32_e32 v4, 16, v4
	v_add_co_u32 v5, vcc_lo, v0, v5
	v_fma_mixlo_f16 v3, v3, v7, 0
	v_lshlrev_b32_e32 v6, 16, v8
	v_add_co_ci_u32_e32 v7, vcc_lo, 0, v1, vcc_lo
	v_or_b32_sdwa v0, v4, v2 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:WORD_0
	v_add_co_u32 v2, vcc_lo, v5, v10
	v_or_b32_sdwa v1, v6, v3 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:WORD_0
	v_add_co_ci_u32_e32 v3, vcc_lo, 0, v7, vcc_lo
	global_store_dwordx2 v[2:3], v[0:1], off
.LBB1_2:
	s_endpgm
.Lfunc_end1:
	.size	_Z9fisa_q3_KPKvP6__halfx, .Lfunc_end1-_Z9fisa_q3_KPKvP6__halfx
	.cfi_endproc
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel _Z9fisa_q3_KPKvP6__halfx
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
		.amdhsa_next_free_vgpr 21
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
	.set .L_Z9fisa_q3_KPKvP6__halfx.num_vgpr, 21
	.set .L_Z9fisa_q3_KPKvP6__halfx.num_agpr, 0
	.set .L_Z9fisa_q3_KPKvP6__halfx.numbered_sgpr, 8
	.set .L_Z9fisa_q3_KPKvP6__halfx.num_named_barrier, 0
	.set .L_Z9fisa_q3_KPKvP6__halfx.private_seg_size, 0
	.set .L_Z9fisa_q3_KPKvP6__halfx.uses_vcc, 1
	.set .L_Z9fisa_q3_KPKvP6__halfx.uses_flat_scratch, 0
	.set .L_Z9fisa_q3_KPKvP6__halfx.has_dyn_sized_stack, 0
	.set .L_Z9fisa_q3_KPKvP6__halfx.has_recursion, 0
	.set .L_Z9fisa_q3_KPKvP6__halfx.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 652
; TotalNumSgprs: 10
; NumVgprs: 21
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 2
; NumSGPRsForWavesPerEU: 10
; NumVGPRsForWavesPerEU: 21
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
	.protected	_Z9fisa_q4_KPKvP6__halfx ; -- Begin function _Z9fisa_q4_KPKvP6__halfx
	.globl	_Z9fisa_q4_KPKvP6__halfx
	.p2align	8
	.type	_Z9fisa_q4_KPKvP6__halfx,@function
_Z9fisa_q4_KPKvP6__halfx:               ; @_Z9fisa_q4_KPKvP6__halfx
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
	.size	_Z9fisa_q4_KPKvP6__halfx, .Lfunc_end2-_Z9fisa_q4_KPKvP6__halfx
	.cfi_endproc
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel _Z9fisa_q4_KPKvP6__halfx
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
	.text
                                        ; -- End function
	.set .L_Z9fisa_q4_KPKvP6__halfx.num_vgpr, 25
	.set .L_Z9fisa_q4_KPKvP6__halfx.num_agpr, 0
	.set .L_Z9fisa_q4_KPKvP6__halfx.numbered_sgpr, 8
	.set .L_Z9fisa_q4_KPKvP6__halfx.num_named_barrier, 0
	.set .L_Z9fisa_q4_KPKvP6__halfx.private_seg_size, 0
	.set .L_Z9fisa_q4_KPKvP6__halfx.uses_vcc, 1
	.set .L_Z9fisa_q4_KPKvP6__halfx.uses_flat_scratch, 0
	.set .L_Z9fisa_q4_KPKvP6__halfx.has_dyn_sized_stack, 0
	.set .L_Z9fisa_q4_KPKvP6__halfx.has_recursion, 0
	.set .L_Z9fisa_q4_KPKvP6__halfx.has_indirect_call, 0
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
	.text
	.protected	_Z9fisa_q5_KPKvP6__halfx ; -- Begin function _Z9fisa_q5_KPKvP6__halfx
	.globl	_Z9fisa_q5_KPKvP6__halfx
	.p2align	8
	.type	_Z9fisa_q5_KPKvP6__halfx,@function
_Z9fisa_q5_KPKvP6__halfx:               ; @_Z9fisa_q5_KPKvP6__halfx
	.cfi_startproc
; %bb.0:
	.cfi_escape 0x0f, 0x04, 0x30, 0x36, 0xe9, 0x02 ; CFA is 0 in private_wave aspace
	.cfi_undefined 16
	s_load_dwordx2 s[0:1], s[4:5], 0x10
	v_lshrrev_b32_e32 v1, 6, v0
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
	v_bfe_u32 v11, v0, 4, 2
	v_lshlrev_b32_e32 v9, 1, v0
	v_lshlrev_b32_e32 v10, 5, v11
	v_and_b32_e32 v12, 30, v9
	s_waitcnt lgkmcnt(0)
	v_mad_u64_u32 v[7:8], s0, 0xb0, v1, s[0:1]
	v_mad_u32_u24 v8, 0xb0, v2, v8
	v_add_co_u32 v9, vcc_lo, v7, v10
	v_lshlrev_b64 v[1:2], 9, v[1:2]
	global_load_dwordx4 v[3:6], v[7:8], off
	v_add_co_ci_u32_e32 v10, vcc_lo, 0, v8, vcc_lo
	v_add_co_u32 v9, vcc_lo, v9, v12
	v_add_co_ci_u32_e32 v10, vcc_lo, 0, v10, vcc_lo
	v_add_co_u32 v7, vcc_lo, v7, v12
	v_add_co_ci_u32_e32 v8, vcc_lo, 0, v8, vcc_lo
	s_clause 0x1
	global_load_ushort v13, v[9:10], off offset:48
	global_load_ushort v14, v[7:8], off offset:16
	v_and_b32_e32 v7, 16, v0
	v_lshlrev_b32_e32 v8, 1, v11
	v_and_b32_e32 v0, 63, v0
	v_lshlrev_b32_e32 v10, 7, v11
	v_lshlrev_b32_e32 v12, 1, v12
	v_or_b32_e32 v9, 8, v7
	v_or_b32_e32 v11, 8, v8
	v_or_b32_e32 v15, 1, v8
	v_or_b32_e32 v16, 9, v8
	v_cmp_lt_u32_e32 vcc_lo, 31, v0
	s_waitcnt vmcnt(2)
	v_lshrrev_b32_e32 v17, v7, v4
	v_lshrrev_b32_e32 v18, v7, v5
	v_lshrrev_b32_e32 v20, v9, v4
	v_lshrrev_b32_e32 v21, v9, v5
	v_lshrrev_b32_e32 v19, v7, v6
	v_lshrrev_b32_e32 v6, v9, v6
	v_bfe_u32 v22, v4, v7, 6
	v_bfe_u32 v7, v5, v7, 6
	v_bfe_u32 v4, v4, v9, 6
	v_bfe_u32 v5, v5, v9, 6
	v_lshrrev_b32_e32 v9, 2, v17
	v_lshrrev_b32_e32 v18, 2, v18
	v_lshrrev_b32_e32 v20, 2, v20
	v_lshrrev_b32_e32 v21, 2, v21
	v_lshrrev_b32_e32 v17, 4, v19
	v_and_b32_e32 v9, 48, v9
	v_and_b32_e32 v18, 48, v18
	v_lshrrev_b32_e32 v23, 4, v6
	v_and_b32_e32 v20, 48, v20
	v_and_b32_e32 v21, 48, v21
	s_waitcnt vmcnt(0)
	v_lshrrev_b32_e32 v8, v8, v14
	v_lshrrev_b32_e32 v11, v11, v14
	v_lshrrev_b32_e32 v15, v15, v14
	v_lshrrev_b32_e32 v14, v16, v14
	v_and_or_b32 v9, v19, 15, v9
	v_and_or_b32 v16, v17, 15, v18
	v_and_or_b32 v6, v6, 15, v20
	v_and_or_b32 v17, v23, 15, v21
	v_bfe_u32 v25, v13, 8, 4
	v_lshlrev_b32_e32 v0, 4, v8
	v_lshlrev_b32_e32 v8, 4, v11
	v_cndmask_b32_e32 v9, v22, v9, vcc_lo
	v_cndmask_b32_e32 v7, v7, v16, vcc_lo
	v_and_b32_e32 v24, 15, v13
	v_bfe_u32 v26, v13, 4, 4
	v_lshrrev_b32_e32 v13, 12, v13
	v_lshlrev_b32_e32 v11, 4, v15
	v_lshlrev_b32_e32 v14, 4, v14
	v_cndmask_b32_e32 v4, v4, v6, vcc_lo
	v_cndmask_b32_e32 v5, v5, v17, vcc_lo
	v_and_or_b32 v6, v8, 16, v25
	v_cvt_f32_ubyte0_e32 v9, v9
	v_cvt_f32_ubyte0_e32 v7, v7
	v_and_or_b32 v8, v11, 16, v26
	v_and_or_b32 v11, v14, 16, v13
	v_cvt_f32_ubyte0_e32 v4, v4
	v_cvt_f32_ubyte0_e32 v5, v5
	v_and_or_b32 v0, v0, 16, v24
	v_cvt_f32_ubyte0_e32 v6, v6
	v_fma_mix_f32 v9, v3, v9, neg(0) op_sel_hi:[1,0,0]
	v_fma_mix_f32 v7, v3, v7, neg(0) op_sel:[1,0,0] op_sel_hi:[1,0,0]
	v_cvt_f32_ubyte0_e32 v11, v11
	v_fma_mix_f32 v4, v3, v4, neg(0) op_sel_hi:[1,0,0]
	v_fma_mix_f32 v3, v3, v5, neg(0) op_sel:[1,0,0] op_sel_hi:[1,0,0]
	v_add_co_u32 v1, vcc_lo, s2, v1
	v_add_co_ci_u32_e32 v2, vcc_lo, s3, v2, vcc_lo
	v_cvt_f32_ubyte0_e32 v0, v0
	v_cvt_f32_ubyte0_e32 v5, v8
	v_fma_mixlo_f16 v6, v9, v6, -v7
	v_fma_mixlo_f16 v8, v4, v11, -v3
	v_add_co_u32 v1, vcc_lo, v1, v10
	v_add_co_ci_u32_e32 v2, vcc_lo, 0, v2, vcc_lo
	v_fma_mixlo_f16 v7, v9, v0, -v7
	v_fma_mixlo_f16 v3, v4, v5, -v3
	v_lshlrev_b32_e32 v4, 16, v6
	v_lshlrev_b32_e32 v5, 16, v8
	v_add_co_u32 v0, vcc_lo, v1, v12
	v_add_co_ci_u32_e32 v1, vcc_lo, 0, v2, vcc_lo
	v_or_b32_sdwa v2, v4, v7 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:WORD_0
	v_or_b32_sdwa v3, v5, v3 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:WORD_0
	global_store_dword v[0:1], v2, off
	global_store_dword v[0:1], v3, off offset:64
.LBB3_2:
	s_endpgm
.Lfunc_end3:
	.size	_Z9fisa_q5_KPKvP6__halfx, .Lfunc_end3-_Z9fisa_q5_KPKvP6__halfx
	.cfi_endproc
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel _Z9fisa_q5_KPKvP6__halfx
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
		.amdhsa_next_free_vgpr 27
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
	.set .L_Z9fisa_q5_KPKvP6__halfx.num_vgpr, 27
	.set .L_Z9fisa_q5_KPKvP6__halfx.num_agpr, 0
	.set .L_Z9fisa_q5_KPKvP6__halfx.numbered_sgpr, 8
	.set .L_Z9fisa_q5_KPKvP6__halfx.num_named_barrier, 0
	.set .L_Z9fisa_q5_KPKvP6__halfx.private_seg_size, 0
	.set .L_Z9fisa_q5_KPKvP6__halfx.uses_vcc, 1
	.set .L_Z9fisa_q5_KPKvP6__halfx.uses_flat_scratch, 0
	.set .L_Z9fisa_q5_KPKvP6__halfx.has_dyn_sized_stack, 0
	.set .L_Z9fisa_q5_KPKvP6__halfx.has_recursion, 0
	.set .L_Z9fisa_q5_KPKvP6__halfx.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 640
; TotalNumSgprs: 10
; NumVgprs: 27
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 3
; NumSGPRsForWavesPerEU: 10
; NumVGPRsForWavesPerEU: 27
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
	.protected	_Z9fisa_q6_KPKvP6__halfx ; -- Begin function _Z9fisa_q6_KPKvP6__halfx
	.globl	_Z9fisa_q6_KPKvP6__halfx
	.p2align	8
	.type	_Z9fisa_q6_KPKvP6__halfx,@function
_Z9fisa_q6_KPKvP6__halfx:               ; @_Z9fisa_q6_KPKvP6__halfx
	.cfi_startproc
; %bb.0:
	.cfi_escape 0x0f, 0x04, 0x30, 0x36, 0xe9, 0x02 ; CFA is 0 in private_wave aspace
	.cfi_undefined 16
	s_load_dwordx2 s[0:1], s[4:5], 0x10
	v_lshrrev_b32_e32 v1, 6, v0
	s_mov_b32 s7, 0
	s_lshl_b64 s[2:3], s[6:7], 2
	v_add_co_u32 v1, s2, s2, v1
	v_add_co_ci_u32_e64 v2, s2, s3, 0, s2
	s_waitcnt lgkmcnt(0)
	v_cmp_gt_i64_e32 vcc_lo, s[0:1], v[1:2]
	s_and_saveexec_b32 s0, vcc_lo
	s_cbranch_execz .LBB4_2
; %bb.1:
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	v_bfe_u32 v9, v0, 5, 1
	v_and_b32_e32 v10, 31, v0
	v_and_b32_e32 v7, 63, v0
	v_bfe_u32 v0, v0, 4, 1
	v_lshl_or_b32 v5, v9, 6, v10
	v_lshl_or_b32 v0, v9, 3, v0
	s_waitcnt lgkmcnt(0)
	v_mad_u64_u32 v[3:4], s0, 0xd2, v1, s[0:1]
	v_mad_u32_u24 v4, 0xd2, v2, v4
	v_add_co_u32 v5, vcc_lo, v3, v5
	v_add_co_ci_u32_e32 v6, vcc_lo, 0, v4, vcc_lo
	v_add_co_u32 v7, vcc_lo, v3, v7
	v_add_co_ci_u32_e32 v8, vcc_lo, 0, v4, vcc_lo
	s_clause 0x1
	global_load_ubyte v11, v[5:6], off
	global_load_ubyte v12, v[7:8], off offset:128
	v_add_co_u32 v7, vcc_lo, v3, v0
	v_add_co_ci_u32_e32 v8, vcc_lo, 0, v4, vcc_lo
	v_lshlrev_b64 v[0:1], 9, v[1:2]
	s_clause 0x2
	global_load_sbyte v13, v[7:8], off offset:192
	global_load_ushort v14, v[3:4], off offset:208
	global_load_ubyte v15, v[5:6], off offset:32
	v_lshlrev_b32_e32 v2, 8, v9
	v_lshlrev_b32_e32 v5, 1, v10
	v_add_co_u32 v0, vcc_lo, s2, v0
	v_add_co_ci_u32_e32 v1, vcc_lo, s3, v1, vcc_lo
	v_add_co_u32 v0, vcc_lo, v0, v2
	v_add_co_ci_u32_e32 v1, vcc_lo, 0, v1, vcc_lo
	v_add_co_u32 v0, vcc_lo, v0, v5
	v_add_co_ci_u32_e32 v1, vcc_lo, 0, v1, vcc_lo
	s_waitcnt vmcnt(4)
	v_and_b32_e32 v3, 15, v11
	s_waitcnt vmcnt(3)
	v_lshlrev_b32_e32 v4, 4, v12
	v_and_or_b32 v3, v4, 48, v3
	s_waitcnt vmcnt(2)
	v_cvt_f32_i32_e32 v4, v13
	v_subrev_nc_u32_e32 v3, 32, v3
	s_waitcnt vmcnt(1)
	v_fma_mix_f32 v2, v14, v4, neg(0) op_sel_hi:[1,0,0]
	v_lshlrev_b32_e32 v4, 2, v12
	v_cvt_f32_i32_e32 v3, v3
	v_fma_mixlo_f16 v2, v2, v3, 0
	s_waitcnt vmcnt(0)
	v_and_b32_e32 v3, 15, v15
	global_store_short v[0:1], v2, off
	global_load_sbyte v2, v[7:8], off offset:194
	v_and_or_b32 v3, v4, 48, v3
	v_lshrrev_b32_e32 v4, 2, v12
	v_subrev_nc_u32_e32 v3, 32, v3
	v_cvt_f32_i32_e32 v3, v3
	s_waitcnt vmcnt(0)
	v_cvt_f32_i32_e32 v2, v2
	v_fma_mix_f32 v2, v14, v2, neg(0) op_sel_hi:[1,0,0]
	v_fma_mixlo_f16 v2, v2, v3, 0
	v_lshrrev_b32_e32 v3, 4, v11
	global_store_short v[0:1], v2, off offset:64
	global_load_sbyte v2, v[7:8], off offset:196
	v_and_or_b32 v3, v12, 48, v3
	v_subrev_nc_u32_e32 v3, 32, v3
	v_cvt_f32_i32_e32 v3, v3
	s_waitcnt vmcnt(0)
	v_cvt_f32_i32_e32 v2, v2
	v_fma_mix_f32 v2, v14, v2, neg(0) op_sel_hi:[1,0,0]
	v_fma_mixlo_f16 v2, v2, v3, 0
	v_lshrrev_b32_e32 v3, 4, v15
	global_store_short v[0:1], v2, off offset:128
	global_load_sbyte v2, v[7:8], off offset:198
	v_and_or_b32 v3, v4, 48, v3
	v_subrev_nc_u32_e32 v3, 32, v3
	v_cvt_f32_i32_e32 v3, v3
	s_waitcnt vmcnt(0)
	v_cvt_f32_i32_e32 v2, v2
	v_fma_mix_f32 v2, v14, v2, neg(0) op_sel_hi:[1,0,0]
	v_fma_mixlo_f16 v2, v2, v3, 0
	global_store_short v[0:1], v2, off offset:192
.LBB4_2:
	s_endpgm
.Lfunc_end4:
	.size	_Z9fisa_q6_KPKvP6__halfx, .Lfunc_end4-_Z9fisa_q6_KPKvP6__halfx
	.cfi_endproc
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel _Z9fisa_q6_KPKvP6__halfx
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
		.amdhsa_next_free_vgpr 16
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
	.set .L_Z9fisa_q6_KPKvP6__halfx.num_vgpr, 16
	.set .L_Z9fisa_q6_KPKvP6__halfx.num_agpr, 0
	.set .L_Z9fisa_q6_KPKvP6__halfx.numbered_sgpr, 8
	.set .L_Z9fisa_q6_KPKvP6__halfx.num_named_barrier, 0
	.set .L_Z9fisa_q6_KPKvP6__halfx.private_seg_size, 0
	.set .L_Z9fisa_q6_KPKvP6__halfx.uses_vcc, 1
	.set .L_Z9fisa_q6_KPKvP6__halfx.uses_flat_scratch, 0
	.set .L_Z9fisa_q6_KPKvP6__halfx.has_dyn_sized_stack, 0
	.set .L_Z9fisa_q6_KPKvP6__halfx.has_recursion, 0
	.set .L_Z9fisa_q6_KPKvP6__halfx.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 532
; TotalNumSgprs: 10
; NumVgprs: 16
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 1
; NumSGPRsForWavesPerEU: 10
; NumVGPRsForWavesPerEU: 16
; Occupancy: 20
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 6
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
	.section	.text._Z8isa_q2_KI6__halfEvPKvPT_,"axG",@progbits,_Z8isa_q2_KI6__halfEvPKvPT_,comdat
	.protected	_Z8isa_q2_KI6__halfEvPKvPT_ ; -- Begin function _Z8isa_q2_KI6__halfEvPKvPT_
	.globl	_Z8isa_q2_KI6__halfEvPKvPT_
	.p2align	8
	.type	_Z8isa_q2_KI6__halfEvPKvPT_,@function
_Z8isa_q2_KI6__halfEvPKvPT_:            ; @_Z8isa_q2_KI6__halfEvPKvPT_
	.cfi_startproc
; %bb.0:
	.cfi_escape 0x0f, 0x04, 0x30, 0x36, 0xe9, 0x02 ; CFA is 0 in private_wave aspace
	.cfi_undefined 16
	v_and_b32_e32 v1, 0x3e0, v0
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	v_lshrrev_b32_e32 v5, 5, v0
	s_mov_b32 s5, 0
	s_mul_hi_u32 s7, s6, 0x54
	v_sub_co_u32 v1, s4, v0, v1
	v_sub_co_ci_u32_e64 v2, s4, 0, 0, s4
	s_lshl_b32 s4, s6, 8
	v_lshrrev_b16 v3, 12, v1
	s_lshl_b64 s[4:5], s[4:5], 1
	v_lshlrev_b32_e32 v4, 3, v5
	s_mulk_i32 s6, 0x54
	v_lshlrev_b32_e32 v5, 8, v5
	v_add_nc_u16 v3, v1, v3
	v_ashrrev_i16 v3, 4, v3
	s_waitcnt lgkmcnt(0)
	s_add_u32 s2, s2, s4
	s_addc_u32 s3, s3, s5
	s_add_u32 s0, s0, s6
	s_addc_u32 s1, s1, s7
	v_bfe_i32 v3, v3, 0, 16
	v_add_co_u32 v4, s4, s0, v4
	v_add_co_ci_u32_e64 v6, s4, s1, 0, s4
	v_ashrrev_i32_e32 v7, 31, v3
	v_add_co_u32 v3, vcc_lo, v4, v3
	v_add_co_ci_u32_e32 v4, vcc_lo, v6, v7, vcc_lo
	s_clause 0x1
	global_load_ubyte v6, v[3:4], off
	global_load_ubyte v7, v0, s[0:1] offset:16
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_load_dword s0, s[0:1], 0x50
	v_lshlrev_b64 v[0:1], 1, v[1:2]
	s_mov_b32 null, 0
	v_add_co_u32 v5, s1, s2, v5
	v_add_co_ci_u32_e64 v9, s1, s3, 0, s1
	v_add_co_u32 v0, vcc_lo, v5, v0
	v_add_co_ci_u32_e32 v1, vcc_lo, v9, v1, vcc_lo
	s_waitcnt vmcnt(1)
	v_and_b32_e32 v8, 15, v6
	v_lshrrev_b32_e32 v6, 4, v6
	s_waitcnt vmcnt(0)
	v_and_b32_e32 v2, 3, v7
	v_cvt_f32_ubyte0_e32 v8, v8
	v_cvt_f32_ubyte0_e32 v6, v6
	v_cvt_f32_ubyte0_e32 v2, v2
	s_waitcnt lgkmcnt(0)
	v_fma_mix_f32 v8, s0, v8, neg(0) op_sel_hi:[1,0,0]
	v_fma_mix_f32 v6, s0, v6, neg(0) op_sel:[1,0,0] op_sel_hi:[1,0,0]
	v_fma_mixlo_f16 v2, v8, v2, -v6
	v_bfe_u32 v6, v7, 2, 2
	global_store_short v[0:1], v2, off
	global_load_ubyte v2, v[3:4], off offset:2
	v_cvt_f32_ubyte0_e32 v6, v6
	s_waitcnt vmcnt(0)
	v_and_b32_e32 v5, 15, v2
	v_lshrrev_b32_e32 v2, 4, v2
	v_cvt_f32_ubyte0_e32 v5, v5
	v_cvt_f32_ubyte0_e32 v2, v2
	v_fma_mix_f32 v5, s0, v5, neg(0) op_sel_hi:[1,0,0]
	v_fma_mix_f32 v2, s0, v2, neg(0) op_sel:[1,0,0] op_sel_hi:[1,0,0]
	v_fma_mixlo_f16 v2, v5, v6, -v2
	v_bfe_u32 v6, v7, 4, 2
	global_store_short v[0:1], v2, off offset:64
	global_load_ubyte v2, v[3:4], off offset:4
	v_cvt_f32_ubyte0_e32 v6, v6
	s_waitcnt vmcnt(0)
	v_and_b32_e32 v5, 15, v2
	v_lshrrev_b32_e32 v2, 4, v2
	v_cvt_f32_ubyte0_e32 v5, v5
	v_cvt_f32_ubyte0_e32 v2, v2
	v_fma_mix_f32 v5, s0, v5, neg(0) op_sel_hi:[1,0,0]
	v_fma_mix_f32 v2, s0, v2, neg(0) op_sel:[1,0,0] op_sel_hi:[1,0,0]
	v_fma_mixlo_f16 v2, v5, v6, -v2
	global_store_short v[0:1], v2, off offset:128
	global_load_ubyte v2, v[3:4], off offset:6
	v_lshrrev_b32_e32 v4, 6, v7
	v_cvt_f32_ubyte0_e32 v4, v4
	s_waitcnt vmcnt(0)
	v_and_b32_e32 v3, 15, v2
	v_lshrrev_b32_e32 v2, 4, v2
	v_cvt_f32_ubyte0_e32 v3, v3
	v_cvt_f32_ubyte0_e32 v2, v2
	v_fma_mix_f32 v3, s0, v3, neg(0) op_sel_hi:[1,0,0]
	v_fma_mix_f32 v2, s0, v2, neg(0) op_sel:[1,0,0] op_sel_hi:[1,0,0]
	v_fma_mixlo_f16 v2, v3, v4, -v2
	global_store_short v[0:1], v2, off offset:192
	s_endpgm
.Lfunc_end5:
	.size	_Z8isa_q2_KI6__halfEvPKvPT_, .Lfunc_end5-_Z8isa_q2_KI6__halfEvPKvPT_
	.cfi_endproc
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel _Z8isa_q2_KI6__halfEvPKvPT_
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
	.section	.text._Z8isa_q2_KI6__halfEvPKvPT_,"axG",@progbits,_Z8isa_q2_KI6__halfEvPKvPT_,comdat
                                        ; -- End function
	.set .L_Z8isa_q2_KI6__halfEvPKvPT_.num_vgpr, 10
	.set .L_Z8isa_q2_KI6__halfEvPKvPT_.num_agpr, 0
	.set .L_Z8isa_q2_KI6__halfEvPKvPT_.numbered_sgpr, 8
	.set .L_Z8isa_q2_KI6__halfEvPKvPT_.num_named_barrier, 0
	.set .L_Z8isa_q2_KI6__halfEvPKvPT_.private_seg_size, 0
	.set .L_Z8isa_q2_KI6__halfEvPKvPT_.uses_vcc, 1
	.set .L_Z8isa_q2_KI6__halfEvPKvPT_.uses_flat_scratch, 0
	.set .L_Z8isa_q2_KI6__halfEvPKvPT_.has_dyn_sized_stack, 0
	.set .L_Z8isa_q2_KI6__halfEvPKvPT_.has_recursion, 0
	.set .L_Z8isa_q2_KI6__halfEvPKvPT_.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 508
; TotalNumSgprs: 10
; NumVgprs: 10
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 1
; NumSGPRsForWavesPerEU: 10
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
	.section	.text._Z8isa_q3_KI6__halfEvPKvPT_,"axG",@progbits,_Z8isa_q3_KI6__halfEvPKvPT_,comdat
	.protected	_Z8isa_q3_KI6__halfEvPKvPT_ ; -- Begin function _Z8isa_q3_KI6__halfEvPKvPT_
	.globl	_Z8isa_q3_KI6__halfEvPKvPT_
	.p2align	8
	.type	_Z8isa_q3_KI6__halfEvPKvPT_,@function
_Z8isa_q3_KI6__halfEvPKvPT_:            ; @_Z8isa_q3_KI6__halfEvPKvPT_
	.cfi_startproc
; %bb.0:
	.cfi_escape 0x0f, 0x04, 0x30, 0x36, 0xe9, 0x02 ; CFA is 0 in private_wave aspace
	.cfi_undefined 16
	v_lshrrev_b32_e32 v9, 5, v0
	v_lshrrev_b32_e32 v12, 3, v0
	v_lshrrev_b32_e32 v11, 2, v0
	v_bfe_u32 v10, v0, 2, 1
	s_mul_hi_u32 s7, s6, 0x6e
	v_lshlrev_b32_e32 v1, 2, v9
	s_mul_i32 s8, s6, 0x6e
	v_and_b32_e32 v5, 0xf8, v11
                                        ; implicit-def: $vgpr13
	v_sub_co_u32 v3, s0, v12, v1
	v_sub_co_ci_u32_e64 v4, s0, 0, 0, s0
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	v_lshlrev_b64 v[1:2], 1, v[3:4]
	v_add_co_u32 v7, vcc_lo, v1, v5
	v_add_co_ci_u32_e32 v8, vcc_lo, 0, v2, vcc_lo
                                        ; implicit-def: $vgpr2
	v_or_b32_e32 v5, v7, v10
	v_mov_b32_e32 v6, v8
	v_cmp_lt_i64_e32 vcc_lo, 3, v[5:6]
	s_and_saveexec_b32 s4, vcc_lo
	s_xor_b32 s4, exec_lo, s4
	s_cbranch_execz .LBB6_10
; %bb.1:
	v_cmp_lt_u64_e32 vcc_lo, 7, v[7:8]
                                        ; implicit-def: $vgpr13
                                        ; implicit-def: $vgpr2
	s_and_saveexec_b32 s5, vcc_lo
	s_xor_b32 s5, exec_lo, s5
	s_cbranch_execz .LBB6_7
; %bb.2:
	s_waitcnt lgkmcnt(0)
	s_add_u32 s9, s0, s8
	s_addc_u32 s10, s1, s7
	v_add_co_u32 v5, vcc_lo, s9, v5
	v_add_co_ci_u32_e32 v6, vcc_lo, s10, v6, vcc_lo
	v_cmp_lt_u64_e32 vcc_lo, 11, v[7:8]
                                        ; implicit-def: $vgpr2
	global_load_ubyte v13, v[5:6], off offset:88
	s_and_saveexec_b32 s9, vcc_lo
	s_xor_b32 s9, exec_lo, s9
	s_cbranch_execz .LBB6_4
; %bb.3:
	global_load_ubyte v2, v[5:6], off offset:92
                                        ; implicit-def: $vgpr5_vgpr6
	s_waitcnt vmcnt(0)
	v_lshrrev_b16 v2, 2, v2
.LBB6_4:
	s_andn2_saveexec_b32 s9, s9
	s_cbranch_execz .LBB6_6
; %bb.5:
	global_load_ubyte v2, v[5:6], off offset:96
.LBB6_6:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s9
	s_waitcnt vmcnt(0)
	v_lshrrev_b16 v13, 4, v13
                                        ; implicit-def: $vgpr5_vgpr6
.LBB6_7:
	s_andn2_saveexec_b32 s5, s5
	s_cbranch_execz .LBB6_9
; %bb.8:
	s_waitcnt lgkmcnt(0)
	s_add_u32 s9, s0, s8
	s_addc_u32 s10, s1, s7
	v_add_co_u32 v5, vcc_lo, s9, v5
	v_add_co_ci_u32_e32 v6, vcc_lo, s10, v6, vcc_lo
	s_clause 0x1
	global_load_ubyte v2, v[5:6], off offset:96
	global_load_ubyte v7, v[5:6], off offset:100
	s_waitcnt vmcnt(1)
	v_and_b32_e32 v13, 15, v2
	s_waitcnt vmcnt(0)
	v_lshlrev_b16 v2, 2, v7
.LBB6_9:
	s_or_b32 exec_lo, exec_lo, s5
                                        ; implicit-def: $vgpr5_vgpr6
.LBB6_10:
	s_andn2_saveexec_b32 s4, s4
	s_cbranch_execz .LBB6_12
; %bb.11:
	s_waitcnt lgkmcnt(0)
	s_add_u32 s5, s0, s8
	s_addc_u32 s9, s1, s7
	v_add_co_u32 v5, vcc_lo, s5, v5
	v_add_co_ci_u32_e32 v6, vcc_lo, s9, v6, vcc_lo
	s_clause 0x1
	global_load_ubyte v2, v[5:6], off offset:96
	global_load_ubyte v7, v[5:6], off offset:104
	s_waitcnt vmcnt(1)
	v_and_b32_e32 v13, 15, v2
	s_waitcnt vmcnt(0)
	v_lshlrev_b16 v2, 4, v7
.LBB6_12:
	s_or_b32 exec_lo, exec_lo, s4
	s_lshl_b32 s4, s6, 8
	s_mov_b32 s5, 0
	v_mov_b32_e32 v5, 0
	s_lshl_b64 s[10:11], s[4:5], 1
	v_and_b32_e32 v2, 48, v2
	s_waitcnt lgkmcnt(0)
	s_add_u32 s4, s2, s10
	s_addc_u32 s6, s3, s11
	s_add_u32 s2, s0, s8
	s_addc_u32 s3, s1, s7
	v_lshlrev_b32_e32 v8, 2, v0
	global_load_ushort v14, v5, s[2:3] offset:108
	v_lshlrev_b32_e64 v0, v12, 1
	v_mov_b32_e32 v12, 32
	v_or_b32_e32 v2, v2, v13
	v_lshlrev_b32_e32 v15, 8, v9
	v_lshlrev_b64 v[6:7], 6, v[3:4]
	v_and_b32_e32 v4, 1, v11
	v_and_b32_e32 v16, 12, v8
	v_sub_nc_u32_sdwa v2, v2, v12 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_0 src1_sel:DWORD
	v_lshlrev_b32_e32 v9, 5, v9
	v_add_co_u32 v11, s0, s4, v15
	v_lshlrev_b32_e32 v13, 4, v4
	v_add_co_ci_u32_e64 v15, s0, s6, 0, s0
	v_lshl_or_b32 v4, v10, 4, v16
	v_cvt_f32_i32_e32 v12, v2
	v_add_co_u32 v8, s0, s2, v9
	v_add_co_u32 v10, vcc_lo, v11, v6
	v_mov_b32_e32 v3, v5
	v_add_co_ci_u32_e64 v9, s0, s3, 0, s0
	v_add_co_ci_u32_e32 v11, vcc_lo, v15, v7, vcc_lo
	v_add_nc_u32_e32 v2, 4, v4
	v_or3_b32 v6, v13, v16, 1
	s_waitcnt vmcnt(0)
	v_fma_mix_f32 v12, v14, v12, neg(0) op_sel_hi:[1,0,0]
.LBB6_13:                               ; =>This Inner Loop Header: Depth=1
	v_add_co_u32 v13, vcc_lo, s2, v4
	v_add_co_ci_u32_e32 v14, vcc_lo, s3, v5, vcc_lo
	v_add_co_u32 v15, vcc_lo, v8, v4
	v_add_co_ci_u32_e32 v16, vcc_lo, v9, v5, vcc_lo
	s_clause 0x1
	global_load_ubyte v7, v[13:14], off
	global_load_ubyte v17, v[15:16], off offset:32
	s_waitcnt vmcnt(1)
	v_and_b32_e32 v7, v0, v7
	s_waitcnt vmcnt(0)
	v_lshrrev_b32_e32 v13, v1, v17
	v_cmp_eq_u32_e32 vcc_lo, 0, v7
	v_ashrrev_i32_e32 v7, 31, v6
	v_cndmask_b32_e64 v14, 0, -4, vcc_lo
	v_cmp_le_i64_e32 vcc_lo, v[2:3], v[6:7]
	v_and_or_b32 v15, v13, 3, v14
	v_lshlrev_b64 v[13:14], 1, v[4:5]
	v_mov_b32_e32 v4, v6
	v_mov_b32_e32 v5, v7
	v_add_nc_u32_e32 v6, 1, v6
	v_cvt_f32_i32_e32 v7, v15
	s_or_b32 s5, vcc_lo, s5
	v_add_co_u32 v13, s0, v10, v13
	v_add_co_ci_u32_e64 v14, s0, v11, v14, s0
	v_fma_mixlo_f16 v7, v12, v7, 0
	global_store_short v[13:14], v7, off
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_andn2_b32 exec_lo, exec_lo, s5
	s_cbranch_execnz .LBB6_13
; %bb.14:
	s_endpgm
.Lfunc_end6:
	.size	_Z8isa_q3_KI6__halfEvPKvPT_, .Lfunc_end6-_Z8isa_q3_KI6__halfEvPKvPT_
	.cfi_endproc
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel _Z8isa_q3_KI6__halfEvPKvPT_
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
		.amdhsa_next_free_vgpr 18
		.amdhsa_next_free_sgpr 12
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
	.section	.text._Z8isa_q3_KI6__halfEvPKvPT_,"axG",@progbits,_Z8isa_q3_KI6__halfEvPKvPT_,comdat
                                        ; -- End function
	.set .L_Z8isa_q3_KI6__halfEvPKvPT_.num_vgpr, 18
	.set .L_Z8isa_q3_KI6__halfEvPKvPT_.num_agpr, 0
	.set .L_Z8isa_q3_KI6__halfEvPKvPT_.numbered_sgpr, 12
	.set .L_Z8isa_q3_KI6__halfEvPKvPT_.num_named_barrier, 0
	.set .L_Z8isa_q3_KI6__halfEvPKvPT_.private_seg_size, 0
	.set .L_Z8isa_q3_KI6__halfEvPKvPT_.uses_vcc, 1
	.set .L_Z8isa_q3_KI6__halfEvPKvPT_.uses_flat_scratch, 0
	.set .L_Z8isa_q3_KI6__halfEvPKvPT_.has_dyn_sized_stack, 0
	.set .L_Z8isa_q3_KI6__halfEvPKvPT_.has_recursion, 0
	.set .L_Z8isa_q3_KI6__halfEvPKvPT_.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 768
; TotalNumSgprs: 14
; NumVgprs: 18
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 2
; NumSGPRsForWavesPerEU: 14
; NumVGPRsForWavesPerEU: 18
; Occupancy: 20
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 6
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
	.section	.text._Z8isa_q4_KI6__halfEvPKvPT_,"axG",@progbits,_Z8isa_q4_KI6__halfEvPKvPT_,comdat
	.protected	_Z8isa_q4_KI6__halfEvPKvPT_ ; -- Begin function _Z8isa_q4_KI6__halfEvPKvPT_
	.globl	_Z8isa_q4_KI6__halfEvPKvPT_
	.p2align	8
	.type	_Z8isa_q4_KI6__halfEvPKvPT_,@function
_Z8isa_q4_KI6__halfEvPKvPT_:            ; @_Z8isa_q4_KI6__halfEvPKvPT_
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
	s_cbranch_execz .LBB7_2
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
	s_cbranch_execz .LBB7_4
	s_branch .LBB7_3
.LBB7_2:
	s_andn2_saveexec_b32 s5, s5
	s_cbranch_execz .LBB7_4
.LBB7_3:
	s_clause 0x1
	global_load_ubyte v4, v[1:2], off offset:4
	global_load_ubyte v5, v[1:2], off offset:8
	s_waitcnt vmcnt(1)
	v_and_b32_e32 v4, 63, v4
	s_waitcnt vmcnt(0)
	v_and_b32_e32 v5, 63, v5
.LBB7_4:
	s_or_b32 exec_lo, exec_lo, s5
                                        ; implicit-def: $vgpr7
                                        ; implicit-def: $vgpr6
	s_and_saveexec_b32 s5, vcc_lo
	s_xor_b32 s5, exec_lo, s5
	s_cbranch_execz .LBB7_6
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
	s_cbranch_execnz .LBB7_7
	s_branch .LBB7_8
.LBB7_6:
	s_andn2_saveexec_b32 s5, s5
	s_cbranch_execz .LBB7_8
.LBB7_7:
	s_clause 0x1
	global_load_ubyte v6, v[1:2], off offset:5
	global_load_ubyte v7, v[1:2], off offset:9
	s_waitcnt vmcnt(1)
	v_and_b32_e32 v6, 63, v6
	s_waitcnt vmcnt(0)
	v_and_b32_e32 v7, 63, v7
.LBB7_8:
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
.Lfunc_end7:
	.size	_Z8isa_q4_KI6__halfEvPKvPT_, .Lfunc_end7-_Z8isa_q4_KI6__halfEvPKvPT_
	.cfi_endproc
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel _Z8isa_q4_KI6__halfEvPKvPT_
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
	.section	.text._Z8isa_q4_KI6__halfEvPKvPT_,"axG",@progbits,_Z8isa_q4_KI6__halfEvPKvPT_,comdat
                                        ; -- End function
	.set .L_Z8isa_q4_KI6__halfEvPKvPT_.num_vgpr, 10
	.set .L_Z8isa_q4_KI6__halfEvPKvPT_.num_agpr, 0
	.set .L_Z8isa_q4_KI6__halfEvPKvPT_.numbered_sgpr, 7
	.set .L_Z8isa_q4_KI6__halfEvPKvPT_.num_named_barrier, 0
	.set .L_Z8isa_q4_KI6__halfEvPKvPT_.private_seg_size, 0
	.set .L_Z8isa_q4_KI6__halfEvPKvPT_.uses_vcc, 1
	.set .L_Z8isa_q4_KI6__halfEvPKvPT_.uses_flat_scratch, 0
	.set .L_Z8isa_q4_KI6__halfEvPKvPT_.has_dyn_sized_stack, 0
	.set .L_Z8isa_q4_KI6__halfEvPKvPT_.has_recursion, 0
	.set .L_Z8isa_q4_KI6__halfEvPKvPT_.has_indirect_call, 0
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
	.section	.text._Z8isa_q5_KI6__halfEvPKvPT_,"axG",@progbits,_Z8isa_q5_KI6__halfEvPKvPT_,comdat
	.protected	_Z8isa_q5_KI6__halfEvPKvPT_ ; -- Begin function _Z8isa_q5_KI6__halfEvPKvPT_
	.globl	_Z8isa_q5_KI6__halfEvPKvPT_
	.p2align	8
	.type	_Z8isa_q5_KI6__halfEvPKvPT_,@function
_Z8isa_q5_KI6__halfEvPKvPT_:            ; @_Z8isa_q5_KI6__halfEvPKvPT_
	.cfi_startproc
; %bb.0:
	.cfi_escape 0x0f, 0x04, 0x30, 0x36, 0xe9, 0x02 ; CFA is 0 in private_wave aspace
	.cfi_undefined 16
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	s_mul_i32 s4, s6, 0xb0
	s_mul_hi_u32 s5, s6, 0xb0
	v_lshrrev_b32_e32 v4, 4, v0
	v_cmp_lt_u32_e32 vcc_lo, 31, v0
                                        ; implicit-def: $vgpr6
                                        ; implicit-def: $vgpr5
	v_lshlrev_b32_e32 v3, 1, v4
	s_waitcnt lgkmcnt(0)
	s_add_u32 s0, s0, s4
	s_addc_u32 s1, s1, s5
	v_add_co_u32 v1, s5, s0, v3
	s_load_dword s4, s[0:1], 0x0
	v_add_co_ci_u32_e64 v2, s5, s1, 0, s5
	s_and_saveexec_b32 s5, vcc_lo
	s_xor_b32 s5, exec_lo, s5
	s_cbranch_execz .LBB8_2
; %bb.1:
	s_clause 0x2
	global_load_ubyte v5, v[1:2], off
	global_load_ubyte v6, v[1:2], off offset:4
	global_load_ubyte v7, v[1:2], off offset:8
	s_waitcnt vmcnt(2)
	v_lshrrev_b16 v5, 2, v5
	s_waitcnt vmcnt(1)
	v_lshrrev_b16 v6, 2, v6
	s_waitcnt vmcnt(0)
	v_and_b32_e32 v8, 15, v7
	v_lshrrev_b16 v7, 4, v7
	v_and_b32_e32 v5, 48, v5
	v_and_b32_e32 v6, 48, v6
	v_or_b32_e32 v5, v5, v8
	v_or_b32_e32 v6, v6, v7
	s_andn2_saveexec_b32 s5, s5
	s_cbranch_execz .LBB8_4
	s_branch .LBB8_3
.LBB8_2:
	s_andn2_saveexec_b32 s5, s5
	s_cbranch_execz .LBB8_4
.LBB8_3:
	s_clause 0x1
	global_load_ubyte v5, v[1:2], off offset:4
	global_load_ubyte v6, v[1:2], off offset:8
	s_waitcnt vmcnt(1)
	v_and_b32_e32 v5, 63, v5
	s_waitcnt vmcnt(0)
	v_and_b32_e32 v6, 63, v6
.LBB8_4:
	s_or_b32 exec_lo, exec_lo, s5
                                        ; implicit-def: $vgpr8
                                        ; implicit-def: $vgpr7
	s_and_saveexec_b32 s5, vcc_lo
	s_xor_b32 s5, exec_lo, s5
	s_cbranch_execz .LBB8_6
; %bb.5:
	s_clause 0x2
	global_load_ubyte v7, v[1:2], off offset:1
	global_load_ubyte v8, v[1:2], off offset:5
	global_load_ubyte v9, v[1:2], off offset:9
	s_waitcnt vmcnt(2)
	v_lshrrev_b16 v1, 2, v7
	s_waitcnt vmcnt(1)
	v_lshrrev_b16 v2, 2, v8
	s_waitcnt vmcnt(0)
	v_and_b32_e32 v7, 15, v9
	v_lshrrev_b16 v8, 4, v9
	v_and_b32_e32 v1, 48, v1
	v_and_b32_e32 v2, 48, v2
	v_or_b32_e32 v7, v1, v7
	v_or_b32_e32 v8, v2, v8
                                        ; implicit-def: $vgpr1_vgpr2
	s_andn2_saveexec_b32 s5, s5
	s_cbranch_execnz .LBB8_7
	s_branch .LBB8_8
.LBB8_6:
	s_andn2_saveexec_b32 s5, s5
	s_cbranch_execz .LBB8_8
.LBB8_7:
	s_clause 0x1
	global_load_ubyte v7, v[1:2], off offset:5
	global_load_ubyte v8, v[1:2], off offset:9
	s_waitcnt vmcnt(1)
	v_and_b32_e32 v7, 63, v7
	s_waitcnt vmcnt(0)
	v_and_b32_e32 v8, 63, v8
.LBB8_8:
	s_or_b32 exec_lo, exec_lo, s5
	v_lshlrev_b32_e32 v0, 1, v0
	v_lshlrev_b32_e64 v11, v3, 1
	s_lshl_b32 s6, s6, 8
	s_mov_b32 s7, 0
	v_cvt_f32_ubyte0_e32 v5, v5
	v_and_b32_e32 v2, 30, v0
	v_lshlrev_b32_e32 v0, 5, v4
	v_lshlrev_b32_e32 v4, 7, v4
	s_lshl_b64 s[6:7], s[6:7], 1
	v_cvt_f32_ubyte0_e32 v6, v6
	global_load_ubyte v9, v2, s[0:1] offset:16
	v_add_co_u32 v1, s5, s0, v2
	v_add_co_ci_u32_e64 v10, s5, s1, 0, s5
	s_add_u32 s2, s2, s6
	v_add_co_u32 v0, vcc_lo, v1, v0
	v_add_co_ci_u32_e32 v1, vcc_lo, 0, v10, vcc_lo
	s_addc_u32 s3, s3, s7
	s_waitcnt lgkmcnt(0)
	v_fma_mix_f32 v12, s4, v5, neg(0) op_sel_hi:[1,0,0]
	v_lshlrev_b32_e32 v5, 1, v2
	global_load_ubyte v10, v[0:1], off offset:48
	v_add_co_u32 v4, s2, s2, v4
	v_fma_mix_f32 v6, s4, v6, neg(0) op_sel:[1,0,0] op_sel_hi:[1,0,0]
	v_lshlrev_b32_e64 v3, v3, 2
	v_cvt_f32_ubyte0_e32 v7, v7
	v_cvt_f32_ubyte0_e32 v8, v8
	v_fma_mix_f32 v7, s4, v7, neg(0) op_sel_hi:[1,0,0]
	v_fma_mix_f32 v8, s4, v8, neg(0) op_sel:[1,0,0] op_sel_hi:[1,0,0]
	s_waitcnt vmcnt(1)
	v_and_b32_e32 v9, v11, v9
	v_cmp_eq_u32_e32 vcc_lo, 0, v9
	v_cndmask_b32_e64 v9, 16, 0, vcc_lo
	v_add_co_u32 v4, vcc_lo, v4, v5
	s_waitcnt vmcnt(0)
	v_and_or_b32 v9, v10, 15, v9
	v_add_co_ci_u32_e64 v10, s2, s3, 0, s2
	v_cvt_f32_ubyte0_e32 v9, v9
	v_add_co_ci_u32_e32 v5, vcc_lo, 0, v10, vcc_lo
	v_fma_mixlo_f16 v9, v12, v9, -v6
	global_store_short v[4:5], v9, off
	s_clause 0x1
	global_load_ubyte v9, v2, s[0:1] offset:17
	global_load_ubyte v10, v[0:1], off offset:49
	s_waitcnt vmcnt(1)
	v_and_b32_e32 v9, v11, v9
	v_cmp_eq_u32_e32 vcc_lo, 0, v9
	v_cndmask_b32_e64 v9, 16, 0, vcc_lo
	s_waitcnt vmcnt(0)
	v_and_or_b32 v9, v10, 15, v9
	v_cvt_f32_ubyte0_e32 v9, v9
	v_fma_mixlo_f16 v6, v12, v9, -v6
	global_store_short v[4:5], v6, off offset:2
	s_clause 0x1
	global_load_ubyte v6, v2, s[0:1] offset:16
	global_load_ubyte v9, v[0:1], off offset:48
	s_waitcnt vmcnt(1)
	v_and_b32_e32 v6, v3, v6
	s_waitcnt vmcnt(0)
	v_lshrrev_b16 v9, 4, v9
	v_cmp_eq_u32_e32 vcc_lo, 0, v6
	v_cndmask_b32_e64 v6, 16, 0, vcc_lo
	v_or_b32_e32 v6, v6, v9
	v_cvt_f32_ubyte0_e32 v6, v6
	v_fma_mixlo_f16 v6, v7, v6, -v8
	global_store_short v[4:5], v6, off offset:64
	s_clause 0x1
	global_load_ubyte v6, v2, s[0:1] offset:17
	global_load_ubyte v9, v[0:1], off offset:49
	s_waitcnt vmcnt(1)
	v_and_b32_e32 v0, v3, v6
	s_waitcnt vmcnt(0)
	v_lshrrev_b16 v1, 4, v9
	v_cmp_eq_u32_e32 vcc_lo, 0, v0
	v_cndmask_b32_e64 v0, 16, 0, vcc_lo
	v_or_b32_e32 v0, v0, v1
	v_cvt_f32_ubyte0_e32 v0, v0
	v_fma_mixlo_f16 v0, v7, v0, -v8
	global_store_short v[4:5], v0, off offset:66
	s_endpgm
.Lfunc_end8:
	.size	_Z8isa_q5_KI6__halfEvPKvPT_, .Lfunc_end8-_Z8isa_q5_KI6__halfEvPKvPT_
	.cfi_endproc
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel _Z8isa_q5_KI6__halfEvPKvPT_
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
		.amdhsa_next_free_vgpr 13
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
	.section	.text._Z8isa_q5_KI6__halfEvPKvPT_,"axG",@progbits,_Z8isa_q5_KI6__halfEvPKvPT_,comdat
                                        ; -- End function
	.set .L_Z8isa_q5_KI6__halfEvPKvPT_.num_vgpr, 13
	.set .L_Z8isa_q5_KI6__halfEvPKvPT_.num_agpr, 0
	.set .L_Z8isa_q5_KI6__halfEvPKvPT_.numbered_sgpr, 8
	.set .L_Z8isa_q5_KI6__halfEvPKvPT_.num_named_barrier, 0
	.set .L_Z8isa_q5_KI6__halfEvPKvPT_.private_seg_size, 0
	.set .L_Z8isa_q5_KI6__halfEvPKvPT_.uses_vcc, 1
	.set .L_Z8isa_q5_KI6__halfEvPKvPT_.uses_flat_scratch, 0
	.set .L_Z8isa_q5_KI6__halfEvPKvPT_.has_dyn_sized_stack, 0
	.set .L_Z8isa_q5_KI6__halfEvPKvPT_.has_recursion, 0
	.set .L_Z8isa_q5_KI6__halfEvPKvPT_.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 876
; TotalNumSgprs: 10
; NumVgprs: 13
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 1
; NumSGPRsForWavesPerEU: 10
; NumVGPRsForWavesPerEU: 13
; Occupancy: 20
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 6
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
	.section	.text._Z8isa_q6_KI6__halfEvPKvPT_,"axG",@progbits,_Z8isa_q6_KI6__halfEvPKvPT_,comdat
	.protected	_Z8isa_q6_KI6__halfEvPKvPT_ ; -- Begin function _Z8isa_q6_KI6__halfEvPKvPT_
	.globl	_Z8isa_q6_KI6__halfEvPKvPT_
	.p2align	8
	.type	_Z8isa_q6_KI6__halfEvPKvPT_,@function
_Z8isa_q6_KI6__halfEvPKvPT_:            ; @_Z8isa_q6_KI6__halfEvPKvPT_
	.cfi_startproc
; %bb.0:
	.cfi_escape 0x0f, 0x04, 0x30, 0x36, 0xe9, 0x02 ; CFA is 0 in private_wave aspace
	.cfi_undefined 16
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	v_and_b32_e32 v1, 0x3e0, v0
	v_lshrrev_b32_e32 v7, 5, v0
	s_mov_b32 s5, 0
	s_mul_hi_u32 s7, s6, 0xd2
	v_mov_b32_e32 v12, 32
	v_sub_co_u32 v1, s4, v0, v1
	v_sub_co_ci_u32_e64 v2, s4, 0, 0, s4
	s_lshl_b32 s4, s6, 8
	v_lshrrev_b16 v3, 12, v1
	s_lshl_b64 s[4:5], s[4:5], 1
	v_lshlrev_b32_e32 v4, 6, v7
	s_mulk_i32 s6, 0xd2
	v_add_nc_u16 v3, v1, v3
	s_waitcnt lgkmcnt(0)
	s_add_u32 s2, s2, s4
	s_addc_u32 s3, s3, s5
	s_add_u32 s0, s0, s6
	s_addc_u32 s1, s1, s7
	v_add_co_u32 v4, s4, s0, v4
	v_add_co_ci_u32_e64 v5, s4, s1, 0, s4
	v_ashrrev_i16 v6, 4, v3
	v_add_co_u32 v3, vcc_lo, v4, v1
	v_add_co_ci_u32_e32 v4, vcc_lo, v5, v2, vcc_lo
	v_lshlrev_b32_e32 v5, 3, v7
	v_bfe_i32 v6, v6, 0, 16
	v_lshlrev_b32_e32 v7, 8, v7
	s_clause 0x1
	global_load_ubyte v8, v[3:4], off
	global_load_ubyte v9, v0, s[0:1] offset:128
	v_add_co_u32 v0, s4, s0, v5
	v_add_co_ci_u32_e64 v10, s4, s1, 0, s4
	v_ashrrev_i32_e32 v11, 31, v6
	v_add_co_u32 v5, vcc_lo, v0, v6
	v_mov_b32_e32 v0, 0
	v_add_co_ci_u32_e32 v6, vcc_lo, v10, v11, vcc_lo
	global_load_ushort v11, v0, s[0:1] offset:208
	v_add_co_u32 v7, s0, s2, v7
	global_load_sbyte v10, v[5:6], off offset:192
	s_waitcnt vmcnt(3)
	v_and_b32_e32 v8, 15, v8
	s_waitcnt vmcnt(2)
	v_lshlrev_b16 v0, 4, v9
	v_and_b32_e32 v0, 48, v0
	v_or_b32_e32 v8, v8, v0
	v_lshlrev_b64 v[0:1], 1, v[1:2]
	v_sub_nc_u32_sdwa v8, v8, v12 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:WORD_0 src1_sel:DWORD
	s_waitcnt vmcnt(0)
	v_cvt_f32_i32_e32 v2, v10
	v_add_co_ci_u32_e64 v10, s0, s3, 0, s0
	v_cvt_f32_i32_e32 v8, v8
	v_add_co_u32 v0, vcc_lo, v7, v0
	v_fma_mix_f32 v2, v11, v2, neg(0) op_sel_hi:[1,0,0]
	v_add_co_ci_u32_e32 v1, vcc_lo, v10, v1, vcc_lo
	v_fma_mixlo_f16 v2, v2, v8, 0
	v_lshlrev_b16 v8, 2, v9
	global_store_short v[0:1], v2, off
	s_clause 0x1
	global_load_ubyte v2, v[3:4], off offset:32
	global_load_sbyte v7, v[5:6], off offset:194
	v_and_b32_e32 v8, 48, v8
	s_waitcnt vmcnt(1)
	v_and_b32_e32 v2, 15, v2
	s_waitcnt vmcnt(0)
	v_cvt_f32_i32_e32 v7, v7
	v_or_b32_e32 v2, v2, v8
	v_fma_mix_f32 v7, v11, v7, neg(0) op_sel_hi:[1,0,0]
	v_and_b32_e32 v8, 48, v9
	v_sub_nc_u32_sdwa v2, v2, v12 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:WORD_0 src1_sel:DWORD
	v_cvt_f32_i32_e32 v2, v2
	v_fma_mixlo_f16 v2, v7, v2, 0
	global_store_short v[0:1], v2, off offset:64
	s_clause 0x1
	global_load_ubyte v2, v[3:4], off
	global_load_sbyte v7, v[5:6], off offset:196
	s_waitcnt vmcnt(1)
	v_lshrrev_b16 v2, 4, v2
	s_waitcnt vmcnt(0)
	v_cvt_f32_i32_e32 v7, v7
	v_or_b32_e32 v2, v2, v8
	v_fma_mix_f32 v7, v11, v7, neg(0) op_sel_hi:[1,0,0]
	v_sub_nc_u32_sdwa v2, v2, v12 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:WORD_0 src1_sel:DWORD
	v_cvt_f32_i32_e32 v2, v2
	v_fma_mixlo_f16 v2, v7, v2, 0
	global_store_short v[0:1], v2, off offset:128
	s_clause 0x1
	global_load_ubyte v2, v[3:4], off offset:32
	global_load_sbyte v7, v[5:6], off offset:198
	v_lshrrev_b16 v3, 2, v9
	v_and_b32_e32 v3, 48, v3
	s_waitcnt vmcnt(1)
	v_lshrrev_b16 v2, 4, v2
	v_or_b32_e32 v2, v2, v3
	s_waitcnt vmcnt(0)
	v_cvt_f32_i32_e32 v3, v7
	v_sub_nc_u32_sdwa v2, v2, v12 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:WORD_0 src1_sel:DWORD
	v_fma_mix_f32 v3, v11, v3, neg(0) op_sel_hi:[1,0,0]
	v_cvt_f32_i32_e32 v2, v2
	v_fma_mixlo_f16 v2, v3, v2, 0
	global_store_short v[0:1], v2, off offset:192
	s_endpgm
.Lfunc_end9:
	.size	_Z8isa_q6_KI6__halfEvPKvPT_, .Lfunc_end9-_Z8isa_q6_KI6__halfEvPKvPT_
	.cfi_endproc
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel _Z8isa_q6_KI6__halfEvPKvPT_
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
		.amdhsa_next_free_vgpr 13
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
	.section	.text._Z8isa_q6_KI6__halfEvPKvPT_,"axG",@progbits,_Z8isa_q6_KI6__halfEvPKvPT_,comdat
                                        ; -- End function
	.set .L_Z8isa_q6_KI6__halfEvPKvPT_.num_vgpr, 13
	.set .L_Z8isa_q6_KI6__halfEvPKvPT_.num_agpr, 0
	.set .L_Z8isa_q6_KI6__halfEvPKvPT_.numbered_sgpr, 8
	.set .L_Z8isa_q6_KI6__halfEvPKvPT_.num_named_barrier, 0
	.set .L_Z8isa_q6_KI6__halfEvPKvPT_.private_seg_size, 0
	.set .L_Z8isa_q6_KI6__halfEvPKvPT_.uses_vcc, 1
	.set .L_Z8isa_q6_KI6__halfEvPKvPT_.uses_flat_scratch, 0
	.set .L_Z8isa_q6_KI6__halfEvPKvPT_.has_dyn_sized_stack, 0
	.set .L_Z8isa_q6_KI6__halfEvPKvPT_.has_recursion, 0
	.set .L_Z8isa_q6_KI6__halfEvPKvPT_.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 604
; TotalNumSgprs: 10
; NumVgprs: 13
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 1
; NumSGPRsForWavesPerEU: 10
; NumVGPRsForWavesPerEU: 13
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
	.type	__hip_cuid_95c909e2e24fc11c,@object ; @__hip_cuid_95c909e2e24fc11c
	.section	.bss,"aw",@nobits
	.globl	__hip_cuid_95c909e2e24fc11c
__hip_cuid_95c909e2e24fc11c:
	.byte	0                               ; 0x0
	.size	__hip_cuid_95c909e2e24fc11c, 1

	.ident	"AMD clang version 23.0.0git (https://github.com/ROCm/llvm-project.git 0bace1908348b840e6aa1b4b6e12151dae208158)"
	.section	".note.GNU-stack","",@progbits
	.addrsig
	.addrsig_sym __hip_cuid_95c909e2e24fc11c
	.amdgpu_metadata
---
amdhsa.kernels:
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
    .name:           _Z9fisa_q2_KPKvP6__halfx
    .private_segment_fixed_size: 0
    .sgpr_count:     10
    .sgpr_spill_count: 0
    .symbol:         _Z9fisa_q2_KPKvP6__halfx.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     16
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
    .name:           _Z9fisa_q3_KPKvP6__halfx
    .private_segment_fixed_size: 0
    .sgpr_count:     10
    .sgpr_spill_count: 0
    .symbol:         _Z9fisa_q3_KPKvP6__halfx.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     21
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
    .name:           _Z9fisa_q4_KPKvP6__halfx
    .private_segment_fixed_size: 0
    .sgpr_count:     10
    .sgpr_spill_count: 0
    .symbol:         _Z9fisa_q4_KPKvP6__halfx.kd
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
    .name:           _Z9fisa_q5_KPKvP6__halfx
    .private_segment_fixed_size: 0
    .sgpr_count:     10
    .sgpr_spill_count: 0
    .symbol:         _Z9fisa_q5_KPKvP6__halfx.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     27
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
    .name:           _Z9fisa_q6_KPKvP6__halfx
    .private_segment_fixed_size: 0
    .sgpr_count:     10
    .sgpr_spill_count: 0
    .symbol:         _Z9fisa_q6_KPKvP6__halfx.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     16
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
    .name:           _Z8isa_q2_KI6__halfEvPKvPT_
    .private_segment_fixed_size: 0
    .sgpr_count:     10
    .sgpr_spill_count: 0
    .symbol:         _Z8isa_q2_KI6__halfEvPKvPT_.kd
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
    .gfx1250_revision: B0
    .group_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .kernarg_segment_size: 16
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 1024
    .name:           _Z8isa_q3_KI6__halfEvPKvPT_
    .private_segment_fixed_size: 0
    .sgpr_count:     14
    .sgpr_spill_count: 0
    .symbol:         _Z8isa_q3_KI6__halfEvPKvPT_.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     18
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
    .name:           _Z8isa_q4_KI6__halfEvPKvPT_
    .private_segment_fixed_size: 0
    .sgpr_count:     9
    .sgpr_spill_count: 0
    .symbol:         _Z8isa_q4_KI6__halfEvPKvPT_.kd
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
    .gfx1250_revision: B0
    .group_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .kernarg_segment_size: 16
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 1024
    .name:           _Z8isa_q5_KI6__halfEvPKvPT_
    .private_segment_fixed_size: 0
    .sgpr_count:     10
    .sgpr_spill_count: 0
    .symbol:         _Z8isa_q5_KI6__halfEvPKvPT_.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     13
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
    .name:           _Z8isa_q6_KI6__halfEvPKvPT_
    .private_segment_fixed_size: 0
    .sgpr_count:     10
    .sgpr_spill_count: 0
    .symbol:         _Z8isa_q6_KI6__halfEvPKvPT_.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     13
    .vgpr_spill_count: 0
    .wavefront_size: 32
    .workgroup_processor_mode: 1
amdhsa.target:   amdgcn-amd-amdhsa-unknown-gfx1010
amdhsa.version:
  - 1
  - 2
...

	.end_amdgpu_metadata
