	.amdgcn_target "amdgcn-amd-amdhsa-unknown-gfx1010"
	.amdhsa_code_object_version 6
	.section	.text._ZL15mmq_q4kt_reducePfPKfiiii,"axG",@progbits,_ZL15mmq_q4kt_reducePfPKfiiii,comdat
	.globl	_ZL15mmq_q4kt_reducePfPKfiiii   ; -- Begin function _ZL15mmq_q4kt_reducePfPKfiiii
	.p2align	8
	.type	_ZL15mmq_q4kt_reducePfPKfiiii,@function
_ZL15mmq_q4kt_reducePfPKfiiii:          ; @_ZL15mmq_q4kt_reducePfPKfiiii
	.cfi_startproc
; %bb.0:
	.cfi_escape 0x0f, 0x04, 0x30, 0x36, 0xe9, 0x02 ; CFA is 0 in private_wave aspace
	.cfi_undefined 16
	s_clause 0x1
	s_load_dword s8, s[4:5], 0x2c
	s_load_dwordx4 s[0:3], s[4:5], 0x10
	s_waitcnt lgkmcnt(0)
	s_and_b32 s8, s8, 0xffff
	s_cmp_lt_i32 s7, s1
	v_mad_u64_u32 v[0:1], s6, s6, s8, v[0:1]
	s_cselect_b32 s6, -1, 0
	v_cmp_gt_i32_e32 vcc_lo, s0, v0
	s_and_b32 s6, s6, vcc_lo
	s_and_saveexec_b32 s8, s6
	s_cbranch_execz .LBB0_8
; %bb.1:
	v_ashrrev_i32_e32 v1, 31, v0
	s_cmp_gt_i32 s2, 0
	s_mov_b32 s12, 0
	s_cbranch_scc1 .LBB0_3
; %bb.2:
	s_ashr_i32 s6, s7, 31
	s_branch .LBB0_4
.LBB0_3:
	s_mov_b32 s12, -1
                                        ; implicit-def: $sgpr6
.LBB0_4:
	s_load_dwordx4 s[8:11], s[4:5], 0x0
	v_mov_b32_e32 v4, 0
	s_and_b32 s4, s12, exec_lo
	s_cselect_b32 s4, 1, 0
	s_cmp_lg_u32 s4, 1
	s_cbranch_scc1 .LBB0_7
; %bb.5:
	s_mul_hi_i32 s5, s7, s0
	s_mul_i32 s4, s7, s0
	v_lshlrev_b64 v[2:3], 2, v[0:1]
	s_lshl_b64 s[4:5], s[4:5], 2
	s_ashr_i32 s6, s7, 31
	s_waitcnt lgkmcnt(0)
	s_add_u32 s4, s10, s4
	s_addc_u32 s5, s11, s5
	v_mov_b32_e32 v4, 0
	v_add_co_u32 v2, vcc_lo, s4, v2
	v_add_co_ci_u32_e32 v3, vcc_lo, s5, v3, vcc_lo
	s_mul_hi_i32 s5, s1, s0
	s_mul_i32 s4, s1, s0
	s_lshl_b64 s[0:1], s[4:5], 2
.LBB0_6:                                ; =>This Inner Loop Header: Depth=1
	global_load_dword v5, v[2:3], off
	v_add_co_u32 v2, vcc_lo, v2, s0
	v_add_co_ci_u32_e32 v3, vcc_lo, s1, v3, vcc_lo
	s_add_i32 s2, s2, -1
	s_cmp_eq_u32 s2, 0
	s_waitcnt vmcnt(0)
	v_add_f32_e32 v4, v4, v5
	s_cbranch_scc0 .LBB0_6
.LBB0_7:
	s_ashr_i32 s0, s3, 31
	s_mul_hi_u32 s1, s7, s3
	s_mul_i32 s0, s7, s0
	s_mul_i32 s2, s6, s3
	s_add_i32 s1, s1, s0
	s_mul_i32 s0, s7, s3
	s_add_i32 s1, s1, s2
	v_lshlrev_b64 v[0:1], 2, v[0:1]
	s_lshl_b64 s[0:1], s[0:1], 2
	s_waitcnt lgkmcnt(0)
	s_add_u32 s0, s8, s0
	s_addc_u32 s1, s9, s1
	v_add_co_u32 v0, vcc_lo, s0, v0
	v_add_co_ci_u32_e32 v1, vcc_lo, s1, v1, vcc_lo
	global_store_dword v[0:1], v4, off
.LBB0_8:
	s_endpgm
.Lfunc_end0:
	.size	_ZL15mmq_q4kt_reducePfPKfiiii, .Lfunc_end0-_ZL15mmq_q4kt_reducePfPKfiiii
	.cfi_endproc
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel _ZL15mmq_q4kt_reducePfPKfiiii
		.amdhsa_group_segment_fixed_size 0
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 288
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
		.amdhsa_system_sgpr_workgroup_id_y 1
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 6
		.amdhsa_next_free_sgpr 13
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
	.section	.text._ZL15mmq_q4kt_reducePfPKfiiii,"axG",@progbits,_ZL15mmq_q4kt_reducePfPKfiiii,comdat
                                        ; -- End function
	.set .L_ZL15mmq_q4kt_reducePfPKfiiii.num_vgpr, 6
	.set .L_ZL15mmq_q4kt_reducePfPKfiiii.num_agpr, 0
	.set .L_ZL15mmq_q4kt_reducePfPKfiiii.numbered_sgpr, 13
	.set .L_ZL15mmq_q4kt_reducePfPKfiiii.num_named_barrier, 0
	.set .L_ZL15mmq_q4kt_reducePfPKfiiii.private_seg_size, 0
	.set .L_ZL15mmq_q4kt_reducePfPKfiiii.uses_vcc, 1
	.set .L_ZL15mmq_q4kt_reducePfPKfiiii.uses_flat_scratch, 0
	.set .L_ZL15mmq_q4kt_reducePfPKfiiii.has_dyn_sized_stack, 0
	.set .L_ZL15mmq_q4kt_reducePfPKfiiii.has_recursion, 0
	.set .L_ZL15mmq_q4kt_reducePfPKfiiii.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 320
; TotalNumSgprs: 15
; NumVgprs: 6
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 0
; NumSGPRsForWavesPerEU: 15
; NumVGPRsForWavesPerEU: 6
; Occupancy: 20
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 6
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
	.section	.text._ZL15mmq_q4kt_kernelILi128ELi16ELi256ELi1ELi0ELi16ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii,"axG",@progbits,_ZL15mmq_q4kt_kernelILi128ELi16ELi256ELi1ELi0ELi16ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii,comdat
	.globl	_ZL15mmq_q4kt_kernelILi128ELi16ELi256ELi1ELi0ELi16ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii ; -- Begin function _ZL15mmq_q4kt_kernelILi128ELi16ELi256ELi1ELi0ELi16ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii
	.p2align	8
	.type	_ZL15mmq_q4kt_kernelILi128ELi16ELi256ELi1ELi0ELi16ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii,@function
_ZL15mmq_q4kt_kernelILi128ELi16ELi256ELi1ELi0ELi16ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii: ; @_ZL15mmq_q4kt_kernelILi128ELi16ELi256ELi1ELi0ELi16ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii
	.cfi_startproc
; %bb.0:
	.cfi_escape 0x0f, 0x04, 0x30, 0x36, 0xe9, 0x02 ; CFA is 0 in private_wave aspace
	.cfi_undefined 16
	s_clause 0x1
	s_load_dword s20, s[4:5], 0x20
	s_load_dwordx4 s[16:19], s[4:5], 0x28
	s_mov_b64 s[24:25], s[0:1]
	v_and_b32_e32 v1, 31, v0
	v_and_b32_e32 v2, 0x60, v0
	s_mov_b64 s[26:27], s[2:3]
	s_add_u32 s24, s24, s8
	s_addc_u32 s25, s25, 0
	s_lshl_b32 s0, s6, 7
	s_load_dword s3, s[4:5], 0x38
	v_or3_b32 v2, s0, v2, v1
	s_waitcnt lgkmcnt(0)
	v_cmp_gt_i32_e64 s0, s20, v2
	s_add_i32 s1, s20, -1
	s_cmp_lt_i32 s17, s18
	v_cndmask_b32_e64 v2, s1, v2, s0
	s_mov_b32 s1, -1
	v_ashrrev_i32_e32 v3, 31, v2
	s_cbranch_scc1 .LBB1_2
; %bb.1:
	s_mov_b32 s1, 0
.LBB1_2:
	s_load_dwordx8 s[8:15], s[4:5], 0x0
	s_lshl_b32 s4, s7, 4
	v_mov_b32_e32 v26, 0
	s_and_b32 s1, s1, exec_lo
	v_mov_b32_e32 v25, 0
	v_mov_b32_e32 v24, 0
	v_mov_b32_e32 v23, 0
	v_mov_b32_e32 v22, 0
	v_mov_b32_e32 v21, 0
	v_mov_b32_e32 v20, 0
	v_mov_b32_e32 v19, 0
	v_mov_b32_e32 v18, 0
	v_mov_b32_e32 v17, 0
	v_mov_b32_e32 v16, 0
	v_mov_b32_e32 v15, 0
	v_mov_b32_e32 v14, 0
	v_mov_b32_e32 v13, 0
	v_mov_b32_e32 v12, 0
	v_mov_b32_e32 v11, 0
	s_cselect_b32 s1, 1, 0
	s_cmp_lg_u32 s1, 1
	s_cbranch_scc1 .LBB1_29
; %bb.3:
	buffer_store_dword v2, off, s[24:27], 0 ; 4-byte Folded Spill
	buffer_store_dword v3, off, s[24:27], 0 offset:4 ; 4-byte Folded Spill
	v_and_b32_e32 v4, 3, v0
	v_mbcnt_lo_u32_b32 v34, -1, 0
	v_cmp_gt_u32_e64 s1, 0x200, v0
	v_mov_b32_e32 v11, 0
	v_lshl_add_u32 v33, v1, 4, 0
	v_cmp_eq_u32_e64 s2, 0, v4
	v_lshlrev_b32_e32 v4, 5, v1
	v_add_nc_u32_e32 v35, 0, v1
	v_mov_b32_e32 v36, 0xf000f
	v_mov_b32_e32 v37, 0x64006400
	v_mov_b32_e32 v38, 0xe400e400
	s_waitcnt lgkmcnt(0)
	v_add_co_u32 v31, s5, s12, v4
	v_add_co_ci_u32_e64 v32, s5, s13, 0, s5
	v_xor_b32_e32 v39, 1, v34
	v_bfi_b32 v40, v34, 0, 32
	v_mov_b32_e32 v12, 0
	v_mov_b32_e32 v13, 0
	v_mov_b32_e32 v14, 0
	v_mov_b32_e32 v15, 0
	v_mov_b32_e32 v16, 0
	v_mov_b32_e32 v17, 0
	v_mov_b32_e32 v18, 0
	v_mov_b32_e32 v19, 0
	v_mov_b32_e32 v20, 0
	v_mov_b32_e32 v21, 0
	v_mov_b32_e32 v22, 0
	v_mov_b32_e32 v23, 0
	v_mov_b32_e32 v24, 0
	v_mov_b32_e32 v25, 0
	v_mov_b32_e32 v26, 0
	s_mov_b32 s5, s19
	v_lshlrev_b64 v[2:3], 4, v[2:3]
	v_add_co_u32 v27, vcc_lo, s10, v2
	v_add_co_ci_u32_e32 v28, vcc_lo, s11, v3, vcc_lo
	v_add_co_u32 v29, vcc_lo, s8, v2
	v_add_co_ci_u32_e32 v30, vcc_lo, s9, v3, vcc_lo
.LBB1_4:                                ; =>This Loop Header: Depth=1
                                        ;     Child Loop BB1_7 Depth 2
                                        ;     Child Loop BB1_12 Depth 2
                                        ;       Child Loop BB1_13 Depth 3
                                        ;     Child Loop BB1_16 Depth 2
                                        ;       Child Loop BB1_17 Depth 3
                                        ;     Child Loop BB1_20 Depth 2
                                        ;       Child Loop BB1_21 Depth 3
                                        ;     Child Loop BB1_24 Depth 2
                                        ;       Child Loop BB1_25 Depth 3
	s_mul_hi_i32 s7, s17, s20
	s_mul_i32 s6, s17, s20
	s_lshl_b64 s[6:7], s[6:7], 4
	v_add_co_u32 v1, vcc_lo, v27, s6
	v_add_co_ci_u32_e32 v2, vcc_lo, s7, v28, vcc_lo
	s_waitcnt_vscnt null, 0x0
	global_load_dwordx4 v[1:4], v[1:2], off
	s_waitcnt vmcnt(0)
	s_waitcnt_vscnt null, 0x0
	s_barrier
	buffer_gl0_inv
	s_and_saveexec_b32 s6, s1
	s_cbranch_execz .LBB1_11
; %bb.5:                                ;   in Loop: Header=BB1_4 Depth=1
	v_xor_b32_e32 v5, 2, v34
	v_cmp_lt_u32_e32 vcc_lo, v39, v40
	s_lshl_b32 s8, s17, 8
	v_mov_b32_e32 v45, v0
	s_ashr_i32 s9, s8, 31
	s_mov_b32 s7, 0
	v_cndmask_b32_e32 v6, v34, v39, vcc_lo
	v_cmp_lt_u32_e32 vcc_lo, v5, v40
	s_lshl_b64 s[8:9], s[8:9], 2
	v_lshlrev_b32_e32 v43, 2, v6
	v_cndmask_b32_e32 v5, v34, v5, vcc_lo
	v_add_co_u32 v41, vcc_lo, v31, s8
	v_add_co_ci_u32_e32 v42, vcc_lo, s9, v32, vcc_lo
	v_lshlrev_b32_e32 v44, 2, v5
	s_branch .LBB1_7
.LBB1_6:                                ;   in Loop: Header=BB1_7 Depth=2
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s8
	v_add_nc_u32_e32 v5, 0x80, v45
	v_cmp_lt_u32_e32 vcc_lo, 0x17f, v45
	v_mov_b32_e32 v45, v5
	s_or_b32 s7, vcc_lo, s7
	s_andn2_b32 exec_lo, exec_lo, s7
	s_cbranch_execz .LBB1_11
.LBB1_7:                                ;   Parent Loop BB1_4 Depth=1
                                        ; =>  This Inner Loop Header: Depth=2
	v_lshrrev_b32_e32 v46, 5, v45
	v_mov_b32_e32 v5, 0
	v_mov_b32_e32 v47, 0
	v_mov_b32_e32 v6, 0
	v_mov_b32_e32 v7, 0
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v48, s4, v46
	v_mov_b32_e32 v8, 0
	v_cmp_gt_i32_e32 vcc_lo, s16, v48
	s_and_saveexec_b32 s8, vcc_lo
	s_cbranch_execz .LBB1_9
; %bb.8:                                ;   in Loop: Header=BB1_7 Depth=2
	v_mad_i64_i32 v[5:6], s9, v48, s5, 0
	v_lshlrev_b64 v[5:6], 2, v[5:6]
	v_add_co_u32 v47, vcc_lo, v41, v5
	v_add_co_ci_u32_e32 v48, vcc_lo, v42, v6, vcc_lo
	s_clause 0x1
	s_waitcnt_vscnt null, 0x0
	global_load_dwordx4 v[5:8], v[47:48], off
	global_load_dwordx4 v[47:50], v[47:48], off offset:16
	s_waitcnt vmcnt(1)
	v_cvt_f16_f32_e32 v51, v5
	v_cvt_f16_f32_e32 v52, v7
	s_waitcnt vmcnt(0)
	v_cvt_f16_f32_e32 v53, v47
	v_cvt_f16_f32_e32 v55, v6
	v_add_f32_e32 v5, v5, v6
	v_add_f32_e32 v6, v7, v8
	v_add_f32_e32 v7, v47, v48
	v_add_f32_e32 v47, v49, v50
	v_cvt_f16_f32_e32 v54, v49
	v_cvt_f16_f32_e32 v8, v8
	v_cvt_f16_f32_e32 v48, v48
	v_cvt_f16_f32_e32 v49, v50
	v_add_f32_e32 v50, v5, v6
	v_add_f32_e32 v47, v7, v47
	v_pack_b32_f16 v5, v51, v52
	v_pack_b32_f16 v6, v53, v54
	v_pack_b32_f16 v7, v55, v8
	v_pack_b32_f16 v8, v48, v49
	v_add_f32_e32 v47, v50, v47
.LBB1_9:                                ;   in Loop: Header=BB1_7 Depth=2
	s_or_b32 exec_lo, exec_lo, s8
	s_waitcnt_vscnt null, 0x0
	ds_bpermute_b32 v48, v43, v47
	v_lshl_add_u32 v46, v46, 9, v33
	ds_write_b128 v46, v[5:8]
	s_waitcnt lgkmcnt(1)
	v_add_f32_e32 v47, v47, v48
	ds_bpermute_b32 v48, v44, v47
	s_and_saveexec_b32 s8, s2
	s_cbranch_execz .LBB1_6
; %bb.10:                               ;   in Loop: Header=BB1_7 Depth=2
	v_and_b32_e32 v5, 0x7fffffe0, v45
	s_waitcnt lgkmcnt(0)
	v_add_f32_e32 v6, v47, v48
	v_add_nc_u32_e32 v5, v35, v5
	ds_write_b32 v5, v6 offset:8192
	s_branch .LBB1_6
.LBB1_11:                               ;   in Loop: Header=BB1_4 Depth=1
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s6
	v_cvt_f32_f16_sdwa v5, v1 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:WORD_1
	v_cvt_f32_f16_e32 v1, v1
	s_lshl_b32 s6, s17, 3
	s_mov_b32 s8, 0
	s_mov_b32 s7, -1
	s_waitcnt lgkmcnt(0)
	s_barrier
	s_waitcnt_vscnt null, 0x0
	buffer_gl0_inv
.LBB1_12:                               ;   Parent Loop BB1_4 Depth=1
                                        ; =>  This Loop Header: Depth=2
                                        ;       Child Loop BB1_13 Depth 3
	v_mov_b32_e32 v41, 0
	v_mov_b32_e32 v43, 0
	v_mov_b32_e32 v44, 0
	v_mov_b32_e32 v45, 0
	v_mov_b32_e32 v46, 0
	v_mov_b32_e32 v47, 0
	v_mov_b32_e32 v48, 0
	v_mov_b32_e32 v49, 0
	v_mov_b32_e32 v50, 0
	v_mov_b32_e32 v51, 0
	v_mov_b32_e32 v52, 0
	v_mov_b32_e32 v53, 0
	v_mov_b32_e32 v42, 0
	v_mov_b32_e32 v8, 0
	v_mov_b32_e32 v7, 0
	v_mov_b32_e32 v6, 0
	s_lshl_b32 s9, s8, 2
	s_lshl_b32 s11, s8, 5
	s_xor_b32 s7, s7, -1
	s_or_b32 s10, s9, 8
	s_lshl_b32 s11, s11, 1
	s_mov_b32 s12, -1
	s_mov_b32 s13, 0
.LBB1_13:                               ;   Parent Loop BB1_4 Depth=1
                                        ;     Parent Loop BB1_12 Depth=2
                                        ; =>    This Inner Loop Header: Depth=3
	s_or_b32 s19, s13, s6
	s_lshl_b32 s13, s13, 5
	s_mul_hi_i32 s23, s19, s20
	s_mul_i32 s22, s19, s20
	s_or_b32 s13, s13, s11
	s_lshl_b64 s[22:23], s[22:23], 4
	v_add_co_u32 v54, vcc_lo, v29, s22
	v_add_co_ci_u32_e32 v55, vcc_lo, s23, v30, vcc_lo
	s_and_b32 vcc_lo, exec_lo, s12
	s_mov_b32 s12, 0
	s_waitcnt_vscnt null, 0x0
	global_load_dwordx4 v[54:57], v[54:55], off
	s_waitcnt vmcnt(0)
	v_lshrrev_b32_e32 v58, s9, v54
	v_lshrrev_b32_e32 v54, s10, v54
	;;#ASMSTART
	v_and_or_b32 v54, v54, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v9, v54, v38
	;;#ASMEND
	v_mov_b32_e32 v54, s13
	v_lshrrev_b32_e32 v59, s9, v55
	;;#ASMSTART
	v_and_or_b32 v58, v58, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v59, v59, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v62, v58, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v63, v59, v38
	;;#ASMEND
	ds_read_b128 v[58:61], v54
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v53, v62, v58, v53
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v53, v63, v59, v53
	;;#ASMEND
	v_lshrrev_b32_e32 v55, s10, v55
	;;#ASMSTART
	v_pk_fma_f16 v53, v9, v60, v53
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v55, v55, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v10, v55, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v53, v10, v61, v53
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:512
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v52, v62, v58, v52
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v52, v63, v59, v52
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v52, v9, v60, v52
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v52, v10, v61, v52
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:1024
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v51, v62, v58, v51
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v51, v63, v59, v51
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v51, v9, v60, v51
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v51, v10, v61, v51
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:1536
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v50, v62, v58, v50
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v50, v63, v59, v50
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v50, v9, v60, v50
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v50, v10, v61, v50
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:2048
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v49, v62, v58, v49
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v49, v63, v59, v49
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v49, v9, v60, v49
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v49, v10, v61, v49
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:2560
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v48, v62, v58, v48
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v48, v63, v59, v48
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v48, v9, v60, v48
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v48, v10, v61, v48
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:3072
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v47, v62, v58, v47
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v47, v63, v59, v47
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v47, v9, v60, v47
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v47, v10, v61, v47
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:3584
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v46, v62, v58, v46
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v46, v63, v59, v46
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v46, v9, v60, v46
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v46, v10, v61, v46
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:4096
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v45, v62, v58, v45
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v45, v63, v59, v45
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v45, v9, v60, v45
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v45, v10, v61, v45
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:4608
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v44, v62, v58, v44
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v44, v63, v59, v44
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v44, v9, v60, v44
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v44, v10, v61, v44
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:5120
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v43, v62, v58, v43
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v43, v63, v59, v43
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v43, v9, v60, v43
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v43, v10, v61, v43
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:5632
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v41, v62, v58, v41
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v41, v63, v59, v41
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v41, v9, v60, v41
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v41, v10, v61, v41
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:6144
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v42, v62, v58, v42
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v42, v63, v59, v42
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v42, v9, v60, v42
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v42, v10, v61, v42
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:6656
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v8, v62, v58, v8
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v8, v63, v59, v8
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v8, v9, v60, v8
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v8, v10, v61, v8
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:7168
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v7, v62, v58, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v63, v59, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v9, v60, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v10, v61, v7
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:7680
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v6, v62, v58, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v63, v59, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v9, v60, v6
	;;#ASMEND
	v_lshrrev_b32_e32 v9, s9, v56
	v_lshrrev_b32_e32 v55, s10, v56
	;;#ASMSTART
	v_pk_fma_f16 v6, v10, v61, v6
	;;#ASMEND
	v_lshrrev_b32_e32 v10, s9, v57
	v_lshrrev_b32_e32 v56, s10, v57
	;;#ASMSTART
	v_and_or_b32 v9, v9, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v57, v55, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v55, v9, v38
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:16
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v53, v55, v59, v53
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v10, v10, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v58, v56, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v56, v10, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v53, v56, v60, v53
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v57, v57, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v53, v57, v61, v53
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v58, v58, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v53, v58, v62, v53
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:528
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v52, v55, v59, v52
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v52, v56, v60, v52
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v52, v57, v61, v52
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v52, v58, v62, v52
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:1040
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v51, v55, v59, v51
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v51, v56, v60, v51
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v51, v57, v61, v51
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v51, v58, v62, v51
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:1552
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v50, v55, v59, v50
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v50, v56, v60, v50
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v50, v57, v61, v50
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v50, v58, v62, v50
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:2064
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v49, v55, v59, v49
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v49, v56, v60, v49
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v49, v57, v61, v49
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v49, v58, v62, v49
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:2576
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v48, v55, v59, v48
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v48, v56, v60, v48
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v48, v57, v61, v48
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v48, v58, v62, v48
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:3088
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v47, v55, v59, v47
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v47, v56, v60, v47
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v47, v57, v61, v47
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v47, v58, v62, v47
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:3600
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v46, v55, v59, v46
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v46, v56, v60, v46
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v46, v57, v61, v46
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v46, v58, v62, v46
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:4112
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v45, v55, v59, v45
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v45, v56, v60, v45
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v45, v57, v61, v45
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v45, v58, v62, v45
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:4624
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v44, v55, v59, v44
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v44, v56, v60, v44
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v44, v57, v61, v44
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v44, v58, v62, v44
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:5136
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v43, v55, v59, v43
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v43, v56, v60, v43
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v43, v57, v61, v43
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v43, v58, v62, v43
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:5648
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v41, v55, v59, v41
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v41, v56, v60, v41
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v41, v57, v61, v41
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v41, v58, v62, v41
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:6160
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v42, v55, v59, v42
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v42, v56, v60, v42
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v42, v57, v61, v42
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v42, v58, v62, v42
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:6672
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v8, v55, v59, v8
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v8, v56, v60, v8
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v8, v57, v61, v8
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v8, v58, v62, v8
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:7184
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v7, v55, v59, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v56, v60, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v57, v61, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v58, v62, v7
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:7696
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v6, v55, v59, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v56, v60, v6
	;;#ASMEND
	s_mov_b32 s13, 1
	;;#ASMSTART
	v_pk_fma_f16 v6, v57, v61, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v58, v62, v6
	;;#ASMEND
	s_cbranch_vccnz .LBB1_13
; %bb.14:                               ;   in Loop: Header=BB1_12 Depth=2
	s_lshl_b32 s9, s8, 3
	s_lshl2_add_u32 s8, s8, 0
	v_bfe_u32 v9, v2, s9, 6
	s_and_b32 s7, s7, exec_lo
	s_cselect_b32 s7, 1, 0
	s_cmp_lg_u32 s7, 1
	v_cvt_f32_ubyte0_e32 v9, v9
	s_mov_b32 s7, 0
	v_mul_f32_e32 v54, v1, v9
	;;#ASMSTART
	v_fma_mix_f32 v26, v54, v53, v26 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v26, v54, v53, v26 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	v_add_nc_u32_e64 v53, 0x2000, s8
	;;#ASMSTART
	v_fma_mix_f32 v18, v54, v45, v18 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v17, v54, v44, v17 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v18, v54, v45, v18 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v17, v54, v44, v17 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[44:45], v53 offset0:64 offset1:72
	v_bfe_u32 v9, v3, s9, 6
	;;#ASMSTART
	v_fma_mix_f32 v25, v54, v52, v25 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v25, v54, v52, v25 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v24, v54, v51, v24 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v23, v54, v50, v23 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	v_cvt_f32_ubyte0_e32 v9, v9
	;;#ASMSTART
	v_fma_mix_f32 v22, v54, v49, v22 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v21, v54, v48, v21 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v20, v54, v47, v20 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v19, v54, v46, v19 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	v_mul_f32_e64 v52, -v5, v9
	;;#ASMSTART
	v_fma_mix_f32 v16, v54, v43, v16 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v15, v54, v41, v15 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v14, v54, v42, v14 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v12, v54, v7, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v11, v54, v6, v11 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[55:56], v53 offset1:8
	;;#ASMSTART
	v_fma_mix_f32 v24, v54, v51, v24 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v23, v54, v50, v23 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[50:51], v53 offset0:16 offset1:24
	;;#ASMSTART
	v_fma_mix_f32 v22, v54, v49, v22 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v21, v54, v48, v21 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[48:49], v53 offset0:32 offset1:40
	;;#ASMSTART
	v_fma_mix_f32 v20, v54, v47, v20 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v19, v54, v46, v19 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[46:47], v53 offset0:48 offset1:56
	s_waitcnt lgkmcnt(4)
	v_fmac_f32_e32 v18, v52, v44
	;;#ASMSTART
	v_fma_mix_f32 v16, v54, v43, v16 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v15, v54, v41, v15 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[43:44], v53 offset0:80 offset1:88
	;;#ASMSTART
	v_fma_mix_f32 v14, v54, v42, v14 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[41:42], v53 offset0:96 offset1:104
	;;#ASMSTART
	v_fma_mix_f32 v12, v54, v7, v12 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v11, v54, v6, v11 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[6:7], v53 offset0:112 offset1:120
	;;#ASMSTART
	v_fma_mix_f32 v13, v54, v8, v13 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v13, v54, v8, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	s_waitcnt lgkmcnt(6)
	v_fmac_f32_e32 v26, v52, v55
	v_fmac_f32_e32 v25, v52, v56
	s_waitcnt lgkmcnt(5)
	v_fmac_f32_e32 v24, v52, v50
	v_fmac_f32_e32 v23, v52, v51
	v_fmac_f32_e32 v17, v52, v45
	s_waitcnt lgkmcnt(4)
	v_fmac_f32_e32 v22, v52, v48
	v_fmac_f32_e32 v21, v52, v49
	s_mov_b32 s8, 1
	s_waitcnt lgkmcnt(3)
	v_fmac_f32_e32 v20, v52, v46
	v_fmac_f32_e32 v19, v52, v47
	s_waitcnt lgkmcnt(2)
	v_fmac_f32_e32 v16, v52, v43
	v_fmac_f32_e32 v15, v52, v44
	s_waitcnt lgkmcnt(1)
	v_fmac_f32_e32 v14, v52, v41
	v_fmac_f32_e32 v13, v52, v42
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v12, v52, v6
	v_fmac_f32_e32 v11, v52, v7
	s_cbranch_scc1 .LBB1_12
; %bb.15:                               ;   in Loop: Header=BB1_4 Depth=1
	s_or_b32 s7, s6, 2
	s_mov_b32 s9, 0
	s_mov_b32 s8, -1
.LBB1_16:                               ;   Parent Loop BB1_4 Depth=1
                                        ; =>  This Loop Header: Depth=2
                                        ;       Child Loop BB1_17 Depth 3
	v_mov_b32_e32 v41, 0
	v_mov_b32_e32 v43, 0
	v_mov_b32_e32 v44, 0
	v_mov_b32_e32 v45, 0
	v_mov_b32_e32 v46, 0
	v_mov_b32_e32 v47, 0
	v_mov_b32_e32 v48, 0
	v_mov_b32_e32 v49, 0
	v_mov_b32_e32 v50, 0
	v_mov_b32_e32 v51, 0
	v_mov_b32_e32 v52, 0
	v_mov_b32_e32 v53, 0
	v_mov_b32_e32 v42, 0
	v_mov_b32_e32 v8, 0
	v_mov_b32_e32 v7, 0
	v_mov_b32_e32 v6, 0
	s_lshl_b32 s10, s9, 2
	s_xor_b32 s8, s8, -1
	s_lshl_b32 s11, s9, 5
	s_or_b32 s12, s10, 8
	s_mov_b32 s21, -1
	s_mov_b32 s19, 0
.LBB1_17:                               ;   Parent Loop BB1_4 Depth=1
                                        ;     Parent Loop BB1_16 Depth=2
                                        ; =>    This Inner Loop Header: Depth=3
	s_and_b32 s13, s21, exec_lo
	s_cselect_b32 s13, 1, 0
	s_or_b32 s21, s19, s7
	s_lshl4_add_u32 s19, s19, s11
	s_mul_hi_i32 s23, s21, s20
	s_mul_i32 s22, s21, s20
	s_lshl1_add_u32 s19, s19, 0
	s_lshl_b64 s[22:23], s[22:23], 4
	s_mov_b32 s21, 0
	v_add_co_u32 v54, vcc_lo, v29, s22
	v_add_co_ci_u32_e32 v55, vcc_lo, s23, v30, vcc_lo
	s_cmp_lg_u32 s13, 1
	s_waitcnt_vscnt null, 0x0
	global_load_dwordx4 v[54:57], v[54:55], off
	s_waitcnt vmcnt(0)
	v_lshrrev_b32_e32 v9, s10, v54
	v_lshrrev_b32_e32 v54, s12, v54
	;;#ASMSTART
	v_and_or_b32 v54, v54, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v62, v54, v38
	;;#ASMEND
	v_mov_b32_e32 v54, s19
	;;#ASMSTART
	v_and_or_b32 v9, v9, v36, v37
	;;#ASMEND
	v_lshrrev_b32_e32 v10, s10, v55
	;;#ASMSTART
	v_and_or_b32 v10, v10, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v9, v9, v38
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:128
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v53, v9, v58, v53
	;;#ASMEND
	v_lshrrev_b32_e32 v55, s12, v55
	;;#ASMSTART
	v_pk_add_f16 v10, v10, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v53, v10, v59, v53
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v55, v55, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v53, v62, v60, v53
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v55, v55, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v53, v55, v61, v53
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:640
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v52, v9, v58, v52
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v52, v10, v59, v52
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v52, v62, v60, v52
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v52, v55, v61, v52
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:1152
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v51, v9, v58, v51
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v51, v10, v59, v51
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v51, v62, v60, v51
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v51, v55, v61, v51
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:1664
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v50, v9, v58, v50
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v50, v10, v59, v50
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v50, v62, v60, v50
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v50, v55, v61, v50
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:2176
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v49, v9, v58, v49
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v49, v10, v59, v49
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v49, v62, v60, v49
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v49, v55, v61, v49
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:2688
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v48, v9, v58, v48
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v48, v10, v59, v48
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v48, v62, v60, v48
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v48, v55, v61, v48
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:3200
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v47, v9, v58, v47
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v47, v10, v59, v47
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v47, v62, v60, v47
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v47, v55, v61, v47
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:3712
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v46, v9, v58, v46
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v46, v10, v59, v46
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v46, v62, v60, v46
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v46, v55, v61, v46
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:4224
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v45, v9, v58, v45
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v45, v10, v59, v45
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v45, v62, v60, v45
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v45, v55, v61, v45
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:4736
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v44, v9, v58, v44
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v44, v10, v59, v44
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v44, v62, v60, v44
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v44, v55, v61, v44
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:5248
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v43, v9, v58, v43
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v43, v10, v59, v43
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v43, v62, v60, v43
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v43, v55, v61, v43
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:5760
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v41, v9, v58, v41
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v41, v10, v59, v41
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v41, v62, v60, v41
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v41, v55, v61, v41
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:6272
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v42, v9, v58, v42
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v42, v10, v59, v42
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v42, v62, v60, v42
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v42, v55, v61, v42
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:6784
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v8, v9, v58, v8
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v8, v10, v59, v8
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v8, v62, v60, v8
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v8, v55, v61, v8
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:7296
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v7, v9, v58, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v10, v59, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v62, v60, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v55, v61, v7
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:7808
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v6, v9, v58, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v10, v59, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v62, v60, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v55, v61, v6
	;;#ASMEND
	v_lshrrev_b32_e32 v9, s10, v56
	v_lshrrev_b32_e32 v55, s12, v56
	v_lshrrev_b32_e32 v10, s10, v57
	v_lshrrev_b32_e32 v56, s12, v57
	;;#ASMSTART
	v_and_or_b32 v9, v9, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v57, v55, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v55, v9, v38
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:144
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v53, v55, v59, v53
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v10, v10, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v58, v56, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v56, v10, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v53, v56, v60, v53
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v57, v57, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v53, v57, v61, v53
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v58, v58, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v53, v58, v62, v53
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:656
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v52, v55, v59, v52
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v52, v56, v60, v52
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v52, v57, v61, v52
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v52, v58, v62, v52
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:1168
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v51, v55, v59, v51
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v51, v56, v60, v51
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v51, v57, v61, v51
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v51, v58, v62, v51
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:1680
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v50, v55, v59, v50
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v50, v56, v60, v50
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v50, v57, v61, v50
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v50, v58, v62, v50
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:2192
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v49, v55, v59, v49
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v49, v56, v60, v49
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v49, v57, v61, v49
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v49, v58, v62, v49
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:2704
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v48, v55, v59, v48
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v48, v56, v60, v48
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v48, v57, v61, v48
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v48, v58, v62, v48
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:3216
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v47, v55, v59, v47
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v47, v56, v60, v47
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v47, v57, v61, v47
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v47, v58, v62, v47
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:3728
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v46, v55, v59, v46
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v46, v56, v60, v46
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v46, v57, v61, v46
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v46, v58, v62, v46
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:4240
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v45, v55, v59, v45
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v45, v56, v60, v45
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v45, v57, v61, v45
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v45, v58, v62, v45
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:4752
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v44, v55, v59, v44
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v44, v56, v60, v44
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v44, v57, v61, v44
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v44, v58, v62, v44
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:5264
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v43, v55, v59, v43
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v43, v56, v60, v43
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v43, v57, v61, v43
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v43, v58, v62, v43
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:5776
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v41, v55, v59, v41
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v41, v56, v60, v41
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v41, v57, v61, v41
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v41, v58, v62, v41
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:6288
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v42, v55, v59, v42
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v42, v56, v60, v42
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v42, v57, v61, v42
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v42, v58, v62, v42
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:6800
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v8, v55, v59, v8
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v8, v56, v60, v8
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v8, v57, v61, v8
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v8, v58, v62, v8
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:7312
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v7, v55, v59, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v56, v60, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v57, v61, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v58, v62, v7
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:7824
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v6, v55, v59, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v56, v60, v6
	;;#ASMEND
	s_mov_b32 s19, 1
	;;#ASMSTART
	v_pk_fma_f16 v6, v57, v61, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v58, v62, v6
	;;#ASMEND
	s_cbranch_scc0 .LBB1_17
; %bb.18:                               ;   in Loop: Header=BB1_16 Depth=2
	s_lshl_b32 s10, s9, 3
	s_lshl2_add_u32 s9, s9, 0
	s_or_b32 s10, s10, 16
	s_and_b32 vcc_lo, exec_lo, s8
	v_bfe_u32 v9, v2, s10, 6
	s_mov_b32 s8, 0
	v_cvt_f32_ubyte0_e32 v9, v9
	v_mul_f32_e32 v54, v1, v9
	;;#ASMSTART
	v_fma_mix_f32 v26, v54, v53, v26 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v26, v54, v53, v26 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	v_add_nc_u32_e64 v53, 0x2000, s9
	;;#ASMSTART
	v_fma_mix_f32 v18, v54, v45, v18 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v17, v54, v44, v17 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v18, v54, v45, v18 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v17, v54, v44, v17 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[44:45], v53 offset0:66 offset1:74
	v_bfe_u32 v9, v3, s10, 6
	;;#ASMSTART
	v_fma_mix_f32 v25, v54, v52, v25 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v25, v54, v52, v25 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v24, v54, v51, v24 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v23, v54, v50, v23 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	v_cvt_f32_ubyte0_e32 v9, v9
	;;#ASMSTART
	v_fma_mix_f32 v22, v54, v49, v22 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v21, v54, v48, v21 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v20, v54, v47, v20 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v19, v54, v46, v19 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	v_mul_f32_e64 v52, -v5, v9
	;;#ASMSTART
	v_fma_mix_f32 v16, v54, v43, v16 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v15, v54, v41, v15 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v14, v54, v42, v14 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v12, v54, v7, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v11, v54, v6, v11 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[55:56], v53 offset0:2 offset1:10
	;;#ASMSTART
	v_fma_mix_f32 v24, v54, v51, v24 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v23, v54, v50, v23 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[50:51], v53 offset0:18 offset1:26
	;;#ASMSTART
	v_fma_mix_f32 v22, v54, v49, v22 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v21, v54, v48, v21 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[48:49], v53 offset0:34 offset1:42
	;;#ASMSTART
	v_fma_mix_f32 v20, v54, v47, v20 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v19, v54, v46, v19 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[46:47], v53 offset0:50 offset1:58
	s_waitcnt lgkmcnt(4)
	v_fmac_f32_e32 v18, v52, v44
	;;#ASMSTART
	v_fma_mix_f32 v16, v54, v43, v16 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v15, v54, v41, v15 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[43:44], v53 offset0:82 offset1:90
	;;#ASMSTART
	v_fma_mix_f32 v14, v54, v42, v14 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[41:42], v53 offset0:98 offset1:106
	;;#ASMSTART
	v_fma_mix_f32 v12, v54, v7, v12 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v11, v54, v6, v11 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[6:7], v53 offset0:114 offset1:122
	;;#ASMSTART
	v_fma_mix_f32 v13, v54, v8, v13 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v13, v54, v8, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	s_waitcnt lgkmcnt(6)
	v_fmac_f32_e32 v26, v52, v55
	v_fmac_f32_e32 v25, v52, v56
	s_waitcnt lgkmcnt(5)
	v_fmac_f32_e32 v24, v52, v50
	v_fmac_f32_e32 v23, v52, v51
	v_fmac_f32_e32 v17, v52, v45
	s_waitcnt lgkmcnt(4)
	v_fmac_f32_e32 v22, v52, v48
	v_fmac_f32_e32 v21, v52, v49
	s_mov_b32 s9, 1
	s_waitcnt lgkmcnt(3)
	v_fmac_f32_e32 v20, v52, v46
	v_fmac_f32_e32 v19, v52, v47
	s_waitcnt lgkmcnt(2)
	v_fmac_f32_e32 v16, v52, v43
	v_fmac_f32_e32 v15, v52, v44
	s_waitcnt lgkmcnt(1)
	v_fmac_f32_e32 v14, v52, v41
	v_fmac_f32_e32 v13, v52, v42
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v12, v52, v6
	v_fmac_f32_e32 v11, v52, v7
	s_cbranch_vccz .LBB1_16
; %bb.19:                               ;   in Loop: Header=BB1_4 Depth=1
	s_or_b32 s7, s6, 4
	s_mov_b32 s9, 0
	s_mov_b32 s10, -1
.LBB1_20:                               ;   Parent Loop BB1_4 Depth=1
                                        ; =>  This Loop Header: Depth=2
                                        ;       Child Loop BB1_21 Depth 3
	v_mov_b32_e32 v41, 0
	v_mov_b32_e32 v43, 0
	v_mov_b32_e32 v44, 0
	v_mov_b32_e32 v45, 0
	v_mov_b32_e32 v46, 0
	v_mov_b32_e32 v47, 0
	v_mov_b32_e32 v48, 0
	v_mov_b32_e32 v49, 0
	v_mov_b32_e32 v50, 0
	v_mov_b32_e32 v51, 0
	v_mov_b32_e32 v52, 0
	v_mov_b32_e32 v53, 0
	v_mov_b32_e32 v42, 0
	v_mov_b32_e32 v8, 0
	v_mov_b32_e32 v7, 0
	v_mov_b32_e32 v6, 0
	s_xor_b32 s8, s10, -1
	s_lshl_b32 s10, s9, 2
	s_lshl_b32 s11, s9, 5
	s_or_b32 s12, s10, 8
	s_mov_b32 s21, -1
	s_mov_b32 s19, 0
.LBB1_21:                               ;   Parent Loop BB1_4 Depth=1
                                        ;     Parent Loop BB1_20 Depth=2
                                        ; =>    This Inner Loop Header: Depth=3
	s_and_b32 s13, s21, exec_lo
	s_cselect_b32 s13, 1, 0
	s_or_b32 s21, s19, s7
	s_lshl4_add_u32 s19, s19, s11
	s_mul_hi_i32 s23, s21, s20
	s_mul_i32 s22, s21, s20
	s_lshl1_add_u32 s19, s19, 0
	s_lshl_b64 s[22:23], s[22:23], 4
	s_mov_b32 s21, 0
	v_add_co_u32 v54, vcc_lo, v29, s22
	v_add_co_ci_u32_e32 v55, vcc_lo, s23, v30, vcc_lo
	s_cmp_lg_u32 s13, 1
	s_waitcnt_vscnt null, 0x0
	global_load_dwordx4 v[54:57], v[54:55], off
	s_waitcnt vmcnt(0)
	v_lshrrev_b32_e32 v9, s10, v54
	v_lshrrev_b32_e32 v54, s12, v54
	;;#ASMSTART
	v_and_or_b32 v54, v54, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v62, v54, v38
	;;#ASMEND
	v_mov_b32_e32 v54, s19
	;;#ASMSTART
	v_and_or_b32 v9, v9, v36, v37
	;;#ASMEND
	v_lshrrev_b32_e32 v10, s10, v55
	;;#ASMSTART
	v_and_or_b32 v10, v10, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v9, v9, v38
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:256
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v53, v9, v58, v53
	;;#ASMEND
	v_lshrrev_b32_e32 v55, s12, v55
	;;#ASMSTART
	v_pk_add_f16 v10, v10, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v53, v10, v59, v53
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v55, v55, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v53, v62, v60, v53
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v55, v55, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v53, v55, v61, v53
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:768
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v52, v9, v58, v52
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v52, v10, v59, v52
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v52, v62, v60, v52
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v52, v55, v61, v52
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:1280
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v51, v9, v58, v51
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v51, v10, v59, v51
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v51, v62, v60, v51
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v51, v55, v61, v51
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:1792
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v50, v9, v58, v50
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v50, v10, v59, v50
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v50, v62, v60, v50
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v50, v55, v61, v50
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:2304
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v49, v9, v58, v49
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v49, v10, v59, v49
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v49, v62, v60, v49
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v49, v55, v61, v49
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:2816
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v48, v9, v58, v48
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v48, v10, v59, v48
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v48, v62, v60, v48
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v48, v55, v61, v48
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:3328
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v47, v9, v58, v47
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v47, v10, v59, v47
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v47, v62, v60, v47
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v47, v55, v61, v47
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:3840
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v46, v9, v58, v46
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v46, v10, v59, v46
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v46, v62, v60, v46
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v46, v55, v61, v46
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:4352
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v45, v9, v58, v45
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v45, v10, v59, v45
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v45, v62, v60, v45
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v45, v55, v61, v45
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:4864
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v44, v9, v58, v44
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v44, v10, v59, v44
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v44, v62, v60, v44
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v44, v55, v61, v44
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:5376
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v43, v9, v58, v43
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v43, v10, v59, v43
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v43, v62, v60, v43
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v43, v55, v61, v43
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:5888
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v41, v9, v58, v41
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v41, v10, v59, v41
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v41, v62, v60, v41
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v41, v55, v61, v41
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:6400
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v42, v9, v58, v42
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v42, v10, v59, v42
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v42, v62, v60, v42
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v42, v55, v61, v42
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:6912
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v8, v9, v58, v8
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v8, v10, v59, v8
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v8, v62, v60, v8
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v8, v55, v61, v8
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:7424
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v7, v9, v58, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v10, v59, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v62, v60, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v55, v61, v7
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:7936
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v6, v9, v58, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v10, v59, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v62, v60, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v55, v61, v6
	;;#ASMEND
	v_lshrrev_b32_e32 v9, s10, v56
	v_lshrrev_b32_e32 v55, s12, v56
	v_lshrrev_b32_e32 v10, s10, v57
	v_lshrrev_b32_e32 v56, s12, v57
	;;#ASMSTART
	v_and_or_b32 v9, v9, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v57, v55, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v55, v9, v38
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:272
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v53, v55, v59, v53
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v10, v10, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v58, v56, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v56, v10, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v53, v56, v60, v53
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v57, v57, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v53, v57, v61, v53
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v58, v58, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v53, v58, v62, v53
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:784
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v52, v55, v59, v52
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v52, v56, v60, v52
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v52, v57, v61, v52
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v52, v58, v62, v52
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:1296
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v51, v55, v59, v51
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v51, v56, v60, v51
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v51, v57, v61, v51
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v51, v58, v62, v51
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:1808
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v50, v55, v59, v50
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v50, v56, v60, v50
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v50, v57, v61, v50
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v50, v58, v62, v50
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:2320
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v49, v55, v59, v49
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v49, v56, v60, v49
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v49, v57, v61, v49
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v49, v58, v62, v49
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:2832
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v48, v55, v59, v48
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v48, v56, v60, v48
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v48, v57, v61, v48
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v48, v58, v62, v48
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:3344
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v47, v55, v59, v47
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v47, v56, v60, v47
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v47, v57, v61, v47
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v47, v58, v62, v47
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:3856
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v46, v55, v59, v46
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v46, v56, v60, v46
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v46, v57, v61, v46
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v46, v58, v62, v46
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:4368
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v45, v55, v59, v45
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v45, v56, v60, v45
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v45, v57, v61, v45
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v45, v58, v62, v45
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:4880
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v44, v55, v59, v44
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v44, v56, v60, v44
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v44, v57, v61, v44
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v44, v58, v62, v44
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:5392
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v43, v55, v59, v43
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v43, v56, v60, v43
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v43, v57, v61, v43
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v43, v58, v62, v43
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:5904
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v41, v55, v59, v41
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v41, v56, v60, v41
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v41, v57, v61, v41
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v41, v58, v62, v41
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:6416
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v42, v55, v59, v42
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v42, v56, v60, v42
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v42, v57, v61, v42
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v42, v58, v62, v42
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:6928
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v8, v55, v59, v8
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v8, v56, v60, v8
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v8, v57, v61, v8
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v8, v58, v62, v8
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:7440
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v7, v55, v59, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v56, v60, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v57, v61, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v58, v62, v7
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:7952
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v6, v55, v59, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v56, v60, v6
	;;#ASMEND
	s_mov_b32 s19, 1
	;;#ASMSTART
	v_pk_fma_f16 v6, v57, v61, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v58, v62, v6
	;;#ASMEND
	s_cbranch_scc0 .LBB1_21
; %bb.22:                               ;   in Loop: Header=BB1_20 Depth=2
	s_lshl_b32 s10, s9, 3
	s_lshl2_add_u32 s9, s9, 0
	s_or_b32 s11, s10, 6
	v_bfe_u32 v10, v4, s10, 4
	v_lshrrev_b32_e32 v9, s11, v2
	s_or_b32 s10, s10, 4
	s_and_b32 vcc_lo, exec_lo, s8
	v_lshlrev_b32_e32 v9, 4, v9
	v_and_or_b32 v9, v9, 48, v10
	v_lshrrev_b32_e32 v10, s11, v3
	v_cvt_f32_ubyte0_e32 v9, v9
	v_lshlrev_b32_e32 v10, 4, v10
	v_mul_f32_e32 v54, v1, v9
	;;#ASMSTART
	v_fma_mix_f32 v26, v54, v53, v26 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v26, v54, v53, v26 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	v_add_nc_u32_e64 v53, 0x2000, s9
	;;#ASMSTART
	v_fma_mix_f32 v25, v54, v52, v25 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v24, v54, v51, v24 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v23, v54, v50, v23 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v22, v54, v49, v22 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v21, v54, v48, v21 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v20, v54, v47, v20 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v19, v54, v46, v19 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v18, v54, v45, v18 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v17, v54, v44, v17 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v16, v54, v43, v16 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v15, v54, v41, v15 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v14, v54, v42, v14 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v13, v54, v8, v13 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v12, v54, v7, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	v_bfe_u32 v9, v4, s10, 4
	ds_read2_b32 v[56:57], v53 offset0:4 offset1:12
	;;#ASMSTART
	v_fma_mix_f32 v25, v54, v52, v25 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v24, v54, v51, v24 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[51:52], v53 offset0:20 offset1:28
	;;#ASMSTART
	v_fma_mix_f32 v23, v54, v50, v23 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v22, v54, v49, v22 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[49:50], v53 offset0:36 offset1:44
	;;#ASMSTART
	v_fma_mix_f32 v21, v54, v48, v21 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v20, v54, v47, v20 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[47:48], v53 offset0:52 offset1:60
	;;#ASMSTART
	v_fma_mix_f32 v19, v54, v46, v19 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v18, v54, v45, v18 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[45:46], v53 offset0:68 offset1:76
	;;#ASMSTART
	v_fma_mix_f32 v17, v54, v44, v17 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v16, v54, v43, v16 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[43:44], v53 offset0:84 offset1:92
	;;#ASMSTART
	v_fma_mix_f32 v15, v54, v41, v15 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v14, v54, v42, v14 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[41:42], v53 offset0:100 offset1:108
	;;#ASMSTART
	v_fma_mix_f32 v13, v54, v8, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v12, v54, v7, v12 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[7:8], v53 offset0:116 offset1:124
	v_and_or_b32 v9, v10, 48, v9
	;;#ASMSTART
	v_fma_mix_f32 v11, v54, v6, v11 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v11, v54, v6, v11 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	s_mov_b32 s9, 1
	s_mov_b32 s10, 0
	v_cvt_f32_ubyte0_e32 v9, v9
	v_mul_f32_e64 v55, -v5, v9
	s_waitcnt lgkmcnt(7)
	v_fmac_f32_e32 v26, v55, v56
	v_fmac_f32_e32 v25, v55, v57
	s_waitcnt lgkmcnt(6)
	v_fmac_f32_e32 v24, v55, v51
	v_fmac_f32_e32 v23, v55, v52
	s_waitcnt lgkmcnt(5)
	v_fmac_f32_e32 v22, v55, v49
	v_fmac_f32_e32 v21, v55, v50
	s_waitcnt lgkmcnt(4)
	v_fmac_f32_e32 v20, v55, v47
	v_fmac_f32_e32 v19, v55, v48
	s_waitcnt lgkmcnt(3)
	v_fmac_f32_e32 v18, v55, v45
	v_fmac_f32_e32 v17, v55, v46
	s_waitcnt lgkmcnt(2)
	v_fmac_f32_e32 v16, v55, v43
	v_fmac_f32_e32 v15, v55, v44
	s_waitcnt lgkmcnt(1)
	v_fmac_f32_e32 v14, v55, v41
	v_fmac_f32_e32 v13, v55, v42
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v12, v55, v7
	v_fmac_f32_e32 v11, v55, v8
	s_cbranch_vccz .LBB1_20
; %bb.23:                               ;   in Loop: Header=BB1_4 Depth=1
	s_or_b32 s6, s6, 6
	s_mov_b32 s8, 0
	s_mov_b32 s7, -1
.LBB1_24:                               ;   Parent Loop BB1_4 Depth=1
                                        ; =>  This Loop Header: Depth=2
                                        ;       Child Loop BB1_25 Depth 3
	v_mov_b32_e32 v41, 0
	v_mov_b32_e32 v43, 0
	v_mov_b32_e32 v44, 0
	v_mov_b32_e32 v45, 0
	v_mov_b32_e32 v46, 0
	v_mov_b32_e32 v47, 0
	v_mov_b32_e32 v48, 0
	v_mov_b32_e32 v49, 0
	v_mov_b32_e32 v50, 0
	v_mov_b32_e32 v51, 0
	v_mov_b32_e32 v52, 0
	v_mov_b32_e32 v53, 0
	v_mov_b32_e32 v42, 0
	v_mov_b32_e32 v8, 0
	v_mov_b32_e32 v7, 0
	v_mov_b32_e32 v6, 0
	s_lshl_b32 s9, s8, 2
	s_xor_b32 s7, s7, -1
	s_lshl_b32 s10, s8, 5
	s_or_b32 s11, s9, 8
	s_mov_b32 s19, -1
	s_mov_b32 s13, 0
.LBB1_25:                               ;   Parent Loop BB1_4 Depth=1
                                        ;     Parent Loop BB1_24 Depth=2
                                        ; =>    This Inner Loop Header: Depth=3
	s_and_b32 s12, s19, exec_lo
	s_cselect_b32 s12, 1, 0
	s_or_b32 s19, s13, s6
	s_lshl4_add_u32 s13, s13, s10
	s_mul_hi_i32 s23, s19, s20
	s_mul_i32 s22, s19, s20
	s_lshl1_add_u32 s13, s13, 0
	s_lshl_b64 s[22:23], s[22:23], 4
	s_mov_b32 s19, 0
	v_add_co_u32 v54, vcc_lo, v29, s22
	v_add_co_ci_u32_e32 v55, vcc_lo, s23, v30, vcc_lo
	s_cmp_lg_u32 s12, 1
	s_waitcnt_vscnt null, 0x0
	global_load_dwordx4 v[54:57], v[54:55], off
	s_waitcnt vmcnt(0)
	v_lshrrev_b32_e32 v9, s9, v54
	v_lshrrev_b32_e32 v54, s11, v54
	;;#ASMSTART
	v_and_or_b32 v54, v54, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v62, v54, v38
	;;#ASMEND
	v_mov_b32_e32 v54, s13
	;;#ASMSTART
	v_and_or_b32 v9, v9, v36, v37
	;;#ASMEND
	v_lshrrev_b32_e32 v10, s9, v55
	;;#ASMSTART
	v_and_or_b32 v10, v10, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v9, v9, v38
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:384
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v53, v9, v58, v53
	;;#ASMEND
	v_lshrrev_b32_e32 v55, s11, v55
	;;#ASMSTART
	v_pk_add_f16 v10, v10, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v53, v10, v59, v53
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v55, v55, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v53, v62, v60, v53
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v55, v55, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v53, v55, v61, v53
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:896
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v52, v9, v58, v52
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v52, v10, v59, v52
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v52, v62, v60, v52
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v52, v55, v61, v52
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:1408
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v51, v9, v58, v51
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v51, v10, v59, v51
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v51, v62, v60, v51
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v51, v55, v61, v51
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:1920
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v50, v9, v58, v50
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v50, v10, v59, v50
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v50, v62, v60, v50
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v50, v55, v61, v50
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:2432
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v49, v9, v58, v49
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v49, v10, v59, v49
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v49, v62, v60, v49
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v49, v55, v61, v49
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:2944
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v48, v9, v58, v48
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v48, v10, v59, v48
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v48, v62, v60, v48
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v48, v55, v61, v48
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:3456
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v47, v9, v58, v47
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v47, v10, v59, v47
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v47, v62, v60, v47
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v47, v55, v61, v47
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:3968
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v46, v9, v58, v46
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v46, v10, v59, v46
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v46, v62, v60, v46
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v46, v55, v61, v46
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:4480
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v45, v9, v58, v45
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v45, v10, v59, v45
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v45, v62, v60, v45
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v45, v55, v61, v45
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:4992
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v44, v9, v58, v44
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v44, v10, v59, v44
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v44, v62, v60, v44
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v44, v55, v61, v44
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:5504
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v43, v9, v58, v43
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v43, v10, v59, v43
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v43, v62, v60, v43
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v43, v55, v61, v43
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:6016
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v41, v9, v58, v41
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v41, v10, v59, v41
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v41, v62, v60, v41
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v41, v55, v61, v41
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:6528
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v42, v9, v58, v42
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v42, v10, v59, v42
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v42, v62, v60, v42
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v42, v55, v61, v42
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:7040
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v8, v9, v58, v8
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v8, v10, v59, v8
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v8, v62, v60, v8
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v8, v55, v61, v8
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:7552
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v7, v9, v58, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v10, v59, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v62, v60, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v55, v61, v7
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:8064
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v6, v9, v58, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v10, v59, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v62, v60, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v55, v61, v6
	;;#ASMEND
	v_lshrrev_b32_e32 v9, s9, v56
	v_lshrrev_b32_e32 v55, s11, v56
	v_lshrrev_b32_e32 v10, s9, v57
	v_lshrrev_b32_e32 v56, s11, v57
	;;#ASMSTART
	v_and_or_b32 v9, v9, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v57, v55, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v55, v9, v38
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:400
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v53, v55, v59, v53
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v10, v10, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v58, v56, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v56, v10, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v53, v56, v60, v53
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v57, v57, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v53, v57, v61, v53
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v58, v58, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v53, v58, v62, v53
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:912
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v52, v55, v59, v52
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v52, v56, v60, v52
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v52, v57, v61, v52
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v52, v58, v62, v52
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:1424
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v51, v55, v59, v51
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v51, v56, v60, v51
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v51, v57, v61, v51
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v51, v58, v62, v51
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:1936
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v50, v55, v59, v50
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v50, v56, v60, v50
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v50, v57, v61, v50
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v50, v58, v62, v50
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:2448
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v49, v55, v59, v49
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v49, v56, v60, v49
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v49, v57, v61, v49
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v49, v58, v62, v49
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:2960
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v48, v55, v59, v48
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v48, v56, v60, v48
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v48, v57, v61, v48
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v48, v58, v62, v48
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:3472
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v47, v55, v59, v47
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v47, v56, v60, v47
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v47, v57, v61, v47
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v47, v58, v62, v47
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:3984
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v46, v55, v59, v46
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v46, v56, v60, v46
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v46, v57, v61, v46
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v46, v58, v62, v46
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:4496
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v45, v55, v59, v45
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v45, v56, v60, v45
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v45, v57, v61, v45
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v45, v58, v62, v45
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:5008
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v44, v55, v59, v44
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v44, v56, v60, v44
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v44, v57, v61, v44
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v44, v58, v62, v44
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:5520
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v43, v55, v59, v43
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v43, v56, v60, v43
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v43, v57, v61, v43
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v43, v58, v62, v43
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:6032
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v41, v55, v59, v41
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v41, v56, v60, v41
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v41, v57, v61, v41
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v41, v58, v62, v41
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:6544
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v42, v55, v59, v42
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v42, v56, v60, v42
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v42, v57, v61, v42
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v42, v58, v62, v42
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:7056
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v8, v55, v59, v8
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v8, v56, v60, v8
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v8, v57, v61, v8
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v8, v58, v62, v8
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:7568
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v7, v55, v59, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v56, v60, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v57, v61, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v58, v62, v7
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:8080
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v6, v55, v59, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v56, v60, v6
	;;#ASMEND
	s_mov_b32 s13, 1
	;;#ASMSTART
	v_pk_fma_f16 v6, v57, v61, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v58, v62, v6
	;;#ASMEND
	s_cbranch_scc0 .LBB1_25
; %bb.26:                               ;   in Loop: Header=BB1_24 Depth=2
	s_lshl_b32 s9, s8, 3
	s_lshl2_add_u32 s8, s8, 0
	s_or_b32 s10, s9, 22
	s_or_b32 s11, s9, 16
	v_lshrrev_b32_e32 v9, s10, v2
	v_bfe_u32 v10, v4, s11, 4
	s_or_b32 s9, s9, 20
	s_and_b32 vcc_lo, exec_lo, s7
	v_bfe_u32 v54, v4, s9, 4
	v_lshlrev_b32_e32 v9, 4, v9
	s_mov_b32 s7, 0
	v_and_or_b32 v9, v9, 48, v10
	v_lshrrev_b32_e32 v10, s10, v3
	v_cvt_f32_ubyte0_e32 v9, v9
	v_lshlrev_b32_e32 v10, 4, v10
	v_and_or_b32 v10, v10, 48, v54
	v_mul_f32_e32 v54, v1, v9
	;;#ASMSTART
	v_fma_mix_f32 v26, v54, v53, v26 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v26, v54, v53, v26 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	v_add_nc_u32_e64 v53, 0x2000, s8
	;;#ASMSTART
	v_fma_mix_f32 v18, v54, v45, v18 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v17, v54, v44, v17 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v18, v54, v45, v18 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v17, v54, v44, v17 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[44:45], v53 offset0:70 offset1:78
	v_cvt_f32_ubyte0_e32 v9, v10
	;;#ASMSTART
	v_fma_mix_f32 v25, v54, v52, v25 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v25, v54, v52, v25 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v24, v54, v51, v24 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v23, v54, v50, v23 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	v_mul_f32_e64 v52, -v5, v9
	;;#ASMSTART
	v_fma_mix_f32 v22, v54, v49, v22 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v21, v54, v48, v21 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v20, v54, v47, v20 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v19, v54, v46, v19 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v16, v54, v43, v16 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v15, v54, v41, v15 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v14, v54, v42, v14 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v12, v54, v7, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v11, v54, v6, v11 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[55:56], v53 offset0:6 offset1:14
	;;#ASMSTART
	v_fma_mix_f32 v24, v54, v51, v24 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v23, v54, v50, v23 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[50:51], v53 offset0:22 offset1:30
	;;#ASMSTART
	v_fma_mix_f32 v22, v54, v49, v22 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v21, v54, v48, v21 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[48:49], v53 offset0:38 offset1:46
	;;#ASMSTART
	v_fma_mix_f32 v20, v54, v47, v20 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v19, v54, v46, v19 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[46:47], v53 offset0:54 offset1:62
	s_waitcnt lgkmcnt(4)
	v_fmac_f32_e32 v18, v52, v44
	;;#ASMSTART
	v_fma_mix_f32 v16, v54, v43, v16 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v15, v54, v41, v15 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[43:44], v53 offset0:86 offset1:94
	;;#ASMSTART
	v_fma_mix_f32 v14, v54, v42, v14 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[41:42], v53 offset0:102 offset1:110
	;;#ASMSTART
	v_fma_mix_f32 v12, v54, v7, v12 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v11, v54, v6, v11 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[6:7], v53 offset0:118 offset1:126
	;;#ASMSTART
	v_fma_mix_f32 v13, v54, v8, v13 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v13, v54, v8, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	s_waitcnt lgkmcnt(6)
	v_fmac_f32_e32 v26, v52, v55
	v_fmac_f32_e32 v25, v52, v56
	s_waitcnt lgkmcnt(5)
	v_fmac_f32_e32 v24, v52, v50
	v_fmac_f32_e32 v23, v52, v51
	v_fmac_f32_e32 v17, v52, v45
	s_waitcnt lgkmcnt(4)
	v_fmac_f32_e32 v22, v52, v48
	v_fmac_f32_e32 v21, v52, v49
	s_mov_b32 s8, 1
	s_waitcnt lgkmcnt(3)
	v_fmac_f32_e32 v20, v52, v46
	v_fmac_f32_e32 v19, v52, v47
	s_waitcnt lgkmcnt(2)
	v_fmac_f32_e32 v16, v52, v43
	v_fmac_f32_e32 v15, v52, v44
	s_waitcnt lgkmcnt(1)
	v_fmac_f32_e32 v14, v52, v41
	v_fmac_f32_e32 v13, v52, v42
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v12, v52, v6
	v_fmac_f32_e32 v11, v52, v7
	s_cbranch_vccz .LBB1_24
; %bb.27:                               ;   in Loop: Header=BB1_4 Depth=1
	s_add_i32 s17, s17, 1
	s_cmp_eq_u32 s17, s18
	s_cbranch_scc0 .LBB1_4
; %bb.28:
	s_clause 0x1                            ; 8-byte Folded Reload
	s_waitcnt_vscnt null, 0x0
	buffer_load_dword v2, off, s[24:27], 0
	buffer_load_dword v3, off, s[24:27], 0 offset:4
.LBB1_29:
	s_waitcnt vmcnt(0)
	v_lshlrev_b64 v[0:1], 2, v[2:3]
	s_cmp_lt_i32 s4, s16
	s_cselect_b32 s1, -1, 0
	s_and_b32 s2, s0, s1
	s_waitcnt lgkmcnt(0)
	v_add_co_u32 v0, vcc_lo, s14, v0
	v_add_co_ci_u32_e32 v1, vcc_lo, s15, v1, vcc_lo
	s_and_saveexec_b32 s1, s2
	s_cbranch_execz .LBB1_31
; %bb.30:
	s_mul_hi_i32 s7, s3, s4
	s_mul_i32 s6, s3, s4
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v26, off
.LBB1_31:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s1
	s_or_b32 s2, s4, 1
	s_cmp_lt_i32 s2, s16
	s_cselect_b32 s1, -1, 0
	s_and_b32 s5, s0, s1
	s_and_saveexec_b32 s1, s5
	s_cbranch_execz .LBB1_33
; %bb.32:
	s_mul_hi_i32 s7, s3, s2
	s_mul_i32 s6, s3, s2
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v25, off
.LBB1_33:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s1
	s_or_b32 s2, s4, 2
	s_cmp_lt_i32 s2, s16
	s_cselect_b32 s1, -1, 0
	s_and_b32 s5, s0, s1
	s_and_saveexec_b32 s1, s5
	s_cbranch_execz .LBB1_35
; %bb.34:
	s_mul_hi_i32 s7, s3, s2
	s_mul_i32 s6, s3, s2
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v24, off
.LBB1_35:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s1
	s_or_b32 s2, s4, 3
	s_cmp_lt_i32 s2, s16
	s_cselect_b32 s1, -1, 0
	s_and_b32 s5, s0, s1
	s_and_saveexec_b32 s1, s5
	s_cbranch_execz .LBB1_37
; %bb.36:
	s_mul_hi_i32 s7, s3, s2
	s_mul_i32 s6, s3, s2
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v23, off
.LBB1_37:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s1
	s_or_b32 s2, s4, 4
	s_cmp_lt_i32 s2, s16
	s_cselect_b32 s1, -1, 0
	s_and_b32 s5, s0, s1
	s_and_saveexec_b32 s1, s5
	s_cbranch_execz .LBB1_39
; %bb.38:
	s_mul_hi_i32 s7, s3, s2
	s_mul_i32 s6, s3, s2
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v22, off
.LBB1_39:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s1
	s_or_b32 s2, s4, 5
	s_cmp_lt_i32 s2, s16
	s_cselect_b32 s1, -1, 0
	s_and_b32 s5, s0, s1
	s_and_saveexec_b32 s1, s5
	s_cbranch_execz .LBB1_41
; %bb.40:
	s_mul_hi_i32 s7, s3, s2
	s_mul_i32 s6, s3, s2
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v21, off
.LBB1_41:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s1
	s_or_b32 s2, s4, 6
	s_cmp_lt_i32 s2, s16
	s_cselect_b32 s1, -1, 0
	s_and_b32 s5, s0, s1
	s_and_saveexec_b32 s1, s5
	s_cbranch_execz .LBB1_43
; %bb.42:
	s_mul_hi_i32 s7, s3, s2
	s_mul_i32 s6, s3, s2
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v20, off
.LBB1_43:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s1
	s_or_b32 s2, s4, 7
	s_cmp_lt_i32 s2, s16
	s_cselect_b32 s1, -1, 0
	s_and_b32 s5, s0, s1
	s_and_saveexec_b32 s1, s5
	s_cbranch_execz .LBB1_45
; %bb.44:
	s_mul_hi_i32 s7, s3, s2
	s_mul_i32 s6, s3, s2
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v19, off
.LBB1_45:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s1
	s_or_b32 s2, s4, 8
	s_cmp_lt_i32 s2, s16
	s_cselect_b32 s1, -1, 0
	s_and_b32 s5, s0, s1
	s_and_saveexec_b32 s1, s5
	s_cbranch_execz .LBB1_47
; %bb.46:
	s_mul_hi_i32 s7, s3, s2
	s_mul_i32 s6, s3, s2
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v18, off
.LBB1_47:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s1
	s_or_b32 s2, s4, 9
	s_cmp_lt_i32 s2, s16
	s_cselect_b32 s1, -1, 0
	s_and_b32 s5, s0, s1
	s_and_saveexec_b32 s1, s5
	s_cbranch_execz .LBB1_49
; %bb.48:
	s_mul_hi_i32 s7, s3, s2
	s_mul_i32 s6, s3, s2
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v17, off
.LBB1_49:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s1
	s_or_b32 s2, s4, 10
	s_cmp_lt_i32 s2, s16
	s_cselect_b32 s1, -1, 0
	s_and_b32 s5, s0, s1
	s_and_saveexec_b32 s1, s5
	s_cbranch_execz .LBB1_51
; %bb.50:
	s_mul_hi_i32 s7, s3, s2
	s_mul_i32 s6, s3, s2
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v16, off
.LBB1_51:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s1
	s_or_b32 s2, s4, 11
	s_cmp_lt_i32 s2, s16
	s_cselect_b32 s1, -1, 0
	s_and_b32 s5, s0, s1
	s_and_saveexec_b32 s1, s5
	s_cbranch_execz .LBB1_53
; %bb.52:
	s_mul_hi_i32 s7, s3, s2
	s_mul_i32 s6, s3, s2
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v15, off
.LBB1_53:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s1
	s_or_b32 s2, s4, 12
	s_cmp_lt_i32 s2, s16
	s_cselect_b32 s1, -1, 0
	s_and_b32 s5, s0, s1
	s_and_saveexec_b32 s1, s5
	s_cbranch_execz .LBB1_55
; %bb.54:
	s_mul_hi_i32 s7, s3, s2
	s_mul_i32 s6, s3, s2
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v14, off
.LBB1_55:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s1
	s_or_b32 s2, s4, 13
	s_cmp_lt_i32 s2, s16
	s_cselect_b32 s1, -1, 0
	s_and_b32 s5, s0, s1
	s_and_saveexec_b32 s1, s5
	s_cbranch_execz .LBB1_57
; %bb.56:
	s_mul_hi_i32 s7, s3, s2
	s_mul_i32 s6, s3, s2
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v13, off
.LBB1_57:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s1
	s_or_b32 s2, s4, 14
	s_cmp_lt_i32 s2, s16
	s_cselect_b32 s1, -1, 0
	s_and_b32 s5, s0, s1
	s_and_saveexec_b32 s1, s5
	s_cbranch_execz .LBB1_59
; %bb.58:
	s_mul_hi_i32 s7, s3, s2
	s_mul_i32 s6, s3, s2
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v12, off
.LBB1_59:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s1
	s_or_b32 s4, s4, 15
	s_cmp_lt_i32 s4, s16
	s_cselect_b32 s1, -1, 0
	s_and_b32 s0, s0, s1
	s_and_saveexec_b32 s1, s0
	s_cbranch_execz .LBB1_61
; %bb.60:
	s_mul_hi_i32 s1, s3, s4
	s_mul_i32 s0, s3, s4
	s_lshl_b64 s[0:1], s[0:1], 2
	v_add_co_u32 v0, vcc_lo, v0, s0
	v_add_co_ci_u32_e32 v1, vcc_lo, s1, v1, vcc_lo
	global_store_dword v[0:1], v11, off
.LBB1_61:
	s_endpgm
.Lfunc_end1:
	.size	_ZL15mmq_q4kt_kernelILi128ELi16ELi256ELi1ELi0ELi16ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii, .Lfunc_end1-_ZL15mmq_q4kt_kernelILi128ELi16ELi256ELi1ELi0ELi16ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii
	.cfi_endproc
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel _ZL15mmq_q4kt_kernelILi128ELi16ELi256ELi1ELi0ELi16ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii
		.amdhsa_group_segment_fixed_size 0
		.amdhsa_private_segment_fixed_size 12
		.amdhsa_kernarg_size 60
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
		.amdhsa_system_sgpr_private_segment_wavefront_offset 1
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 1
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 64
		.amdhsa_next_free_sgpr 28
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
	.section	.text._ZL15mmq_q4kt_kernelILi128ELi16ELi256ELi1ELi0ELi16ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii,"axG",@progbits,_ZL15mmq_q4kt_kernelILi128ELi16ELi256ELi1ELi0ELi16ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii,comdat
                                        ; -- End function
	.set .L_ZL15mmq_q4kt_kernelILi128ELi16ELi256ELi1ELi0ELi16ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.num_vgpr, 64
	.set .L_ZL15mmq_q4kt_kernelILi128ELi16ELi256ELi1ELi0ELi16ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.num_agpr, 0
	.set .L_ZL15mmq_q4kt_kernelILi128ELi16ELi256ELi1ELi0ELi16ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.numbered_sgpr, 28
	.set .L_ZL15mmq_q4kt_kernelILi128ELi16ELi256ELi1ELi0ELi16ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.num_named_barrier, 0
	.set .L_ZL15mmq_q4kt_kernelILi128ELi16ELi256ELi1ELi0ELi16ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.private_seg_size, 12
	.set .L_ZL15mmq_q4kt_kernelILi128ELi16ELi256ELi1ELi0ELi16ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.uses_vcc, 1
	.set .L_ZL15mmq_q4kt_kernelILi128ELi16ELi256ELi1ELi0ELi16ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.uses_flat_scratch, 0
	.set .L_ZL15mmq_q4kt_kernelILi128ELi16ELi256ELi1ELi0ELi16ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.has_dyn_sized_stack, 0
	.set .L_ZL15mmq_q4kt_kernelILi128ELi16ELi256ELi1ELi0ELi16ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.has_recursion, 0
	.set .L_ZL15mmq_q4kt_kernelILi128ELi16ELi256ELi1ELi0ELi16ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 19612
; TotalNumSgprs: 30
; NumVgprs: 64
; ScratchSize: 12
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 7
; NumSGPRsForWavesPerEU: 30
; NumVGPRsForWavesPerEU: 64
; Occupancy: 16
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 1
; COMPUTE_PGM_RSRC2:USER_SGPR: 6
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
	.section	.text._ZL15mmq_q4kt_kernelILi128ELi16ELi256ELi1ELi0ELi16ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii,"axG",@progbits,_ZL15mmq_q4kt_kernelILi128ELi16ELi256ELi1ELi0ELi16ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii,comdat
	.globl	_ZL15mmq_q4kt_kernelILi128ELi16ELi256ELi1ELi0ELi16ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii ; -- Begin function _ZL15mmq_q4kt_kernelILi128ELi16ELi256ELi1ELi0ELi16ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii
	.p2align	8
	.type	_ZL15mmq_q4kt_kernelILi128ELi16ELi256ELi1ELi0ELi16ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii,@function
_ZL15mmq_q4kt_kernelILi128ELi16ELi256ELi1ELi0ELi16ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii: ; @_ZL15mmq_q4kt_kernelILi128ELi16ELi256ELi1ELi0ELi16ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii
	.cfi_startproc
; %bb.0:
	.cfi_escape 0x0f, 0x04, 0x30, 0x36, 0xe9, 0x02 ; CFA is 0 in private_wave aspace
	.cfi_undefined 16
	s_clause 0x1
	s_load_dword s20, s[4:5], 0x20
	s_load_dwordx4 s[16:19], s[4:5], 0x28
	s_mov_b64 s[24:25], s[0:1]
	v_and_b32_e32 v1, 31, v0
	v_and_b32_e32 v2, 0x60, v0
	s_mov_b64 s[26:27], s[2:3]
	s_add_u32 s24, s24, s8
	s_addc_u32 s25, s25, 0
	s_lshl_b32 s0, s6, 7
	s_load_dword s3, s[4:5], 0x38
	v_or3_b32 v2, s0, v2, v1
	s_waitcnt lgkmcnt(0)
	v_cmp_gt_i32_e64 s0, s20, v2
	s_add_i32 s1, s20, -1
	s_cmp_lt_i32 s17, s18
	v_cndmask_b32_e64 v2, s1, v2, s0
	s_mov_b32 s1, -1
	v_ashrrev_i32_e32 v3, 31, v2
	s_cbranch_scc1 .LBB2_2
; %bb.1:
	s_mov_b32 s1, 0
.LBB2_2:
	s_load_dwordx8 s[8:15], s[4:5], 0x0
	s_lshl_b32 s4, s7, 4
	v_mov_b32_e32 v26, 0
	s_and_b32 s1, s1, exec_lo
	v_mov_b32_e32 v25, 0
	v_mov_b32_e32 v24, 0
	v_mov_b32_e32 v23, 0
	v_mov_b32_e32 v22, 0
	v_mov_b32_e32 v21, 0
	v_mov_b32_e32 v20, 0
	v_mov_b32_e32 v19, 0
	v_mov_b32_e32 v18, 0
	v_mov_b32_e32 v17, 0
	v_mov_b32_e32 v16, 0
	v_mov_b32_e32 v15, 0
	v_mov_b32_e32 v14, 0
	v_mov_b32_e32 v13, 0
	v_mov_b32_e32 v12, 0
	v_mov_b32_e32 v11, 0
	s_cselect_b32 s1, 1, 0
	s_cmp_lg_u32 s1, 1
	s_cbranch_scc1 .LBB2_29
; %bb.3:
	buffer_store_dword v2, off, s[24:27], 0 ; 4-byte Folded Spill
	buffer_store_dword v3, off, s[24:27], 0 offset:4 ; 4-byte Folded Spill
	v_and_b32_e32 v4, 3, v0
	v_mbcnt_lo_u32_b32 v10, -1, 0
	v_cmp_gt_u32_e64 s1, 0x200, v0
	v_mov_b32_e32 v11, 0
	v_lshl_add_u32 v9, v1, 4, 0
	v_cmp_eq_u32_e64 s2, 0, v4
	v_lshlrev_b32_e32 v4, 5, v1
	v_add_nc_u32_e32 v35, 0, v1
	v_mov_b32_e32 v36, 0xf000f
	v_mov_b32_e32 v37, 0x64006400
	v_mov_b32_e32 v38, 0xe400e400
	s_waitcnt lgkmcnt(0)
	v_add_co_u32 v62, s5, s12, v4
	v_add_co_ci_u32_e64 v63, s5, s13, 0, s5
	v_xor_b32_e32 v39, 1, v10
	v_bfi_b32 v40, v10, 0, 32
	v_mov_b32_e32 v12, 0
	v_mov_b32_e32 v13, 0
	v_mov_b32_e32 v14, 0
	v_mov_b32_e32 v15, 0
	v_mov_b32_e32 v16, 0
	v_mov_b32_e32 v17, 0
	v_mov_b32_e32 v18, 0
	v_mov_b32_e32 v19, 0
	v_mov_b32_e32 v20, 0
	v_mov_b32_e32 v21, 0
	v_mov_b32_e32 v22, 0
	v_mov_b32_e32 v23, 0
	v_mov_b32_e32 v24, 0
	v_mov_b32_e32 v25, 0
	v_mov_b32_e32 v26, 0
	s_mov_b32 s5, s19
	v_lshlrev_b64 v[2:3], 4, v[2:3]
	v_add_co_u32 v27, vcc_lo, s10, v2
	v_add_co_ci_u32_e32 v28, vcc_lo, s11, v3, vcc_lo
	v_add_co_u32 v29, vcc_lo, s8, v2
	v_add_co_ci_u32_e32 v30, vcc_lo, s9, v3, vcc_lo
.LBB2_4:                                ; =>This Loop Header: Depth=1
                                        ;     Child Loop BB2_7 Depth 2
                                        ;     Child Loop BB2_12 Depth 2
                                        ;       Child Loop BB2_13 Depth 3
                                        ;     Child Loop BB2_16 Depth 2
                                        ;       Child Loop BB2_17 Depth 3
                                        ;     Child Loop BB2_20 Depth 2
                                        ;       Child Loop BB2_21 Depth 3
                                        ;     Child Loop BB2_24 Depth 2
                                        ;       Child Loop BB2_25 Depth 3
	s_mul_hi_i32 s7, s17, s20
	s_mul_i32 s6, s17, s20
	s_lshl_b64 s[6:7], s[6:7], 4
	v_add_co_u32 v1, vcc_lo, v27, s6
	v_add_co_ci_u32_e32 v2, vcc_lo, s7, v28, vcc_lo
	s_waitcnt_vscnt null, 0x0
	global_load_dwordx4 v[1:4], v[1:2], off
	s_waitcnt vmcnt(0)
	s_waitcnt_vscnt null, 0x0
	s_barrier
	buffer_gl0_inv
	s_and_saveexec_b32 s6, s1
	s_cbranch_execz .LBB2_11
; %bb.5:                                ;   in Loop: Header=BB2_4 Depth=1
	v_xor_b32_e32 v5, 2, v10
	v_cmp_lt_u32_e32 vcc_lo, v39, v40
	s_lshl_b32 s8, s17, 8
	v_mov_b32_e32 v45, v0
	s_ashr_i32 s9, s8, 31
	s_mov_b32 s7, 0
	v_cndmask_b32_e32 v6, v10, v39, vcc_lo
	v_cmp_lt_u32_e32 vcc_lo, v5, v40
	s_lshl_b64 s[8:9], s[8:9], 2
	v_lshlrev_b32_e32 v43, 2, v6
	v_cndmask_b32_e32 v5, v10, v5, vcc_lo
	v_add_co_u32 v41, vcc_lo, v62, s8
	v_add_co_ci_u32_e32 v42, vcc_lo, s9, v63, vcc_lo
	v_lshlrev_b32_e32 v44, 2, v5
	s_branch .LBB2_7
.LBB2_6:                                ;   in Loop: Header=BB2_7 Depth=2
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s8
	v_add_nc_u32_e32 v5, 0x80, v45
	v_cmp_lt_u32_e32 vcc_lo, 0x17f, v45
	v_mov_b32_e32 v45, v5
	s_or_b32 s7, vcc_lo, s7
	s_andn2_b32 exec_lo, exec_lo, s7
	s_cbranch_execz .LBB2_11
.LBB2_7:                                ;   Parent Loop BB2_4 Depth=1
                                        ; =>  This Inner Loop Header: Depth=2
	v_lshrrev_b32_e32 v46, 5, v45
	v_mov_b32_e32 v5, 0
	v_mov_b32_e32 v47, 0
	v_mov_b32_e32 v6, 0
	v_mov_b32_e32 v7, 0
	s_waitcnt lgkmcnt(1)
	v_add_nc_u32_e32 v48, s4, v46
	v_mov_b32_e32 v8, 0
	v_cmp_gt_i32_e32 vcc_lo, s16, v48
	s_and_saveexec_b32 s8, vcc_lo
	s_cbranch_execz .LBB2_9
; %bb.8:                                ;   in Loop: Header=BB2_7 Depth=2
	v_mad_i64_i32 v[5:6], s9, v48, s5, 0
	v_lshlrev_b64 v[5:6], 2, v[5:6]
	v_add_co_u32 v31, vcc_lo, v41, v5
	v_add_co_ci_u32_e32 v32, vcc_lo, v42, v6, vcc_lo
	s_clause 0x1
	s_waitcnt_vscnt null, 0x0
	global_load_dwordx4 v[5:8], v[31:32], off
	global_load_dwordx4 v[47:50], v[31:32], off offset:16
	s_waitcnt vmcnt(1)
	v_cvt_f16_f32_e32 v31, v5
	v_cvt_f16_f32_e32 v32, v7
	s_waitcnt vmcnt(0)
	v_cvt_f16_f32_e32 v33, v47
	v_cvt_f16_f32_e32 v51, v6
	v_add_f32_e32 v5, v5, v6
	v_add_f32_e32 v6, v7, v8
	v_add_f32_e32 v7, v47, v48
	v_add_f32_e32 v47, v49, v50
	v_cvt_f16_f32_e32 v34, v49
	v_cvt_f16_f32_e32 v8, v8
	v_cvt_f16_f32_e32 v48, v48
	v_cvt_f16_f32_e32 v49, v50
	v_add_f32_e32 v50, v5, v6
	v_add_f32_e32 v47, v7, v47
	v_pack_b32_f16 v5, v31, v32
	v_pack_b32_f16 v6, v33, v34
	v_pack_b32_f16 v7, v51, v8
	v_pack_b32_f16 v8, v48, v49
	v_add_f32_e32 v47, v50, v47
.LBB2_9:                                ;   in Loop: Header=BB2_7 Depth=2
	s_or_b32 exec_lo, exec_lo, s8
	s_waitcnt_vscnt null, 0x0
	ds_bpermute_b32 v31, v43, v47
	s_waitcnt lgkmcnt(0)
	v_add_f32_e32 v47, v47, v31
	v_lshl_add_u32 v31, v46, 9, v9
	ds_bpermute_b32 v48, v44, v47
	ds_write_b128 v31, v[5:8]
	s_and_saveexec_b32 s8, s2
	s_cbranch_execz .LBB2_6
; %bb.10:                               ;   in Loop: Header=BB2_7 Depth=2
	v_and_b32_e32 v5, 0x7fffffe0, v45
	s_waitcnt lgkmcnt(1)
	v_add_f32_e32 v6, v47, v48
	v_add_nc_u32_e32 v5, v35, v5
	ds_write_b32 v5, v6 offset:8192
	s_branch .LBB2_6
.LBB2_11:                               ;   in Loop: Header=BB2_4 Depth=1
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s6
	v_cvt_f32_f16_sdwa v41, v1 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:WORD_1
	v_cvt_f32_f16_e32 v1, v1
	s_lshl_b32 s6, s17, 3
	s_mov_b32 s8, 0
	s_mov_b32 s7, -1
	s_waitcnt lgkmcnt(0)
	s_barrier
	s_waitcnt_vscnt null, 0x0
	buffer_gl0_inv
.LBB2_12:                               ;   Parent Loop BB2_4 Depth=1
                                        ; =>  This Loop Header: Depth=2
                                        ;       Child Loop BB2_13 Depth 3
	v_mov_b32_e32 v44, 0
	v_mov_b32_e32 v47, 0
	v_mov_b32_e32 v48, 0
	v_mov_b32_e32 v49, 0
	v_mov_b32_e32 v50, 0
	v_mov_b32_e32 v51, 0
	v_mov_b32_e32 v52, 0
	v_mov_b32_e32 v53, 0
	v_mov_b32_e32 v54, 0
	v_mov_b32_e32 v55, 0
	v_mov_b32_e32 v56, 0
	v_mov_b32_e32 v57, 0
	v_mov_b32_e32 v46, 0
	v_mov_b32_e32 v45, 0
	v_mov_b32_e32 v43, 0
	v_mov_b32_e32 v42, 0
	s_lshl_b32 s9, s8, 2
	s_lshl_b32 s11, s8, 5
	s_xor_b32 s7, s7, -1
	s_or_b32 s10, s9, 8
	s_lshl_b32 s11, s11, 1
	s_mov_b32 s12, -1
	s_mov_b32 s13, 0
.LBB2_13:                               ;   Parent Loop BB2_4 Depth=1
                                        ;     Parent Loop BB2_12 Depth=2
                                        ; =>    This Inner Loop Header: Depth=3
	s_or_b32 s19, s13, s6
	s_lshl_b32 s13, s13, 5
	s_mul_hi_i32 s23, s19, s20
	s_mul_i32 s22, s19, s20
	s_or_b32 s13, s13, s11
	s_lshl_b64 s[22:23], s[22:23], 4
	v_add_co_u32 v5, vcc_lo, v29, s22
	v_add_co_ci_u32_e32 v6, vcc_lo, s23, v30, vcc_lo
	s_and_b32 vcc_lo, exec_lo, s12
	s_mov_b32 s12, 0
	s_waitcnt_vscnt null, 0x0
	global_load_dwordx4 v[5:8], v[5:6], off
	s_waitcnt vmcnt(0)
	v_lshrrev_b32_e32 v31, s9, v5
	v_lshrrev_b32_e32 v5, s10, v5
	;;#ASMSTART
	v_and_or_b32 v5, v5, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v58, v5, v38
	;;#ASMEND
	v_mov_b32_e32 v5, s13
	v_lshrrev_b32_e32 v32, s9, v6
	;;#ASMSTART
	v_and_or_b32 v31, v31, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v32, v32, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v60, v31, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v59, v32, v38
	;;#ASMEND
	ds_read_b128 v[31:34], v5
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v57, v60, v31, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v60, v31, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v59, v32, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v59, v32, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	v_lshrrev_b32_e32 v6, s10, v6
	;;#ASMSTART
	v_fma_mix_f32 v57, v58, v33, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v6, v6, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v58, v33, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v6, v6, v38
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v6, v34, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v6, v34, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:512
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v56, v60, v31, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v60, v31, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v59, v32, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v59, v32, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v58, v33, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v58, v33, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v6, v34, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v6, v34, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:1024
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v55, v60, v31, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v60, v31, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v59, v32, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v59, v32, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v58, v33, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v58, v33, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v6, v34, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v6, v34, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:1536
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v54, v60, v31, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v60, v31, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v59, v32, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v59, v32, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v58, v33, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v58, v33, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v6, v34, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v6, v34, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:2048
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v53, v60, v31, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v60, v31, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v59, v32, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v59, v32, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v58, v33, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v58, v33, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v6, v34, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v6, v34, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:2560
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v52, v60, v31, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v60, v31, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v59, v32, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v59, v32, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v58, v33, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v58, v33, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v6, v34, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v6, v34, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:3072
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v51, v60, v31, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v60, v31, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v59, v32, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v59, v32, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v58, v33, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v58, v33, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v6, v34, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v6, v34, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:3584
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v50, v60, v31, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v60, v31, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v59, v32, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v59, v32, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v58, v33, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v58, v33, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v6, v34, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v6, v34, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:4096
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v49, v60, v31, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v60, v31, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v59, v32, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v59, v32, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v58, v33, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v58, v33, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v6, v34, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v6, v34, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:4608
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v48, v60, v31, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v60, v31, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v59, v32, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v59, v32, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v58, v33, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v58, v33, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v6, v34, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v6, v34, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:5120
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v47, v60, v31, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v60, v31, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v59, v32, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v59, v32, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v58, v33, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v58, v33, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v6, v34, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v6, v34, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:5632
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v44, v60, v31, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v60, v31, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v59, v32, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v59, v32, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v58, v33, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v58, v33, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v6, v34, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v6, v34, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:6144
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v46, v60, v31, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v60, v31, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v59, v32, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v59, v32, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v58, v33, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v58, v33, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v6, v34, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v6, v34, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:6656
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v45, v60, v31, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v60, v31, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v59, v32, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v59, v32, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v58, v33, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v58, v33, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v6, v34, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v6, v34, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:7168
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v43, v60, v31, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v60, v31, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v59, v32, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v59, v32, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v58, v33, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v58, v33, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v6, v34, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v6, v34, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:7680
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v42, v60, v31, v42 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v42, v60, v31, v42 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v42, v59, v32, v42 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v42, v59, v32, v42 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v42, v58, v33, v42 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v42, v58, v33, v42 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v42, v6, v34, v42 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	v_lshrrev_b32_e32 v31, s9, v8
	;;#ASMSTART
	v_fma_mix_f32 v42, v6, v34, v42 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	v_lshrrev_b32_e32 v6, s9, v7
	;;#ASMSTART
	v_and_or_b32 v31, v31, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v6, v6, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v61, v6, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v60, v31, v38
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:16
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v57, v61, v31, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v61, v31, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v60, v32, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	v_lshrrev_b32_e32 v7, s10, v7
	;;#ASMSTART
	v_fma_mix_f32 v57, v60, v32, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v7, v7, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v59, v7, v38
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v59, v33, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	v_lshrrev_b32_e32 v8, s10, v8
	;;#ASMSTART
	v_fma_mix_f32 v57, v59, v33, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v8, v8, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v58, v8, v38
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v58, v34, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v58, v34, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:528
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v56, v61, v31, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v61, v31, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v60, v32, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v60, v32, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v59, v33, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v59, v33, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v58, v34, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v58, v34, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:1040
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v55, v61, v31, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v61, v31, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v60, v32, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v60, v32, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v59, v33, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v59, v33, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v58, v34, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v58, v34, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:1552
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v54, v61, v31, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v61, v31, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v60, v32, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v60, v32, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v59, v33, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v59, v33, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v58, v34, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v58, v34, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:2064
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v53, v61, v31, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v61, v31, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v60, v32, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v60, v32, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v59, v33, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v59, v33, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v58, v34, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v58, v34, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:2576
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v52, v61, v31, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v61, v31, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v60, v32, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v60, v32, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v59, v33, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v59, v33, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v58, v34, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v58, v34, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:3088
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v51, v61, v31, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v61, v31, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v60, v32, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v60, v32, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v59, v33, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v59, v33, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v58, v34, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v58, v34, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:3600
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v50, v61, v31, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v61, v31, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v60, v32, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v60, v32, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v59, v33, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v59, v33, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v58, v34, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v58, v34, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:4112
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v49, v61, v31, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v61, v31, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v60, v32, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v60, v32, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v59, v33, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v59, v33, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v58, v34, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v58, v34, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:4624
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v48, v61, v31, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v61, v31, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v60, v32, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v60, v32, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v59, v33, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v59, v33, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v58, v34, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v58, v34, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:5136
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v47, v61, v31, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v61, v31, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v60, v32, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v60, v32, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v59, v33, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v59, v33, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v58, v34, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v58, v34, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:5648
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v44, v61, v31, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v61, v31, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v60, v32, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v60, v32, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v59, v33, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v59, v33, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v58, v34, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v58, v34, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:6160
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v46, v61, v31, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v61, v31, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v60, v32, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v60, v32, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v59, v33, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v59, v33, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v58, v34, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v58, v34, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:6672
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v45, v61, v31, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v61, v31, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v60, v32, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v60, v32, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v59, v33, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v59, v33, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v58, v34, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v58, v34, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:7184
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v43, v61, v31, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[5:8], v5 offset:7696
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v42, v61, v5, v42 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v61, v31, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v42, v61, v5, v42 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v60, v32, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v42, v60, v6, v42 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v60, v32, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v42, v60, v6, v42 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v59, v33, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v42, v59, v7, v42 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v59, v33, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v42, v59, v7, v42 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	s_mov_b32 s13, 1
	;;#ASMSTART
	v_fma_mix_f32 v43, v58, v34, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v42, v58, v8, v42 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v58, v34, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v42, v58, v8, v42 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	s_cbranch_vccnz .LBB2_13
; %bb.14:                               ;   in Loop: Header=BB2_12 Depth=2
	s_lshl_b32 s9, s8, 3
	s_lshl2_add_u32 s8, s8, 0
	v_bfe_u32 v5, v2, s9, 6
	v_add_nc_u32_e64 v7, 0x2000, s8
	v_bfe_u32 v6, v3, s9, 6
	s_and_b32 s7, s7, exec_lo
	s_cselect_b32 s7, 1, 0
	v_cvt_f32_ubyte0_e32 v5, v5
	ds_read2_b32 v[31:32], v7 offset1:8
	v_cvt_f32_ubyte0_e32 v6, v6
	s_mov_b32 s8, 1
	s_cmp_lg_u32 s7, 1
	v_mul_f32_e32 v5, v1, v5
	s_mov_b32 s7, 0
	v_mul_f32_e64 v6, -v41, v6
	v_fmac_f32_e32 v26, v5, v57
	v_fmac_f32_e32 v25, v5, v56
	v_fmac_f32_e32 v24, v5, v55
	v_fmac_f32_e32 v23, v5, v54
	v_fmac_f32_e32 v22, v5, v53
	v_fmac_f32_e32 v21, v5, v52
	v_fmac_f32_e32 v20, v5, v51
	v_fmac_f32_e32 v19, v5, v50
	v_fmac_f32_e32 v18, v5, v49
	v_fmac_f32_e32 v17, v5, v48
	v_fmac_f32_e32 v16, v5, v47
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v26, v6, v31
	v_fmac_f32_e32 v25, v6, v32
	ds_read2_b32 v[31:32], v7 offset0:16 offset1:24
	v_fmac_f32_e32 v15, v5, v44
	v_fmac_f32_e32 v14, v5, v46
	v_fmac_f32_e32 v13, v5, v45
	v_fmac_f32_e32 v12, v5, v43
	v_fmac_f32_e32 v11, v5, v42
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v24, v6, v31
	v_fmac_f32_e32 v23, v6, v32
	ds_read2_b32 v[31:32], v7 offset0:32 offset1:40
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v22, v6, v31
	v_fmac_f32_e32 v21, v6, v32
	ds_read2_b32 v[31:32], v7 offset0:48 offset1:56
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v20, v6, v31
	v_fmac_f32_e32 v19, v6, v32
	ds_read2_b32 v[31:32], v7 offset0:64 offset1:72
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v18, v6, v31
	v_fmac_f32_e32 v17, v6, v32
	ds_read2_b32 v[31:32], v7 offset0:80 offset1:88
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v16, v6, v31
	v_fmac_f32_e32 v15, v6, v32
	ds_read2_b32 v[31:32], v7 offset0:96 offset1:104
	ds_read2_b32 v[7:8], v7 offset0:112 offset1:120
	s_waitcnt lgkmcnt(1)
	v_fmac_f32_e32 v14, v6, v31
	v_fmac_f32_e32 v13, v6, v32
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v12, v6, v7
	v_fmac_f32_e32 v11, v6, v8
	s_cbranch_scc1 .LBB2_12
; %bb.15:                               ;   in Loop: Header=BB2_4 Depth=1
	s_or_b32 s7, s6, 2
	s_mov_b32 s9, 0
	s_mov_b32 s8, -1
.LBB2_16:                               ;   Parent Loop BB2_4 Depth=1
                                        ; =>  This Loop Header: Depth=2
                                        ;       Child Loop BB2_17 Depth 3
	v_mov_b32_e32 v45, 0
	v_mov_b32_e32 v47, 0
	v_mov_b32_e32 v48, 0
	v_mov_b32_e32 v49, 0
	v_mov_b32_e32 v50, 0
	v_mov_b32_e32 v51, 0
	v_mov_b32_e32 v52, 0
	v_mov_b32_e32 v53, 0
	v_mov_b32_e32 v54, 0
	v_mov_b32_e32 v55, 0
	v_mov_b32_e32 v56, 0
	v_mov_b32_e32 v57, 0
	v_mov_b32_e32 v46, 0
	v_mov_b32_e32 v44, 0
	v_mov_b32_e32 v43, 0
	v_mov_b32_e32 v42, 0
	s_lshl_b32 s10, s9, 2
	s_xor_b32 s8, s8, -1
	s_lshl_b32 s11, s9, 5
	s_or_b32 s12, s10, 8
	s_mov_b32 s21, -1
	s_mov_b32 s19, 0
.LBB2_17:                               ;   Parent Loop BB2_4 Depth=1
                                        ;     Parent Loop BB2_16 Depth=2
                                        ; =>    This Inner Loop Header: Depth=3
	s_and_b32 s13, s21, exec_lo
	s_cselect_b32 s13, 1, 0
	s_or_b32 s21, s19, s7
	s_lshl4_add_u32 s19, s19, s11
	s_mul_hi_i32 s23, s21, s20
	s_mul_i32 s22, s21, s20
	s_lshl1_add_u32 s19, s19, 0
	s_lshl_b64 s[22:23], s[22:23], 4
	s_mov_b32 s21, 0
	v_add_co_u32 v5, vcc_lo, v29, s22
	v_add_co_ci_u32_e32 v6, vcc_lo, s23, v30, vcc_lo
	s_cmp_lg_u32 s13, 1
	s_waitcnt_vscnt null, 0x0
	global_load_dwordx4 v[5:8], v[5:6], off
	s_waitcnt vmcnt(0)
	v_lshrrev_b32_e32 v31, s10, v5
	v_lshrrev_b32_e32 v5, s12, v5
	;;#ASMSTART
	v_and_or_b32 v5, v5, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v58, v5, v38
	;;#ASMEND
	v_mov_b32_e32 v5, s19
	v_lshrrev_b32_e32 v32, s10, v6
	;;#ASMSTART
	v_and_or_b32 v31, v31, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v32, v32, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v60, v31, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v59, v32, v38
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:128
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v57, v60, v31, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v60, v31, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v59, v32, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v59, v32, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	v_lshrrev_b32_e32 v6, s12, v6
	;;#ASMSTART
	v_fma_mix_f32 v57, v58, v33, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v6, v6, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v58, v33, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v6, v6, v38
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v6, v34, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v6, v34, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:640
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v56, v60, v31, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v60, v31, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v59, v32, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v59, v32, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v58, v33, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v58, v33, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v6, v34, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v6, v34, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:1152
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v55, v60, v31, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v60, v31, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v59, v32, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v59, v32, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v58, v33, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v58, v33, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v6, v34, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v6, v34, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:1664
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v54, v60, v31, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v60, v31, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v59, v32, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v59, v32, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v58, v33, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v58, v33, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v6, v34, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v6, v34, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:2176
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v53, v60, v31, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v60, v31, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v59, v32, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v59, v32, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v58, v33, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v58, v33, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v6, v34, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v6, v34, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:2688
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v52, v60, v31, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v60, v31, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v59, v32, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v59, v32, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v58, v33, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v58, v33, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v6, v34, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v6, v34, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:3200
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v51, v60, v31, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v60, v31, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v59, v32, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v59, v32, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v58, v33, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v58, v33, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v6, v34, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v6, v34, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:3712
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v50, v60, v31, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v60, v31, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v59, v32, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v59, v32, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v58, v33, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v58, v33, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v6, v34, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v6, v34, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:4224
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v49, v60, v31, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v60, v31, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v59, v32, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v59, v32, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v58, v33, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v58, v33, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v6, v34, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v6, v34, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:4736
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v48, v60, v31, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v60, v31, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v59, v32, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v59, v32, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v58, v33, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v58, v33, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v6, v34, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v6, v34, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:5248
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v47, v60, v31, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v60, v31, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v59, v32, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v59, v32, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v58, v33, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v58, v33, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v6, v34, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v6, v34, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:5760
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v45, v60, v31, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v60, v31, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v59, v32, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v59, v32, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v58, v33, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v58, v33, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v6, v34, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v6, v34, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:6272
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v46, v60, v31, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v60, v31, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v59, v32, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v59, v32, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v58, v33, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v58, v33, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v6, v34, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v6, v34, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:6784
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v44, v60, v31, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v60, v31, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v59, v32, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v59, v32, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v58, v33, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v58, v33, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v6, v34, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v6, v34, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:7296
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v43, v60, v31, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v60, v31, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v59, v32, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v59, v32, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v58, v33, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v58, v33, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v6, v34, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v6, v34, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:7808
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v42, v60, v31, v42 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v42, v60, v31, v42 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v42, v59, v32, v42 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v42, v59, v32, v42 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v42, v58, v33, v42 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v42, v58, v33, v42 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v42, v6, v34, v42 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	v_lshrrev_b32_e32 v31, s10, v8
	;;#ASMSTART
	v_fma_mix_f32 v42, v6, v34, v42 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	v_lshrrev_b32_e32 v6, s10, v7
	;;#ASMSTART
	v_and_or_b32 v31, v31, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v6, v6, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v61, v6, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v60, v31, v38
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:144
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v57, v61, v31, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v61, v31, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v60, v32, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	v_lshrrev_b32_e32 v7, s12, v7
	;;#ASMSTART
	v_fma_mix_f32 v57, v60, v32, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v7, v7, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v59, v7, v38
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v59, v33, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	v_lshrrev_b32_e32 v8, s12, v8
	;;#ASMSTART
	v_fma_mix_f32 v57, v59, v33, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v8, v8, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v58, v8, v38
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v58, v34, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v58, v34, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:656
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v56, v61, v31, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v61, v31, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v60, v32, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v60, v32, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v59, v33, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v59, v33, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v58, v34, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v58, v34, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:1168
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v55, v61, v31, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v61, v31, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v60, v32, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v60, v32, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v59, v33, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v59, v33, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v58, v34, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v58, v34, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:1680
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v54, v61, v31, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v61, v31, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v60, v32, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v60, v32, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v59, v33, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v59, v33, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v58, v34, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v58, v34, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:2192
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v53, v61, v31, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v61, v31, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v60, v32, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v60, v32, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v59, v33, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v59, v33, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v58, v34, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v58, v34, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:2704
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v52, v61, v31, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v61, v31, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v60, v32, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v60, v32, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v59, v33, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v59, v33, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v58, v34, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v58, v34, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:3216
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v51, v61, v31, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v61, v31, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v60, v32, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v60, v32, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v59, v33, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v59, v33, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v58, v34, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v58, v34, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:3728
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v50, v61, v31, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v61, v31, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v60, v32, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v60, v32, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v59, v33, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v59, v33, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v58, v34, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v58, v34, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:4240
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v49, v61, v31, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v61, v31, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v60, v32, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v60, v32, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v59, v33, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v59, v33, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v58, v34, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v58, v34, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:4752
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v48, v61, v31, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v61, v31, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v60, v32, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v60, v32, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v59, v33, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v59, v33, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v58, v34, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v58, v34, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:5264
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v47, v61, v31, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v61, v31, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v60, v32, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v60, v32, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v59, v33, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v59, v33, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v58, v34, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v58, v34, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:5776
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v45, v61, v31, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v61, v31, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v60, v32, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v60, v32, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v59, v33, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v59, v33, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v58, v34, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v58, v34, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:6288
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v46, v61, v31, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v61, v31, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v60, v32, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v60, v32, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v59, v33, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v59, v33, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v58, v34, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v58, v34, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:6800
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v44, v61, v31, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v61, v31, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v60, v32, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v60, v32, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v59, v33, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v59, v33, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v58, v34, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v58, v34, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:7312
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v43, v61, v31, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[5:8], v5 offset:7824
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v42, v61, v5, v42 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v61, v31, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v42, v61, v5, v42 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v60, v32, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v42, v60, v6, v42 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v60, v32, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v42, v60, v6, v42 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v59, v33, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v42, v59, v7, v42 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v59, v33, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v42, v59, v7, v42 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	s_mov_b32 s19, 1
	;;#ASMSTART
	v_fma_mix_f32 v43, v58, v34, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v42, v58, v8, v42 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v58, v34, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v42, v58, v8, v42 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	s_cbranch_scc0 .LBB2_17
; %bb.18:                               ;   in Loop: Header=BB2_16 Depth=2
	s_lshl_b32 s10, s9, 3
	s_lshl2_add_u32 s9, s9, 0
	s_or_b32 s10, s10, 16
	v_add_nc_u32_e64 v7, 0x2000, s9
	v_bfe_u32 v5, v2, s10, 6
	v_bfe_u32 v6, v3, s10, 6
	s_mov_b32 s9, 1
	s_and_b32 vcc_lo, exec_lo, s8
	ds_read2_b32 v[31:32], v7 offset0:2 offset1:10
	v_cvt_f32_ubyte0_e32 v5, v5
	v_cvt_f32_ubyte0_e32 v6, v6
	s_mov_b32 s8, 0
	v_mul_f32_e32 v5, v1, v5
	v_mul_f32_e64 v6, -v41, v6
	v_fmac_f32_e32 v26, v5, v57
	v_fmac_f32_e32 v25, v5, v56
	v_fmac_f32_e32 v24, v5, v55
	v_fmac_f32_e32 v23, v5, v54
	v_fmac_f32_e32 v22, v5, v53
	v_fmac_f32_e32 v21, v5, v52
	v_fmac_f32_e32 v20, v5, v51
	v_fmac_f32_e32 v19, v5, v50
	v_fmac_f32_e32 v18, v5, v49
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v26, v6, v31
	v_fmac_f32_e32 v25, v6, v32
	ds_read2_b32 v[31:32], v7 offset0:18 offset1:26
	v_fmac_f32_e32 v17, v5, v48
	v_fmac_f32_e32 v16, v5, v47
	v_fmac_f32_e32 v15, v5, v45
	v_fmac_f32_e32 v14, v5, v46
	v_fmac_f32_e32 v13, v5, v44
	v_fmac_f32_e32 v12, v5, v43
	v_fmac_f32_e32 v11, v5, v42
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v24, v6, v31
	v_fmac_f32_e32 v23, v6, v32
	ds_read2_b32 v[31:32], v7 offset0:34 offset1:42
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v22, v6, v31
	v_fmac_f32_e32 v21, v6, v32
	ds_read2_b32 v[31:32], v7 offset0:50 offset1:58
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v20, v6, v31
	v_fmac_f32_e32 v19, v6, v32
	ds_read2_b32 v[31:32], v7 offset0:66 offset1:74
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v18, v6, v31
	v_fmac_f32_e32 v17, v6, v32
	ds_read2_b32 v[31:32], v7 offset0:82 offset1:90
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v16, v6, v31
	v_fmac_f32_e32 v15, v6, v32
	ds_read2_b32 v[31:32], v7 offset0:98 offset1:106
	ds_read2_b32 v[7:8], v7 offset0:114 offset1:122
	s_waitcnt lgkmcnt(1)
	v_fmac_f32_e32 v14, v6, v31
	v_fmac_f32_e32 v13, v6, v32
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v12, v6, v7
	v_fmac_f32_e32 v11, v6, v8
	s_cbranch_vccz .LBB2_16
; %bb.19:                               ;   in Loop: Header=BB2_4 Depth=1
	s_or_b32 s7, s6, 4
	s_mov_b32 s9, 0
	s_mov_b32 s10, -1
.LBB2_20:                               ;   Parent Loop BB2_4 Depth=1
                                        ; =>  This Loop Header: Depth=2
                                        ;       Child Loop BB2_21 Depth 3
	v_mov_b32_e32 v45, 0
	v_mov_b32_e32 v47, 0
	v_mov_b32_e32 v48, 0
	v_mov_b32_e32 v49, 0
	v_mov_b32_e32 v50, 0
	v_mov_b32_e32 v51, 0
	v_mov_b32_e32 v52, 0
	v_mov_b32_e32 v53, 0
	v_mov_b32_e32 v54, 0
	v_mov_b32_e32 v55, 0
	v_mov_b32_e32 v56, 0
	v_mov_b32_e32 v57, 0
	v_mov_b32_e32 v46, 0
	v_mov_b32_e32 v44, 0
	v_mov_b32_e32 v43, 0
	v_mov_b32_e32 v42, 0
	s_xor_b32 s8, s10, -1
	s_lshl_b32 s10, s9, 2
	s_lshl_b32 s11, s9, 5
	s_or_b32 s12, s10, 8
	s_mov_b32 s21, -1
	s_mov_b32 s19, 0
.LBB2_21:                               ;   Parent Loop BB2_4 Depth=1
                                        ;     Parent Loop BB2_20 Depth=2
                                        ; =>    This Inner Loop Header: Depth=3
	s_and_b32 s13, s21, exec_lo
	s_cselect_b32 s13, 1, 0
	s_or_b32 s21, s19, s7
	s_lshl4_add_u32 s19, s19, s11
	s_mul_hi_i32 s23, s21, s20
	s_mul_i32 s22, s21, s20
	s_lshl1_add_u32 s19, s19, 0
	s_lshl_b64 s[22:23], s[22:23], 4
	s_mov_b32 s21, 0
	v_add_co_u32 v5, vcc_lo, v29, s22
	v_add_co_ci_u32_e32 v6, vcc_lo, s23, v30, vcc_lo
	s_cmp_lg_u32 s13, 1
	s_waitcnt_vscnt null, 0x0
	global_load_dwordx4 v[5:8], v[5:6], off
	s_waitcnt vmcnt(0)
	v_lshrrev_b32_e32 v31, s10, v5
	v_lshrrev_b32_e32 v5, s12, v5
	;;#ASMSTART
	v_and_or_b32 v5, v5, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v58, v5, v38
	;;#ASMEND
	v_mov_b32_e32 v5, s19
	v_lshrrev_b32_e32 v32, s10, v6
	;;#ASMSTART
	v_and_or_b32 v31, v31, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v32, v32, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v60, v31, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v59, v32, v38
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:256
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v57, v60, v31, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v60, v31, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v59, v32, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v59, v32, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	v_lshrrev_b32_e32 v6, s12, v6
	;;#ASMSTART
	v_fma_mix_f32 v57, v58, v33, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v6, v6, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v58, v33, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v6, v6, v38
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v6, v34, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v6, v34, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:768
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v56, v60, v31, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v60, v31, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v59, v32, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v59, v32, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v58, v33, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v58, v33, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v6, v34, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v6, v34, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:1280
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v55, v60, v31, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v60, v31, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v59, v32, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v59, v32, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v58, v33, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v58, v33, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v6, v34, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v6, v34, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:1792
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v54, v60, v31, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v60, v31, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v59, v32, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v59, v32, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v58, v33, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v58, v33, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v6, v34, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v6, v34, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:2304
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v53, v60, v31, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v60, v31, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v59, v32, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v59, v32, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v58, v33, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v58, v33, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v6, v34, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v6, v34, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:2816
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v52, v60, v31, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v60, v31, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v59, v32, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v59, v32, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v58, v33, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v58, v33, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v6, v34, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v6, v34, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:3328
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v51, v60, v31, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v60, v31, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v59, v32, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v59, v32, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v58, v33, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v58, v33, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v6, v34, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v6, v34, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:3840
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v50, v60, v31, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v60, v31, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v59, v32, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v59, v32, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v58, v33, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v58, v33, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v6, v34, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v6, v34, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:4352
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v49, v60, v31, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v60, v31, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v59, v32, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v59, v32, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v58, v33, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v58, v33, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v6, v34, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v6, v34, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:4864
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v48, v60, v31, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v60, v31, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v59, v32, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v59, v32, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v58, v33, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v58, v33, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v6, v34, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v6, v34, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:5376
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v47, v60, v31, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v60, v31, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v59, v32, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v59, v32, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v58, v33, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v58, v33, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v6, v34, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v6, v34, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:5888
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v45, v60, v31, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v60, v31, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v59, v32, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v59, v32, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v58, v33, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v58, v33, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v6, v34, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v6, v34, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:6400
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v46, v60, v31, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v60, v31, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v59, v32, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v59, v32, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v58, v33, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v58, v33, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v6, v34, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v6, v34, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:6912
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v44, v60, v31, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v60, v31, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v59, v32, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v59, v32, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v58, v33, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v58, v33, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v6, v34, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v6, v34, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:7424
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v43, v60, v31, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v60, v31, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v59, v32, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v59, v32, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v58, v33, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v58, v33, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v6, v34, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v6, v34, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:7936
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v42, v60, v31, v42 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v42, v60, v31, v42 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v42, v59, v32, v42 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v42, v59, v32, v42 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v42, v58, v33, v42 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v42, v58, v33, v42 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v42, v6, v34, v42 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	v_lshrrev_b32_e32 v31, s10, v8
	;;#ASMSTART
	v_fma_mix_f32 v42, v6, v34, v42 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	v_lshrrev_b32_e32 v6, s10, v7
	;;#ASMSTART
	v_and_or_b32 v31, v31, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v6, v6, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v61, v6, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v60, v31, v38
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:272
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v57, v61, v31, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v61, v31, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v60, v32, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	v_lshrrev_b32_e32 v7, s12, v7
	;;#ASMSTART
	v_fma_mix_f32 v57, v60, v32, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v7, v7, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v59, v7, v38
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v59, v33, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	v_lshrrev_b32_e32 v8, s12, v8
	;;#ASMSTART
	v_fma_mix_f32 v57, v59, v33, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v8, v8, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v58, v8, v38
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v58, v34, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v58, v34, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:784
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v56, v61, v31, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v61, v31, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v60, v32, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v60, v32, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v59, v33, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v59, v33, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v58, v34, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v58, v34, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:1296
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v55, v61, v31, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v61, v31, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v60, v32, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v60, v32, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v59, v33, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v59, v33, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v58, v34, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v58, v34, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:1808
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v54, v61, v31, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v61, v31, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v60, v32, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v60, v32, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v59, v33, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v59, v33, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v58, v34, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v58, v34, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:2320
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v53, v61, v31, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v61, v31, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v60, v32, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v60, v32, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v59, v33, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v59, v33, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v58, v34, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v58, v34, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:2832
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v52, v61, v31, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v61, v31, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v60, v32, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v60, v32, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v59, v33, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v59, v33, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v58, v34, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v58, v34, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:3344
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v51, v61, v31, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v61, v31, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v60, v32, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v60, v32, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v59, v33, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v59, v33, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v58, v34, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v58, v34, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:3856
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v50, v61, v31, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v61, v31, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v60, v32, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v60, v32, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v59, v33, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v59, v33, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v58, v34, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v58, v34, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:4368
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v49, v61, v31, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v61, v31, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v60, v32, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v60, v32, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v59, v33, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v59, v33, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v58, v34, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v58, v34, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:4880
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v48, v61, v31, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v61, v31, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v60, v32, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v60, v32, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v59, v33, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v59, v33, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v58, v34, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v58, v34, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:5392
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v47, v61, v31, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v61, v31, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v60, v32, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v60, v32, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v59, v33, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v59, v33, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v58, v34, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v58, v34, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:5904
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v45, v61, v31, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v61, v31, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v60, v32, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v60, v32, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v59, v33, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v59, v33, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v58, v34, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v58, v34, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:6416
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v46, v61, v31, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v61, v31, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v60, v32, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v60, v32, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v59, v33, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v59, v33, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v58, v34, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v58, v34, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:6928
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v44, v61, v31, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v61, v31, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v60, v32, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v60, v32, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v59, v33, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v59, v33, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v58, v34, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v58, v34, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:7440
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v43, v61, v31, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[5:8], v5 offset:7952
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v42, v61, v5, v42 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v61, v31, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v42, v61, v5, v42 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v60, v32, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v42, v60, v6, v42 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v60, v32, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v42, v60, v6, v42 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v59, v33, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v42, v59, v7, v42 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v59, v33, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v42, v59, v7, v42 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	s_mov_b32 s19, 1
	;;#ASMSTART
	v_fma_mix_f32 v43, v58, v34, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v42, v58, v8, v42 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v58, v34, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v42, v58, v8, v42 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	s_cbranch_scc0 .LBB2_21
; %bb.22:                               ;   in Loop: Header=BB2_20 Depth=2
	s_lshl_b32 s10, s9, 3
	s_lshl2_add_u32 s9, s9, 0
	s_or_b32 s11, s10, 6
	v_bfe_u32 v6, v4, s10, 4
	v_lshrrev_b32_e32 v5, s11, v2
	s_or_b32 s10, s10, 4
	s_and_b32 vcc_lo, exec_lo, s8
	v_lshlrev_b32_e32 v5, 4, v5
	v_and_or_b32 v5, v5, 48, v6
	v_lshrrev_b32_e32 v6, s11, v3
	v_cvt_f32_ubyte0_e32 v5, v5
	v_lshlrev_b32_e32 v7, 4, v6
	v_mul_f32_e32 v6, v1, v5
	v_bfe_u32 v5, v4, s10, 4
	s_mov_b32 s10, 0
	v_fmac_f32_e32 v26, v6, v57
	v_and_or_b32 v5, v7, 48, v5
	v_add_nc_u32_e64 v7, 0x2000, s9
	v_fmac_f32_e32 v25, v6, v56
	v_fmac_f32_e32 v24, v6, v55
	v_fmac_f32_e32 v23, v6, v54
	v_cvt_f32_ubyte0_e32 v5, v5
	ds_read2_b32 v[31:32], v7 offset0:4 offset1:12
	v_fmac_f32_e32 v22, v6, v53
	v_fmac_f32_e32 v21, v6, v52
	v_fmac_f32_e32 v20, v6, v51
	v_mul_f32_e64 v5, -v41, v5
	v_fmac_f32_e32 v19, v6, v50
	v_fmac_f32_e32 v18, v6, v49
	v_fmac_f32_e32 v17, v6, v48
	v_fmac_f32_e32 v16, v6, v47
	v_fmac_f32_e32 v15, v6, v45
	v_fmac_f32_e32 v14, v6, v46
	v_fmac_f32_e32 v13, v6, v44
	v_fmac_f32_e32 v12, v6, v43
	v_fmac_f32_e32 v11, v6, v42
	s_mov_b32 s9, 1
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v26, v5, v31
	v_fmac_f32_e32 v25, v5, v32
	ds_read2_b32 v[31:32], v7 offset0:20 offset1:28
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v24, v5, v31
	v_fmac_f32_e32 v23, v5, v32
	ds_read2_b32 v[31:32], v7 offset0:36 offset1:44
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v22, v5, v31
	v_fmac_f32_e32 v21, v5, v32
	ds_read2_b32 v[31:32], v7 offset0:52 offset1:60
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v20, v5, v31
	v_fmac_f32_e32 v19, v5, v32
	ds_read2_b32 v[31:32], v7 offset0:68 offset1:76
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v18, v5, v31
	v_fmac_f32_e32 v17, v5, v32
	ds_read2_b32 v[31:32], v7 offset0:84 offset1:92
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v16, v5, v31
	v_fmac_f32_e32 v15, v5, v32
	ds_read2_b32 v[31:32], v7 offset0:100 offset1:108
	ds_read2_b32 v[7:8], v7 offset0:116 offset1:124
	s_waitcnt lgkmcnt(1)
	v_fmac_f32_e32 v14, v5, v31
	v_fmac_f32_e32 v13, v5, v32
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v12, v5, v7
	v_fmac_f32_e32 v11, v5, v8
	s_cbranch_vccz .LBB2_20
; %bb.23:                               ;   in Loop: Header=BB2_4 Depth=1
	s_or_b32 s6, s6, 6
	s_mov_b32 s8, 0
	s_mov_b32 s7, -1
.LBB2_24:                               ;   Parent Loop BB2_4 Depth=1
                                        ; =>  This Loop Header: Depth=2
                                        ;       Child Loop BB2_25 Depth 3
	v_mov_b32_e32 v45, 0
	v_mov_b32_e32 v47, 0
	v_mov_b32_e32 v48, 0
	v_mov_b32_e32 v49, 0
	v_mov_b32_e32 v50, 0
	v_mov_b32_e32 v51, 0
	v_mov_b32_e32 v52, 0
	v_mov_b32_e32 v53, 0
	v_mov_b32_e32 v54, 0
	v_mov_b32_e32 v55, 0
	v_mov_b32_e32 v56, 0
	v_mov_b32_e32 v57, 0
	v_mov_b32_e32 v46, 0
	v_mov_b32_e32 v44, 0
	v_mov_b32_e32 v43, 0
	v_mov_b32_e32 v42, 0
	s_lshl_b32 s9, s8, 2
	s_xor_b32 s7, s7, -1
	s_lshl_b32 s10, s8, 5
	s_or_b32 s11, s9, 8
	s_mov_b32 s19, -1
	s_mov_b32 s13, 0
.LBB2_25:                               ;   Parent Loop BB2_4 Depth=1
                                        ;     Parent Loop BB2_24 Depth=2
                                        ; =>    This Inner Loop Header: Depth=3
	s_and_b32 s12, s19, exec_lo
	s_cselect_b32 s12, 1, 0
	s_or_b32 s19, s13, s6
	s_lshl4_add_u32 s13, s13, s10
	s_mul_hi_i32 s23, s19, s20
	s_mul_i32 s22, s19, s20
	s_lshl1_add_u32 s13, s13, 0
	s_lshl_b64 s[22:23], s[22:23], 4
	s_mov_b32 s19, 0
	v_add_co_u32 v5, vcc_lo, v29, s22
	v_add_co_ci_u32_e32 v6, vcc_lo, s23, v30, vcc_lo
	s_cmp_lg_u32 s12, 1
	s_waitcnt_vscnt null, 0x0
	global_load_dwordx4 v[5:8], v[5:6], off
	s_waitcnt vmcnt(0)
	v_lshrrev_b32_e32 v31, s9, v5
	v_lshrrev_b32_e32 v5, s11, v5
	;;#ASMSTART
	v_and_or_b32 v5, v5, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v58, v5, v38
	;;#ASMEND
	v_mov_b32_e32 v5, s13
	v_lshrrev_b32_e32 v32, s9, v6
	;;#ASMSTART
	v_and_or_b32 v31, v31, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v32, v32, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v60, v31, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v59, v32, v38
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:384
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v57, v60, v31, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v60, v31, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v59, v32, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v59, v32, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	v_lshrrev_b32_e32 v6, s11, v6
	;;#ASMSTART
	v_fma_mix_f32 v57, v58, v33, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v6, v6, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v58, v33, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v6, v6, v38
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v6, v34, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v6, v34, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:896
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v56, v60, v31, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v60, v31, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v59, v32, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v59, v32, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v58, v33, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v58, v33, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v6, v34, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v6, v34, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:1408
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v55, v60, v31, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v60, v31, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v59, v32, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v59, v32, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v58, v33, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v58, v33, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v6, v34, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v6, v34, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:1920
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v54, v60, v31, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v60, v31, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v59, v32, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v59, v32, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v58, v33, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v58, v33, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v6, v34, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v6, v34, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:2432
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v53, v60, v31, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v60, v31, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v59, v32, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v59, v32, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v58, v33, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v58, v33, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v6, v34, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v6, v34, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:2944
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v52, v60, v31, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v60, v31, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v59, v32, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v59, v32, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v58, v33, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v58, v33, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v6, v34, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v6, v34, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:3456
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v51, v60, v31, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v60, v31, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v59, v32, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v59, v32, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v58, v33, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v58, v33, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v6, v34, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v6, v34, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:3968
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v50, v60, v31, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v60, v31, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v59, v32, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v59, v32, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v58, v33, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v58, v33, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v6, v34, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v6, v34, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:4480
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v49, v60, v31, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v60, v31, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v59, v32, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v59, v32, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v58, v33, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v58, v33, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v6, v34, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v6, v34, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:4992
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v48, v60, v31, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v60, v31, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v59, v32, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v59, v32, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v58, v33, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v58, v33, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v6, v34, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v6, v34, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:5504
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v47, v60, v31, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v60, v31, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v59, v32, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v59, v32, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v58, v33, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v58, v33, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v6, v34, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v6, v34, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:6016
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v45, v60, v31, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v60, v31, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v59, v32, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v59, v32, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v58, v33, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v58, v33, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v6, v34, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v6, v34, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:6528
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v46, v60, v31, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v60, v31, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v59, v32, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v59, v32, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v58, v33, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v58, v33, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v6, v34, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v6, v34, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:7040
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v44, v60, v31, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v60, v31, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v59, v32, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v59, v32, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v58, v33, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v58, v33, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v6, v34, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v6, v34, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:7552
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v43, v60, v31, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v60, v31, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v59, v32, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v59, v32, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v58, v33, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v58, v33, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v6, v34, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v6, v34, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:8064
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v42, v60, v31, v42 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v42, v60, v31, v42 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v42, v59, v32, v42 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v42, v59, v32, v42 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v42, v58, v33, v42 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v42, v58, v33, v42 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v42, v6, v34, v42 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	v_lshrrev_b32_e32 v31, s9, v8
	;;#ASMSTART
	v_fma_mix_f32 v42, v6, v34, v42 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	v_lshrrev_b32_e32 v6, s9, v7
	;;#ASMSTART
	v_and_or_b32 v31, v31, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v6, v6, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v61, v6, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v60, v31, v38
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:400
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v57, v61, v31, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v61, v31, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v60, v32, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	v_lshrrev_b32_e32 v7, s11, v7
	;;#ASMSTART
	v_fma_mix_f32 v57, v60, v32, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v7, v7, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v59, v7, v38
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v59, v33, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	v_lshrrev_b32_e32 v8, s11, v8
	;;#ASMSTART
	v_fma_mix_f32 v57, v59, v33, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v8, v8, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v58, v8, v38
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v58, v34, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v58, v34, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:912
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v56, v61, v31, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v61, v31, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v60, v32, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v60, v32, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v59, v33, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v59, v33, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v58, v34, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v58, v34, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:1424
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v55, v61, v31, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v61, v31, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v60, v32, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v60, v32, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v59, v33, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v59, v33, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v58, v34, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v58, v34, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:1936
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v54, v61, v31, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v61, v31, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v60, v32, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v60, v32, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v59, v33, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v59, v33, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v58, v34, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v58, v34, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:2448
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v53, v61, v31, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v61, v31, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v60, v32, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v60, v32, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v59, v33, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v59, v33, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v58, v34, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v58, v34, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:2960
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v52, v61, v31, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v61, v31, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v60, v32, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v60, v32, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v59, v33, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v59, v33, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v58, v34, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v58, v34, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:3472
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v51, v61, v31, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v61, v31, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v60, v32, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v60, v32, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v59, v33, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v59, v33, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v58, v34, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v58, v34, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:3984
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v50, v61, v31, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v61, v31, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v60, v32, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v60, v32, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v59, v33, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v59, v33, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v58, v34, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v58, v34, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:4496
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v49, v61, v31, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v61, v31, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v60, v32, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v60, v32, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v59, v33, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v59, v33, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v58, v34, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v58, v34, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:5008
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v48, v61, v31, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v61, v31, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v60, v32, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v60, v32, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v59, v33, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v59, v33, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v58, v34, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v58, v34, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:5520
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v47, v61, v31, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v61, v31, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v60, v32, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v60, v32, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v59, v33, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v59, v33, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v58, v34, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v58, v34, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:6032
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v45, v61, v31, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v61, v31, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v60, v32, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v60, v32, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v59, v33, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v59, v33, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v58, v34, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v58, v34, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:6544
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v46, v61, v31, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v61, v31, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v60, v32, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v60, v32, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v59, v33, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v59, v33, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v58, v34, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v58, v34, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:7056
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v44, v61, v31, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v61, v31, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v60, v32, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v60, v32, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v59, v33, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v59, v33, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v58, v34, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v58, v34, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:7568
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v43, v61, v31, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[5:8], v5 offset:8080
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v42, v61, v5, v42 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v61, v31, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v42, v61, v5, v42 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v60, v32, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v42, v60, v6, v42 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v60, v32, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v42, v60, v6, v42 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v59, v33, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v42, v59, v7, v42 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v59, v33, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v42, v59, v7, v42 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	s_mov_b32 s13, 1
	;;#ASMSTART
	v_fma_mix_f32 v43, v58, v34, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v42, v58, v8, v42 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v58, v34, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v42, v58, v8, v42 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	s_cbranch_scc0 .LBB2_25
; %bb.26:                               ;   in Loop: Header=BB2_24 Depth=2
	s_lshl_b32 s9, s8, 3
	s_lshl2_add_u32 s8, s8, 0
	s_or_b32 s10, s9, 22
	s_or_b32 s11, s9, 16
	v_lshrrev_b32_e32 v5, s10, v2
	v_bfe_u32 v6, v4, s11, 4
	s_or_b32 s9, s9, 20
	s_and_b32 vcc_lo, exec_lo, s7
	v_bfe_u32 v7, v4, s9, 4
	v_lshlrev_b32_e32 v5, 4, v5
	s_mov_b32 s7, 0
	v_and_or_b32 v5, v5, 48, v6
	v_lshrrev_b32_e32 v6, s10, v3
	v_cvt_f32_ubyte0_e32 v5, v5
	v_lshlrev_b32_e32 v6, 4, v6
	v_mul_f32_e32 v5, v1, v5
	v_and_or_b32 v6, v6, 48, v7
	v_add_nc_u32_e64 v7, 0x2000, s8
	s_mov_b32 s8, 1
	v_fmac_f32_e32 v26, v5, v57
	v_cvt_f32_ubyte0_e32 v6, v6
	ds_read2_b32 v[31:32], v7 offset0:6 offset1:14
	v_fmac_f32_e32 v25, v5, v56
	v_fmac_f32_e32 v24, v5, v55
	v_fmac_f32_e32 v23, v5, v54
	v_mul_f32_e64 v6, -v41, v6
	v_fmac_f32_e32 v22, v5, v53
	v_fmac_f32_e32 v21, v5, v52
	v_fmac_f32_e32 v20, v5, v51
	v_fmac_f32_e32 v19, v5, v50
	v_fmac_f32_e32 v18, v5, v49
	v_fmac_f32_e32 v17, v5, v48
	v_fmac_f32_e32 v16, v5, v47
	v_fmac_f32_e32 v15, v5, v45
	v_fmac_f32_e32 v14, v5, v46
	v_fmac_f32_e32 v13, v5, v44
	v_fmac_f32_e32 v12, v5, v43
	v_fmac_f32_e32 v11, v5, v42
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v26, v6, v31
	v_fmac_f32_e32 v25, v6, v32
	ds_read2_b32 v[31:32], v7 offset0:22 offset1:30
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v24, v6, v31
	v_fmac_f32_e32 v23, v6, v32
	ds_read2_b32 v[31:32], v7 offset0:38 offset1:46
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v22, v6, v31
	v_fmac_f32_e32 v21, v6, v32
	ds_read2_b32 v[31:32], v7 offset0:54 offset1:62
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v20, v6, v31
	v_fmac_f32_e32 v19, v6, v32
	ds_read2_b32 v[31:32], v7 offset0:70 offset1:78
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v18, v6, v31
	v_fmac_f32_e32 v17, v6, v32
	ds_read2_b32 v[31:32], v7 offset0:86 offset1:94
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v16, v6, v31
	v_fmac_f32_e32 v15, v6, v32
	ds_read2_b32 v[31:32], v7 offset0:102 offset1:110
	ds_read2_b32 v[7:8], v7 offset0:118 offset1:126
	s_waitcnt lgkmcnt(1)
	v_fmac_f32_e32 v14, v6, v31
	v_fmac_f32_e32 v13, v6, v32
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v12, v6, v7
	v_fmac_f32_e32 v11, v6, v8
	s_cbranch_vccz .LBB2_24
; %bb.27:                               ;   in Loop: Header=BB2_4 Depth=1
	s_add_i32 s17, s17, 1
	s_cmp_eq_u32 s17, s18
	s_cbranch_scc0 .LBB2_4
; %bb.28:
	s_clause 0x1                            ; 8-byte Folded Reload
	s_waitcnt_vscnt null, 0x0
	buffer_load_dword v2, off, s[24:27], 0
	buffer_load_dword v3, off, s[24:27], 0 offset:4
.LBB2_29:
	s_waitcnt vmcnt(0)
	v_lshlrev_b64 v[0:1], 2, v[2:3]
	s_cmp_lt_i32 s4, s16
	s_cselect_b32 s1, -1, 0
	s_and_b32 s2, s0, s1
	s_waitcnt lgkmcnt(0)
	v_add_co_u32 v0, vcc_lo, s14, v0
	v_add_co_ci_u32_e32 v1, vcc_lo, s15, v1, vcc_lo
	s_and_saveexec_b32 s1, s2
	s_cbranch_execz .LBB2_31
; %bb.30:
	s_mul_hi_i32 s7, s3, s4
	s_mul_i32 s6, s3, s4
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v26, off
.LBB2_31:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s1
	s_or_b32 s2, s4, 1
	s_cmp_lt_i32 s2, s16
	s_cselect_b32 s1, -1, 0
	s_and_b32 s5, s0, s1
	s_and_saveexec_b32 s1, s5
	s_cbranch_execz .LBB2_33
; %bb.32:
	s_mul_hi_i32 s7, s3, s2
	s_mul_i32 s6, s3, s2
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v25, off
.LBB2_33:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s1
	s_or_b32 s2, s4, 2
	s_cmp_lt_i32 s2, s16
	s_cselect_b32 s1, -1, 0
	s_and_b32 s5, s0, s1
	s_and_saveexec_b32 s1, s5
	s_cbranch_execz .LBB2_35
; %bb.34:
	s_mul_hi_i32 s7, s3, s2
	s_mul_i32 s6, s3, s2
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v24, off
.LBB2_35:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s1
	s_or_b32 s2, s4, 3
	s_cmp_lt_i32 s2, s16
	s_cselect_b32 s1, -1, 0
	s_and_b32 s5, s0, s1
	s_and_saveexec_b32 s1, s5
	s_cbranch_execz .LBB2_37
; %bb.36:
	s_mul_hi_i32 s7, s3, s2
	s_mul_i32 s6, s3, s2
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v23, off
.LBB2_37:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s1
	s_or_b32 s2, s4, 4
	s_cmp_lt_i32 s2, s16
	s_cselect_b32 s1, -1, 0
	s_and_b32 s5, s0, s1
	s_and_saveexec_b32 s1, s5
	s_cbranch_execz .LBB2_39
; %bb.38:
	s_mul_hi_i32 s7, s3, s2
	s_mul_i32 s6, s3, s2
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v22, off
.LBB2_39:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s1
	s_or_b32 s2, s4, 5
	s_cmp_lt_i32 s2, s16
	s_cselect_b32 s1, -1, 0
	s_and_b32 s5, s0, s1
	s_and_saveexec_b32 s1, s5
	s_cbranch_execz .LBB2_41
; %bb.40:
	s_mul_hi_i32 s7, s3, s2
	s_mul_i32 s6, s3, s2
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v21, off
.LBB2_41:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s1
	s_or_b32 s2, s4, 6
	s_cmp_lt_i32 s2, s16
	s_cselect_b32 s1, -1, 0
	s_and_b32 s5, s0, s1
	s_and_saveexec_b32 s1, s5
	s_cbranch_execz .LBB2_43
; %bb.42:
	s_mul_hi_i32 s7, s3, s2
	s_mul_i32 s6, s3, s2
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v20, off
.LBB2_43:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s1
	s_or_b32 s2, s4, 7
	s_cmp_lt_i32 s2, s16
	s_cselect_b32 s1, -1, 0
	s_and_b32 s5, s0, s1
	s_and_saveexec_b32 s1, s5
	s_cbranch_execz .LBB2_45
; %bb.44:
	s_mul_hi_i32 s7, s3, s2
	s_mul_i32 s6, s3, s2
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v19, off
.LBB2_45:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s1
	s_or_b32 s2, s4, 8
	s_cmp_lt_i32 s2, s16
	s_cselect_b32 s1, -1, 0
	s_and_b32 s5, s0, s1
	s_and_saveexec_b32 s1, s5
	s_cbranch_execz .LBB2_47
; %bb.46:
	s_mul_hi_i32 s7, s3, s2
	s_mul_i32 s6, s3, s2
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v18, off
.LBB2_47:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s1
	s_or_b32 s2, s4, 9
	s_cmp_lt_i32 s2, s16
	s_cselect_b32 s1, -1, 0
	s_and_b32 s5, s0, s1
	s_and_saveexec_b32 s1, s5
	s_cbranch_execz .LBB2_49
; %bb.48:
	s_mul_hi_i32 s7, s3, s2
	s_mul_i32 s6, s3, s2
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v17, off
.LBB2_49:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s1
	s_or_b32 s2, s4, 10
	s_cmp_lt_i32 s2, s16
	s_cselect_b32 s1, -1, 0
	s_and_b32 s5, s0, s1
	s_and_saveexec_b32 s1, s5
	s_cbranch_execz .LBB2_51
; %bb.50:
	s_mul_hi_i32 s7, s3, s2
	s_mul_i32 s6, s3, s2
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v16, off
.LBB2_51:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s1
	s_or_b32 s2, s4, 11
	s_cmp_lt_i32 s2, s16
	s_cselect_b32 s1, -1, 0
	s_and_b32 s5, s0, s1
	s_and_saveexec_b32 s1, s5
	s_cbranch_execz .LBB2_53
; %bb.52:
	s_mul_hi_i32 s7, s3, s2
	s_mul_i32 s6, s3, s2
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v15, off
.LBB2_53:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s1
	s_or_b32 s2, s4, 12
	s_cmp_lt_i32 s2, s16
	s_cselect_b32 s1, -1, 0
	s_and_b32 s5, s0, s1
	s_and_saveexec_b32 s1, s5
	s_cbranch_execz .LBB2_55
; %bb.54:
	s_mul_hi_i32 s7, s3, s2
	s_mul_i32 s6, s3, s2
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v14, off
.LBB2_55:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s1
	s_or_b32 s2, s4, 13
	s_cmp_lt_i32 s2, s16
	s_cselect_b32 s1, -1, 0
	s_and_b32 s5, s0, s1
	s_and_saveexec_b32 s1, s5
	s_cbranch_execz .LBB2_57
; %bb.56:
	s_mul_hi_i32 s7, s3, s2
	s_mul_i32 s6, s3, s2
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v13, off
.LBB2_57:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s1
	s_or_b32 s2, s4, 14
	s_cmp_lt_i32 s2, s16
	s_cselect_b32 s1, -1, 0
	s_and_b32 s5, s0, s1
	s_and_saveexec_b32 s1, s5
	s_cbranch_execz .LBB2_59
; %bb.58:
	s_mul_hi_i32 s7, s3, s2
	s_mul_i32 s6, s3, s2
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v12, off
.LBB2_59:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s1
	s_or_b32 s4, s4, 15
	s_cmp_lt_i32 s4, s16
	s_cselect_b32 s1, -1, 0
	s_and_b32 s0, s0, s1
	s_and_saveexec_b32 s1, s0
	s_cbranch_execz .LBB2_61
; %bb.60:
	s_mul_hi_i32 s1, s3, s4
	s_mul_i32 s0, s3, s4
	s_lshl_b64 s[0:1], s[0:1], 2
	v_add_co_u32 v0, vcc_lo, v0, s0
	v_add_co_ci_u32_e32 v1, vcc_lo, s1, v1, vcc_lo
	global_store_dword v[0:1], v11, off
.LBB2_61:
	s_endpgm
.Lfunc_end2:
	.size	_ZL15mmq_q4kt_kernelILi128ELi16ELi256ELi1ELi0ELi16ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii, .Lfunc_end2-_ZL15mmq_q4kt_kernelILi128ELi16ELi256ELi1ELi0ELi16ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii
	.cfi_endproc
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel _ZL15mmq_q4kt_kernelILi128ELi16ELi256ELi1ELi0ELi16ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii
		.amdhsa_group_segment_fixed_size 0
		.amdhsa_private_segment_fixed_size 12
		.amdhsa_kernarg_size 60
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
		.amdhsa_system_sgpr_private_segment_wavefront_offset 1
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 1
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 64
		.amdhsa_next_free_sgpr 28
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
	.section	.text._ZL15mmq_q4kt_kernelILi128ELi16ELi256ELi1ELi0ELi16ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii,"axG",@progbits,_ZL15mmq_q4kt_kernelILi128ELi16ELi256ELi1ELi0ELi16ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii,comdat
                                        ; -- End function
	.set .L_ZL15mmq_q4kt_kernelILi128ELi16ELi256ELi1ELi0ELi16ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.num_vgpr, 64
	.set .L_ZL15mmq_q4kt_kernelILi128ELi16ELi256ELi1ELi0ELi16ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.num_agpr, 0
	.set .L_ZL15mmq_q4kt_kernelILi128ELi16ELi256ELi1ELi0ELi16ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.numbered_sgpr, 28
	.set .L_ZL15mmq_q4kt_kernelILi128ELi16ELi256ELi1ELi0ELi16ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.num_named_barrier, 0
	.set .L_ZL15mmq_q4kt_kernelILi128ELi16ELi256ELi1ELi0ELi16ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.private_seg_size, 12
	.set .L_ZL15mmq_q4kt_kernelILi128ELi16ELi256ELi1ELi0ELi16ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.uses_vcc, 1
	.set .L_ZL15mmq_q4kt_kernelILi128ELi16ELi256ELi1ELi0ELi16ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.uses_flat_scratch, 0
	.set .L_ZL15mmq_q4kt_kernelILi128ELi16ELi256ELi1ELi0ELi16ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.has_dyn_sized_stack, 0
	.set .L_ZL15mmq_q4kt_kernelILi128ELi16ELi256ELi1ELi0ELi16ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.has_recursion, 0
	.set .L_ZL15mmq_q4kt_kernelILi128ELi16ELi256ELi1ELi0ELi16ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 27548
; TotalNumSgprs: 30
; NumVgprs: 64
; ScratchSize: 12
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 7
; NumSGPRsForWavesPerEU: 30
; NumVGPRsForWavesPerEU: 64
; Occupancy: 16
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 1
; COMPUTE_PGM_RSRC2:USER_SGPR: 6
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
	.section	.text._ZL15mmq_q4kt_kernelILi128ELi8ELi128ELi1ELi0ELi20ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii,"axG",@progbits,_ZL15mmq_q4kt_kernelILi128ELi8ELi128ELi1ELi0ELi20ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii,comdat
	.globl	_ZL15mmq_q4kt_kernelILi128ELi8ELi128ELi1ELi0ELi20ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii ; -- Begin function _ZL15mmq_q4kt_kernelILi128ELi8ELi128ELi1ELi0ELi20ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii
	.p2align	8
	.type	_ZL15mmq_q4kt_kernelILi128ELi8ELi128ELi1ELi0ELi20ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii,@function
_ZL15mmq_q4kt_kernelILi128ELi8ELi128ELi1ELi0ELi20ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii: ; @_ZL15mmq_q4kt_kernelILi128ELi8ELi128ELi1ELi0ELi20ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii
	.cfi_startproc
; %bb.0:
	.cfi_escape 0x0f, 0x04, 0x30, 0x36, 0xe9, 0x02 ; CFA is 0 in private_wave aspace
	.cfi_undefined 16
	s_clause 0x1
	s_load_dword s21, s[4:5], 0x20
	s_load_dwordx4 s[16:19], s[4:5], 0x28
	v_and_b32_e32 v1, 31, v0
	v_and_b32_e32 v2, 0x60, v0
	s_lshl_b32 s0, s6, 7
	s_load_dword s20, s[4:5], 0x38
	v_or3_b32 v1, s0, v2, v1
	s_waitcnt lgkmcnt(0)
	v_cmp_gt_i32_e64 s0, s21, v1
	s_add_i32 s1, s21, -1
	s_cmp_lt_i32 s17, s18
	v_cndmask_b32_e64 v8, s1, v1, s0
	s_mov_b32 s1, -1
	v_ashrrev_i32_e32 v9, 31, v8
	s_cbranch_scc1 .LBB3_2
; %bb.1:
	s_mov_b32 s1, 0
.LBB3_2:
	s_load_dwordx8 s[8:15], s[4:5], 0x0
	s_lshl_b32 s4, s7, 3
	v_mov_b32_e32 v17, 0
	s_and_b32 s1, s1, exec_lo
	v_mov_b32_e32 v16, 0
	v_mov_b32_e32 v15, 0
	v_mov_b32_e32 v14, 0
	v_mov_b32_e32 v13, 0
	v_mov_b32_e32 v12, 0
	v_mov_b32_e32 v11, 0
	v_mov_b32_e32 v10, 0
	s_cselect_b32 s1, 1, 0
	s_cmp_lg_u32 s1, 1
	s_cbranch_scc1 .LBB3_31
; %bb.3:
	v_lshrrev_b32_e32 v5, 4, v0
	v_lshlrev_b64 v[1:2], 4, v[8:9]
	v_and_b32_e32 v11, 15, v0
	v_cmp_gt_u32_e64 s1, 0x80, v0
	v_and_b32_e32 v7, 3, v0
	v_or_b32_e32 v6, s4, v5
	v_and_b32_e32 v18, 0x70, v0
	s_waitcnt lgkmcnt(0)
	v_add_co_u32 v20, vcc_lo, s10, v1
	v_add_co_ci_u32_e32 v21, vcc_lo, s11, v2, vcc_lo
	v_mad_i64_i32 v[3:4], s2, s19, v6, 0
	v_lshlrev_b32_e32 v0, 5, v11
	v_cmp_eq_u32_e64 s2, 0, v7
	v_lshlrev_b32_e32 v5, 8, v5
	v_lshlrev_b32_e32 v7, 4, v11
	v_mov_b32_e32 v10, 0
	v_add_nc_u32_e32 v19, 0, v11
	v_cmp_gt_i32_e64 s3, s16, v6
	v_lshlrev_b64 v[3:4], 2, v[3:4]
	v_add3_u32 v26, 0, v5, v7
	v_mov_b32_e32 v27, 0xf000f
	v_mov_b32_e32 v28, 0x64006400
	v_mov_b32_e32 v29, 0xe400e400
	v_mbcnt_lo_u32_b32 v30, -1, 0
	v_add_co_u32 v3, vcc_lo, s12, v3
	v_add_co_ci_u32_e32 v4, vcc_lo, s13, v4, vcc_lo
	v_mov_b32_e32 v11, 0
	v_add_co_u32 v22, vcc_lo, v3, v0
	v_add_co_ci_u32_e32 v23, vcc_lo, 0, v4, vcc_lo
	v_add_co_u32 v24, vcc_lo, s8, v1
	v_add_co_ci_u32_e32 v25, vcc_lo, s9, v2, vcc_lo
	v_mov_b32_e32 v12, 0
	v_mov_b32_e32 v13, 0
	v_mov_b32_e32 v14, 0
	v_mov_b32_e32 v15, 0
	v_mov_b32_e32 v16, 0
	v_mov_b32_e32 v17, 0
.LBB3_4:                                ; =>This Loop Header: Depth=1
                                        ;     Child Loop BB3_10 Depth 2
                                        ;       Child Loop BB3_11 Depth 3
                                        ;     Child Loop BB3_14 Depth 2
                                        ;       Child Loop BB3_15 Depth 3
                                        ;     Child Loop BB3_23 Depth 2
                                        ;       Child Loop BB3_24 Depth 3
                                        ;     Child Loop BB3_27 Depth 2
                                        ;       Child Loop BB3_28 Depth 3
	s_mul_hi_i32 s7, s17, s21
	s_mul_i32 s6, s17, s21
	s_lshl_b64 s[6:7], s[6:7], 4
	v_add_co_u32 v0, vcc_lo, v20, s6
	v_add_co_ci_u32_e32 v1, vcc_lo, s7, v21, vcc_lo
	s_waitcnt_vscnt null, 0x0
	global_load_dwordx4 v[0:3], v[0:1], off
	s_waitcnt vmcnt(0)
	s_barrier
	buffer_gl0_inv
	s_and_saveexec_b32 s5, s1
	s_cbranch_execz .LBB3_9
; %bb.5:                                ;   in Loop: Header=BB3_4 Depth=1
	v_mov_b32_e32 v4, 0
	v_mov_b32_e32 v31, 0
	v_mov_b32_e32 v5, v4
	v_mov_b32_e32 v6, v4
	v_mov_b32_e32 v7, v4
	s_and_saveexec_b32 s6, s3
	s_cbranch_execz .LBB3_7
; %bb.6:                                ;   in Loop: Header=BB3_4 Depth=1
	s_lshl_b32 s8, s17, 8
	s_ashr_i32 s9, s8, 31
	s_lshl_b64 s[8:9], s[8:9], 2
	v_add_co_u32 v31, vcc_lo, v22, s8
	v_add_co_ci_u32_e32 v32, vcc_lo, s9, v23, vcc_lo
	s_clause 0x1
	global_load_dwordx4 v[4:7], v[31:32], off
	global_load_dwordx4 v[31:34], v[31:32], off offset:16
	s_waitcnt vmcnt(1)
	v_cvt_f16_f32_e32 v35, v4
	v_cvt_f16_f32_e32 v36, v6
	s_waitcnt vmcnt(0)
	v_cvt_f16_f32_e32 v37, v31
	v_cvt_f16_f32_e32 v39, v5
	v_add_f32_e32 v4, v4, v5
	v_add_f32_e32 v5, v6, v7
	v_add_f32_e32 v6, v31, v32
	v_add_f32_e32 v31, v33, v34
	v_cvt_f16_f32_e32 v38, v33
	v_cvt_f16_f32_e32 v7, v7
	v_cvt_f16_f32_e32 v32, v32
	v_cvt_f16_f32_e32 v33, v34
	v_add_f32_e32 v34, v4, v5
	v_add_f32_e32 v31, v6, v31
	v_pack_b32_f16 v4, v35, v36
	v_pack_b32_f16 v5, v37, v38
	v_pack_b32_f16 v6, v39, v7
	v_pack_b32_f16 v7, v32, v33
	v_add_f32_e32 v31, v34, v31
.LBB3_7:                                ;   in Loop: Header=BB3_4 Depth=1
	s_or_b32 exec_lo, exec_lo, s6
	v_xor_b32_e32 v32, 1, v30
	v_bfi_b32 v33, v30, 0, 32
	v_xor_b32_e32 v34, 2, v30
	s_waitcnt_vscnt null, 0x0
	ds_write_b128 v26, v[4:7]
	v_cmp_lt_u32_e32 vcc_lo, v32, v33
	v_cndmask_b32_e32 v32, v30, v32, vcc_lo
	v_cmp_lt_u32_e32 vcc_lo, v34, v33
	v_lshlrev_b32_e32 v32, 2, v32
	v_cndmask_b32_e32 v33, v30, v34, vcc_lo
	ds_bpermute_b32 v32, v32, v31
	s_waitcnt lgkmcnt(0)
	v_add_f32_e32 v31, v31, v32
	v_lshlrev_b32_e32 v32, 2, v33
	ds_bpermute_b32 v32, v32, v31
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_and_b32 exec_lo, exec_lo, s2
	s_cbranch_execz .LBB3_9
; %bb.8:                                ;   in Loop: Header=BB3_4 Depth=1
	s_waitcnt lgkmcnt(0)
	v_add_f32_e32 v4, v31, v32
	v_add_nc_u32_e32 v5, v19, v18
	ds_write_b32 v5, v4 offset:2048
.LBB3_9:                                ;   in Loop: Header=BB3_4 Depth=1
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s5
	v_cvt_f32_f16_sdwa v31, v0 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:WORD_1
	v_cvt_f32_f16_e32 v0, v0
	s_lshl_b32 s5, s17, 3
	s_mov_b32 s7, 0
	s_mov_b32 s6, -1
	s_waitcnt lgkmcnt(0)
	s_barrier
	s_waitcnt_vscnt null, 0x0
	buffer_gl0_inv
.LBB3_10:                               ;   Parent Loop BB3_4 Depth=1
                                        ; =>  This Loop Header: Depth=2
                                        ;       Child Loop BB3_11 Depth 3
	v_mov_b32_e32 v7, 0
	v_mov_b32_e32 v32, 0
	v_mov_b32_e32 v34, 0
	v_mov_b32_e32 v35, 0
	v_mov_b32_e32 v33, 0
	v_mov_b32_e32 v6, 0
	v_mov_b32_e32 v5, 0
	v_mov_b32_e32 v4, 0
	s_lshl_b32 s8, s7, 2
	s_lshl_b32 s10, s7, 5
	s_xor_b32 s6, s6, -1
	s_or_b32 s9, s8, 8
	s_lshl_b32 s10, s10, 1
	s_mov_b32 s11, -1
	s_mov_b32 s12, 0
.LBB3_11:                               ;   Parent Loop BB3_4 Depth=1
                                        ;     Parent Loop BB3_10 Depth=2
                                        ; =>    This Inner Loop Header: Depth=3
	s_or_b32 s19, s12, s5
	s_lshl_b32 s22, s12, 5
	s_mul_hi_i32 s13, s19, s21
	s_mul_i32 s12, s19, s21
	s_or_b32 s19, s22, s10
	s_lshl_b64 s[12:13], s[12:13], 4
	v_add_co_u32 v36, vcc_lo, v24, s12
	v_add_co_ci_u32_e32 v37, vcc_lo, s13, v25, vcc_lo
	s_and_b32 vcc_lo, exec_lo, s11
	s_mov_b32 s11, 0
	s_mov_b32 s12, 1
	s_waitcnt_vscnt null, 0x0
	global_load_dwordx4 v[36:39], v[36:37], off
	s_waitcnt vmcnt(0)
	v_lshrrev_b32_e32 v40, s8, v36
	;;#ASMSTART
	v_and_or_b32 v40, v40, v27, v28
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v45, v40, v29
	;;#ASMEND
	v_mov_b32_e32 v40, s19
	v_lshrrev_b32_e32 v41, s8, v37
	;;#ASMSTART
	v_and_or_b32 v41, v41, v27, v28
	;;#ASMEND
	v_lshrrev_b32_e32 v36, s9, v36
	;;#ASMSTART
	v_pk_add_f16 v46, v41, v29
	;;#ASMEND
	ds_read_b128 v[41:44], v40
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v35, v45, v41, v35
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v36, v36, v27, v28
	;;#ASMEND
	v_lshrrev_b32_e32 v37, s9, v37
	;;#ASMSTART
	v_pk_fma_f16 v35, v46, v42, v35
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v37, v37, v27, v28
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v36, v36, v29
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v35, v36, v43, v35
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v37, v37, v29
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v35, v37, v44, v35
	;;#ASMEND
	ds_read_b128 v[41:44], v40 offset:256
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v34, v45, v41, v34
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v34, v46, v42, v34
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v34, v36, v43, v34
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v34, v37, v44, v34
	;;#ASMEND
	ds_read_b128 v[41:44], v40 offset:512
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v32, v45, v41, v32
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v32, v46, v42, v32
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v32, v36, v43, v32
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v32, v37, v44, v32
	;;#ASMEND
	ds_read_b128 v[41:44], v40 offset:768
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v7, v45, v41, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v46, v42, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v36, v43, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v37, v44, v7
	;;#ASMEND
	ds_read_b128 v[41:44], v40 offset:1024
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v33, v45, v41, v33
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v33, v46, v42, v33
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v33, v36, v43, v33
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v33, v37, v44, v33
	;;#ASMEND
	ds_read_b128 v[41:44], v40 offset:1280
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v6, v45, v41, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v46, v42, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v36, v43, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v37, v44, v6
	;;#ASMEND
	ds_read_b128 v[41:44], v40 offset:1536
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v5, v45, v41, v5
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v5, v46, v42, v5
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v5, v36, v43, v5
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v5, v37, v44, v5
	;;#ASMEND
	ds_read_b128 v[41:44], v40 offset:1792
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v4, v45, v41, v4
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v4, v46, v42, v4
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v4, v36, v43, v4
	;;#ASMEND
	v_lshrrev_b32_e32 v36, s8, v38
	;;#ASMSTART
	v_pk_fma_f16 v4, v37, v44, v4
	;;#ASMEND
	v_lshrrev_b32_e32 v37, s8, v39
	;;#ASMSTART
	v_and_or_b32 v36, v36, v27, v28
	;;#ASMEND
	v_lshrrev_b32_e32 v38, s9, v38
	;;#ASMSTART
	v_and_or_b32 v37, v37, v27, v28
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v36, v36, v29
	;;#ASMEND
	ds_read_b128 v[41:44], v40 offset:16
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v35, v36, v41, v35
	;;#ASMEND
	v_lshrrev_b32_e32 v39, s9, v39
	;;#ASMSTART
	v_and_or_b32 v38, v38, v27, v28
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v37, v37, v29
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v35, v37, v42, v35
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v39, v39, v27, v28
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v38, v38, v29
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v35, v38, v43, v35
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v39, v39, v29
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v35, v39, v44, v35
	;;#ASMEND
	ds_read_b128 v[41:44], v40 offset:272
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v34, v36, v41, v34
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v34, v37, v42, v34
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v34, v38, v43, v34
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v34, v39, v44, v34
	;;#ASMEND
	ds_read_b128 v[41:44], v40 offset:528
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v32, v36, v41, v32
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v32, v37, v42, v32
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v32, v38, v43, v32
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v32, v39, v44, v32
	;;#ASMEND
	ds_read_b128 v[41:44], v40 offset:784
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v7, v36, v41, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v37, v42, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v38, v43, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v39, v44, v7
	;;#ASMEND
	ds_read_b128 v[41:44], v40 offset:1040
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v33, v36, v41, v33
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v33, v37, v42, v33
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v33, v38, v43, v33
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v33, v39, v44, v33
	;;#ASMEND
	ds_read_b128 v[41:44], v40 offset:1296
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v6, v36, v41, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v37, v42, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v38, v43, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v39, v44, v6
	;;#ASMEND
	ds_read_b128 v[41:44], v40 offset:1552
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v5, v36, v41, v5
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v5, v37, v42, v5
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v5, v38, v43, v5
	;;#ASMEND
	ds_read_b128 v[40:43], v40 offset:1808
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v4, v36, v40, v4
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v4, v37, v41, v4
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v4, v38, v42, v4
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v5, v39, v44, v5
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v4, v39, v43, v4
	;;#ASMEND
	s_cbranch_vccnz .LBB3_11
; %bb.12:                               ;   in Loop: Header=BB3_10 Depth=2
	s_lshl_b32 s8, s7, 3
	s_lshl2_add_u32 s7, s7, 0
	v_bfe_u32 v36, v1, s8, 6
	v_add_nc_u32_e64 v42, 0x800, s7
	v_bfe_u32 v40, v2, s8, 6
	s_and_b32 s6, s6, exec_lo
	s_cselect_b32 s6, 1, 0
	v_cvt_f32_ubyte0_e32 v43, v36
	ds_read2_b32 v[36:37], v42 offset1:4
	ds_read2_b32 v[38:39], v42 offset0:8 offset1:12
	v_cvt_f32_ubyte0_e32 v44, v40
	ds_read2_b32 v[40:41], v42 offset0:16 offset1:20
	s_mov_b32 s7, 1
	v_mul_f32_e32 v45, v0, v43
	ds_read2_b32 v[42:43], v42 offset0:24 offset1:28
	v_mul_f32_e64 v44, -v31, v44
	;;#ASMSTART
	v_fma_mix_f32 v17, v45, v35, v17 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v16, v45, v34, v16 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v15, v45, v32, v15 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v14, v45, v7, v14 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v13, v45, v33, v13 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v12, v45, v6, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v11, v45, v5, v11 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v10, v45, v4, v10 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v17, v45, v35, v17 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v16, v45, v34, v16 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v15, v45, v32, v15 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v14, v45, v7, v14 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v13, v45, v33, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v12, v45, v6, v12 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v11, v45, v5, v11 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v10, v45, v4, v10 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	s_waitcnt lgkmcnt(3)
	v_fmac_f32_e32 v17, v44, v36
	v_fmac_f32_e32 v16, v44, v37
	s_waitcnt lgkmcnt(2)
	v_fmac_f32_e32 v15, v44, v38
	v_fmac_f32_e32 v14, v44, v39
	s_waitcnt lgkmcnt(1)
	v_fmac_f32_e32 v13, v44, v40
	v_fmac_f32_e32 v12, v44, v41
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v11, v44, v42
	v_fmac_f32_e32 v10, v44, v43
	s_cmp_lg_u32 s6, 1
	s_mov_b32 s6, 0
	s_cbranch_scc1 .LBB3_10
; %bb.13:                               ;   in Loop: Header=BB3_4 Depth=1
	s_or_b32 s6, s5, 2
	s_mov_b32 s8, 0
	s_mov_b32 s7, -1
.LBB3_14:                               ;   Parent Loop BB3_4 Depth=1
                                        ; =>  This Loop Header: Depth=2
                                        ;       Child Loop BB3_15 Depth 3
	v_mov_b32_e32 v7, 0
	v_mov_b32_e32 v32, 0
	v_mov_b32_e32 v34, 0
	v_mov_b32_e32 v35, 0
	v_mov_b32_e32 v33, 0
	v_mov_b32_e32 v6, 0
	v_mov_b32_e32 v5, 0
	v_mov_b32_e32 v4, 0
	s_lshl_b32 s9, s8, 2
	s_xor_b32 s7, s7, -1
	s_lshl_b32 s10, s8, 5
	s_or_b32 s11, s9, 8
	s_mov_b32 s19, -1
	s_mov_b32 s13, 0
.LBB3_15:                               ;   Parent Loop BB3_4 Depth=1
                                        ;     Parent Loop BB3_14 Depth=2
                                        ; =>    This Inner Loop Header: Depth=3
	s_and_b32 s12, s19, exec_lo
	s_cselect_b32 s12, 1, 0
	s_or_b32 s19, s13, s6
	s_lshl4_add_u32 s13, s13, s10
	s_mul_hi_i32 s23, s19, s21
	s_mul_i32 s22, s19, s21
	s_lshl1_add_u32 s13, s13, 0
	s_lshl_b64 s[22:23], s[22:23], 4
	s_mov_b32 s19, 0
	v_add_co_u32 v36, vcc_lo, v24, s22
	v_add_co_ci_u32_e32 v37, vcc_lo, s23, v25, vcc_lo
	s_cmp_lg_u32 s12, 1
	s_waitcnt_vscnt null, 0x0
	global_load_dwordx4 v[36:39], v[36:37], off
	s_waitcnt vmcnt(0)
	v_lshrrev_b32_e32 v40, s9, v36
	;;#ASMSTART
	v_and_or_b32 v40, v40, v27, v28
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v45, v40, v29
	;;#ASMEND
	v_mov_b32_e32 v40, s13
	v_lshrrev_b32_e32 v41, s9, v37
	;;#ASMSTART
	v_and_or_b32 v41, v41, v27, v28
	;;#ASMEND
	v_lshrrev_b32_e32 v36, s11, v36
	;;#ASMSTART
	v_pk_add_f16 v46, v41, v29
	;;#ASMEND
	ds_read_b128 v[41:44], v40 offset:128
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v35, v45, v41, v35
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v36, v36, v27, v28
	;;#ASMEND
	v_lshrrev_b32_e32 v37, s11, v37
	;;#ASMSTART
	v_pk_fma_f16 v35, v46, v42, v35
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v37, v37, v27, v28
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v36, v36, v29
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v35, v36, v43, v35
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v37, v37, v29
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v35, v37, v44, v35
	;;#ASMEND
	ds_read_b128 v[41:44], v40 offset:384
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v34, v45, v41, v34
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v34, v46, v42, v34
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v34, v36, v43, v34
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v34, v37, v44, v34
	;;#ASMEND
	ds_read_b128 v[41:44], v40 offset:640
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v32, v45, v41, v32
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v32, v46, v42, v32
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v32, v36, v43, v32
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v32, v37, v44, v32
	;;#ASMEND
	ds_read_b128 v[41:44], v40 offset:896
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v7, v45, v41, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v46, v42, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v36, v43, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v37, v44, v7
	;;#ASMEND
	ds_read_b128 v[41:44], v40 offset:1152
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v33, v45, v41, v33
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v33, v46, v42, v33
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v33, v36, v43, v33
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v33, v37, v44, v33
	;;#ASMEND
	ds_read_b128 v[41:44], v40 offset:1408
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v6, v45, v41, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v46, v42, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v36, v43, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v37, v44, v6
	;;#ASMEND
	ds_read_b128 v[41:44], v40 offset:1664
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v5, v45, v41, v5
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v5, v46, v42, v5
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v5, v36, v43, v5
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v5, v37, v44, v5
	;;#ASMEND
	ds_read_b128 v[41:44], v40 offset:1920
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v4, v45, v41, v4
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v4, v46, v42, v4
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v4, v36, v43, v4
	;;#ASMEND
	v_lshrrev_b32_e32 v36, s9, v38
	;;#ASMSTART
	v_pk_fma_f16 v4, v37, v44, v4
	;;#ASMEND
	v_lshrrev_b32_e32 v37, s9, v39
	;;#ASMSTART
	v_and_or_b32 v36, v36, v27, v28
	;;#ASMEND
	v_lshrrev_b32_e32 v38, s11, v38
	;;#ASMSTART
	v_and_or_b32 v37, v37, v27, v28
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v36, v36, v29
	;;#ASMEND
	ds_read_b128 v[41:44], v40 offset:144
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v35, v36, v41, v35
	;;#ASMEND
	v_lshrrev_b32_e32 v39, s11, v39
	;;#ASMSTART
	v_and_or_b32 v38, v38, v27, v28
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v37, v37, v29
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v35, v37, v42, v35
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v39, v39, v27, v28
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v38, v38, v29
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v35, v38, v43, v35
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v39, v39, v29
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v35, v39, v44, v35
	;;#ASMEND
	ds_read_b128 v[41:44], v40 offset:400
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v34, v36, v41, v34
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v34, v37, v42, v34
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v34, v38, v43, v34
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v34, v39, v44, v34
	;;#ASMEND
	ds_read_b128 v[41:44], v40 offset:656
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v32, v36, v41, v32
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v32, v37, v42, v32
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v32, v38, v43, v32
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v32, v39, v44, v32
	;;#ASMEND
	ds_read_b128 v[41:44], v40 offset:912
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v7, v36, v41, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v37, v42, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v38, v43, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v39, v44, v7
	;;#ASMEND
	ds_read_b128 v[41:44], v40 offset:1168
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v33, v36, v41, v33
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v33, v37, v42, v33
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v33, v38, v43, v33
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v33, v39, v44, v33
	;;#ASMEND
	ds_read_b128 v[41:44], v40 offset:1424
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v6, v36, v41, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v37, v42, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v38, v43, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v39, v44, v6
	;;#ASMEND
	ds_read_b128 v[41:44], v40 offset:1680
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v5, v36, v41, v5
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v5, v37, v42, v5
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v5, v38, v43, v5
	;;#ASMEND
	ds_read_b128 v[40:43], v40 offset:1936
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v4, v36, v40, v4
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v4, v37, v41, v4
	;;#ASMEND
	s_mov_b32 s13, 1
	;;#ASMSTART
	v_pk_fma_f16 v4, v38, v42, v4
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v5, v39, v44, v5
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v4, v39, v43, v4
	;;#ASMEND
	s_cbranch_scc0 .LBB3_15
; %bb.16:                               ;   in Loop: Header=BB3_14 Depth=2
	s_lshl_b32 s9, s8, 3
	s_lshl2_add_u32 s8, s8, 0
	s_or_b32 s9, s9, 16
	v_add_nc_u32_e64 v42, 0x800, s8
	v_bfe_u32 v38, v1, s9, 6
	v_bfe_u32 v43, v2, s9, 6
	s_mov_b32 s8, 1
	s_and_b32 vcc_lo, exec_lo, s7
	ds_read2_b32 v[36:37], v42 offset0:2 offset1:6
	v_cvt_f32_ubyte0_e32 v44, v38
	ds_read2_b32 v[38:39], v42 offset0:10 offset1:14
	ds_read2_b32 v[40:41], v42 offset0:18 offset1:22
	v_cvt_f32_ubyte0_e32 v45, v43
	ds_read2_b32 v[42:43], v42 offset0:26 offset1:30
	s_mov_b32 s7, 0
	v_mul_f32_e32 v44, v0, v44
	;;#ASMSTART
	v_fma_mix_f32 v17, v44, v35, v17 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	v_mul_f32_e64 v45, -v31, v45
	;;#ASMSTART
	v_fma_mix_f32 v16, v44, v34, v16 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v15, v44, v32, v15 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v14, v44, v7, v14 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v13, v44, v33, v13 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v12, v44, v6, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v11, v44, v5, v11 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v10, v44, v4, v10 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v17, v44, v35, v17 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v16, v44, v34, v16 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v15, v44, v32, v15 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v14, v44, v7, v14 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v13, v44, v33, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v12, v44, v6, v12 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v11, v44, v5, v11 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v10, v44, v4, v10 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	s_waitcnt lgkmcnt(3)
	v_fmac_f32_e32 v17, v45, v36
	v_fmac_f32_e32 v16, v45, v37
	s_waitcnt lgkmcnt(2)
	v_fmac_f32_e32 v15, v45, v38
	v_fmac_f32_e32 v14, v45, v39
	s_waitcnt lgkmcnt(1)
	v_fmac_f32_e32 v13, v45, v40
	v_fmac_f32_e32 v12, v45, v41
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v11, v45, v42
	v_fmac_f32_e32 v10, v45, v43
	s_cbranch_vccz .LBB3_14
; %bb.17:                               ;   in Loop: Header=BB3_4 Depth=1
	s_barrier
	s_waitcnt_vscnt null, 0x0
	buffer_gl0_inv
	s_and_saveexec_b32 s6, s1
	s_cbranch_execz .LBB3_22
; %bb.18:                               ;   in Loop: Header=BB3_4 Depth=1
	v_mov_b32_e32 v4, 0
	v_mov_b32_e32 v32, 0
	v_mov_b32_e32 v5, v4
	v_mov_b32_e32 v6, v4
	v_mov_b32_e32 v7, v4
	s_and_saveexec_b32 s7, s3
	s_cbranch_execz .LBB3_20
; %bb.19:                               ;   in Loop: Header=BB3_4 Depth=1
	s_lshl_b32 s8, s17, 8
	s_ashr_i32 s9, s8, 31
	s_lshl_b64 s[8:9], s[8:9], 2
	v_add_co_u32 v32, vcc_lo, v22, s8
	v_add_co_ci_u32_e32 v33, vcc_lo, s9, v23, vcc_lo
	s_clause 0x1
	global_load_dwordx4 v[4:7], v[32:33], off offset:512
	global_load_dwordx4 v[32:35], v[32:33], off offset:528
	s_waitcnt vmcnt(1)
	v_cvt_f16_f32_e32 v36, v4
	v_cvt_f16_f32_e32 v37, v6
	s_waitcnt vmcnt(0)
	v_cvt_f16_f32_e32 v38, v32
	v_cvt_f16_f32_e32 v40, v5
	v_add_f32_e32 v4, v4, v5
	v_add_f32_e32 v5, v6, v7
	v_add_f32_e32 v6, v32, v33
	v_add_f32_e32 v32, v34, v35
	v_cvt_f16_f32_e32 v39, v34
	v_cvt_f16_f32_e32 v7, v7
	v_cvt_f16_f32_e32 v33, v33
	v_cvt_f16_f32_e32 v34, v35
	v_add_f32_e32 v35, v4, v5
	v_add_f32_e32 v32, v6, v32
	v_pack_b32_f16 v4, v36, v37
	v_pack_b32_f16 v5, v38, v39
	v_pack_b32_f16 v6, v40, v7
	v_pack_b32_f16 v7, v33, v34
	v_add_f32_e32 v32, v35, v32
.LBB3_20:                               ;   in Loop: Header=BB3_4 Depth=1
	s_or_b32 exec_lo, exec_lo, s7
	v_xor_b32_e32 v33, 1, v30
	v_bfi_b32 v34, v30, 0, 32
	v_xor_b32_e32 v35, 2, v30
	s_waitcnt_vscnt null, 0x0
	ds_write_b128 v26, v[4:7]
	v_cmp_lt_u32_e32 vcc_lo, v33, v34
	v_cndmask_b32_e32 v33, v30, v33, vcc_lo
	v_cmp_lt_u32_e32 vcc_lo, v35, v34
	v_lshlrev_b32_e32 v33, 2, v33
	v_cndmask_b32_e32 v34, v30, v35, vcc_lo
	ds_bpermute_b32 v33, v33, v32
	s_waitcnt lgkmcnt(0)
	v_add_f32_e32 v32, v32, v33
	v_lshlrev_b32_e32 v33, 2, v34
	ds_bpermute_b32 v33, v33, v32
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_and_b32 exec_lo, exec_lo, s2
	s_cbranch_execz .LBB3_22
; %bb.21:                               ;   in Loop: Header=BB3_4 Depth=1
	s_waitcnt lgkmcnt(0)
	v_add_f32_e32 v4, v32, v33
	v_add_nc_u32_e32 v5, v19, v18
	ds_write_b32 v5, v4 offset:2048
.LBB3_22:                               ;   in Loop: Header=BB3_4 Depth=1
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s6
	s_or_b32 s6, s5, 4
	s_mov_b32 s8, 0
	s_mov_b32 s7, -1
	s_waitcnt lgkmcnt(0)
	s_barrier
	s_waitcnt_vscnt null, 0x0
	buffer_gl0_inv
.LBB3_23:                               ;   Parent Loop BB3_4 Depth=1
                                        ; =>  This Loop Header: Depth=2
                                        ;       Child Loop BB3_24 Depth 3
	v_mov_b32_e32 v7, 0
	v_mov_b32_e32 v33, 0
	v_mov_b32_e32 v34, 0
	v_mov_b32_e32 v35, 0
	v_mov_b32_e32 v32, 0
	v_mov_b32_e32 v6, 0
	v_mov_b32_e32 v5, 0
	v_mov_b32_e32 v4, 0
	s_lshl_b32 s9, s8, 2
	s_lshl_b32 s11, s8, 5
	s_xor_b32 s7, s7, -1
	s_or_b32 s10, s9, 8
	s_lshl_b32 s11, s11, 1
	s_mov_b32 s12, -1
	s_mov_b32 s13, 0
.LBB3_24:                               ;   Parent Loop BB3_4 Depth=1
                                        ;     Parent Loop BB3_23 Depth=2
                                        ; =>    This Inner Loop Header: Depth=3
	s_or_b32 s19, s13, s6
	s_lshl_b32 s13, s13, 5
	s_mul_hi_i32 s23, s19, s21
	s_mul_i32 s22, s19, s21
	s_or_b32 s13, s13, s11
	s_lshl_b64 s[22:23], s[22:23], 4
	v_add_co_u32 v36, vcc_lo, v24, s22
	v_add_co_ci_u32_e32 v37, vcc_lo, s23, v25, vcc_lo
	s_and_b32 vcc_lo, exec_lo, s12
	s_mov_b32 s12, 0
	s_waitcnt_vscnt null, 0x0
	global_load_dwordx4 v[36:39], v[36:37], off
	s_waitcnt vmcnt(0)
	v_lshrrev_b32_e32 v40, s9, v36
	;;#ASMSTART
	v_and_or_b32 v40, v40, v27, v28
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v45, v40, v29
	;;#ASMEND
	v_mov_b32_e32 v40, s13
	v_lshrrev_b32_e32 v41, s9, v37
	;;#ASMSTART
	v_and_or_b32 v41, v41, v27, v28
	;;#ASMEND
	v_lshrrev_b32_e32 v36, s10, v36
	;;#ASMSTART
	v_pk_add_f16 v46, v41, v29
	;;#ASMEND
	ds_read_b128 v[41:44], v40
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v35, v45, v41, v35
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v36, v36, v27, v28
	;;#ASMEND
	v_lshrrev_b32_e32 v37, s10, v37
	;;#ASMSTART
	v_pk_fma_f16 v35, v46, v42, v35
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v37, v37, v27, v28
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v36, v36, v29
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v35, v36, v43, v35
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v37, v37, v29
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v35, v37, v44, v35
	;;#ASMEND
	ds_read_b128 v[41:44], v40 offset:256
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v34, v45, v41, v34
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v34, v46, v42, v34
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v34, v36, v43, v34
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v34, v37, v44, v34
	;;#ASMEND
	ds_read_b128 v[41:44], v40 offset:512
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v33, v45, v41, v33
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v33, v46, v42, v33
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v33, v36, v43, v33
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v33, v37, v44, v33
	;;#ASMEND
	ds_read_b128 v[41:44], v40 offset:768
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v7, v45, v41, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v46, v42, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v36, v43, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v37, v44, v7
	;;#ASMEND
	ds_read_b128 v[41:44], v40 offset:1024
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v32, v45, v41, v32
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v32, v46, v42, v32
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v32, v36, v43, v32
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v32, v37, v44, v32
	;;#ASMEND
	ds_read_b128 v[41:44], v40 offset:1280
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v6, v45, v41, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v46, v42, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v36, v43, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v37, v44, v6
	;;#ASMEND
	ds_read_b128 v[41:44], v40 offset:1536
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v5, v45, v41, v5
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v5, v46, v42, v5
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v5, v36, v43, v5
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v5, v37, v44, v5
	;;#ASMEND
	ds_read_b128 v[41:44], v40 offset:1792
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v4, v45, v41, v4
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v4, v46, v42, v4
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v4, v36, v43, v4
	;;#ASMEND
	v_lshrrev_b32_e32 v36, s9, v38
	;;#ASMSTART
	v_pk_fma_f16 v4, v37, v44, v4
	;;#ASMEND
	v_lshrrev_b32_e32 v37, s9, v39
	;;#ASMSTART
	v_and_or_b32 v36, v36, v27, v28
	;;#ASMEND
	v_lshrrev_b32_e32 v38, s10, v38
	;;#ASMSTART
	v_and_or_b32 v37, v37, v27, v28
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v36, v36, v29
	;;#ASMEND
	ds_read_b128 v[41:44], v40 offset:16
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v35, v36, v41, v35
	;;#ASMEND
	v_lshrrev_b32_e32 v39, s10, v39
	;;#ASMSTART
	v_and_or_b32 v38, v38, v27, v28
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v37, v37, v29
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v35, v37, v42, v35
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v39, v39, v27, v28
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v38, v38, v29
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v35, v38, v43, v35
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v39, v39, v29
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v35, v39, v44, v35
	;;#ASMEND
	ds_read_b128 v[41:44], v40 offset:272
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v34, v36, v41, v34
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v34, v37, v42, v34
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v34, v38, v43, v34
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v34, v39, v44, v34
	;;#ASMEND
	ds_read_b128 v[41:44], v40 offset:528
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v33, v36, v41, v33
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v33, v37, v42, v33
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v33, v38, v43, v33
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v33, v39, v44, v33
	;;#ASMEND
	ds_read_b128 v[41:44], v40 offset:784
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v7, v36, v41, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v37, v42, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v38, v43, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v39, v44, v7
	;;#ASMEND
	ds_read_b128 v[41:44], v40 offset:1040
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v32, v36, v41, v32
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v32, v37, v42, v32
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v32, v38, v43, v32
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v32, v39, v44, v32
	;;#ASMEND
	ds_read_b128 v[41:44], v40 offset:1296
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v6, v36, v41, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v37, v42, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v38, v43, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v39, v44, v6
	;;#ASMEND
	ds_read_b128 v[41:44], v40 offset:1552
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v5, v36, v41, v5
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v5, v37, v42, v5
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v5, v38, v43, v5
	;;#ASMEND
	ds_read_b128 v[40:43], v40 offset:1808
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v4, v36, v40, v4
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v4, v37, v41, v4
	;;#ASMEND
	s_mov_b32 s13, 1
	;;#ASMSTART
	v_pk_fma_f16 v4, v38, v42, v4
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v5, v39, v44, v5
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v4, v39, v43, v4
	;;#ASMEND
	s_cbranch_vccnz .LBB3_24
; %bb.25:                               ;   in Loop: Header=BB3_23 Depth=2
	s_lshl_b32 s9, s8, 3
	s_lshl2_add_u32 s8, s8, 0
	s_or_b32 s10, s9, 6
	v_bfe_u32 v37, v3, s9, 4
	v_lshrrev_b32_e32 v36, s10, v1
	v_lshrrev_b32_e32 v38, s10, v2
	s_or_b32 s9, s9, 4
	v_add_nc_u32_e64 v42, 0x800, s8
	v_bfe_u32 v40, v3, s9, 4
	v_lshlrev_b32_e32 v36, 4, v36
	v_lshlrev_b32_e32 v41, 4, v38
	s_and_b32 s7, s7, exec_lo
	s_cselect_b32 s7, 1, 0
	s_mov_b32 s8, 1
	v_and_or_b32 v43, v36, 48, v37
	ds_read2_b32 v[36:37], v42 offset1:4
	ds_read2_b32 v[38:39], v42 offset0:8 offset1:12
	v_and_or_b32 v44, v41, 48, v40
	ds_read2_b32 v[40:41], v42 offset0:16 offset1:20
	s_cmp_lg_u32 s7, 1
	v_cvt_f32_ubyte0_e32 v43, v43
	s_mov_b32 s7, 0
	v_cvt_f32_ubyte0_e32 v44, v44
	v_mul_f32_e32 v45, v0, v43
	ds_read2_b32 v[42:43], v42 offset0:24 offset1:28
	v_mul_f32_e64 v44, -v31, v44
	;;#ASMSTART
	v_fma_mix_f32 v17, v45, v35, v17 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v16, v45, v34, v16 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v15, v45, v33, v15 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v14, v45, v7, v14 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v13, v45, v32, v13 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v12, v45, v6, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v11, v45, v5, v11 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v10, v45, v4, v10 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v17, v45, v35, v17 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v16, v45, v34, v16 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v15, v45, v33, v15 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v14, v45, v7, v14 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v13, v45, v32, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v12, v45, v6, v12 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v11, v45, v5, v11 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v10, v45, v4, v10 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	s_waitcnt lgkmcnt(3)
	v_fmac_f32_e32 v17, v44, v36
	v_fmac_f32_e32 v16, v44, v37
	s_waitcnt lgkmcnt(2)
	v_fmac_f32_e32 v15, v44, v38
	v_fmac_f32_e32 v14, v44, v39
	s_waitcnt lgkmcnt(1)
	v_fmac_f32_e32 v13, v44, v40
	v_fmac_f32_e32 v12, v44, v41
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v11, v44, v42
	v_fmac_f32_e32 v10, v44, v43
	s_cbranch_scc1 .LBB3_23
; %bb.26:                               ;   in Loop: Header=BB3_4 Depth=1
	s_or_b32 s5, s5, 6
	s_mov_b32 s6, -1
.LBB3_27:                               ;   Parent Loop BB3_4 Depth=1
                                        ; =>  This Loop Header: Depth=2
                                        ;       Child Loop BB3_28 Depth 3
	v_mov_b32_e32 v6, 0
	v_mov_b32_e32 v33, 0
	v_mov_b32_e32 v34, 0
	v_mov_b32_e32 v35, 0
	v_mov_b32_e32 v32, 0
	v_mov_b32_e32 v7, 0
	v_mov_b32_e32 v5, 0
	v_mov_b32_e32 v4, 0
	s_lshl_b32 s8, s7, 2
	s_xor_b32 s6, s6, -1
	s_lshl_b32 s9, s7, 5
	s_or_b32 s10, s8, 8
	s_mov_b32 s13, -1
	s_mov_b32 s12, 0
.LBB3_28:                               ;   Parent Loop BB3_4 Depth=1
                                        ;     Parent Loop BB3_27 Depth=2
                                        ; =>    This Inner Loop Header: Depth=3
	s_and_b32 s11, s13, exec_lo
	s_cselect_b32 s11, 1, 0
	s_or_b32 s19, s12, s5
	s_lshl4_add_u32 s22, s12, s9
	s_mul_hi_i32 s13, s19, s21
	s_mul_i32 s12, s19, s21
	s_lshl1_add_u32 s19, s22, 0
	s_lshl_b64 s[12:13], s[12:13], 4
	s_cmp_lg_u32 s11, 1
	v_add_co_u32 v36, vcc_lo, v24, s12
	v_add_co_ci_u32_e32 v37, vcc_lo, s13, v25, vcc_lo
	s_mov_b32 s13, 0
	s_mov_b32 s12, 1
	s_waitcnt_vscnt null, 0x0
	global_load_dwordx4 v[36:39], v[36:37], off
	s_waitcnt vmcnt(0)
	v_lshrrev_b32_e32 v40, s8, v36
	;;#ASMSTART
	v_and_or_b32 v40, v40, v27, v28
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v45, v40, v29
	;;#ASMEND
	v_mov_b32_e32 v40, s19
	v_lshrrev_b32_e32 v41, s8, v37
	;;#ASMSTART
	v_and_or_b32 v41, v41, v27, v28
	;;#ASMEND
	v_lshrrev_b32_e32 v36, s10, v36
	;;#ASMSTART
	v_pk_add_f16 v46, v41, v29
	;;#ASMEND
	ds_read_b128 v[41:44], v40 offset:128
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v35, v45, v41, v35
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v36, v36, v27, v28
	;;#ASMEND
	v_lshrrev_b32_e32 v37, s10, v37
	;;#ASMSTART
	v_pk_fma_f16 v35, v46, v42, v35
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v37, v37, v27, v28
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v36, v36, v29
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v35, v36, v43, v35
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v37, v37, v29
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v35, v37, v44, v35
	;;#ASMEND
	ds_read_b128 v[41:44], v40 offset:384
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v34, v45, v41, v34
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v34, v46, v42, v34
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v34, v36, v43, v34
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v34, v37, v44, v34
	;;#ASMEND
	ds_read_b128 v[41:44], v40 offset:640
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v33, v45, v41, v33
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v33, v46, v42, v33
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v33, v36, v43, v33
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v33, v37, v44, v33
	;;#ASMEND
	ds_read_b128 v[41:44], v40 offset:896
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v6, v45, v41, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v46, v42, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v36, v43, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v37, v44, v6
	;;#ASMEND
	ds_read_b128 v[41:44], v40 offset:1152
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v32, v45, v41, v32
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v32, v46, v42, v32
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v32, v36, v43, v32
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v32, v37, v44, v32
	;;#ASMEND
	ds_read_b128 v[41:44], v40 offset:1408
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v7, v45, v41, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v46, v42, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v36, v43, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v37, v44, v7
	;;#ASMEND
	ds_read_b128 v[41:44], v40 offset:1664
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v5, v45, v41, v5
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v5, v46, v42, v5
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v5, v36, v43, v5
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v5, v37, v44, v5
	;;#ASMEND
	ds_read_b128 v[41:44], v40 offset:1920
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v4, v45, v41, v4
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v4, v46, v42, v4
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v4, v36, v43, v4
	;;#ASMEND
	v_lshrrev_b32_e32 v36, s8, v38
	;;#ASMSTART
	v_pk_fma_f16 v4, v37, v44, v4
	;;#ASMEND
	v_lshrrev_b32_e32 v37, s8, v39
	;;#ASMSTART
	v_and_or_b32 v36, v36, v27, v28
	;;#ASMEND
	v_lshrrev_b32_e32 v38, s10, v38
	;;#ASMSTART
	v_and_or_b32 v37, v37, v27, v28
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v36, v36, v29
	;;#ASMEND
	ds_read_b128 v[41:44], v40 offset:144
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v35, v36, v41, v35
	;;#ASMEND
	v_lshrrev_b32_e32 v39, s10, v39
	;;#ASMSTART
	v_and_or_b32 v38, v38, v27, v28
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v37, v37, v29
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v35, v37, v42, v35
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v39, v39, v27, v28
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v38, v38, v29
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v35, v38, v43, v35
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v39, v39, v29
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v35, v39, v44, v35
	;;#ASMEND
	ds_read_b128 v[41:44], v40 offset:400
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v34, v36, v41, v34
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v34, v37, v42, v34
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v34, v38, v43, v34
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v34, v39, v44, v34
	;;#ASMEND
	ds_read_b128 v[41:44], v40 offset:656
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v33, v36, v41, v33
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v33, v37, v42, v33
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v33, v38, v43, v33
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v33, v39, v44, v33
	;;#ASMEND
	ds_read_b128 v[41:44], v40 offset:912
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v6, v36, v41, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v37, v42, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v38, v43, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v39, v44, v6
	;;#ASMEND
	ds_read_b128 v[41:44], v40 offset:1168
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v32, v36, v41, v32
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v32, v37, v42, v32
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v32, v38, v43, v32
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v32, v39, v44, v32
	;;#ASMEND
	ds_read_b128 v[41:44], v40 offset:1424
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v7, v36, v41, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v37, v42, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v38, v43, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v39, v44, v7
	;;#ASMEND
	ds_read_b128 v[41:44], v40 offset:1680
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v5, v36, v41, v5
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v5, v37, v42, v5
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v5, v38, v43, v5
	;;#ASMEND
	ds_read_b128 v[40:43], v40 offset:1936
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v4, v36, v40, v4
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v4, v37, v41, v4
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v4, v38, v42, v4
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v5, v39, v44, v5
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v4, v39, v43, v4
	;;#ASMEND
	s_cbranch_scc0 .LBB3_28
; %bb.29:                               ;   in Loop: Header=BB3_27 Depth=2
	s_lshl_b32 s8, s7, 3
	s_lshl2_add_u32 s7, s7, 0
	s_or_b32 s9, s8, 22
	s_or_b32 s10, s8, 16
	v_lshrrev_b32_e32 v36, s9, v1
	v_bfe_u32 v37, v3, s10, 4
	v_lshrrev_b32_e32 v38, s9, v2
	s_or_b32 s8, s8, 20
	v_add_nc_u32_e64 v42, 0x800, s7
	v_lshlrev_b32_e32 v36, 4, v36
	v_bfe_u32 v40, v3, s8, 4
	v_lshlrev_b32_e32 v41, 4, v38
	s_mov_b32 s7, 1
	s_and_b32 vcc_lo, exec_lo, s6
	v_and_or_b32 v43, v36, 48, v37
	ds_read2_b32 v[36:37], v42 offset0:2 offset1:6
	ds_read2_b32 v[38:39], v42 offset0:10 offset1:14
	v_and_or_b32 v44, v41, 48, v40
	ds_read2_b32 v[40:41], v42 offset0:18 offset1:22
	s_mov_b32 s6, 0
	v_cvt_f32_ubyte0_e32 v43, v43
	v_cvt_f32_ubyte0_e32 v44, v44
	v_mul_f32_e32 v45, v0, v43
	ds_read2_b32 v[42:43], v42 offset0:26 offset1:30
	v_mul_f32_e64 v44, -v31, v44
	;;#ASMSTART
	v_fma_mix_f32 v17, v45, v35, v17 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v16, v45, v34, v16 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v15, v45, v33, v15 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v14, v45, v6, v14 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v13, v45, v32, v13 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v12, v45, v7, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v11, v45, v5, v11 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v10, v45, v4, v10 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v17, v45, v35, v17 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v16, v45, v34, v16 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v15, v45, v33, v15 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v14, v45, v6, v14 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v13, v45, v32, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v12, v45, v7, v12 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v11, v45, v5, v11 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v10, v45, v4, v10 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	s_waitcnt lgkmcnt(3)
	v_fmac_f32_e32 v17, v44, v36
	v_fmac_f32_e32 v16, v44, v37
	s_waitcnt lgkmcnt(2)
	v_fmac_f32_e32 v15, v44, v38
	v_fmac_f32_e32 v14, v44, v39
	s_waitcnt lgkmcnt(1)
	v_fmac_f32_e32 v13, v44, v40
	v_fmac_f32_e32 v12, v44, v41
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v11, v44, v42
	v_fmac_f32_e32 v10, v44, v43
	s_cbranch_vccz .LBB3_27
; %bb.30:                               ;   in Loop: Header=BB3_4 Depth=1
	s_add_i32 s17, s17, 1
	s_cmp_eq_u32 s17, s18
	s_cbranch_scc0 .LBB3_4
.LBB3_31:
	v_lshlrev_b64 v[0:1], 2, v[8:9]
	s_cmp_lt_i32 s4, s16
	s_cselect_b32 s1, -1, 0
	s_and_b32 s2, s0, s1
	s_waitcnt lgkmcnt(0)
	v_add_co_u32 v0, vcc_lo, s14, v0
	v_add_co_ci_u32_e32 v1, vcc_lo, s15, v1, vcc_lo
	s_and_saveexec_b32 s1, s2
	s_cbranch_execz .LBB3_33
; %bb.32:
	s_mul_hi_i32 s3, s20, s4
	s_mul_i32 s2, s20, s4
	s_lshl_b64 s[2:3], s[2:3], 2
	v_add_co_u32 v2, vcc_lo, v0, s2
	v_add_co_ci_u32_e32 v3, vcc_lo, s3, v1, vcc_lo
	s_waitcnt_vscnt null, 0x0
	global_store_dword v[2:3], v17, off
.LBB3_33:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s1
	s_or_b32 s2, s4, 1
	s_cmp_lt_i32 s2, s16
	s_cselect_b32 s1, -1, 0
	s_and_b32 s3, s0, s1
	s_and_saveexec_b32 s1, s3
	s_cbranch_execz .LBB3_35
; %bb.34:
	s_mul_hi_i32 s3, s20, s2
	s_mul_i32 s2, s20, s2
	s_lshl_b64 s[2:3], s[2:3], 2
	v_add_co_u32 v2, vcc_lo, v0, s2
	v_add_co_ci_u32_e32 v3, vcc_lo, s3, v1, vcc_lo
	s_waitcnt_vscnt null, 0x0
	global_store_dword v[2:3], v16, off
.LBB3_35:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s1
	s_or_b32 s2, s4, 2
	s_cmp_lt_i32 s2, s16
	s_cselect_b32 s1, -1, 0
	s_and_b32 s3, s0, s1
	s_and_saveexec_b32 s1, s3
	s_cbranch_execz .LBB3_37
; %bb.36:
	s_mul_hi_i32 s3, s20, s2
	s_mul_i32 s2, s20, s2
	s_lshl_b64 s[2:3], s[2:3], 2
	v_add_co_u32 v2, vcc_lo, v0, s2
	v_add_co_ci_u32_e32 v3, vcc_lo, s3, v1, vcc_lo
	s_waitcnt_vscnt null, 0x0
	global_store_dword v[2:3], v15, off
.LBB3_37:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s1
	s_or_b32 s2, s4, 3
	s_cmp_lt_i32 s2, s16
	s_cselect_b32 s1, -1, 0
	s_and_b32 s3, s0, s1
	s_and_saveexec_b32 s1, s3
	s_cbranch_execz .LBB3_39
; %bb.38:
	s_mul_hi_i32 s3, s20, s2
	s_mul_i32 s2, s20, s2
	s_lshl_b64 s[2:3], s[2:3], 2
	v_add_co_u32 v2, vcc_lo, v0, s2
	v_add_co_ci_u32_e32 v3, vcc_lo, s3, v1, vcc_lo
	s_waitcnt_vscnt null, 0x0
	global_store_dword v[2:3], v14, off
.LBB3_39:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s1
	s_or_b32 s2, s4, 4
	s_cmp_lt_i32 s2, s16
	s_cselect_b32 s1, -1, 0
	s_and_b32 s3, s0, s1
	s_and_saveexec_b32 s1, s3
	s_cbranch_execz .LBB3_41
; %bb.40:
	s_mul_hi_i32 s3, s20, s2
	s_mul_i32 s2, s20, s2
	s_lshl_b64 s[2:3], s[2:3], 2
	v_add_co_u32 v2, vcc_lo, v0, s2
	v_add_co_ci_u32_e32 v3, vcc_lo, s3, v1, vcc_lo
	s_waitcnt_vscnt null, 0x0
	global_store_dword v[2:3], v13, off
.LBB3_41:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s1
	s_or_b32 s2, s4, 5
	s_cmp_lt_i32 s2, s16
	s_cselect_b32 s1, -1, 0
	s_and_b32 s3, s0, s1
	s_and_saveexec_b32 s1, s3
	s_cbranch_execz .LBB3_43
; %bb.42:
	s_mul_hi_i32 s3, s20, s2
	s_mul_i32 s2, s20, s2
	s_lshl_b64 s[2:3], s[2:3], 2
	v_add_co_u32 v2, vcc_lo, v0, s2
	v_add_co_ci_u32_e32 v3, vcc_lo, s3, v1, vcc_lo
	s_waitcnt_vscnt null, 0x0
	global_store_dword v[2:3], v12, off
.LBB3_43:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s1
	s_or_b32 s2, s4, 6
	s_cmp_lt_i32 s2, s16
	s_cselect_b32 s1, -1, 0
	s_and_b32 s3, s0, s1
	s_and_saveexec_b32 s1, s3
	s_cbranch_execz .LBB3_45
; %bb.44:
	s_mul_hi_i32 s3, s20, s2
	s_mul_i32 s2, s20, s2
	s_lshl_b64 s[2:3], s[2:3], 2
	v_add_co_u32 v2, vcc_lo, v0, s2
	v_add_co_ci_u32_e32 v3, vcc_lo, s3, v1, vcc_lo
	s_waitcnt_vscnt null, 0x0
	global_store_dword v[2:3], v11, off
.LBB3_45:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s1
	s_or_b32 s4, s4, 7
	s_cmp_lt_i32 s4, s16
	s_cselect_b32 s1, -1, 0
	s_and_b32 s0, s0, s1
	s_and_saveexec_b32 s1, s0
	s_cbranch_execz .LBB3_47
; %bb.46:
	s_mul_hi_i32 s1, s20, s4
	s_mul_i32 s0, s20, s4
	s_lshl_b64 s[0:1], s[0:1], 2
	v_add_co_u32 v0, vcc_lo, v0, s0
	v_add_co_ci_u32_e32 v1, vcc_lo, s1, v1, vcc_lo
	s_waitcnt_vscnt null, 0x0
	global_store_dword v[0:1], v10, off
.LBB3_47:
	s_endpgm
.Lfunc_end3:
	.size	_ZL15mmq_q4kt_kernelILi128ELi8ELi128ELi1ELi0ELi20ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii, .Lfunc_end3-_ZL15mmq_q4kt_kernelILi128ELi8ELi128ELi1ELi0ELi20ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii
	.cfi_endproc
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel _ZL15mmq_q4kt_kernelILi128ELi8ELi128ELi1ELi0ELi20ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii
		.amdhsa_group_segment_fixed_size 0
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 60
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
		.amdhsa_system_sgpr_workgroup_id_y 1
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 47
		.amdhsa_next_free_sgpr 24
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
	.section	.text._ZL15mmq_q4kt_kernelILi128ELi8ELi128ELi1ELi0ELi20ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii,"axG",@progbits,_ZL15mmq_q4kt_kernelILi128ELi8ELi128ELi1ELi0ELi20ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii,comdat
                                        ; -- End function
	.set .L_ZL15mmq_q4kt_kernelILi128ELi8ELi128ELi1ELi0ELi20ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.num_vgpr, 47
	.set .L_ZL15mmq_q4kt_kernelILi128ELi8ELi128ELi1ELi0ELi20ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.num_agpr, 0
	.set .L_ZL15mmq_q4kt_kernelILi128ELi8ELi128ELi1ELi0ELi20ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.numbered_sgpr, 24
	.set .L_ZL15mmq_q4kt_kernelILi128ELi8ELi128ELi1ELi0ELi20ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.num_named_barrier, 0
	.set .L_ZL15mmq_q4kt_kernelILi128ELi8ELi128ELi1ELi0ELi20ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.private_seg_size, 0
	.set .L_ZL15mmq_q4kt_kernelILi128ELi8ELi128ELi1ELi0ELi20ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.uses_vcc, 1
	.set .L_ZL15mmq_q4kt_kernelILi128ELi8ELi128ELi1ELi0ELi20ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.uses_flat_scratch, 0
	.set .L_ZL15mmq_q4kt_kernelILi128ELi8ELi128ELi1ELi0ELi20ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.has_dyn_sized_stack, 0
	.set .L_ZL15mmq_q4kt_kernelILi128ELi8ELi128ELi1ELi0ELi20ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.has_recursion, 0
	.set .L_ZL15mmq_q4kt_kernelILi128ELi8ELi128ELi1ELi0ELi20ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 11632
; TotalNumSgprs: 26
; NumVgprs: 47
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 5
; NumSGPRsForWavesPerEU: 26
; NumVGPRsForWavesPerEU: 47
; Occupancy: 20
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 6
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
	.section	.text._ZL15mmq_q4kt_kernelILi128ELi8ELi128ELi1ELi0ELi20ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii,"axG",@progbits,_ZL15mmq_q4kt_kernelILi128ELi8ELi128ELi1ELi0ELi20ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii,comdat
	.globl	_ZL15mmq_q4kt_kernelILi128ELi8ELi128ELi1ELi0ELi20ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii ; -- Begin function _ZL15mmq_q4kt_kernelILi128ELi8ELi128ELi1ELi0ELi20ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii
	.p2align	8
	.type	_ZL15mmq_q4kt_kernelILi128ELi8ELi128ELi1ELi0ELi20ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii,@function
_ZL15mmq_q4kt_kernelILi128ELi8ELi128ELi1ELi0ELi20ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii: ; @_ZL15mmq_q4kt_kernelILi128ELi8ELi128ELi1ELi0ELi20ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii
	.cfi_startproc
; %bb.0:
	.cfi_escape 0x0f, 0x04, 0x30, 0x36, 0xe9, 0x02 ; CFA is 0 in private_wave aspace
	.cfi_undefined 16
	s_clause 0x1
	s_load_dword s21, s[4:5], 0x20
	s_load_dwordx4 s[16:19], s[4:5], 0x28
	v_and_b32_e32 v1, 31, v0
	v_and_b32_e32 v2, 0x60, v0
	s_lshl_b32 s0, s6, 7
	s_load_dword s20, s[4:5], 0x38
	v_or3_b32 v1, s0, v2, v1
	s_waitcnt lgkmcnt(0)
	v_cmp_gt_i32_e64 s0, s21, v1
	s_add_i32 s1, s21, -1
	s_cmp_lt_i32 s17, s18
	v_cndmask_b32_e64 v8, s1, v1, s0
	s_mov_b32 s1, -1
	v_ashrrev_i32_e32 v9, 31, v8
	s_cbranch_scc1 .LBB4_2
; %bb.1:
	s_mov_b32 s1, 0
.LBB4_2:
	s_load_dwordx8 s[8:15], s[4:5], 0x0
	s_lshl_b32 s4, s7, 3
	v_mov_b32_e32 v17, 0
	s_and_b32 s1, s1, exec_lo
	v_mov_b32_e32 v16, 0
	v_mov_b32_e32 v15, 0
	v_mov_b32_e32 v14, 0
	v_mov_b32_e32 v13, 0
	v_mov_b32_e32 v12, 0
	v_mov_b32_e32 v11, 0
	v_mov_b32_e32 v10, 0
	s_cselect_b32 s1, 1, 0
	s_cmp_lg_u32 s1, 1
	s_cbranch_scc1 .LBB4_31
; %bb.3:
	v_lshrrev_b32_e32 v5, 4, v0
	v_lshlrev_b64 v[1:2], 4, v[8:9]
	v_and_b32_e32 v11, 15, v0
	v_cmp_gt_u32_e64 s1, 0x80, v0
	v_and_b32_e32 v7, 3, v0
	v_or_b32_e32 v6, s4, v5
	v_and_b32_e32 v18, 0x70, v0
	s_waitcnt lgkmcnt(0)
	v_add_co_u32 v20, vcc_lo, s10, v1
	v_add_co_ci_u32_e32 v21, vcc_lo, s11, v2, vcc_lo
	v_mad_i64_i32 v[3:4], s2, s19, v6, 0
	v_lshlrev_b32_e32 v0, 5, v11
	v_cmp_eq_u32_e64 s2, 0, v7
	v_lshlrev_b32_e32 v5, 8, v5
	v_lshlrev_b32_e32 v7, 4, v11
	v_mov_b32_e32 v10, 0
	v_add_nc_u32_e32 v19, 0, v11
	v_cmp_gt_i32_e64 s3, s16, v6
	v_lshlrev_b64 v[3:4], 2, v[3:4]
	v_add3_u32 v26, 0, v5, v7
	v_mov_b32_e32 v27, 0xf000f
	v_mov_b32_e32 v28, 0x64006400
	v_mov_b32_e32 v29, 0xe400e400
	v_mbcnt_lo_u32_b32 v30, -1, 0
	v_add_co_u32 v3, vcc_lo, s12, v3
	v_add_co_ci_u32_e32 v4, vcc_lo, s13, v4, vcc_lo
	v_mov_b32_e32 v11, 0
	v_add_co_u32 v22, vcc_lo, v3, v0
	v_add_co_ci_u32_e32 v23, vcc_lo, 0, v4, vcc_lo
	v_add_co_u32 v24, vcc_lo, s8, v1
	v_add_co_ci_u32_e32 v25, vcc_lo, s9, v2, vcc_lo
	v_mov_b32_e32 v12, 0
	v_mov_b32_e32 v13, 0
	v_mov_b32_e32 v14, 0
	v_mov_b32_e32 v15, 0
	v_mov_b32_e32 v16, 0
	v_mov_b32_e32 v17, 0
.LBB4_4:                                ; =>This Loop Header: Depth=1
                                        ;     Child Loop BB4_10 Depth 2
                                        ;       Child Loop BB4_11 Depth 3
                                        ;     Child Loop BB4_14 Depth 2
                                        ;       Child Loop BB4_15 Depth 3
                                        ;     Child Loop BB4_23 Depth 2
                                        ;       Child Loop BB4_24 Depth 3
                                        ;     Child Loop BB4_27 Depth 2
                                        ;       Child Loop BB4_28 Depth 3
	s_mul_hi_i32 s7, s17, s21
	s_mul_i32 s6, s17, s21
	s_lshl_b64 s[6:7], s[6:7], 4
	v_add_co_u32 v0, vcc_lo, v20, s6
	v_add_co_ci_u32_e32 v1, vcc_lo, s7, v21, vcc_lo
	s_waitcnt_vscnt null, 0x0
	global_load_dwordx4 v[0:3], v[0:1], off
	s_waitcnt vmcnt(0)
	s_barrier
	buffer_gl0_inv
	s_and_saveexec_b32 s5, s1
	s_cbranch_execz .LBB4_9
; %bb.5:                                ;   in Loop: Header=BB4_4 Depth=1
	v_mov_b32_e32 v4, 0
	v_mov_b32_e32 v31, 0
	v_mov_b32_e32 v5, v4
	v_mov_b32_e32 v6, v4
	v_mov_b32_e32 v7, v4
	s_and_saveexec_b32 s6, s3
	s_cbranch_execz .LBB4_7
; %bb.6:                                ;   in Loop: Header=BB4_4 Depth=1
	s_lshl_b32 s8, s17, 8
	s_ashr_i32 s9, s8, 31
	s_lshl_b64 s[8:9], s[8:9], 2
	v_add_co_u32 v31, vcc_lo, v22, s8
	v_add_co_ci_u32_e32 v32, vcc_lo, s9, v23, vcc_lo
	s_clause 0x1
	global_load_dwordx4 v[4:7], v[31:32], off
	global_load_dwordx4 v[31:34], v[31:32], off offset:16
	s_waitcnt vmcnt(1)
	v_cvt_f16_f32_e32 v35, v4
	v_cvt_f16_f32_e32 v36, v6
	s_waitcnt vmcnt(0)
	v_cvt_f16_f32_e32 v37, v31
	v_cvt_f16_f32_e32 v39, v5
	v_add_f32_e32 v4, v4, v5
	v_add_f32_e32 v5, v6, v7
	v_add_f32_e32 v6, v31, v32
	v_add_f32_e32 v31, v33, v34
	v_cvt_f16_f32_e32 v38, v33
	v_cvt_f16_f32_e32 v7, v7
	v_cvt_f16_f32_e32 v32, v32
	v_cvt_f16_f32_e32 v33, v34
	v_add_f32_e32 v34, v4, v5
	v_add_f32_e32 v31, v6, v31
	v_pack_b32_f16 v4, v35, v36
	v_pack_b32_f16 v5, v37, v38
	v_pack_b32_f16 v6, v39, v7
	v_pack_b32_f16 v7, v32, v33
	v_add_f32_e32 v31, v34, v31
.LBB4_7:                                ;   in Loop: Header=BB4_4 Depth=1
	s_or_b32 exec_lo, exec_lo, s6
	v_xor_b32_e32 v32, 1, v30
	v_bfi_b32 v33, v30, 0, 32
	v_xor_b32_e32 v34, 2, v30
	s_waitcnt_vscnt null, 0x0
	ds_write_b128 v26, v[4:7]
	v_cmp_lt_u32_e32 vcc_lo, v32, v33
	v_cndmask_b32_e32 v32, v30, v32, vcc_lo
	v_cmp_lt_u32_e32 vcc_lo, v34, v33
	v_lshlrev_b32_e32 v32, 2, v32
	v_cndmask_b32_e32 v33, v30, v34, vcc_lo
	ds_bpermute_b32 v32, v32, v31
	s_waitcnt lgkmcnt(0)
	v_add_f32_e32 v31, v31, v32
	v_lshlrev_b32_e32 v32, 2, v33
	ds_bpermute_b32 v32, v32, v31
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_and_b32 exec_lo, exec_lo, s2
	s_cbranch_execz .LBB4_9
; %bb.8:                                ;   in Loop: Header=BB4_4 Depth=1
	s_waitcnt lgkmcnt(0)
	v_add_f32_e32 v4, v31, v32
	v_add_nc_u32_e32 v5, v19, v18
	ds_write_b32 v5, v4 offset:2048
.LBB4_9:                                ;   in Loop: Header=BB4_4 Depth=1
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s5
	v_cvt_f32_f16_sdwa v31, v0 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:WORD_1
	v_cvt_f32_f16_e32 v0, v0
	s_lshl_b32 s5, s17, 3
	s_mov_b32 s7, 0
	s_mov_b32 s6, -1
	s_waitcnt lgkmcnt(0)
	s_barrier
	s_waitcnt_vscnt null, 0x0
	buffer_gl0_inv
.LBB4_10:                               ;   Parent Loop BB4_4 Depth=1
                                        ; =>  This Loop Header: Depth=2
                                        ;       Child Loop BB4_11 Depth 3
	v_mov_b32_e32 v32, 0
	v_mov_b32_e32 v34, 0
	v_mov_b32_e32 v38, 0
	v_mov_b32_e32 v39, 0
	v_mov_b32_e32 v35, 0
	v_mov_b32_e32 v36, 0
	v_mov_b32_e32 v37, 0
	v_mov_b32_e32 v33, 0
	s_lshl_b32 s8, s7, 2
	s_lshl_b32 s10, s7, 5
	s_xor_b32 s6, s6, -1
	s_or_b32 s9, s8, 8
	s_lshl_b32 s10, s10, 1
	s_mov_b32 s11, -1
	s_mov_b32 s12, 0
.LBB4_11:                               ;   Parent Loop BB4_4 Depth=1
                                        ;     Parent Loop BB4_10 Depth=2
                                        ; =>    This Inner Loop Header: Depth=3
	s_or_b32 s19, s12, s5
	s_lshl_b32 s22, s12, 5
	s_mul_hi_i32 s13, s19, s21
	s_mul_i32 s12, s19, s21
	s_or_b32 s19, s22, s10
	s_lshl_b64 s[12:13], s[12:13], 4
	v_add_co_u32 v4, vcc_lo, v24, s12
	v_add_co_ci_u32_e32 v5, vcc_lo, s13, v25, vcc_lo
	s_and_b32 vcc_lo, exec_lo, s11
	s_mov_b32 s11, 0
	s_mov_b32 s12, 1
	s_waitcnt_vscnt null, 0x0
	global_load_dwordx4 v[4:7], v[4:5], off
	s_waitcnt vmcnt(0)
	v_lshrrev_b32_e32 v40, s8, v4
	v_lshrrev_b32_e32 v4, s9, v4
	;;#ASMSTART
	v_and_or_b32 v4, v4, v27, v28
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v46, v4, v29
	;;#ASMEND
	v_mov_b32_e32 v4, s19
	v_lshrrev_b32_e32 v41, s8, v5
	;;#ASMSTART
	v_and_or_b32 v40, v40, v27, v28
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v41, v41, v27, v28
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v44, v40, v29
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v45, v41, v29
	;;#ASMEND
	ds_read_b128 v[40:43], v4
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v39, v44, v40, v39 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v39, v44, v40, v39 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v39, v45, v41, v39 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v39, v45, v41, v39 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	v_lshrrev_b32_e32 v5, s9, v5
	;;#ASMSTART
	v_fma_mix_f32 v39, v46, v42, v39 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v5, v5, v27, v28
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v39, v46, v42, v39 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v5, v5, v29
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v39, v5, v43, v39 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v39, v5, v43, v39 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[40:43], v4 offset:256
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v38, v44, v40, v38 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v38, v44, v40, v38 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v38, v45, v41, v38 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v38, v45, v41, v38 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v38, v46, v42, v38 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v38, v46, v42, v38 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v38, v5, v43, v38 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v38, v5, v43, v38 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[40:43], v4 offset:512
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v34, v44, v40, v34 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v34, v44, v40, v34 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v34, v45, v41, v34 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v34, v45, v41, v34 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v34, v46, v42, v34 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v34, v46, v42, v34 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v34, v5, v43, v34 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v34, v5, v43, v34 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[40:43], v4 offset:768
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v32, v44, v40, v32 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v32, v44, v40, v32 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v32, v45, v41, v32 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v32, v45, v41, v32 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v32, v46, v42, v32 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v32, v46, v42, v32 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v32, v5, v43, v32 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v32, v5, v43, v32 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[40:43], v4 offset:1024
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v35, v44, v40, v35 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v35, v44, v40, v35 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v35, v45, v41, v35 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v35, v45, v41, v35 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v35, v46, v42, v35 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v35, v46, v42, v35 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v35, v5, v43, v35 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v35, v5, v43, v35 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[40:43], v4 offset:1280
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v36, v44, v40, v36 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v36, v44, v40, v36 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v36, v45, v41, v36 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v36, v45, v41, v36 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v36, v46, v42, v36 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v36, v46, v42, v36 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v36, v5, v43, v36 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v36, v5, v43, v36 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[40:43], v4 offset:1536
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v37, v44, v40, v37 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v37, v44, v40, v37 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v37, v45, v41, v37 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v37, v45, v41, v37 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v37, v46, v42, v37 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v37, v46, v42, v37 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v37, v5, v43, v37 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v37, v5, v43, v37 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[40:43], v4 offset:1792
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v33, v44, v40, v33 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v33, v44, v40, v33 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v33, v45, v41, v33 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v33, v45, v41, v33 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v33, v46, v42, v33 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v33, v46, v42, v33 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v33, v5, v43, v33 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v33, v5, v43, v33 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	v_lshrrev_b32_e32 v5, s8, v6
	;;#ASMSTART
	v_and_or_b32 v5, v5, v27, v28
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v43, v5, v29
	;;#ASMEND
	ds_read_b128 v[44:47], v4 offset:16
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v39, v43, v44, v39 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	v_lshrrev_b32_e32 v40, s8, v7
	;;#ASMSTART
	v_fma_mix_f32 v39, v43, v44, v39 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v40, v40, v27, v28
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v42, v40, v29
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v39, v42, v45, v39 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	v_lshrrev_b32_e32 v6, s9, v6
	;;#ASMSTART
	v_fma_mix_f32 v39, v42, v45, v39 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v6, v6, v27, v28
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v41, v6, v29
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v39, v41, v46, v39 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	v_lshrrev_b32_e32 v7, s9, v7
	;;#ASMSTART
	v_fma_mix_f32 v39, v41, v46, v39 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v7, v7, v27, v28
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v40, v7, v29
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v39, v40, v47, v39 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v39, v40, v47, v39 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[44:47], v4 offset:272
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v38, v43, v44, v38 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v38, v43, v44, v38 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v38, v42, v45, v38 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v38, v42, v45, v38 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v38, v41, v46, v38 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v38, v41, v46, v38 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v38, v40, v47, v38 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v38, v40, v47, v38 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[44:47], v4 offset:528
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v34, v43, v44, v34 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v34, v43, v44, v34 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v34, v42, v45, v34 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v34, v42, v45, v34 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v34, v41, v46, v34 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v34, v41, v46, v34 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v34, v40, v47, v34 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v34, v40, v47, v34 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[44:47], v4 offset:784
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v32, v43, v44, v32 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v32, v43, v44, v32 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v32, v42, v45, v32 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v32, v42, v45, v32 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v32, v41, v46, v32 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v32, v41, v46, v32 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v32, v40, v47, v32 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v32, v40, v47, v32 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[44:47], v4 offset:1040
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v35, v43, v44, v35 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v35, v43, v44, v35 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v35, v42, v45, v35 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v35, v42, v45, v35 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v35, v41, v46, v35 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v35, v41, v46, v35 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v35, v40, v47, v35 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v35, v40, v47, v35 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[44:47], v4 offset:1296
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v36, v43, v44, v36 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v36, v43, v44, v36 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v36, v42, v45, v36 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v36, v42, v45, v36 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v36, v41, v46, v36 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v36, v41, v46, v36 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v36, v40, v47, v36 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v36, v40, v47, v36 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[44:47], v4 offset:1552
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v37, v43, v44, v37 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[4:7], v4 offset:1808
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v33, v43, v4, v33 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v37, v43, v44, v37 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v33, v43, v4, v33 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v37, v42, v45, v37 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v33, v42, v5, v33 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v37, v42, v45, v37 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v33, v42, v5, v33 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v37, v41, v46, v37 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v33, v41, v6, v33 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v37, v41, v46, v37 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v33, v41, v6, v33 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v37, v40, v47, v37 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v33, v40, v7, v33 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v37, v40, v47, v37 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v33, v40, v7, v33 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	s_cbranch_vccnz .LBB4_11
; %bb.12:                               ;   in Loop: Header=BB4_10 Depth=2
	s_lshl2_add_u32 s8, s7, 0
	s_lshl_b32 s7, s7, 3
	v_add_nc_u32_e64 v42, 0x800, s8
	v_bfe_u32 v6, v1, s7, 6
	v_bfe_u32 v43, v2, s7, 6
	s_and_b32 s6, s6, exec_lo
	s_cselect_b32 s6, 1, 0
	ds_read2_b32 v[4:5], v42 offset1:4
	v_cvt_f32_ubyte0_e32 v44, v6
	ds_read2_b32 v[6:7], v42 offset0:8 offset1:12
	ds_read2_b32 v[40:41], v42 offset0:16 offset1:20
	v_cvt_f32_ubyte0_e32 v45, v43
	ds_read2_b32 v[42:43], v42 offset0:24 offset1:28
	s_mov_b32 s7, 1
	v_mul_f32_e32 v44, v0, v44
	s_cmp_lg_u32 s6, 1
	v_mul_f32_e64 v45, -v31, v45
	s_mov_b32 s6, 0
	v_fmac_f32_e32 v17, v44, v39
	v_fmac_f32_e32 v16, v44, v38
	v_fmac_f32_e32 v15, v44, v34
	v_fmac_f32_e32 v14, v44, v32
	v_fmac_f32_e32 v13, v44, v35
	v_fmac_f32_e32 v12, v44, v36
	v_fmac_f32_e32 v11, v44, v37
	v_fmac_f32_e32 v10, v44, v33
	s_waitcnt lgkmcnt(3)
	v_fmac_f32_e32 v17, v45, v4
	v_fmac_f32_e32 v16, v45, v5
	s_waitcnt lgkmcnt(2)
	v_fmac_f32_e32 v15, v45, v6
	v_fmac_f32_e32 v14, v45, v7
	s_waitcnt lgkmcnt(1)
	v_fmac_f32_e32 v13, v45, v40
	v_fmac_f32_e32 v12, v45, v41
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v11, v45, v42
	v_fmac_f32_e32 v10, v45, v43
	s_cbranch_scc1 .LBB4_10
; %bb.13:                               ;   in Loop: Header=BB4_4 Depth=1
	s_or_b32 s6, s5, 2
	s_mov_b32 s8, 0
	s_mov_b32 s7, -1
.LBB4_14:                               ;   Parent Loop BB4_4 Depth=1
                                        ; =>  This Loop Header: Depth=2
                                        ;       Child Loop BB4_15 Depth 3
	v_mov_b32_e32 v32, 0
	v_mov_b32_e32 v34, 0
	v_mov_b32_e32 v38, 0
	v_mov_b32_e32 v39, 0
	v_mov_b32_e32 v35, 0
	v_mov_b32_e32 v36, 0
	v_mov_b32_e32 v37, 0
	v_mov_b32_e32 v33, 0
	s_lshl_b32 s9, s8, 2
	s_xor_b32 s7, s7, -1
	s_lshl_b32 s10, s8, 5
	s_or_b32 s11, s9, 8
	s_mov_b32 s19, -1
	s_mov_b32 s13, 0
.LBB4_15:                               ;   Parent Loop BB4_4 Depth=1
                                        ;     Parent Loop BB4_14 Depth=2
                                        ; =>    This Inner Loop Header: Depth=3
	s_and_b32 s12, s19, exec_lo
	s_cselect_b32 s12, 1, 0
	s_or_b32 s19, s13, s6
	s_lshl4_add_u32 s13, s13, s10
	s_mul_hi_i32 s23, s19, s21
	s_mul_i32 s22, s19, s21
	s_lshl1_add_u32 s13, s13, 0
	s_lshl_b64 s[22:23], s[22:23], 4
	s_mov_b32 s19, 0
	v_add_co_u32 v4, vcc_lo, v24, s22
	v_add_co_ci_u32_e32 v5, vcc_lo, s23, v25, vcc_lo
	s_cmp_lg_u32 s12, 1
	s_waitcnt_vscnt null, 0x0
	global_load_dwordx4 v[4:7], v[4:5], off
	s_waitcnt vmcnt(0)
	v_lshrrev_b32_e32 v40, s9, v4
	v_lshrrev_b32_e32 v4, s11, v4
	;;#ASMSTART
	v_and_or_b32 v4, v4, v27, v28
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v46, v4, v29
	;;#ASMEND
	v_mov_b32_e32 v4, s13
	v_lshrrev_b32_e32 v41, s9, v5
	;;#ASMSTART
	v_and_or_b32 v40, v40, v27, v28
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v41, v41, v27, v28
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v44, v40, v29
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v45, v41, v29
	;;#ASMEND
	ds_read_b128 v[40:43], v4 offset:128
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v39, v44, v40, v39 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v39, v44, v40, v39 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v39, v45, v41, v39 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v39, v45, v41, v39 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	v_lshrrev_b32_e32 v5, s11, v5
	;;#ASMSTART
	v_fma_mix_f32 v39, v46, v42, v39 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v5, v5, v27, v28
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v39, v46, v42, v39 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v5, v5, v29
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v39, v5, v43, v39 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v39, v5, v43, v39 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[40:43], v4 offset:384
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v38, v44, v40, v38 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v38, v44, v40, v38 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v38, v45, v41, v38 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v38, v45, v41, v38 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v38, v46, v42, v38 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v38, v46, v42, v38 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v38, v5, v43, v38 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v38, v5, v43, v38 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[40:43], v4 offset:640
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v34, v44, v40, v34 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v34, v44, v40, v34 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v34, v45, v41, v34 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v34, v45, v41, v34 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v34, v46, v42, v34 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v34, v46, v42, v34 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v34, v5, v43, v34 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v34, v5, v43, v34 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[40:43], v4 offset:896
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v32, v44, v40, v32 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v32, v44, v40, v32 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v32, v45, v41, v32 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v32, v45, v41, v32 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v32, v46, v42, v32 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v32, v46, v42, v32 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v32, v5, v43, v32 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v32, v5, v43, v32 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[40:43], v4 offset:1152
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v35, v44, v40, v35 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v35, v44, v40, v35 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v35, v45, v41, v35 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v35, v45, v41, v35 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v35, v46, v42, v35 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v35, v46, v42, v35 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v35, v5, v43, v35 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v35, v5, v43, v35 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[40:43], v4 offset:1408
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v36, v44, v40, v36 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v36, v44, v40, v36 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v36, v45, v41, v36 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v36, v45, v41, v36 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v36, v46, v42, v36 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v36, v46, v42, v36 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v36, v5, v43, v36 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v36, v5, v43, v36 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[40:43], v4 offset:1664
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v37, v44, v40, v37 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v37, v44, v40, v37 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v37, v45, v41, v37 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v37, v45, v41, v37 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v37, v46, v42, v37 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v37, v46, v42, v37 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v37, v5, v43, v37 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v37, v5, v43, v37 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[40:43], v4 offset:1920
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v33, v44, v40, v33 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v33, v44, v40, v33 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v33, v45, v41, v33 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v33, v45, v41, v33 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v33, v46, v42, v33 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v33, v46, v42, v33 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v33, v5, v43, v33 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v33, v5, v43, v33 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	v_lshrrev_b32_e32 v5, s9, v6
	;;#ASMSTART
	v_and_or_b32 v5, v5, v27, v28
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v43, v5, v29
	;;#ASMEND
	ds_read_b128 v[44:47], v4 offset:144
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v39, v43, v44, v39 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	v_lshrrev_b32_e32 v40, s9, v7
	;;#ASMSTART
	v_fma_mix_f32 v39, v43, v44, v39 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v40, v40, v27, v28
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v42, v40, v29
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v39, v42, v45, v39 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	v_lshrrev_b32_e32 v6, s11, v6
	;;#ASMSTART
	v_fma_mix_f32 v39, v42, v45, v39 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v6, v6, v27, v28
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v41, v6, v29
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v39, v41, v46, v39 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	v_lshrrev_b32_e32 v7, s11, v7
	;;#ASMSTART
	v_fma_mix_f32 v39, v41, v46, v39 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v7, v7, v27, v28
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v40, v7, v29
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v39, v40, v47, v39 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v39, v40, v47, v39 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[44:47], v4 offset:400
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v38, v43, v44, v38 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v38, v43, v44, v38 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v38, v42, v45, v38 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v38, v42, v45, v38 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v38, v41, v46, v38 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v38, v41, v46, v38 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v38, v40, v47, v38 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v38, v40, v47, v38 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[44:47], v4 offset:656
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v34, v43, v44, v34 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v34, v43, v44, v34 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v34, v42, v45, v34 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v34, v42, v45, v34 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v34, v41, v46, v34 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v34, v41, v46, v34 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v34, v40, v47, v34 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v34, v40, v47, v34 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[44:47], v4 offset:912
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v32, v43, v44, v32 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v32, v43, v44, v32 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v32, v42, v45, v32 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v32, v42, v45, v32 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v32, v41, v46, v32 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v32, v41, v46, v32 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v32, v40, v47, v32 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v32, v40, v47, v32 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[44:47], v4 offset:1168
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v35, v43, v44, v35 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v35, v43, v44, v35 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v35, v42, v45, v35 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v35, v42, v45, v35 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v35, v41, v46, v35 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v35, v41, v46, v35 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v35, v40, v47, v35 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v35, v40, v47, v35 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[44:47], v4 offset:1424
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v36, v43, v44, v36 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v36, v43, v44, v36 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v36, v42, v45, v36 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v36, v42, v45, v36 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v36, v41, v46, v36 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v36, v41, v46, v36 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v36, v40, v47, v36 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v36, v40, v47, v36 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[44:47], v4 offset:1680
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v37, v43, v44, v37 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[4:7], v4 offset:1936
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v33, v43, v4, v33 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v37, v43, v44, v37 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v33, v43, v4, v33 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v37, v42, v45, v37 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v33, v42, v5, v33 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v37, v42, v45, v37 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v33, v42, v5, v33 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v37, v41, v46, v37 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v33, v41, v6, v33 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v37, v41, v46, v37 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v33, v41, v6, v33 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	s_mov_b32 s13, 1
	;;#ASMSTART
	v_fma_mix_f32 v37, v40, v47, v37 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v33, v40, v7, v33 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v37, v40, v47, v37 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v33, v40, v7, v33 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	s_cbranch_scc0 .LBB4_15
; %bb.16:                               ;   in Loop: Header=BB4_14 Depth=2
	s_lshl_b32 s9, s8, 3
	s_lshl2_add_u32 s8, s8, 0
	s_or_b32 s9, s9, 16
	v_add_nc_u32_e64 v42, 0x800, s8
	v_bfe_u32 v40, v1, s9, 6
	v_bfe_u32 v44, v2, s9, 6
	s_mov_b32 s8, 1
	ds_read2_b32 v[4:5], v42 offset0:2 offset1:6
	ds_read2_b32 v[6:7], v42 offset0:10 offset1:14
	v_cvt_f32_ubyte0_e32 v45, v40
	ds_read2_b32 v[40:41], v42 offset0:18 offset1:22
	ds_read2_b32 v[42:43], v42 offset0:26 offset1:30
	v_cvt_f32_ubyte0_e32 v44, v44
	s_and_b32 vcc_lo, exec_lo, s7
	s_mov_b32 s7, 0
	v_mul_f32_e32 v45, v0, v45
	v_mul_f32_e64 v44, -v31, v44
	v_fmac_f32_e32 v17, v45, v39
	v_fmac_f32_e32 v16, v45, v38
	v_fmac_f32_e32 v15, v45, v34
	v_fmac_f32_e32 v14, v45, v32
	v_fmac_f32_e32 v13, v45, v35
	v_fmac_f32_e32 v12, v45, v36
	v_fmac_f32_e32 v11, v45, v37
	v_fmac_f32_e32 v10, v45, v33
	s_waitcnt lgkmcnt(3)
	v_fmac_f32_e32 v17, v44, v4
	v_fmac_f32_e32 v16, v44, v5
	s_waitcnt lgkmcnt(2)
	v_fmac_f32_e32 v15, v44, v6
	v_fmac_f32_e32 v14, v44, v7
	s_waitcnt lgkmcnt(1)
	v_fmac_f32_e32 v13, v44, v40
	v_fmac_f32_e32 v12, v44, v41
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v11, v44, v42
	v_fmac_f32_e32 v10, v44, v43
	s_cbranch_vccz .LBB4_14
; %bb.17:                               ;   in Loop: Header=BB4_4 Depth=1
	s_barrier
	s_waitcnt_vscnt null, 0x0
	buffer_gl0_inv
	s_and_saveexec_b32 s6, s1
	s_cbranch_execz .LBB4_22
; %bb.18:                               ;   in Loop: Header=BB4_4 Depth=1
	v_mov_b32_e32 v4, 0
	v_mov_b32_e32 v32, 0
	v_mov_b32_e32 v5, v4
	v_mov_b32_e32 v6, v4
	v_mov_b32_e32 v7, v4
	s_and_saveexec_b32 s7, s3
	s_cbranch_execz .LBB4_20
; %bb.19:                               ;   in Loop: Header=BB4_4 Depth=1
	s_lshl_b32 s8, s17, 8
	s_ashr_i32 s9, s8, 31
	s_lshl_b64 s[8:9], s[8:9], 2
	v_add_co_u32 v32, vcc_lo, v22, s8
	v_add_co_ci_u32_e32 v33, vcc_lo, s9, v23, vcc_lo
	s_clause 0x1
	global_load_dwordx4 v[4:7], v[32:33], off offset:512
	global_load_dwordx4 v[32:35], v[32:33], off offset:528
	s_waitcnt vmcnt(1)
	v_cvt_f16_f32_e32 v36, v4
	v_cvt_f16_f32_e32 v37, v6
	s_waitcnt vmcnt(0)
	v_cvt_f16_f32_e32 v38, v32
	v_cvt_f16_f32_e32 v40, v5
	v_add_f32_e32 v4, v4, v5
	v_add_f32_e32 v5, v6, v7
	v_add_f32_e32 v6, v32, v33
	v_add_f32_e32 v32, v34, v35
	v_cvt_f16_f32_e32 v39, v34
	v_cvt_f16_f32_e32 v7, v7
	v_cvt_f16_f32_e32 v33, v33
	v_cvt_f16_f32_e32 v34, v35
	v_add_f32_e32 v35, v4, v5
	v_add_f32_e32 v32, v6, v32
	v_pack_b32_f16 v4, v36, v37
	v_pack_b32_f16 v5, v38, v39
	v_pack_b32_f16 v6, v40, v7
	v_pack_b32_f16 v7, v33, v34
	v_add_f32_e32 v32, v35, v32
.LBB4_20:                               ;   in Loop: Header=BB4_4 Depth=1
	s_or_b32 exec_lo, exec_lo, s7
	v_xor_b32_e32 v33, 1, v30
	v_bfi_b32 v34, v30, 0, 32
	v_xor_b32_e32 v35, 2, v30
	s_waitcnt_vscnt null, 0x0
	ds_write_b128 v26, v[4:7]
	v_cmp_lt_u32_e32 vcc_lo, v33, v34
	v_cndmask_b32_e32 v33, v30, v33, vcc_lo
	v_cmp_lt_u32_e32 vcc_lo, v35, v34
	v_lshlrev_b32_e32 v33, 2, v33
	v_cndmask_b32_e32 v34, v30, v35, vcc_lo
	ds_bpermute_b32 v33, v33, v32
	s_waitcnt lgkmcnt(0)
	v_add_f32_e32 v32, v32, v33
	v_lshlrev_b32_e32 v33, 2, v34
	ds_bpermute_b32 v33, v33, v32
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_and_b32 exec_lo, exec_lo, s2
	s_cbranch_execz .LBB4_22
; %bb.21:                               ;   in Loop: Header=BB4_4 Depth=1
	s_waitcnt lgkmcnt(0)
	v_add_f32_e32 v4, v32, v33
	v_add_nc_u32_e32 v5, v19, v18
	ds_write_b32 v5, v4 offset:2048
.LBB4_22:                               ;   in Loop: Header=BB4_4 Depth=1
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s6
	s_or_b32 s6, s5, 4
	s_mov_b32 s8, 0
	s_mov_b32 s7, -1
	s_waitcnt lgkmcnt(0)
	s_barrier
	s_waitcnt_vscnt null, 0x0
	buffer_gl0_inv
.LBB4_23:                               ;   Parent Loop BB4_4 Depth=1
                                        ; =>  This Loop Header: Depth=2
                                        ;       Child Loop BB4_24 Depth 3
	v_mov_b32_e32 v32, 0
	v_mov_b32_e32 v34, 0
	v_mov_b32_e32 v38, 0
	v_mov_b32_e32 v39, 0
	v_mov_b32_e32 v35, 0
	v_mov_b32_e32 v36, 0
	v_mov_b32_e32 v37, 0
	v_mov_b32_e32 v33, 0
	s_lshl_b32 s9, s8, 2
	s_lshl_b32 s11, s8, 5
	s_xor_b32 s7, s7, -1
	s_or_b32 s10, s9, 8
	s_lshl_b32 s11, s11, 1
	s_mov_b32 s12, -1
	s_mov_b32 s13, 0
.LBB4_24:                               ;   Parent Loop BB4_4 Depth=1
                                        ;     Parent Loop BB4_23 Depth=2
                                        ; =>    This Inner Loop Header: Depth=3
	s_or_b32 s19, s13, s6
	s_lshl_b32 s13, s13, 5
	s_mul_hi_i32 s23, s19, s21
	s_mul_i32 s22, s19, s21
	s_or_b32 s13, s13, s11
	s_lshl_b64 s[22:23], s[22:23], 4
	v_add_co_u32 v4, vcc_lo, v24, s22
	v_add_co_ci_u32_e32 v5, vcc_lo, s23, v25, vcc_lo
	s_and_b32 vcc_lo, exec_lo, s12
	s_mov_b32 s12, 0
	s_waitcnt_vscnt null, 0x0
	global_load_dwordx4 v[4:7], v[4:5], off
	s_waitcnt vmcnt(0)
	v_lshrrev_b32_e32 v40, s9, v4
	v_lshrrev_b32_e32 v4, s10, v4
	;;#ASMSTART
	v_and_or_b32 v4, v4, v27, v28
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v46, v4, v29
	;;#ASMEND
	v_mov_b32_e32 v4, s13
	v_lshrrev_b32_e32 v41, s9, v5
	;;#ASMSTART
	v_and_or_b32 v40, v40, v27, v28
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v41, v41, v27, v28
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v44, v40, v29
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v45, v41, v29
	;;#ASMEND
	ds_read_b128 v[40:43], v4
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v39, v44, v40, v39 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v39, v44, v40, v39 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v39, v45, v41, v39 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v39, v45, v41, v39 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	v_lshrrev_b32_e32 v5, s10, v5
	;;#ASMSTART
	v_fma_mix_f32 v39, v46, v42, v39 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v5, v5, v27, v28
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v39, v46, v42, v39 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v5, v5, v29
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v39, v5, v43, v39 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v39, v5, v43, v39 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[40:43], v4 offset:256
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v38, v44, v40, v38 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v38, v44, v40, v38 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v38, v45, v41, v38 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v38, v45, v41, v38 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v38, v46, v42, v38 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v38, v46, v42, v38 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v38, v5, v43, v38 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v38, v5, v43, v38 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[40:43], v4 offset:512
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v34, v44, v40, v34 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v34, v44, v40, v34 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v34, v45, v41, v34 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v34, v45, v41, v34 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v34, v46, v42, v34 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v34, v46, v42, v34 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v34, v5, v43, v34 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v34, v5, v43, v34 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[40:43], v4 offset:768
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v32, v44, v40, v32 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v32, v44, v40, v32 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v32, v45, v41, v32 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v32, v45, v41, v32 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v32, v46, v42, v32 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v32, v46, v42, v32 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v32, v5, v43, v32 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v32, v5, v43, v32 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[40:43], v4 offset:1024
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v35, v44, v40, v35 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v35, v44, v40, v35 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v35, v45, v41, v35 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v35, v45, v41, v35 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v35, v46, v42, v35 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v35, v46, v42, v35 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v35, v5, v43, v35 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v35, v5, v43, v35 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[40:43], v4 offset:1280
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v36, v44, v40, v36 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v36, v44, v40, v36 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v36, v45, v41, v36 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v36, v45, v41, v36 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v36, v46, v42, v36 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v36, v46, v42, v36 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v36, v5, v43, v36 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v36, v5, v43, v36 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[40:43], v4 offset:1536
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v37, v44, v40, v37 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v37, v44, v40, v37 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v37, v45, v41, v37 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v37, v45, v41, v37 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v37, v46, v42, v37 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v37, v46, v42, v37 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v37, v5, v43, v37 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v37, v5, v43, v37 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[40:43], v4 offset:1792
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v33, v44, v40, v33 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v33, v44, v40, v33 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v33, v45, v41, v33 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v33, v45, v41, v33 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v33, v46, v42, v33 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v33, v46, v42, v33 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v33, v5, v43, v33 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v33, v5, v43, v33 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	v_lshrrev_b32_e32 v5, s9, v6
	;;#ASMSTART
	v_and_or_b32 v5, v5, v27, v28
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v43, v5, v29
	;;#ASMEND
	ds_read_b128 v[44:47], v4 offset:16
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v39, v43, v44, v39 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	v_lshrrev_b32_e32 v40, s9, v7
	;;#ASMSTART
	v_fma_mix_f32 v39, v43, v44, v39 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v40, v40, v27, v28
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v42, v40, v29
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v39, v42, v45, v39 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	v_lshrrev_b32_e32 v6, s10, v6
	;;#ASMSTART
	v_fma_mix_f32 v39, v42, v45, v39 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v6, v6, v27, v28
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v41, v6, v29
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v39, v41, v46, v39 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	v_lshrrev_b32_e32 v7, s10, v7
	;;#ASMSTART
	v_fma_mix_f32 v39, v41, v46, v39 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v7, v7, v27, v28
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v40, v7, v29
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v39, v40, v47, v39 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v39, v40, v47, v39 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[44:47], v4 offset:272
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v38, v43, v44, v38 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v38, v43, v44, v38 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v38, v42, v45, v38 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v38, v42, v45, v38 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v38, v41, v46, v38 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v38, v41, v46, v38 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v38, v40, v47, v38 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v38, v40, v47, v38 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[44:47], v4 offset:528
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v34, v43, v44, v34 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v34, v43, v44, v34 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v34, v42, v45, v34 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v34, v42, v45, v34 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v34, v41, v46, v34 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v34, v41, v46, v34 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v34, v40, v47, v34 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v34, v40, v47, v34 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[44:47], v4 offset:784
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v32, v43, v44, v32 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v32, v43, v44, v32 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v32, v42, v45, v32 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v32, v42, v45, v32 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v32, v41, v46, v32 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v32, v41, v46, v32 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v32, v40, v47, v32 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v32, v40, v47, v32 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[44:47], v4 offset:1040
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v35, v43, v44, v35 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v35, v43, v44, v35 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v35, v42, v45, v35 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v35, v42, v45, v35 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v35, v41, v46, v35 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v35, v41, v46, v35 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v35, v40, v47, v35 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v35, v40, v47, v35 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[44:47], v4 offset:1296
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v36, v43, v44, v36 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v36, v43, v44, v36 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v36, v42, v45, v36 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v36, v42, v45, v36 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v36, v41, v46, v36 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v36, v41, v46, v36 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v36, v40, v47, v36 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v36, v40, v47, v36 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[44:47], v4 offset:1552
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v37, v43, v44, v37 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[4:7], v4 offset:1808
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v33, v43, v4, v33 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v37, v43, v44, v37 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v33, v43, v4, v33 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v37, v42, v45, v37 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v33, v42, v5, v33 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v37, v42, v45, v37 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v33, v42, v5, v33 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v37, v41, v46, v37 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v33, v41, v6, v33 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v37, v41, v46, v37 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v33, v41, v6, v33 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	s_mov_b32 s13, 1
	;;#ASMSTART
	v_fma_mix_f32 v37, v40, v47, v37 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v33, v40, v7, v33 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v37, v40, v47, v37 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v33, v40, v7, v33 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	s_cbranch_vccnz .LBB4_24
; %bb.25:                               ;   in Loop: Header=BB4_23 Depth=2
	s_lshl_b32 s9, s8, 3
	s_lshl2_add_u32 s8, s8, 0
	s_or_b32 s10, s9, 6
	v_bfe_u32 v5, v3, s9, 4
	v_lshrrev_b32_e32 v4, s10, v1
	v_lshrrev_b32_e32 v6, s10, v2
	s_or_b32 s9, s9, 4
	v_add_nc_u32_e64 v42, 0x800, s8
	v_bfe_u32 v40, v3, s9, 4
	v_lshlrev_b32_e32 v4, 4, v4
	v_lshlrev_b32_e32 v41, 4, v6
	s_and_b32 s7, s7, exec_lo
	s_cselect_b32 s7, 1, 0
	s_mov_b32 s8, 1
	v_and_or_b32 v43, v4, 48, v5
	ds_read2_b32 v[4:5], v42 offset1:4
	ds_read2_b32 v[6:7], v42 offset0:8 offset1:12
	v_and_or_b32 v44, v41, 48, v40
	s_cmp_lg_u32 s7, 1
	s_mov_b32 s7, 0
	v_cvt_f32_ubyte0_e32 v45, v43
	ds_read2_b32 v[40:41], v42 offset0:16 offset1:20
	ds_read2_b32 v[42:43], v42 offset0:24 offset1:28
	v_cvt_f32_ubyte0_e32 v44, v44
	v_mul_f32_e32 v45, v0, v45
	v_mul_f32_e64 v44, -v31, v44
	v_fmac_f32_e32 v17, v45, v39
	v_fmac_f32_e32 v16, v45, v38
	v_fmac_f32_e32 v15, v45, v34
	v_fmac_f32_e32 v14, v45, v32
	v_fmac_f32_e32 v13, v45, v35
	v_fmac_f32_e32 v12, v45, v36
	v_fmac_f32_e32 v11, v45, v37
	v_fmac_f32_e32 v10, v45, v33
	s_waitcnt lgkmcnt(3)
	v_fmac_f32_e32 v17, v44, v4
	v_fmac_f32_e32 v16, v44, v5
	s_waitcnt lgkmcnt(2)
	v_fmac_f32_e32 v15, v44, v6
	v_fmac_f32_e32 v14, v44, v7
	s_waitcnt lgkmcnt(1)
	v_fmac_f32_e32 v13, v44, v40
	v_fmac_f32_e32 v12, v44, v41
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v11, v44, v42
	v_fmac_f32_e32 v10, v44, v43
	s_cbranch_scc1 .LBB4_23
; %bb.26:                               ;   in Loop: Header=BB4_4 Depth=1
	s_or_b32 s5, s5, 6
	s_mov_b32 s6, -1
.LBB4_27:                               ;   Parent Loop BB4_4 Depth=1
                                        ; =>  This Loop Header: Depth=2
                                        ;       Child Loop BB4_28 Depth 3
	v_mov_b32_e32 v32, 0
	v_mov_b32_e32 v34, 0
	v_mov_b32_e32 v38, 0
	v_mov_b32_e32 v39, 0
	v_mov_b32_e32 v35, 0
	v_mov_b32_e32 v36, 0
	v_mov_b32_e32 v37, 0
	v_mov_b32_e32 v33, 0
	s_lshl_b32 s8, s7, 2
	s_xor_b32 s6, s6, -1
	s_lshl_b32 s9, s7, 5
	s_or_b32 s10, s8, 8
	s_mov_b32 s13, -1
	s_mov_b32 s12, 0
.LBB4_28:                               ;   Parent Loop BB4_4 Depth=1
                                        ;     Parent Loop BB4_27 Depth=2
                                        ; =>    This Inner Loop Header: Depth=3
	s_and_b32 s11, s13, exec_lo
	s_cselect_b32 s11, 1, 0
	s_or_b32 s19, s12, s5
	s_lshl4_add_u32 s22, s12, s9
	s_mul_hi_i32 s13, s19, s21
	s_mul_i32 s12, s19, s21
	s_lshl1_add_u32 s19, s22, 0
	s_lshl_b64 s[12:13], s[12:13], 4
	s_cmp_lg_u32 s11, 1
	v_add_co_u32 v4, vcc_lo, v24, s12
	v_add_co_ci_u32_e32 v5, vcc_lo, s13, v25, vcc_lo
	s_mov_b32 s13, 0
	s_mov_b32 s12, 1
	s_waitcnt_vscnt null, 0x0
	global_load_dwordx4 v[4:7], v[4:5], off
	s_waitcnt vmcnt(0)
	v_lshrrev_b32_e32 v40, s8, v4
	v_lshrrev_b32_e32 v4, s10, v4
	;;#ASMSTART
	v_and_or_b32 v4, v4, v27, v28
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v46, v4, v29
	;;#ASMEND
	v_mov_b32_e32 v4, s19
	v_lshrrev_b32_e32 v41, s8, v5
	;;#ASMSTART
	v_and_or_b32 v40, v40, v27, v28
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v41, v41, v27, v28
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v44, v40, v29
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v45, v41, v29
	;;#ASMEND
	ds_read_b128 v[40:43], v4 offset:128
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v39, v44, v40, v39 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v39, v44, v40, v39 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v39, v45, v41, v39 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v39, v45, v41, v39 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	v_lshrrev_b32_e32 v5, s10, v5
	;;#ASMSTART
	v_fma_mix_f32 v39, v46, v42, v39 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v5, v5, v27, v28
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v39, v46, v42, v39 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v5, v5, v29
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v39, v5, v43, v39 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v39, v5, v43, v39 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[40:43], v4 offset:384
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v38, v44, v40, v38 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v38, v44, v40, v38 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v38, v45, v41, v38 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v38, v45, v41, v38 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v38, v46, v42, v38 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v38, v46, v42, v38 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v38, v5, v43, v38 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v38, v5, v43, v38 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[40:43], v4 offset:640
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v34, v44, v40, v34 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v34, v44, v40, v34 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v34, v45, v41, v34 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v34, v45, v41, v34 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v34, v46, v42, v34 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v34, v46, v42, v34 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v34, v5, v43, v34 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v34, v5, v43, v34 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[40:43], v4 offset:896
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v32, v44, v40, v32 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v32, v44, v40, v32 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v32, v45, v41, v32 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v32, v45, v41, v32 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v32, v46, v42, v32 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v32, v46, v42, v32 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v32, v5, v43, v32 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v32, v5, v43, v32 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[40:43], v4 offset:1152
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v35, v44, v40, v35 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v35, v44, v40, v35 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v35, v45, v41, v35 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v35, v45, v41, v35 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v35, v46, v42, v35 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v35, v46, v42, v35 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v35, v5, v43, v35 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v35, v5, v43, v35 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[40:43], v4 offset:1408
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v36, v44, v40, v36 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v36, v44, v40, v36 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v36, v45, v41, v36 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v36, v45, v41, v36 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v36, v46, v42, v36 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v36, v46, v42, v36 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v36, v5, v43, v36 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v36, v5, v43, v36 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[40:43], v4 offset:1664
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v37, v44, v40, v37 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v37, v44, v40, v37 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v37, v45, v41, v37 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v37, v45, v41, v37 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v37, v46, v42, v37 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v37, v46, v42, v37 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v37, v5, v43, v37 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v37, v5, v43, v37 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[40:43], v4 offset:1920
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v33, v44, v40, v33 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v33, v44, v40, v33 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v33, v45, v41, v33 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v33, v45, v41, v33 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v33, v46, v42, v33 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v33, v46, v42, v33 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v33, v5, v43, v33 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v33, v5, v43, v33 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	v_lshrrev_b32_e32 v5, s8, v6
	;;#ASMSTART
	v_and_or_b32 v5, v5, v27, v28
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v43, v5, v29
	;;#ASMEND
	ds_read_b128 v[44:47], v4 offset:144
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v39, v43, v44, v39 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	v_lshrrev_b32_e32 v40, s8, v7
	;;#ASMSTART
	v_fma_mix_f32 v39, v43, v44, v39 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v40, v40, v27, v28
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v42, v40, v29
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v39, v42, v45, v39 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	v_lshrrev_b32_e32 v6, s10, v6
	;;#ASMSTART
	v_fma_mix_f32 v39, v42, v45, v39 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v6, v6, v27, v28
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v41, v6, v29
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v39, v41, v46, v39 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	v_lshrrev_b32_e32 v7, s10, v7
	;;#ASMSTART
	v_fma_mix_f32 v39, v41, v46, v39 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v7, v7, v27, v28
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v40, v7, v29
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v39, v40, v47, v39 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v39, v40, v47, v39 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[44:47], v4 offset:400
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v38, v43, v44, v38 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v38, v43, v44, v38 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v38, v42, v45, v38 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v38, v42, v45, v38 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v38, v41, v46, v38 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v38, v41, v46, v38 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v38, v40, v47, v38 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v38, v40, v47, v38 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[44:47], v4 offset:656
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v34, v43, v44, v34 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v34, v43, v44, v34 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v34, v42, v45, v34 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v34, v42, v45, v34 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v34, v41, v46, v34 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v34, v41, v46, v34 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v34, v40, v47, v34 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v34, v40, v47, v34 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[44:47], v4 offset:912
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v32, v43, v44, v32 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v32, v43, v44, v32 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v32, v42, v45, v32 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v32, v42, v45, v32 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v32, v41, v46, v32 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v32, v41, v46, v32 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v32, v40, v47, v32 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v32, v40, v47, v32 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[44:47], v4 offset:1168
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v35, v43, v44, v35 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v35, v43, v44, v35 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v35, v42, v45, v35 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v35, v42, v45, v35 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v35, v41, v46, v35 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v35, v41, v46, v35 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v35, v40, v47, v35 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v35, v40, v47, v35 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[44:47], v4 offset:1424
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v36, v43, v44, v36 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v36, v43, v44, v36 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v36, v42, v45, v36 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v36, v42, v45, v36 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v36, v41, v46, v36 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v36, v41, v46, v36 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v36, v40, v47, v36 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v36, v40, v47, v36 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[44:47], v4 offset:1680
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v37, v43, v44, v37 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[4:7], v4 offset:1936
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v33, v43, v4, v33 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v37, v43, v44, v37 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v33, v43, v4, v33 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v37, v42, v45, v37 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v33, v42, v5, v33 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v37, v42, v45, v37 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v33, v42, v5, v33 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v37, v41, v46, v37 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v33, v41, v6, v33 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v37, v41, v46, v37 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v33, v41, v6, v33 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v37, v40, v47, v37 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v33, v40, v7, v33 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v37, v40, v47, v37 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v33, v40, v7, v33 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	s_cbranch_scc0 .LBB4_28
; %bb.29:                               ;   in Loop: Header=BB4_27 Depth=2
	s_lshl_b32 s8, s7, 3
	s_lshl2_add_u32 s7, s7, 0
	s_or_b32 s9, s8, 22
	s_or_b32 s10, s8, 16
	v_lshrrev_b32_e32 v4, s9, v1
	v_bfe_u32 v5, v3, s10, 4
	v_lshrrev_b32_e32 v6, s9, v2
	s_or_b32 s8, s8, 20
	v_add_nc_u32_e64 v42, 0x800, s7
	v_lshlrev_b32_e32 v4, 4, v4
	v_bfe_u32 v40, v3, s8, 4
	v_lshlrev_b32_e32 v41, 4, v6
	s_mov_b32 s7, 1
	s_and_b32 vcc_lo, exec_lo, s6
	v_and_or_b32 v43, v4, 48, v5
	ds_read2_b32 v[4:5], v42 offset0:2 offset1:6
	ds_read2_b32 v[6:7], v42 offset0:10 offset1:14
	v_and_or_b32 v44, v41, 48, v40
	s_mov_b32 s6, 0
	v_cvt_f32_ubyte0_e32 v45, v43
	ds_read2_b32 v[40:41], v42 offset0:18 offset1:22
	ds_read2_b32 v[42:43], v42 offset0:26 offset1:30
	v_cvt_f32_ubyte0_e32 v44, v44
	v_mul_f32_e32 v45, v0, v45
	v_mul_f32_e64 v44, -v31, v44
	v_fmac_f32_e32 v17, v45, v39
	v_fmac_f32_e32 v16, v45, v38
	v_fmac_f32_e32 v15, v45, v34
	v_fmac_f32_e32 v14, v45, v32
	v_fmac_f32_e32 v13, v45, v35
	v_fmac_f32_e32 v12, v45, v36
	v_fmac_f32_e32 v11, v45, v37
	v_fmac_f32_e32 v10, v45, v33
	s_waitcnt lgkmcnt(3)
	v_fmac_f32_e32 v17, v44, v4
	v_fmac_f32_e32 v16, v44, v5
	s_waitcnt lgkmcnt(2)
	v_fmac_f32_e32 v15, v44, v6
	v_fmac_f32_e32 v14, v44, v7
	s_waitcnt lgkmcnt(1)
	v_fmac_f32_e32 v13, v44, v40
	v_fmac_f32_e32 v12, v44, v41
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v11, v44, v42
	v_fmac_f32_e32 v10, v44, v43
	s_cbranch_vccz .LBB4_27
; %bb.30:                               ;   in Loop: Header=BB4_4 Depth=1
	s_add_i32 s17, s17, 1
	s_cmp_eq_u32 s17, s18
	s_cbranch_scc0 .LBB4_4
.LBB4_31:
	v_lshlrev_b64 v[0:1], 2, v[8:9]
	s_cmp_lt_i32 s4, s16
	s_cselect_b32 s1, -1, 0
	s_and_b32 s2, s0, s1
	s_waitcnt lgkmcnt(0)
	v_add_co_u32 v0, vcc_lo, s14, v0
	v_add_co_ci_u32_e32 v1, vcc_lo, s15, v1, vcc_lo
	s_and_saveexec_b32 s1, s2
	s_cbranch_execz .LBB4_33
; %bb.32:
	s_mul_hi_i32 s3, s20, s4
	s_mul_i32 s2, s20, s4
	s_lshl_b64 s[2:3], s[2:3], 2
	v_add_co_u32 v2, vcc_lo, v0, s2
	v_add_co_ci_u32_e32 v3, vcc_lo, s3, v1, vcc_lo
	s_waitcnt_vscnt null, 0x0
	global_store_dword v[2:3], v17, off
.LBB4_33:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s1
	s_or_b32 s2, s4, 1
	s_cmp_lt_i32 s2, s16
	s_cselect_b32 s1, -1, 0
	s_and_b32 s3, s0, s1
	s_and_saveexec_b32 s1, s3
	s_cbranch_execz .LBB4_35
; %bb.34:
	s_mul_hi_i32 s3, s20, s2
	s_mul_i32 s2, s20, s2
	s_lshl_b64 s[2:3], s[2:3], 2
	v_add_co_u32 v2, vcc_lo, v0, s2
	v_add_co_ci_u32_e32 v3, vcc_lo, s3, v1, vcc_lo
	s_waitcnt_vscnt null, 0x0
	global_store_dword v[2:3], v16, off
.LBB4_35:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s1
	s_or_b32 s2, s4, 2
	s_cmp_lt_i32 s2, s16
	s_cselect_b32 s1, -1, 0
	s_and_b32 s3, s0, s1
	s_and_saveexec_b32 s1, s3
	s_cbranch_execz .LBB4_37
; %bb.36:
	s_mul_hi_i32 s3, s20, s2
	s_mul_i32 s2, s20, s2
	s_lshl_b64 s[2:3], s[2:3], 2
	v_add_co_u32 v2, vcc_lo, v0, s2
	v_add_co_ci_u32_e32 v3, vcc_lo, s3, v1, vcc_lo
	s_waitcnt_vscnt null, 0x0
	global_store_dword v[2:3], v15, off
.LBB4_37:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s1
	s_or_b32 s2, s4, 3
	s_cmp_lt_i32 s2, s16
	s_cselect_b32 s1, -1, 0
	s_and_b32 s3, s0, s1
	s_and_saveexec_b32 s1, s3
	s_cbranch_execz .LBB4_39
; %bb.38:
	s_mul_hi_i32 s3, s20, s2
	s_mul_i32 s2, s20, s2
	s_lshl_b64 s[2:3], s[2:3], 2
	v_add_co_u32 v2, vcc_lo, v0, s2
	v_add_co_ci_u32_e32 v3, vcc_lo, s3, v1, vcc_lo
	s_waitcnt_vscnt null, 0x0
	global_store_dword v[2:3], v14, off
.LBB4_39:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s1
	s_or_b32 s2, s4, 4
	s_cmp_lt_i32 s2, s16
	s_cselect_b32 s1, -1, 0
	s_and_b32 s3, s0, s1
	s_and_saveexec_b32 s1, s3
	s_cbranch_execz .LBB4_41
; %bb.40:
	s_mul_hi_i32 s3, s20, s2
	s_mul_i32 s2, s20, s2
	s_lshl_b64 s[2:3], s[2:3], 2
	v_add_co_u32 v2, vcc_lo, v0, s2
	v_add_co_ci_u32_e32 v3, vcc_lo, s3, v1, vcc_lo
	s_waitcnt_vscnt null, 0x0
	global_store_dword v[2:3], v13, off
.LBB4_41:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s1
	s_or_b32 s2, s4, 5
	s_cmp_lt_i32 s2, s16
	s_cselect_b32 s1, -1, 0
	s_and_b32 s3, s0, s1
	s_and_saveexec_b32 s1, s3
	s_cbranch_execz .LBB4_43
; %bb.42:
	s_mul_hi_i32 s3, s20, s2
	s_mul_i32 s2, s20, s2
	s_lshl_b64 s[2:3], s[2:3], 2
	v_add_co_u32 v2, vcc_lo, v0, s2
	v_add_co_ci_u32_e32 v3, vcc_lo, s3, v1, vcc_lo
	s_waitcnt_vscnt null, 0x0
	global_store_dword v[2:3], v12, off
.LBB4_43:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s1
	s_or_b32 s2, s4, 6
	s_cmp_lt_i32 s2, s16
	s_cselect_b32 s1, -1, 0
	s_and_b32 s3, s0, s1
	s_and_saveexec_b32 s1, s3
	s_cbranch_execz .LBB4_45
; %bb.44:
	s_mul_hi_i32 s3, s20, s2
	s_mul_i32 s2, s20, s2
	s_lshl_b64 s[2:3], s[2:3], 2
	v_add_co_u32 v2, vcc_lo, v0, s2
	v_add_co_ci_u32_e32 v3, vcc_lo, s3, v1, vcc_lo
	s_waitcnt_vscnt null, 0x0
	global_store_dword v[2:3], v11, off
.LBB4_45:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s1
	s_or_b32 s4, s4, 7
	s_cmp_lt_i32 s4, s16
	s_cselect_b32 s1, -1, 0
	s_and_b32 s0, s0, s1
	s_and_saveexec_b32 s1, s0
	s_cbranch_execz .LBB4_47
; %bb.46:
	s_mul_hi_i32 s1, s20, s4
	s_mul_i32 s0, s20, s4
	s_lshl_b64 s[0:1], s[0:1], 2
	v_add_co_u32 v0, vcc_lo, v0, s0
	v_add_co_ci_u32_e32 v1, vcc_lo, s1, v1, vcc_lo
	s_waitcnt_vscnt null, 0x0
	global_store_dword v[0:1], v10, off
.LBB4_47:
	s_endpgm
.Lfunc_end4:
	.size	_ZL15mmq_q4kt_kernelILi128ELi8ELi128ELi1ELi0ELi20ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii, .Lfunc_end4-_ZL15mmq_q4kt_kernelILi128ELi8ELi128ELi1ELi0ELi20ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii
	.cfi_endproc
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel _ZL15mmq_q4kt_kernelILi128ELi8ELi128ELi1ELi0ELi20ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii
		.amdhsa_group_segment_fixed_size 0
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 60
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
		.amdhsa_system_sgpr_workgroup_id_y 1
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 48
		.amdhsa_next_free_sgpr 24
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
	.section	.text._ZL15mmq_q4kt_kernelILi128ELi8ELi128ELi1ELi0ELi20ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii,"axG",@progbits,_ZL15mmq_q4kt_kernelILi128ELi8ELi128ELi1ELi0ELi20ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii,comdat
                                        ; -- End function
	.set .L_ZL15mmq_q4kt_kernelILi128ELi8ELi128ELi1ELi0ELi20ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.num_vgpr, 48
	.set .L_ZL15mmq_q4kt_kernelILi128ELi8ELi128ELi1ELi0ELi20ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.num_agpr, 0
	.set .L_ZL15mmq_q4kt_kernelILi128ELi8ELi128ELi1ELi0ELi20ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.numbered_sgpr, 24
	.set .L_ZL15mmq_q4kt_kernelILi128ELi8ELi128ELi1ELi0ELi20ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.num_named_barrier, 0
	.set .L_ZL15mmq_q4kt_kernelILi128ELi8ELi128ELi1ELi0ELi20ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.private_seg_size, 0
	.set .L_ZL15mmq_q4kt_kernelILi128ELi8ELi128ELi1ELi0ELi20ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.uses_vcc, 1
	.set .L_ZL15mmq_q4kt_kernelILi128ELi8ELi128ELi1ELi0ELi20ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.uses_flat_scratch, 0
	.set .L_ZL15mmq_q4kt_kernelILi128ELi8ELi128ELi1ELi0ELi20ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.has_dyn_sized_stack, 0
	.set .L_ZL15mmq_q4kt_kernelILi128ELi8ELi128ELi1ELi0ELi20ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.has_recursion, 0
	.set .L_ZL15mmq_q4kt_kernelILi128ELi8ELi128ELi1ELi0ELi20ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 15600
; TotalNumSgprs: 26
; NumVgprs: 48
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 5
; NumSGPRsForWavesPerEU: 26
; NumVGPRsForWavesPerEU: 48
; Occupancy: 20
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 6
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
	.section	.text._ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi0ELi16ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii,"axG",@progbits,_ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi0ELi16ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii,comdat
	.globl	_ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi0ELi16ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii ; -- Begin function _ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi0ELi16ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii
	.p2align	8
	.type	_ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi0ELi16ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii,@function
_ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi0ELi16ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii: ; @_ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi0ELi16ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii
	.cfi_startproc
; %bb.0:
	.cfi_escape 0x0f, 0x04, 0x30, 0x36, 0xe9, 0x02 ; CFA is 0 in private_wave aspace
	.cfi_undefined 16
	s_clause 0x1
	s_load_dword s20, s[4:5], 0x20
	s_load_dwordx4 s[16:19], s[4:5], 0x28
	s_mov_b64 s[24:25], s[0:1]
	v_and_b32_e32 v1, 31, v0
	v_and_b32_e32 v2, 0x60, v0
	s_mov_b64 s[26:27], s[2:3]
	s_add_u32 s24, s24, s8
	s_addc_u32 s25, s25, 0
	s_lshl_b32 s0, s6, 7
	s_load_dword s3, s[4:5], 0x38
	v_or3_b32 v1, s0, v2, v1
	s_waitcnt lgkmcnt(0)
	v_cmp_gt_i32_e64 s0, s20, v1
	s_add_i32 s1, s20, -1
	s_cmp_lt_i32 s17, s18
	v_cndmask_b32_e64 v1, s1, v1, s0
	s_mov_b32 s1, -1
	v_ashrrev_i32_e32 v2, 31, v1
	s_cbranch_scc1 .LBB5_2
; %bb.1:
	s_mov_b32 s1, 0
.LBB5_2:
	s_load_dwordx8 s[8:15], s[4:5], 0x0
	s_lshl_b32 s4, s7, 4
	v_mov_b32_e32 v26, 0
	s_and_b32 s1, s1, exec_lo
	v_mov_b32_e32 v25, 0
	v_mov_b32_e32 v24, 0
	v_mov_b32_e32 v23, 0
	v_mov_b32_e32 v22, 0
	v_mov_b32_e32 v21, 0
	v_mov_b32_e32 v20, 0
	v_mov_b32_e32 v19, 0
	v_mov_b32_e32 v18, 0
	v_mov_b32_e32 v17, 0
	v_mov_b32_e32 v16, 0
	v_mov_b32_e32 v15, 0
	v_mov_b32_e32 v14, 0
	v_mov_b32_e32 v13, 0
	v_mov_b32_e32 v12, 0
	v_mov_b32_e32 v11, 0
	s_cselect_b32 s1, 1, 0
	s_cmp_lg_u32 s1, 1
	s_cbranch_scc1 .LBB5_36
; %bb.3:
	buffer_store_dword v1, off, s[24:27], 0 ; 4-byte Folded Spill
	buffer_store_dword v2, off, s[24:27], 0 offset:4 ; 4-byte Folded Spill
	v_and_b32_e32 v3, 3, v0
	v_and_b32_e32 v4, 15, v0
	v_mbcnt_lo_u32_b32 v34, -1, 0
	v_cmp_gt_u32_e64 s1, 0x100, v0
	v_mov_b32_e32 v11, 0
	v_cmp_eq_u32_e64 s2, 0, v3
	v_lshlrev_b32_e32 v3, 5, v4
	v_lshl_add_u32 v33, v4, 4, 0
	v_add_nc_u32_e32 v35, 0, v4
	v_mov_b32_e32 v36, 0xf000f
	v_mov_b32_e32 v37, 0x64006400
	s_waitcnt lgkmcnt(0)
	v_add_co_u32 v31, s5, s12, v3
	v_add_co_ci_u32_e64 v32, s5, s13, 0, s5
	v_mov_b32_e32 v38, 0xe400e400
	v_xor_b32_e32 v39, 1, v34
	v_bfi_b32 v40, v34, 0, 32
	v_mov_b32_e32 v12, 0
	v_mov_b32_e32 v13, 0
	v_mov_b32_e32 v14, 0
	v_mov_b32_e32 v15, 0
	v_mov_b32_e32 v16, 0
	v_mov_b32_e32 v17, 0
	v_mov_b32_e32 v18, 0
	v_mov_b32_e32 v19, 0
	v_mov_b32_e32 v20, 0
	v_mov_b32_e32 v21, 0
	v_mov_b32_e32 v22, 0
	v_mov_b32_e32 v23, 0
	v_mov_b32_e32 v24, 0
	v_mov_b32_e32 v25, 0
	v_mov_b32_e32 v26, 0
	s_mov_b32 s5, s19
	v_lshlrev_b64 v[1:2], 4, v[1:2]
	v_add_co_u32 v27, vcc_lo, s10, v1
	v_add_co_ci_u32_e32 v28, vcc_lo, s11, v2, vcc_lo
	v_add_co_u32 v29, vcc_lo, s8, v1
	v_add_co_ci_u32_e32 v30, vcc_lo, s9, v2, vcc_lo
.LBB5_4:                                ; =>This Loop Header: Depth=1
                                        ;     Child Loop BB5_7 Depth 2
                                        ;     Child Loop BB5_12 Depth 2
                                        ;       Child Loop BB5_13 Depth 3
                                        ;     Child Loop BB5_16 Depth 2
                                        ;       Child Loop BB5_17 Depth 3
                                        ;     Child Loop BB5_22 Depth 2
                                        ;     Child Loop BB5_27 Depth 2
                                        ;       Child Loop BB5_28 Depth 3
                                        ;     Child Loop BB5_31 Depth 2
                                        ;       Child Loop BB5_32 Depth 3
	s_mul_hi_i32 s7, s17, s20
	s_mul_i32 s6, s17, s20
	v_xor_b32_e32 v42, 2, v34
	s_lshl_b64 s[6:7], s[6:7], 4
	v_add_co_u32 v1, vcc_lo, v27, s6
	v_add_co_ci_u32_e32 v2, vcc_lo, s7, v28, vcc_lo
	s_waitcnt_vscnt null, 0x0
	global_load_dwordx4 v[1:4], v[1:2], off
	s_waitcnt vmcnt(0)
	s_waitcnt_vscnt null, 0x0
	s_barrier
	buffer_gl0_inv
	s_and_saveexec_b32 s6, s1
	s_cbranch_execz .LBB5_11
; %bb.5:                                ;   in Loop: Header=BB5_4 Depth=1
	v_cmp_lt_u32_e32 vcc_lo, v39, v40
	s_lshl_b32 s8, s17, 8
	v_mov_b32_e32 v46, v0
	s_ashr_i32 s9, s8, 31
	s_mov_b32 s7, 0
	v_cndmask_b32_e32 v5, v34, v39, vcc_lo
	v_cmp_lt_u32_e32 vcc_lo, v42, v40
	s_lshl_b64 s[8:9], s[8:9], 2
	v_lshlrev_b32_e32 v44, 2, v5
	v_cndmask_b32_e32 v6, v34, v42, vcc_lo
	v_add_co_u32 v41, vcc_lo, v31, s8
	v_add_co_ci_u32_e32 v43, vcc_lo, s9, v32, vcc_lo
	v_lshlrev_b32_e32 v45, 2, v6
	s_branch .LBB5_7
.LBB5_6:                                ;   in Loop: Header=BB5_7 Depth=2
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s8
	v_add_nc_u32_e32 v5, 0x80, v46
	v_cmp_lt_u32_e32 vcc_lo, 0x7f, v46
	v_mov_b32_e32 v46, v5
	s_or_b32 s7, vcc_lo, s7
	s_andn2_b32 exec_lo, exec_lo, s7
	s_cbranch_execz .LBB5_11
.LBB5_7:                                ;   Parent Loop BB5_4 Depth=1
                                        ; =>  This Inner Loop Header: Depth=2
	v_lshrrev_b32_e32 v47, 4, v46
	v_mov_b32_e32 v5, 0
	v_mov_b32_e32 v48, 0
	v_mov_b32_e32 v6, 0
	v_mov_b32_e32 v7, 0
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v49, s4, v47
	v_mov_b32_e32 v8, 0
	v_cmp_gt_i32_e32 vcc_lo, s16, v49
	s_and_saveexec_b32 s8, vcc_lo
	s_cbranch_execz .LBB5_9
; %bb.8:                                ;   in Loop: Header=BB5_7 Depth=2
	v_mad_i64_i32 v[5:6], s9, v49, s5, 0
	v_lshlrev_b64 v[5:6], 2, v[5:6]
	v_add_co_u32 v48, vcc_lo, v41, v5
	v_add_co_ci_u32_e32 v49, vcc_lo, v43, v6, vcc_lo
	s_clause 0x1
	s_waitcnt_vscnt null, 0x0
	global_load_dwordx4 v[5:8], v[48:49], off
	global_load_dwordx4 v[48:51], v[48:49], off offset:16
	s_waitcnt vmcnt(1)
	v_cvt_f16_f32_e32 v52, v5
	v_cvt_f16_f32_e32 v53, v7
	s_waitcnt vmcnt(0)
	v_cvt_f16_f32_e32 v54, v48
	v_cvt_f16_f32_e32 v56, v6
	v_add_f32_e32 v5, v5, v6
	v_add_f32_e32 v6, v7, v8
	v_add_f32_e32 v7, v48, v49
	v_add_f32_e32 v48, v50, v51
	v_cvt_f16_f32_e32 v55, v50
	v_cvt_f16_f32_e32 v8, v8
	v_cvt_f16_f32_e32 v49, v49
	v_cvt_f16_f32_e32 v50, v51
	v_add_f32_e32 v51, v5, v6
	v_add_f32_e32 v48, v7, v48
	v_pack_b32_f16 v5, v52, v53
	v_pack_b32_f16 v6, v54, v55
	v_pack_b32_f16 v7, v56, v8
	v_pack_b32_f16 v8, v49, v50
	v_add_f32_e32 v48, v51, v48
.LBB5_9:                                ;   in Loop: Header=BB5_7 Depth=2
	s_or_b32 exec_lo, exec_lo, s8
	s_waitcnt_vscnt null, 0x0
	ds_bpermute_b32 v49, v44, v48
	v_lshl_add_u32 v47, v47, 8, v33
	ds_write_b128 v47, v[5:8]
	s_waitcnt lgkmcnt(1)
	v_add_f32_e32 v48, v48, v49
	ds_bpermute_b32 v49, v45, v48
	s_and_saveexec_b32 s8, s2
	s_cbranch_execz .LBB5_6
; %bb.10:                               ;   in Loop: Header=BB5_7 Depth=2
	v_and_b32_e32 v5, 0x7ffffff0, v46
	s_waitcnt lgkmcnt(0)
	v_add_f32_e32 v6, v48, v49
	v_add_nc_u32_e32 v5, v35, v5
	ds_write_b32 v5, v6 offset:4096
	s_branch .LBB5_6
.LBB5_11:                               ;   in Loop: Header=BB5_4 Depth=1
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s6
	v_cvt_f32_f16_sdwa v41, v1 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:WORD_1
	v_cvt_f32_f16_e32 v1, v1
	s_lshl_b32 s6, s17, 3
	s_mov_b32 s8, 0
	s_mov_b32 s7, -1
	s_waitcnt lgkmcnt(0)
	s_barrier
	s_waitcnt_vscnt null, 0x0
	buffer_gl0_inv
.LBB5_12:                               ;   Parent Loop BB5_4 Depth=1
                                        ; =>  This Loop Header: Depth=2
                                        ;       Child Loop BB5_13 Depth 3
	v_mov_b32_e32 v8, 0
	v_mov_b32_e32 v44, 0
	v_mov_b32_e32 v45, 0
	v_mov_b32_e32 v46, 0
	v_mov_b32_e32 v47, 0
	v_mov_b32_e32 v48, 0
	v_mov_b32_e32 v49, 0
	v_mov_b32_e32 v50, 0
	v_mov_b32_e32 v51, 0
	v_mov_b32_e32 v52, 0
	v_mov_b32_e32 v53, 0
	v_mov_b32_e32 v54, 0
	v_mov_b32_e32 v43, 0
	v_mov_b32_e32 v7, 0
	v_mov_b32_e32 v6, 0
	v_mov_b32_e32 v5, 0
	s_lshl_b32 s9, s8, 2
	s_lshl_b32 s11, s8, 5
	s_xor_b32 s7, s7, -1
	s_or_b32 s10, s9, 8
	s_lshl_b32 s11, s11, 1
	s_mov_b32 s12, -1
	s_mov_b32 s13, 0
.LBB5_13:                               ;   Parent Loop BB5_4 Depth=1
                                        ;     Parent Loop BB5_12 Depth=2
                                        ; =>    This Inner Loop Header: Depth=3
	s_or_b32 s19, s13, s6
	s_lshl_b32 s13, s13, 5
	s_mul_hi_i32 s23, s19, s20
	s_mul_i32 s22, s19, s20
	s_or_b32 s13, s13, s11
	s_lshl_b64 s[22:23], s[22:23], 4
	v_add_co_u32 v55, vcc_lo, v29, s22
	v_add_co_ci_u32_e32 v56, vcc_lo, s23, v30, vcc_lo
	s_and_b32 vcc_lo, exec_lo, s12
	s_mov_b32 s12, 0
	s_waitcnt_vscnt null, 0x0
	global_load_dwordx4 v[55:58], v[55:56], off
	s_waitcnt vmcnt(0)
	v_lshrrev_b32_e32 v59, s9, v55
	v_lshrrev_b32_e32 v55, s10, v55
	;;#ASMSTART
	v_and_or_b32 v55, v55, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v10, v55, v38
	;;#ASMEND
	v_mov_b32_e32 v55, s13
	v_lshrrev_b32_e32 v60, s9, v56
	;;#ASMSTART
	v_and_or_b32 v59, v59, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v60, v60, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v63, v59, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v9, v60, v38
	;;#ASMEND
	ds_read_b128 v[59:62], v55
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v54, v63, v59, v54
	;;#ASMEND
	v_lshrrev_b32_e32 v56, s10, v56
	;;#ASMSTART
	v_pk_fma_f16 v54, v9, v60, v54
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v56, v56, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v54, v10, v61, v54
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v56, v56, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v54, v56, v62, v54
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:256
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v53, v63, v59, v53
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v53, v9, v60, v53
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v53, v10, v61, v53
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v53, v56, v62, v53
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:512
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v52, v63, v59, v52
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v52, v9, v60, v52
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v52, v10, v61, v52
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v52, v56, v62, v52
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:768
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v51, v63, v59, v51
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v51, v9, v60, v51
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v51, v10, v61, v51
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v51, v56, v62, v51
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:1024
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v50, v63, v59, v50
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v50, v9, v60, v50
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v50, v10, v61, v50
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v50, v56, v62, v50
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:1280
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v49, v63, v59, v49
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v49, v9, v60, v49
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v49, v10, v61, v49
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v49, v56, v62, v49
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:1536
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v48, v63, v59, v48
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v48, v9, v60, v48
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v48, v10, v61, v48
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v48, v56, v62, v48
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:1792
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v47, v63, v59, v47
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v47, v9, v60, v47
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v47, v10, v61, v47
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v47, v56, v62, v47
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:2048
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v46, v63, v59, v46
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v46, v9, v60, v46
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v46, v10, v61, v46
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v46, v56, v62, v46
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:2304
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v45, v63, v59, v45
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v45, v9, v60, v45
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v45, v10, v61, v45
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v45, v56, v62, v45
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:2560
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v44, v63, v59, v44
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v44, v9, v60, v44
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v44, v10, v61, v44
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v44, v56, v62, v44
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:2816
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v8, v63, v59, v8
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v8, v9, v60, v8
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v8, v10, v61, v8
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v8, v56, v62, v8
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:3072
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v43, v63, v59, v43
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v43, v9, v60, v43
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v43, v10, v61, v43
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v43, v56, v62, v43
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:3328
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v7, v63, v59, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v9, v60, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v10, v61, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v56, v62, v7
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:3584
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v6, v63, v59, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v9, v60, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v10, v61, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v56, v62, v6
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:3840
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v5, v63, v59, v5
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v5, v9, v60, v5
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v5, v10, v61, v5
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v5, v56, v62, v5
	;;#ASMEND
	v_lshrrev_b32_e32 v9, s9, v57
	v_lshrrev_b32_e32 v56, s10, v57
	v_lshrrev_b32_e32 v10, s9, v58
	v_lshrrev_b32_e32 v57, s10, v58
	;;#ASMSTART
	v_and_or_b32 v9, v9, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v58, v56, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v56, v9, v38
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:16
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v54, v56, v60, v54
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v10, v10, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v59, v57, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v57, v10, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v54, v57, v61, v54
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v58, v58, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v54, v58, v62, v54
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v59, v59, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v54, v59, v63, v54
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:272
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v53, v56, v60, v53
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v53, v57, v61, v53
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v53, v58, v62, v53
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v53, v59, v63, v53
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:528
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v52, v56, v60, v52
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v52, v57, v61, v52
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v52, v58, v62, v52
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v52, v59, v63, v52
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:784
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v51, v56, v60, v51
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v51, v57, v61, v51
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v51, v58, v62, v51
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v51, v59, v63, v51
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:1040
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v50, v56, v60, v50
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v50, v57, v61, v50
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v50, v58, v62, v50
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v50, v59, v63, v50
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:1296
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v49, v56, v60, v49
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v49, v57, v61, v49
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v49, v58, v62, v49
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v49, v59, v63, v49
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:1552
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v48, v56, v60, v48
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v48, v57, v61, v48
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v48, v58, v62, v48
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v48, v59, v63, v48
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:1808
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v47, v56, v60, v47
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v47, v57, v61, v47
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v47, v58, v62, v47
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v47, v59, v63, v47
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:2064
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v46, v56, v60, v46
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v46, v57, v61, v46
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v46, v58, v62, v46
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v46, v59, v63, v46
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:2320
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v45, v56, v60, v45
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v45, v57, v61, v45
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v45, v58, v62, v45
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v45, v59, v63, v45
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:2576
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v44, v56, v60, v44
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v44, v57, v61, v44
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v44, v58, v62, v44
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v44, v59, v63, v44
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:2832
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v8, v56, v60, v8
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v8, v57, v61, v8
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v8, v58, v62, v8
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v8, v59, v63, v8
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:3088
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v43, v56, v60, v43
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v43, v57, v61, v43
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v43, v58, v62, v43
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v43, v59, v63, v43
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:3344
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v7, v56, v60, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v57, v61, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v58, v62, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v59, v63, v7
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:3600
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v6, v56, v60, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v57, v61, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v58, v62, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v59, v63, v6
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:3856
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v5, v56, v60, v5
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v5, v57, v61, v5
	;;#ASMEND
	s_mov_b32 s13, 1
	;;#ASMSTART
	v_pk_fma_f16 v5, v58, v62, v5
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v5, v59, v63, v5
	;;#ASMEND
	s_cbranch_vccnz .LBB5_13
; %bb.14:                               ;   in Loop: Header=BB5_12 Depth=2
	s_lshl_b32 s9, s8, 3
	s_lshl2_add_u32 s8, s8, 0
	v_bfe_u32 v9, v2, s9, 6
	s_and_b32 s7, s7, exec_lo
	s_cselect_b32 s7, 1, 0
	s_cmp_lg_u32 s7, 1
	v_cvt_f32_ubyte0_e32 v9, v9
	s_mov_b32 s7, 0
	v_mul_f32_e32 v55, v1, v9
	;;#ASMSTART
	v_fma_mix_f32 v26, v55, v54, v26 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v26, v55, v54, v26 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	v_add_nc_u32_e64 v54, 0x1000, s8
	;;#ASMSTART
	v_fma_mix_f32 v18, v55, v46, v18 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v17, v55, v45, v17 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v18, v55, v46, v18 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v17, v55, v45, v17 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[45:46], v54 offset0:32 offset1:36
	v_bfe_u32 v9, v3, s9, 6
	;;#ASMSTART
	v_fma_mix_f32 v25, v55, v53, v25 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v25, v55, v53, v25 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v24, v55, v52, v24 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v23, v55, v51, v23 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	v_cvt_f32_ubyte0_e32 v9, v9
	;;#ASMSTART
	v_fma_mix_f32 v22, v55, v50, v22 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v21, v55, v49, v21 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v20, v55, v48, v20 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v19, v55, v47, v19 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	v_mul_f32_e64 v53, -v41, v9
	;;#ASMSTART
	v_fma_mix_f32 v16, v55, v44, v16 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v15, v55, v8, v15 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v13, v55, v7, v13 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v12, v55, v6, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v11, v55, v5, v11 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[56:57], v54 offset1:4
	;;#ASMSTART
	v_fma_mix_f32 v24, v55, v52, v24 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v23, v55, v51, v23 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[51:52], v54 offset0:8 offset1:12
	;;#ASMSTART
	v_fma_mix_f32 v22, v55, v50, v22 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v21, v55, v49, v21 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[49:50], v54 offset0:16 offset1:20
	;;#ASMSTART
	v_fma_mix_f32 v20, v55, v48, v20 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v19, v55, v47, v19 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[47:48], v54 offset0:24 offset1:28
	s_waitcnt lgkmcnt(4)
	v_fmac_f32_e32 v18, v53, v45
	;;#ASMSTART
	v_fma_mix_f32 v16, v55, v44, v16 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v15, v55, v8, v15 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[44:45], v54 offset0:40 offset1:44
	;;#ASMSTART
	v_fma_mix_f32 v13, v55, v7, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[7:8], v54 offset0:48 offset1:52
	;;#ASMSTART
	v_fma_mix_f32 v12, v55, v6, v12 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v11, v55, v5, v11 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[5:6], v54 offset0:56 offset1:60
	;;#ASMSTART
	v_fma_mix_f32 v14, v55, v43, v14 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v14, v55, v43, v14 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	s_waitcnt lgkmcnt(6)
	v_fmac_f32_e32 v26, v53, v56
	v_fmac_f32_e32 v25, v53, v57
	s_waitcnt lgkmcnt(5)
	v_fmac_f32_e32 v24, v53, v51
	v_fmac_f32_e32 v23, v53, v52
	v_fmac_f32_e32 v17, v53, v46
	s_waitcnt lgkmcnt(4)
	v_fmac_f32_e32 v22, v53, v49
	v_fmac_f32_e32 v21, v53, v50
	s_mov_b32 s8, 1
	s_waitcnt lgkmcnt(3)
	v_fmac_f32_e32 v20, v53, v47
	v_fmac_f32_e32 v19, v53, v48
	s_waitcnt lgkmcnt(2)
	v_fmac_f32_e32 v16, v53, v44
	v_fmac_f32_e32 v15, v53, v45
	s_waitcnt lgkmcnt(1)
	v_fmac_f32_e32 v14, v53, v7
	v_fmac_f32_e32 v13, v53, v8
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v12, v53, v5
	v_fmac_f32_e32 v11, v53, v6
	s_cbranch_scc1 .LBB5_12
; %bb.15:                               ;   in Loop: Header=BB5_4 Depth=1
	s_or_b32 s7, s6, 2
	s_mov_b32 s9, 0
	s_mov_b32 s8, -1
.LBB5_16:                               ;   Parent Loop BB5_4 Depth=1
                                        ; =>  This Loop Header: Depth=2
                                        ;       Child Loop BB5_17 Depth 3
	v_mov_b32_e32 v8, 0
	v_mov_b32_e32 v44, 0
	v_mov_b32_e32 v45, 0
	v_mov_b32_e32 v46, 0
	v_mov_b32_e32 v47, 0
	v_mov_b32_e32 v48, 0
	v_mov_b32_e32 v49, 0
	v_mov_b32_e32 v50, 0
	v_mov_b32_e32 v51, 0
	v_mov_b32_e32 v52, 0
	v_mov_b32_e32 v53, 0
	v_mov_b32_e32 v54, 0
	v_mov_b32_e32 v43, 0
	v_mov_b32_e32 v7, 0
	v_mov_b32_e32 v6, 0
	v_mov_b32_e32 v5, 0
	s_lshl_b32 s10, s9, 2
	s_xor_b32 s8, s8, -1
	s_lshl_b32 s11, s9, 5
	s_or_b32 s12, s10, 8
	s_mov_b32 s21, -1
	s_mov_b32 s19, 0
.LBB5_17:                               ;   Parent Loop BB5_4 Depth=1
                                        ;     Parent Loop BB5_16 Depth=2
                                        ; =>    This Inner Loop Header: Depth=3
	s_and_b32 s13, s21, exec_lo
	s_cselect_b32 s13, 1, 0
	s_or_b32 s21, s19, s7
	s_lshl4_add_u32 s19, s19, s11
	s_mul_hi_i32 s23, s21, s20
	s_mul_i32 s22, s21, s20
	s_lshl1_add_u32 s19, s19, 0
	s_lshl_b64 s[22:23], s[22:23], 4
	s_mov_b32 s21, 0
	v_add_co_u32 v55, vcc_lo, v29, s22
	v_add_co_ci_u32_e32 v56, vcc_lo, s23, v30, vcc_lo
	s_cmp_lg_u32 s13, 1
	s_waitcnt_vscnt null, 0x0
	global_load_dwordx4 v[55:58], v[55:56], off
	s_waitcnt vmcnt(0)
	v_lshrrev_b32_e32 v9, s10, v55
	v_lshrrev_b32_e32 v55, s12, v55
	;;#ASMSTART
	v_and_or_b32 v55, v55, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v63, v55, v38
	;;#ASMEND
	v_mov_b32_e32 v55, s19
	;;#ASMSTART
	v_and_or_b32 v9, v9, v36, v37
	;;#ASMEND
	v_lshrrev_b32_e32 v10, s10, v56
	;;#ASMSTART
	v_and_or_b32 v10, v10, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v9, v9, v38
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:128
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v54, v9, v59, v54
	;;#ASMEND
	v_lshrrev_b32_e32 v56, s12, v56
	;;#ASMSTART
	v_pk_add_f16 v10, v10, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v54, v10, v60, v54
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v56, v56, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v54, v63, v61, v54
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v56, v56, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v54, v56, v62, v54
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:384
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v53, v9, v59, v53
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v53, v10, v60, v53
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v53, v63, v61, v53
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v53, v56, v62, v53
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:640
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v52, v9, v59, v52
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v52, v10, v60, v52
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v52, v63, v61, v52
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v52, v56, v62, v52
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:896
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v51, v9, v59, v51
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v51, v10, v60, v51
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v51, v63, v61, v51
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v51, v56, v62, v51
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:1152
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v50, v9, v59, v50
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v50, v10, v60, v50
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v50, v63, v61, v50
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v50, v56, v62, v50
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:1408
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v49, v9, v59, v49
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v49, v10, v60, v49
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v49, v63, v61, v49
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v49, v56, v62, v49
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:1664
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v48, v9, v59, v48
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v48, v10, v60, v48
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v48, v63, v61, v48
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v48, v56, v62, v48
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:1920
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v47, v9, v59, v47
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v47, v10, v60, v47
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v47, v63, v61, v47
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v47, v56, v62, v47
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:2176
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v46, v9, v59, v46
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v46, v10, v60, v46
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v46, v63, v61, v46
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v46, v56, v62, v46
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:2432
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v45, v9, v59, v45
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v45, v10, v60, v45
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v45, v63, v61, v45
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v45, v56, v62, v45
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:2688
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v44, v9, v59, v44
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v44, v10, v60, v44
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v44, v63, v61, v44
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v44, v56, v62, v44
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:2944
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v8, v9, v59, v8
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v8, v10, v60, v8
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v8, v63, v61, v8
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v8, v56, v62, v8
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:3200
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v43, v9, v59, v43
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v43, v10, v60, v43
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v43, v63, v61, v43
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v43, v56, v62, v43
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:3456
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v7, v9, v59, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v10, v60, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v63, v61, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v56, v62, v7
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:3712
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v6, v9, v59, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v10, v60, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v63, v61, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v56, v62, v6
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:3968
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v5, v9, v59, v5
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v5, v10, v60, v5
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v5, v63, v61, v5
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v5, v56, v62, v5
	;;#ASMEND
	v_lshrrev_b32_e32 v9, s10, v57
	v_lshrrev_b32_e32 v56, s12, v57
	v_lshrrev_b32_e32 v10, s10, v58
	v_lshrrev_b32_e32 v57, s12, v58
	;;#ASMSTART
	v_and_or_b32 v9, v9, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v58, v56, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v56, v9, v38
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:144
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v54, v56, v60, v54
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v10, v10, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v59, v57, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v57, v10, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v54, v57, v61, v54
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v58, v58, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v54, v58, v62, v54
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v59, v59, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v54, v59, v63, v54
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:400
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v53, v56, v60, v53
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v53, v57, v61, v53
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v53, v58, v62, v53
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v53, v59, v63, v53
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:656
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v52, v56, v60, v52
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v52, v57, v61, v52
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v52, v58, v62, v52
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v52, v59, v63, v52
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:912
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v51, v56, v60, v51
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v51, v57, v61, v51
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v51, v58, v62, v51
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v51, v59, v63, v51
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:1168
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v50, v56, v60, v50
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v50, v57, v61, v50
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v50, v58, v62, v50
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v50, v59, v63, v50
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:1424
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v49, v56, v60, v49
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v49, v57, v61, v49
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v49, v58, v62, v49
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v49, v59, v63, v49
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:1680
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v48, v56, v60, v48
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v48, v57, v61, v48
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v48, v58, v62, v48
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v48, v59, v63, v48
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:1936
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v47, v56, v60, v47
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v47, v57, v61, v47
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v47, v58, v62, v47
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v47, v59, v63, v47
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:2192
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v46, v56, v60, v46
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v46, v57, v61, v46
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v46, v58, v62, v46
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v46, v59, v63, v46
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:2448
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v45, v56, v60, v45
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v45, v57, v61, v45
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v45, v58, v62, v45
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v45, v59, v63, v45
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:2704
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v44, v56, v60, v44
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v44, v57, v61, v44
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v44, v58, v62, v44
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v44, v59, v63, v44
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:2960
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v8, v56, v60, v8
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v8, v57, v61, v8
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v8, v58, v62, v8
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v8, v59, v63, v8
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:3216
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v43, v56, v60, v43
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v43, v57, v61, v43
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v43, v58, v62, v43
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v43, v59, v63, v43
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:3472
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v7, v56, v60, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v57, v61, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v58, v62, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v59, v63, v7
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:3728
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v6, v56, v60, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v57, v61, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v58, v62, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v59, v63, v6
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:3984
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v5, v56, v60, v5
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v5, v57, v61, v5
	;;#ASMEND
	s_mov_b32 s19, 1
	;;#ASMSTART
	v_pk_fma_f16 v5, v58, v62, v5
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v5, v59, v63, v5
	;;#ASMEND
	s_cbranch_scc0 .LBB5_17
; %bb.18:                               ;   in Loop: Header=BB5_16 Depth=2
	s_lshl_b32 s10, s9, 3
	s_lshl2_add_u32 s9, s9, 0
	s_or_b32 s10, s10, 16
	s_and_b32 vcc_lo, exec_lo, s8
	v_bfe_u32 v9, v2, s10, 6
	s_mov_b32 s8, 0
	v_cvt_f32_ubyte0_e32 v9, v9
	v_mul_f32_e32 v55, v1, v9
	;;#ASMSTART
	v_fma_mix_f32 v26, v55, v54, v26 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v26, v55, v54, v26 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	v_add_nc_u32_e64 v54, 0x1000, s9
	;;#ASMSTART
	v_fma_mix_f32 v18, v55, v46, v18 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v17, v55, v45, v17 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v18, v55, v46, v18 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v17, v55, v45, v17 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[45:46], v54 offset0:34 offset1:38
	v_bfe_u32 v9, v3, s10, 6
	;;#ASMSTART
	v_fma_mix_f32 v25, v55, v53, v25 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v25, v55, v53, v25 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v24, v55, v52, v24 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v23, v55, v51, v23 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	v_cvt_f32_ubyte0_e32 v9, v9
	;;#ASMSTART
	v_fma_mix_f32 v22, v55, v50, v22 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v21, v55, v49, v21 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v20, v55, v48, v20 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v19, v55, v47, v19 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	v_mul_f32_e64 v53, -v41, v9
	;;#ASMSTART
	v_fma_mix_f32 v16, v55, v44, v16 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v15, v55, v8, v15 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v13, v55, v7, v13 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v12, v55, v6, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v11, v55, v5, v11 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[56:57], v54 offset0:2 offset1:6
	;;#ASMSTART
	v_fma_mix_f32 v24, v55, v52, v24 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v23, v55, v51, v23 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[51:52], v54 offset0:10 offset1:14
	;;#ASMSTART
	v_fma_mix_f32 v22, v55, v50, v22 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v21, v55, v49, v21 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[49:50], v54 offset0:18 offset1:22
	;;#ASMSTART
	v_fma_mix_f32 v20, v55, v48, v20 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v19, v55, v47, v19 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[47:48], v54 offset0:26 offset1:30
	s_waitcnt lgkmcnt(4)
	v_fmac_f32_e32 v18, v53, v45
	;;#ASMSTART
	v_fma_mix_f32 v16, v55, v44, v16 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v15, v55, v8, v15 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[44:45], v54 offset0:42 offset1:46
	;;#ASMSTART
	v_fma_mix_f32 v13, v55, v7, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[7:8], v54 offset0:50 offset1:54
	;;#ASMSTART
	v_fma_mix_f32 v12, v55, v6, v12 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v11, v55, v5, v11 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[5:6], v54 offset0:58 offset1:62
	;;#ASMSTART
	v_fma_mix_f32 v14, v55, v43, v14 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v14, v55, v43, v14 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	s_waitcnt lgkmcnt(6)
	v_fmac_f32_e32 v26, v53, v56
	v_fmac_f32_e32 v25, v53, v57
	s_waitcnt lgkmcnt(5)
	v_fmac_f32_e32 v24, v53, v51
	v_fmac_f32_e32 v23, v53, v52
	v_fmac_f32_e32 v17, v53, v46
	s_waitcnt lgkmcnt(4)
	v_fmac_f32_e32 v22, v53, v49
	v_fmac_f32_e32 v21, v53, v50
	s_mov_b32 s9, 1
	s_waitcnt lgkmcnt(3)
	v_fmac_f32_e32 v20, v53, v47
	v_fmac_f32_e32 v19, v53, v48
	s_waitcnt lgkmcnt(2)
	v_fmac_f32_e32 v16, v53, v44
	v_fmac_f32_e32 v15, v53, v45
	s_waitcnt lgkmcnt(1)
	v_fmac_f32_e32 v14, v53, v7
	v_fmac_f32_e32 v13, v53, v8
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v12, v53, v5
	v_fmac_f32_e32 v11, v53, v6
	s_cbranch_vccz .LBB5_16
; %bb.19:                               ;   in Loop: Header=BB5_4 Depth=1
	s_barrier
	s_waitcnt_vscnt null, 0x0
	buffer_gl0_inv
	s_and_saveexec_b32 s7, s1
	s_cbranch_execz .LBB5_26
; %bb.20:                               ;   in Loop: Header=BB5_4 Depth=1
	v_cmp_lt_u32_e32 vcc_lo, v39, v40
	s_lshl_b32 s8, s17, 8
	v_mov_b32_e32 v46, v0
	s_ashr_i32 s9, s8, 31
	s_lshl_b64 s[8:9], s[8:9], 2
	v_cndmask_b32_e32 v5, v34, v39, vcc_lo
	v_cmp_lt_u32_e32 vcc_lo, v42, v40
	v_lshlrev_b32_e32 v44, 2, v5
	v_cndmask_b32_e32 v6, v34, v42, vcc_lo
	v_add_co_u32 v42, vcc_lo, v31, s8
	v_add_co_ci_u32_e32 v43, vcc_lo, s9, v32, vcc_lo
	v_lshlrev_b32_e32 v45, 2, v6
	s_mov_b32 s8, 0
	s_branch .LBB5_22
.LBB5_21:                               ;   in Loop: Header=BB5_22 Depth=2
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s9
	v_add_nc_u32_e32 v5, 0x80, v46
	v_cmp_lt_u32_e32 vcc_lo, 0x7f, v46
	v_mov_b32_e32 v46, v5
	s_or_b32 s8, vcc_lo, s8
	s_andn2_b32 exec_lo, exec_lo, s8
	s_cbranch_execz .LBB5_26
.LBB5_22:                               ;   Parent Loop BB5_4 Depth=1
                                        ; =>  This Inner Loop Header: Depth=2
	v_lshrrev_b32_e32 v47, 4, v46
	v_mov_b32_e32 v5, 0
	v_mov_b32_e32 v48, 0
	v_mov_b32_e32 v6, 0
	v_mov_b32_e32 v7, 0
	s_waitcnt lgkmcnt(1)
	v_add_nc_u32_e32 v49, s4, v47
	v_mov_b32_e32 v8, 0
	v_cmp_gt_i32_e32 vcc_lo, s16, v49
	s_and_saveexec_b32 s9, vcc_lo
	s_cbranch_execz .LBB5_24
; %bb.23:                               ;   in Loop: Header=BB5_22 Depth=2
	v_mad_i64_i32 v[5:6], s10, v49, s5, 0
	v_lshlrev_b64 v[5:6], 2, v[5:6]
	v_add_co_u32 v48, vcc_lo, v42, v5
	v_add_co_ci_u32_e32 v49, vcc_lo, v43, v6, vcc_lo
	s_clause 0x1
	s_waitcnt_vscnt null, 0x0
	global_load_dwordx4 v[5:8], v[48:49], off offset:512
	global_load_dwordx4 v[48:51], v[48:49], off offset:528
	s_waitcnt vmcnt(1)
	v_cvt_f16_f32_e32 v9, v5
	v_cvt_f16_f32_e32 v10, v7
	s_waitcnt vmcnt(0)
	v_cvt_f16_f32_e32 v52, v48
	v_cvt_f16_f32_e32 v54, v6
	v_add_f32_e32 v5, v5, v6
	v_add_f32_e32 v6, v7, v8
	v_add_f32_e32 v7, v48, v49
	v_add_f32_e32 v48, v50, v51
	v_cvt_f16_f32_e32 v53, v50
	v_cvt_f16_f32_e32 v8, v8
	v_cvt_f16_f32_e32 v49, v49
	v_cvt_f16_f32_e32 v50, v51
	v_add_f32_e32 v51, v5, v6
	v_add_f32_e32 v48, v7, v48
	v_pack_b32_f16 v5, v9, v10
	v_pack_b32_f16 v6, v52, v53
	v_pack_b32_f16 v7, v54, v8
	v_pack_b32_f16 v8, v49, v50
	v_add_f32_e32 v48, v51, v48
.LBB5_24:                               ;   in Loop: Header=BB5_22 Depth=2
	s_or_b32 exec_lo, exec_lo, s9
	s_waitcnt_vscnt null, 0x0
	ds_bpermute_b32 v9, v44, v48
	s_waitcnt lgkmcnt(0)
	v_add_f32_e32 v48, v48, v9
	v_lshl_add_u32 v9, v47, 8, v33
	ds_bpermute_b32 v49, v45, v48
	ds_write_b128 v9, v[5:8]
	s_and_saveexec_b32 s9, s2
	s_cbranch_execz .LBB5_21
; %bb.25:                               ;   in Loop: Header=BB5_22 Depth=2
	v_and_b32_e32 v5, 0x7ffffff0, v46
	s_waitcnt lgkmcnt(1)
	v_add_f32_e32 v6, v48, v49
	v_add_nc_u32_e32 v5, v35, v5
	ds_write_b32 v5, v6 offset:4096
	s_branch .LBB5_21
.LBB5_26:                               ;   in Loop: Header=BB5_4 Depth=1
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s7
	s_or_b32 s7, s6, 4
	s_mov_b32 s9, 0
	s_mov_b32 s8, -1
	s_waitcnt lgkmcnt(0)
	s_barrier
	s_waitcnt_vscnt null, 0x0
	buffer_gl0_inv
.LBB5_27:                               ;   Parent Loop BB5_4 Depth=1
                                        ; =>  This Loop Header: Depth=2
                                        ;       Child Loop BB5_28 Depth 3
	v_mov_b32_e32 v8, 0
	v_mov_b32_e32 v43, 0
	v_mov_b32_e32 v44, 0
	v_mov_b32_e32 v45, 0
	v_mov_b32_e32 v46, 0
	v_mov_b32_e32 v47, 0
	v_mov_b32_e32 v48, 0
	v_mov_b32_e32 v49, 0
	v_mov_b32_e32 v50, 0
	v_mov_b32_e32 v51, 0
	v_mov_b32_e32 v52, 0
	v_mov_b32_e32 v53, 0
	v_mov_b32_e32 v42, 0
	v_mov_b32_e32 v7, 0
	v_mov_b32_e32 v6, 0
	v_mov_b32_e32 v5, 0
	s_lshl_b32 s10, s9, 2
	s_lshl_b32 s12, s9, 5
	s_xor_b32 s8, s8, -1
	s_or_b32 s11, s10, 8
	s_lshl_b32 s12, s12, 1
	s_mov_b32 s13, -1
	s_mov_b32 s19, 0
.LBB5_28:                               ;   Parent Loop BB5_4 Depth=1
                                        ;     Parent Loop BB5_27 Depth=2
                                        ; =>    This Inner Loop Header: Depth=3
	s_or_b32 s21, s19, s7
	s_lshl_b32 s19, s19, 5
	s_mul_hi_i32 s23, s21, s20
	s_mul_i32 s22, s21, s20
	s_or_b32 s19, s19, s12
	s_lshl_b64 s[22:23], s[22:23], 4
	v_add_co_u32 v54, vcc_lo, v29, s22
	v_add_co_ci_u32_e32 v55, vcc_lo, s23, v30, vcc_lo
	s_and_b32 vcc_lo, exec_lo, s13
	s_mov_b32 s13, 0
	s_waitcnt_vscnt null, 0x0
	global_load_dwordx4 v[54:57], v[54:55], off
	s_waitcnt vmcnt(0)
	v_lshrrev_b32_e32 v9, s10, v54
	v_lshrrev_b32_e32 v54, s11, v54
	;;#ASMSTART
	v_and_or_b32 v54, v54, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v62, v54, v38
	;;#ASMEND
	v_mov_b32_e32 v54, s19
	;;#ASMSTART
	v_and_or_b32 v9, v9, v36, v37
	;;#ASMEND
	v_lshrrev_b32_e32 v10, s10, v55
	;;#ASMSTART
	v_and_or_b32 v10, v10, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v9, v9, v38
	;;#ASMEND
	ds_read_b128 v[58:61], v54
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v53, v9, v58, v53
	;;#ASMEND
	v_lshrrev_b32_e32 v55, s11, v55
	;;#ASMSTART
	v_pk_add_f16 v10, v10, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v53, v10, v59, v53
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v55, v55, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v53, v62, v60, v53
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v55, v55, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v53, v55, v61, v53
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:256
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v52, v9, v58, v52
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v52, v10, v59, v52
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v52, v62, v60, v52
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v52, v55, v61, v52
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:512
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v51, v9, v58, v51
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v51, v10, v59, v51
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v51, v62, v60, v51
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v51, v55, v61, v51
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:768
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v50, v9, v58, v50
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v50, v10, v59, v50
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v50, v62, v60, v50
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v50, v55, v61, v50
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:1024
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v49, v9, v58, v49
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v49, v10, v59, v49
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v49, v62, v60, v49
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v49, v55, v61, v49
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:1280
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v48, v9, v58, v48
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v48, v10, v59, v48
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v48, v62, v60, v48
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v48, v55, v61, v48
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:1536
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v47, v9, v58, v47
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v47, v10, v59, v47
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v47, v62, v60, v47
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v47, v55, v61, v47
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:1792
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v46, v9, v58, v46
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v46, v10, v59, v46
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v46, v62, v60, v46
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v46, v55, v61, v46
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:2048
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v45, v9, v58, v45
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v45, v10, v59, v45
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v45, v62, v60, v45
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v45, v55, v61, v45
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:2304
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v44, v9, v58, v44
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v44, v10, v59, v44
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v44, v62, v60, v44
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v44, v55, v61, v44
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:2560
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v43, v9, v58, v43
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v43, v10, v59, v43
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v43, v62, v60, v43
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v43, v55, v61, v43
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:2816
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v8, v9, v58, v8
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v8, v10, v59, v8
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v8, v62, v60, v8
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v8, v55, v61, v8
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:3072
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v42, v9, v58, v42
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v42, v10, v59, v42
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v42, v62, v60, v42
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v42, v55, v61, v42
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:3328
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v7, v9, v58, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v10, v59, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v62, v60, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v55, v61, v7
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:3584
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v6, v9, v58, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v10, v59, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v62, v60, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v55, v61, v6
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:3840
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v5, v9, v58, v5
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v5, v10, v59, v5
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v5, v62, v60, v5
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v5, v55, v61, v5
	;;#ASMEND
	v_lshrrev_b32_e32 v9, s10, v56
	v_lshrrev_b32_e32 v55, s11, v56
	v_lshrrev_b32_e32 v10, s10, v57
	v_lshrrev_b32_e32 v56, s11, v57
	;;#ASMSTART
	v_and_or_b32 v9, v9, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v57, v55, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v55, v9, v38
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:16
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v53, v55, v59, v53
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v10, v10, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v58, v56, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v56, v10, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v53, v56, v60, v53
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v57, v57, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v53, v57, v61, v53
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v58, v58, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v53, v58, v62, v53
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:272
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v52, v55, v59, v52
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v52, v56, v60, v52
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v52, v57, v61, v52
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v52, v58, v62, v52
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:528
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v51, v55, v59, v51
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v51, v56, v60, v51
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v51, v57, v61, v51
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v51, v58, v62, v51
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:784
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v50, v55, v59, v50
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v50, v56, v60, v50
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v50, v57, v61, v50
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v50, v58, v62, v50
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:1040
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v49, v55, v59, v49
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v49, v56, v60, v49
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v49, v57, v61, v49
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v49, v58, v62, v49
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:1296
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v48, v55, v59, v48
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v48, v56, v60, v48
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v48, v57, v61, v48
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v48, v58, v62, v48
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:1552
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v47, v55, v59, v47
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v47, v56, v60, v47
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v47, v57, v61, v47
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v47, v58, v62, v47
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:1808
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v46, v55, v59, v46
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v46, v56, v60, v46
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v46, v57, v61, v46
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v46, v58, v62, v46
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:2064
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v45, v55, v59, v45
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v45, v56, v60, v45
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v45, v57, v61, v45
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v45, v58, v62, v45
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:2320
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v44, v55, v59, v44
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v44, v56, v60, v44
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v44, v57, v61, v44
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v44, v58, v62, v44
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:2576
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v43, v55, v59, v43
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v43, v56, v60, v43
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v43, v57, v61, v43
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v43, v58, v62, v43
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:2832
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v8, v55, v59, v8
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v8, v56, v60, v8
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v8, v57, v61, v8
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v8, v58, v62, v8
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:3088
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v42, v55, v59, v42
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v42, v56, v60, v42
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v42, v57, v61, v42
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v42, v58, v62, v42
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:3344
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v7, v55, v59, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v56, v60, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v57, v61, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v58, v62, v7
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:3600
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v6, v55, v59, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v56, v60, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v57, v61, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v58, v62, v6
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:3856
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v5, v55, v59, v5
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v5, v56, v60, v5
	;;#ASMEND
	s_mov_b32 s19, 1
	;;#ASMSTART
	v_pk_fma_f16 v5, v57, v61, v5
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v5, v58, v62, v5
	;;#ASMEND
	s_cbranch_vccnz .LBB5_28
; %bb.29:                               ;   in Loop: Header=BB5_27 Depth=2
	s_lshl_b32 s10, s9, 3
	s_lshl2_add_u32 s9, s9, 0
	s_or_b32 s11, s10, 6
	v_bfe_u32 v10, v4, s10, 4
	v_lshrrev_b32_e32 v9, s11, v2
	s_or_b32 s10, s10, 4
	s_and_b32 s8, s8, exec_lo
	v_bfe_u32 v54, v4, s10, 4
	s_cselect_b32 s8, 1, 0
	v_lshlrev_b32_e32 v9, 4, v9
	s_cmp_lg_u32 s8, 1
	s_mov_b32 s8, 0
	v_and_or_b32 v9, v9, 48, v10
	v_lshrrev_b32_e32 v10, s11, v3
	v_cvt_f32_ubyte0_e32 v9, v9
	v_lshlrev_b32_e32 v10, 4, v10
	v_and_or_b32 v10, v10, 48, v54
	v_mul_f32_e32 v54, v1, v9
	;;#ASMSTART
	v_fma_mix_f32 v26, v54, v53, v26 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v26, v54, v53, v26 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	v_add_nc_u32_e64 v53, 0x1000, s9
	;;#ASMSTART
	v_fma_mix_f32 v18, v54, v45, v18 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v17, v54, v44, v17 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v18, v54, v45, v18 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v17, v54, v44, v17 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[44:45], v53 offset0:32 offset1:36
	v_cvt_f32_ubyte0_e32 v9, v10
	;;#ASMSTART
	v_fma_mix_f32 v25, v54, v52, v25 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v25, v54, v52, v25 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v24, v54, v51, v24 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v23, v54, v50, v23 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	v_mul_f32_e64 v52, -v41, v9
	;;#ASMSTART
	v_fma_mix_f32 v22, v54, v49, v22 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v21, v54, v48, v21 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v20, v54, v47, v20 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v19, v54, v46, v19 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v16, v54, v43, v16 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v15, v54, v8, v15 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v13, v54, v7, v13 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v12, v54, v6, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v11, v54, v5, v11 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[55:56], v53 offset1:4
	;;#ASMSTART
	v_fma_mix_f32 v24, v54, v51, v24 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v23, v54, v50, v23 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[50:51], v53 offset0:8 offset1:12
	;;#ASMSTART
	v_fma_mix_f32 v22, v54, v49, v22 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v21, v54, v48, v21 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[48:49], v53 offset0:16 offset1:20
	;;#ASMSTART
	v_fma_mix_f32 v20, v54, v47, v20 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v19, v54, v46, v19 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[46:47], v53 offset0:24 offset1:28
	s_waitcnt lgkmcnt(4)
	v_fmac_f32_e32 v18, v52, v44
	;;#ASMSTART
	v_fma_mix_f32 v16, v54, v43, v16 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v15, v54, v8, v15 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[43:44], v53 offset0:40 offset1:44
	;;#ASMSTART
	v_fma_mix_f32 v13, v54, v7, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[7:8], v53 offset0:48 offset1:52
	;;#ASMSTART
	v_fma_mix_f32 v12, v54, v6, v12 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v11, v54, v5, v11 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[5:6], v53 offset0:56 offset1:60
	;;#ASMSTART
	v_fma_mix_f32 v14, v54, v42, v14 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v14, v54, v42, v14 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	s_waitcnt lgkmcnt(6)
	v_fmac_f32_e32 v26, v52, v55
	v_fmac_f32_e32 v25, v52, v56
	s_waitcnt lgkmcnt(5)
	v_fmac_f32_e32 v24, v52, v50
	v_fmac_f32_e32 v23, v52, v51
	v_fmac_f32_e32 v17, v52, v45
	s_waitcnt lgkmcnt(4)
	v_fmac_f32_e32 v22, v52, v48
	v_fmac_f32_e32 v21, v52, v49
	s_mov_b32 s9, 1
	s_waitcnt lgkmcnt(3)
	v_fmac_f32_e32 v20, v52, v46
	v_fmac_f32_e32 v19, v52, v47
	s_waitcnt lgkmcnt(2)
	v_fmac_f32_e32 v16, v52, v43
	v_fmac_f32_e32 v15, v52, v44
	s_waitcnt lgkmcnt(1)
	v_fmac_f32_e32 v14, v52, v7
	v_fmac_f32_e32 v13, v52, v8
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v12, v52, v5
	v_fmac_f32_e32 v11, v52, v6
	s_cbranch_scc1 .LBB5_27
; %bb.30:                               ;   in Loop: Header=BB5_4 Depth=1
	s_or_b32 s6, s6, 6
	s_mov_b32 s7, -1
.LBB5_31:                               ;   Parent Loop BB5_4 Depth=1
                                        ; =>  This Loop Header: Depth=2
                                        ;       Child Loop BB5_32 Depth 3
	v_mov_b32_e32 v8, 0
	v_mov_b32_e32 v43, 0
	v_mov_b32_e32 v44, 0
	v_mov_b32_e32 v45, 0
	v_mov_b32_e32 v46, 0
	v_mov_b32_e32 v47, 0
	v_mov_b32_e32 v48, 0
	v_mov_b32_e32 v49, 0
	v_mov_b32_e32 v50, 0
	v_mov_b32_e32 v51, 0
	v_mov_b32_e32 v52, 0
	v_mov_b32_e32 v53, 0
	v_mov_b32_e32 v42, 0
	v_mov_b32_e32 v7, 0
	v_mov_b32_e32 v6, 0
	v_mov_b32_e32 v5, 0
	s_lshl_b32 s9, s8, 2
	s_xor_b32 s7, s7, -1
	s_lshl_b32 s10, s8, 5
	s_or_b32 s11, s9, 8
	s_mov_b32 s19, -1
	s_mov_b32 s13, 0
.LBB5_32:                               ;   Parent Loop BB5_4 Depth=1
                                        ;     Parent Loop BB5_31 Depth=2
                                        ; =>    This Inner Loop Header: Depth=3
	s_and_b32 s12, s19, exec_lo
	s_cselect_b32 s12, 1, 0
	s_or_b32 s19, s13, s6
	s_lshl4_add_u32 s13, s13, s10
	s_mul_hi_i32 s23, s19, s20
	s_mul_i32 s22, s19, s20
	s_lshl1_add_u32 s13, s13, 0
	s_lshl_b64 s[22:23], s[22:23], 4
	s_mov_b32 s19, 0
	v_add_co_u32 v54, vcc_lo, v29, s22
	v_add_co_ci_u32_e32 v55, vcc_lo, s23, v30, vcc_lo
	s_cmp_lg_u32 s12, 1
	s_waitcnt_vscnt null, 0x0
	global_load_dwordx4 v[54:57], v[54:55], off
	s_waitcnt vmcnt(0)
	v_lshrrev_b32_e32 v9, s9, v54
	v_lshrrev_b32_e32 v54, s11, v54
	;;#ASMSTART
	v_and_or_b32 v54, v54, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v62, v54, v38
	;;#ASMEND
	v_mov_b32_e32 v54, s13
	;;#ASMSTART
	v_and_or_b32 v9, v9, v36, v37
	;;#ASMEND
	v_lshrrev_b32_e32 v10, s9, v55
	;;#ASMSTART
	v_and_or_b32 v10, v10, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v9, v9, v38
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:128
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v53, v9, v58, v53
	;;#ASMEND
	v_lshrrev_b32_e32 v55, s11, v55
	;;#ASMSTART
	v_pk_add_f16 v10, v10, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v53, v10, v59, v53
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v55, v55, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v53, v62, v60, v53
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v55, v55, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v53, v55, v61, v53
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:384
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v52, v9, v58, v52
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v52, v10, v59, v52
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v52, v62, v60, v52
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v52, v55, v61, v52
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:640
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v51, v9, v58, v51
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v51, v10, v59, v51
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v51, v62, v60, v51
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v51, v55, v61, v51
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:896
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v50, v9, v58, v50
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v50, v10, v59, v50
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v50, v62, v60, v50
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v50, v55, v61, v50
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:1152
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v49, v9, v58, v49
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v49, v10, v59, v49
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v49, v62, v60, v49
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v49, v55, v61, v49
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:1408
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v48, v9, v58, v48
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v48, v10, v59, v48
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v48, v62, v60, v48
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v48, v55, v61, v48
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:1664
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v47, v9, v58, v47
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v47, v10, v59, v47
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v47, v62, v60, v47
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v47, v55, v61, v47
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:1920
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v46, v9, v58, v46
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v46, v10, v59, v46
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v46, v62, v60, v46
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v46, v55, v61, v46
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:2176
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v45, v9, v58, v45
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v45, v10, v59, v45
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v45, v62, v60, v45
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v45, v55, v61, v45
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:2432
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v44, v9, v58, v44
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v44, v10, v59, v44
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v44, v62, v60, v44
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v44, v55, v61, v44
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:2688
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v43, v9, v58, v43
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v43, v10, v59, v43
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v43, v62, v60, v43
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v43, v55, v61, v43
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:2944
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v8, v9, v58, v8
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v8, v10, v59, v8
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v8, v62, v60, v8
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v8, v55, v61, v8
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:3200
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v42, v9, v58, v42
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v42, v10, v59, v42
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v42, v62, v60, v42
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v42, v55, v61, v42
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:3456
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v7, v9, v58, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v10, v59, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v62, v60, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v55, v61, v7
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:3712
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v6, v9, v58, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v10, v59, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v62, v60, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v55, v61, v6
	;;#ASMEND
	ds_read_b128 v[58:61], v54 offset:3968
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v5, v9, v58, v5
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v5, v10, v59, v5
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v5, v62, v60, v5
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v5, v55, v61, v5
	;;#ASMEND
	v_lshrrev_b32_e32 v9, s9, v56
	v_lshrrev_b32_e32 v55, s11, v56
	v_lshrrev_b32_e32 v10, s9, v57
	v_lshrrev_b32_e32 v56, s11, v57
	;;#ASMSTART
	v_and_or_b32 v9, v9, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v57, v55, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v55, v9, v38
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:144
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v53, v55, v59, v53
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v10, v10, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v58, v56, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v56, v10, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v53, v56, v60, v53
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v57, v57, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v53, v57, v61, v53
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v58, v58, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v53, v58, v62, v53
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:400
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v52, v55, v59, v52
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v52, v56, v60, v52
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v52, v57, v61, v52
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v52, v58, v62, v52
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:656
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v51, v55, v59, v51
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v51, v56, v60, v51
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v51, v57, v61, v51
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v51, v58, v62, v51
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:912
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v50, v55, v59, v50
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v50, v56, v60, v50
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v50, v57, v61, v50
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v50, v58, v62, v50
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:1168
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v49, v55, v59, v49
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v49, v56, v60, v49
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v49, v57, v61, v49
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v49, v58, v62, v49
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:1424
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v48, v55, v59, v48
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v48, v56, v60, v48
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v48, v57, v61, v48
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v48, v58, v62, v48
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:1680
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v47, v55, v59, v47
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v47, v56, v60, v47
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v47, v57, v61, v47
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v47, v58, v62, v47
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:1936
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v46, v55, v59, v46
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v46, v56, v60, v46
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v46, v57, v61, v46
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v46, v58, v62, v46
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:2192
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v45, v55, v59, v45
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v45, v56, v60, v45
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v45, v57, v61, v45
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v45, v58, v62, v45
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:2448
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v44, v55, v59, v44
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v44, v56, v60, v44
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v44, v57, v61, v44
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v44, v58, v62, v44
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:2704
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v43, v55, v59, v43
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v43, v56, v60, v43
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v43, v57, v61, v43
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v43, v58, v62, v43
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:2960
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v8, v55, v59, v8
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v8, v56, v60, v8
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v8, v57, v61, v8
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v8, v58, v62, v8
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:3216
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v42, v55, v59, v42
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v42, v56, v60, v42
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v42, v57, v61, v42
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v42, v58, v62, v42
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:3472
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v7, v55, v59, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v56, v60, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v57, v61, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v58, v62, v7
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:3728
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v6, v55, v59, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v56, v60, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v57, v61, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v58, v62, v6
	;;#ASMEND
	ds_read_b128 v[59:62], v54 offset:3984
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v5, v55, v59, v5
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v5, v56, v60, v5
	;;#ASMEND
	s_mov_b32 s13, 1
	;;#ASMSTART
	v_pk_fma_f16 v5, v57, v61, v5
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v5, v58, v62, v5
	;;#ASMEND
	s_cbranch_scc0 .LBB5_32
; %bb.33:                               ;   in Loop: Header=BB5_31 Depth=2
	s_lshl_b32 s9, s8, 3
	s_lshl2_add_u32 s8, s8, 0
	s_or_b32 s10, s9, 22
	s_or_b32 s11, s9, 16
	v_lshrrev_b32_e32 v9, s10, v2
	v_bfe_u32 v10, v4, s11, 4
	s_or_b32 s9, s9, 20
	s_and_b32 vcc_lo, exec_lo, s7
	v_bfe_u32 v54, v4, s9, 4
	v_lshlrev_b32_e32 v9, 4, v9
	s_mov_b32 s7, 0
	v_and_or_b32 v9, v9, 48, v10
	v_lshrrev_b32_e32 v10, s10, v3
	v_cvt_f32_ubyte0_e32 v9, v9
	v_lshlrev_b32_e32 v10, 4, v10
	v_and_or_b32 v10, v10, 48, v54
	v_mul_f32_e32 v54, v1, v9
	;;#ASMSTART
	v_fma_mix_f32 v26, v54, v53, v26 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v26, v54, v53, v26 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	v_add_nc_u32_e64 v53, 0x1000, s8
	;;#ASMSTART
	v_fma_mix_f32 v18, v54, v45, v18 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v17, v54, v44, v17 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v18, v54, v45, v18 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v17, v54, v44, v17 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[44:45], v53 offset0:34 offset1:38
	v_cvt_f32_ubyte0_e32 v9, v10
	;;#ASMSTART
	v_fma_mix_f32 v25, v54, v52, v25 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v25, v54, v52, v25 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v24, v54, v51, v24 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v23, v54, v50, v23 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	v_mul_f32_e64 v52, -v41, v9
	;;#ASMSTART
	v_fma_mix_f32 v22, v54, v49, v22 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v21, v54, v48, v21 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v20, v54, v47, v20 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v19, v54, v46, v19 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v16, v54, v43, v16 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v15, v54, v8, v15 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v13, v54, v7, v13 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v12, v54, v6, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v11, v54, v5, v11 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[55:56], v53 offset0:2 offset1:6
	;;#ASMSTART
	v_fma_mix_f32 v24, v54, v51, v24 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v23, v54, v50, v23 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[50:51], v53 offset0:10 offset1:14
	;;#ASMSTART
	v_fma_mix_f32 v22, v54, v49, v22 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v21, v54, v48, v21 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[48:49], v53 offset0:18 offset1:22
	;;#ASMSTART
	v_fma_mix_f32 v20, v54, v47, v20 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v19, v54, v46, v19 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[46:47], v53 offset0:26 offset1:30
	s_waitcnt lgkmcnt(4)
	v_fmac_f32_e32 v18, v52, v44
	;;#ASMSTART
	v_fma_mix_f32 v16, v54, v43, v16 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v15, v54, v8, v15 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[43:44], v53 offset0:42 offset1:46
	;;#ASMSTART
	v_fma_mix_f32 v13, v54, v7, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[7:8], v53 offset0:50 offset1:54
	;;#ASMSTART
	v_fma_mix_f32 v12, v54, v6, v12 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v11, v54, v5, v11 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[5:6], v53 offset0:58 offset1:62
	;;#ASMSTART
	v_fma_mix_f32 v14, v54, v42, v14 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v14, v54, v42, v14 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	s_waitcnt lgkmcnt(6)
	v_fmac_f32_e32 v26, v52, v55
	v_fmac_f32_e32 v25, v52, v56
	s_waitcnt lgkmcnt(5)
	v_fmac_f32_e32 v24, v52, v50
	v_fmac_f32_e32 v23, v52, v51
	v_fmac_f32_e32 v17, v52, v45
	s_waitcnt lgkmcnt(4)
	v_fmac_f32_e32 v22, v52, v48
	v_fmac_f32_e32 v21, v52, v49
	s_mov_b32 s8, 1
	s_waitcnt lgkmcnt(3)
	v_fmac_f32_e32 v20, v52, v46
	v_fmac_f32_e32 v19, v52, v47
	s_waitcnt lgkmcnt(2)
	v_fmac_f32_e32 v16, v52, v43
	v_fmac_f32_e32 v15, v52, v44
	s_waitcnt lgkmcnt(1)
	v_fmac_f32_e32 v14, v52, v7
	v_fmac_f32_e32 v13, v52, v8
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v12, v52, v5
	v_fmac_f32_e32 v11, v52, v6
	s_cbranch_vccz .LBB5_31
; %bb.34:                               ;   in Loop: Header=BB5_4 Depth=1
	s_add_i32 s17, s17, 1
	s_cmp_eq_u32 s17, s18
	s_cbranch_scc0 .LBB5_4
; %bb.35:
	s_clause 0x1                            ; 8-byte Folded Reload
	s_waitcnt_vscnt null, 0x0
	buffer_load_dword v1, off, s[24:27], 0
	buffer_load_dword v2, off, s[24:27], 0 offset:4
.LBB5_36:
	s_waitcnt vmcnt(0)
	v_lshlrev_b64 v[0:1], 2, v[1:2]
	s_cmp_lt_i32 s4, s16
	s_cselect_b32 s1, -1, 0
	s_and_b32 s2, s0, s1
	s_waitcnt lgkmcnt(0)
	v_add_co_u32 v0, vcc_lo, s14, v0
	v_add_co_ci_u32_e32 v1, vcc_lo, s15, v1, vcc_lo
	s_and_saveexec_b32 s1, s2
	s_cbranch_execz .LBB5_38
; %bb.37:
	s_mul_hi_i32 s7, s3, s4
	s_mul_i32 s6, s3, s4
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v26, off
.LBB5_38:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s1
	s_or_b32 s2, s4, 1
	s_cmp_lt_i32 s2, s16
	s_cselect_b32 s1, -1, 0
	s_and_b32 s5, s0, s1
	s_and_saveexec_b32 s1, s5
	s_cbranch_execz .LBB5_40
; %bb.39:
	s_mul_hi_i32 s7, s3, s2
	s_mul_i32 s6, s3, s2
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v25, off
.LBB5_40:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s1
	s_or_b32 s2, s4, 2
	s_cmp_lt_i32 s2, s16
	s_cselect_b32 s1, -1, 0
	s_and_b32 s5, s0, s1
	s_and_saveexec_b32 s1, s5
	s_cbranch_execz .LBB5_42
; %bb.41:
	s_mul_hi_i32 s7, s3, s2
	s_mul_i32 s6, s3, s2
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v24, off
.LBB5_42:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s1
	s_or_b32 s2, s4, 3
	s_cmp_lt_i32 s2, s16
	s_cselect_b32 s1, -1, 0
	s_and_b32 s5, s0, s1
	s_and_saveexec_b32 s1, s5
	s_cbranch_execz .LBB5_44
; %bb.43:
	s_mul_hi_i32 s7, s3, s2
	s_mul_i32 s6, s3, s2
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v23, off
.LBB5_44:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s1
	s_or_b32 s2, s4, 4
	s_cmp_lt_i32 s2, s16
	s_cselect_b32 s1, -1, 0
	s_and_b32 s5, s0, s1
	s_and_saveexec_b32 s1, s5
	s_cbranch_execz .LBB5_46
; %bb.45:
	s_mul_hi_i32 s7, s3, s2
	s_mul_i32 s6, s3, s2
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v22, off
.LBB5_46:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s1
	s_or_b32 s2, s4, 5
	s_cmp_lt_i32 s2, s16
	s_cselect_b32 s1, -1, 0
	s_and_b32 s5, s0, s1
	s_and_saveexec_b32 s1, s5
	s_cbranch_execz .LBB5_48
; %bb.47:
	s_mul_hi_i32 s7, s3, s2
	s_mul_i32 s6, s3, s2
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v21, off
.LBB5_48:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s1
	s_or_b32 s2, s4, 6
	s_cmp_lt_i32 s2, s16
	s_cselect_b32 s1, -1, 0
	s_and_b32 s5, s0, s1
	s_and_saveexec_b32 s1, s5
	s_cbranch_execz .LBB5_50
; %bb.49:
	s_mul_hi_i32 s7, s3, s2
	s_mul_i32 s6, s3, s2
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v20, off
.LBB5_50:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s1
	s_or_b32 s2, s4, 7
	s_cmp_lt_i32 s2, s16
	s_cselect_b32 s1, -1, 0
	s_and_b32 s5, s0, s1
	s_and_saveexec_b32 s1, s5
	s_cbranch_execz .LBB5_52
; %bb.51:
	s_mul_hi_i32 s7, s3, s2
	s_mul_i32 s6, s3, s2
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v19, off
.LBB5_52:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s1
	s_or_b32 s2, s4, 8
	s_cmp_lt_i32 s2, s16
	s_cselect_b32 s1, -1, 0
	s_and_b32 s5, s0, s1
	s_and_saveexec_b32 s1, s5
	s_cbranch_execz .LBB5_54
; %bb.53:
	s_mul_hi_i32 s7, s3, s2
	s_mul_i32 s6, s3, s2
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v18, off
.LBB5_54:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s1
	s_or_b32 s2, s4, 9
	s_cmp_lt_i32 s2, s16
	s_cselect_b32 s1, -1, 0
	s_and_b32 s5, s0, s1
	s_and_saveexec_b32 s1, s5
	s_cbranch_execz .LBB5_56
; %bb.55:
	s_mul_hi_i32 s7, s3, s2
	s_mul_i32 s6, s3, s2
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v17, off
.LBB5_56:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s1
	s_or_b32 s2, s4, 10
	s_cmp_lt_i32 s2, s16
	s_cselect_b32 s1, -1, 0
	s_and_b32 s5, s0, s1
	s_and_saveexec_b32 s1, s5
	s_cbranch_execz .LBB5_58
; %bb.57:
	s_mul_hi_i32 s7, s3, s2
	s_mul_i32 s6, s3, s2
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v16, off
.LBB5_58:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s1
	s_or_b32 s2, s4, 11
	s_cmp_lt_i32 s2, s16
	s_cselect_b32 s1, -1, 0
	s_and_b32 s5, s0, s1
	s_and_saveexec_b32 s1, s5
	s_cbranch_execz .LBB5_60
; %bb.59:
	s_mul_hi_i32 s7, s3, s2
	s_mul_i32 s6, s3, s2
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v15, off
.LBB5_60:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s1
	s_or_b32 s2, s4, 12
	s_cmp_lt_i32 s2, s16
	s_cselect_b32 s1, -1, 0
	s_and_b32 s5, s0, s1
	s_and_saveexec_b32 s1, s5
	s_cbranch_execz .LBB5_62
; %bb.61:
	s_mul_hi_i32 s7, s3, s2
	s_mul_i32 s6, s3, s2
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v14, off
.LBB5_62:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s1
	s_or_b32 s2, s4, 13
	s_cmp_lt_i32 s2, s16
	s_cselect_b32 s1, -1, 0
	s_and_b32 s5, s0, s1
	s_and_saveexec_b32 s1, s5
	s_cbranch_execz .LBB5_64
; %bb.63:
	s_mul_hi_i32 s7, s3, s2
	s_mul_i32 s6, s3, s2
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v13, off
.LBB5_64:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s1
	s_or_b32 s2, s4, 14
	s_cmp_lt_i32 s2, s16
	s_cselect_b32 s1, -1, 0
	s_and_b32 s5, s0, s1
	s_and_saveexec_b32 s1, s5
	s_cbranch_execz .LBB5_66
; %bb.65:
	s_mul_hi_i32 s7, s3, s2
	s_mul_i32 s6, s3, s2
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v12, off
.LBB5_66:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s1
	s_or_b32 s4, s4, 15
	s_cmp_lt_i32 s4, s16
	s_cselect_b32 s1, -1, 0
	s_and_b32 s0, s0, s1
	s_and_saveexec_b32 s1, s0
	s_cbranch_execz .LBB5_68
; %bb.67:
	s_mul_hi_i32 s1, s3, s4
	s_mul_i32 s0, s3, s4
	s_lshl_b64 s[0:1], s[0:1], 2
	v_add_co_u32 v0, vcc_lo, v0, s0
	v_add_co_ci_u32_e32 v1, vcc_lo, s1, v1, vcc_lo
	global_store_dword v[0:1], v11, off
.LBB5_68:
	s_endpgm
.Lfunc_end5:
	.size	_ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi0ELi16ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii, .Lfunc_end5-_ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi0ELi16ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii
	.cfi_endproc
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel _ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi0ELi16ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii
		.amdhsa_group_segment_fixed_size 0
		.amdhsa_private_segment_fixed_size 12
		.amdhsa_kernarg_size 60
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
		.amdhsa_system_sgpr_private_segment_wavefront_offset 1
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 1
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 64
		.amdhsa_next_free_sgpr 28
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
	.section	.text._ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi0ELi16ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii,"axG",@progbits,_ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi0ELi16ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii,comdat
                                        ; -- End function
	.set .L_ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi0ELi16ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.num_vgpr, 64
	.set .L_ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi0ELi16ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.num_agpr, 0
	.set .L_ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi0ELi16ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.numbered_sgpr, 28
	.set .L_ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi0ELi16ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.num_named_barrier, 0
	.set .L_ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi0ELi16ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.private_seg_size, 12
	.set .L_ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi0ELi16ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.uses_vcc, 1
	.set .L_ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi0ELi16ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.uses_flat_scratch, 0
	.set .L_ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi0ELi16ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.has_dyn_sized_stack, 0
	.set .L_ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi0ELi16ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.has_recursion, 0
	.set .L_ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi0ELi16ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 20076
; TotalNumSgprs: 30
; NumVgprs: 64
; ScratchSize: 12
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 7
; NumSGPRsForWavesPerEU: 30
; NumVGPRsForWavesPerEU: 64
; Occupancy: 16
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 1
; COMPUTE_PGM_RSRC2:USER_SGPR: 6
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
	.section	.text._ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi0ELi16ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii,"axG",@progbits,_ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi0ELi16ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii,comdat
	.globl	_ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi0ELi16ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii ; -- Begin function _ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi0ELi16ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii
	.p2align	8
	.type	_ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi0ELi16ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii,@function
_ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi0ELi16ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii: ; @_ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi0ELi16ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii
	.cfi_startproc
; %bb.0:
	.cfi_escape 0x0f, 0x04, 0x30, 0x36, 0xe9, 0x02 ; CFA is 0 in private_wave aspace
	.cfi_undefined 16
	s_clause 0x1
	s_load_dword s20, s[4:5], 0x20
	s_load_dwordx4 s[16:19], s[4:5], 0x28
	s_mov_b64 s[24:25], s[0:1]
	v_and_b32_e32 v1, 31, v0
	v_and_b32_e32 v2, 0x60, v0
	s_mov_b64 s[26:27], s[2:3]
	s_add_u32 s24, s24, s8
	s_addc_u32 s25, s25, 0
	s_lshl_b32 s0, s6, 7
	s_load_dword s3, s[4:5], 0x38
	v_or3_b32 v1, s0, v2, v1
	s_waitcnt lgkmcnt(0)
	v_cmp_gt_i32_e64 s0, s20, v1
	s_add_i32 s1, s20, -1
	s_cmp_lt_i32 s17, s18
	v_cndmask_b32_e64 v1, s1, v1, s0
	s_mov_b32 s1, -1
	v_ashrrev_i32_e32 v2, 31, v1
	s_cbranch_scc1 .LBB6_2
; %bb.1:
	s_mov_b32 s1, 0
.LBB6_2:
	s_load_dwordx8 s[8:15], s[4:5], 0x0
	s_lshl_b32 s4, s7, 4
	v_mov_b32_e32 v26, 0
	s_and_b32 s1, s1, exec_lo
	v_mov_b32_e32 v25, 0
	v_mov_b32_e32 v24, 0
	v_mov_b32_e32 v23, 0
	v_mov_b32_e32 v22, 0
	v_mov_b32_e32 v21, 0
	v_mov_b32_e32 v20, 0
	v_mov_b32_e32 v19, 0
	v_mov_b32_e32 v18, 0
	v_mov_b32_e32 v17, 0
	v_mov_b32_e32 v16, 0
	v_mov_b32_e32 v15, 0
	v_mov_b32_e32 v14, 0
	v_mov_b32_e32 v13, 0
	v_mov_b32_e32 v12, 0
	v_mov_b32_e32 v11, 0
	s_cselect_b32 s1, 1, 0
	s_cmp_lg_u32 s1, 1
	s_cbranch_scc1 .LBB6_36
; %bb.3:
	buffer_store_dword v1, off, s[24:27], 0 ; 4-byte Folded Spill
	buffer_store_dword v2, off, s[24:27], 0 offset:4 ; 4-byte Folded Spill
	v_and_b32_e32 v3, 3, v0
	v_and_b32_e32 v4, 15, v0
	v_mbcnt_lo_u32_b32 v39, -1, 0
	v_cmp_gt_u32_e64 s1, 0x100, v0
	v_mov_b32_e32 v11, 0
	v_cmp_eq_u32_e64 s2, 0, v3
	v_lshlrev_b32_e32 v3, 5, v4
	v_lshl_add_u32 v10, v4, 4, 0
	v_add_nc_u32_e32 v35, 0, v4
	v_mov_b32_e32 v36, 0xf000f
	v_mov_b32_e32 v37, 0x64006400
	s_waitcnt lgkmcnt(0)
	v_add_co_u32 v63, s5, s12, v3
	v_add_co_ci_u32_e64 v9, s5, s13, 0, s5
	v_mov_b32_e32 v38, 0xe400e400
	v_bfi_b32 v40, v39, 0, 32
	v_mov_b32_e32 v12, 0
	v_mov_b32_e32 v13, 0
	v_mov_b32_e32 v14, 0
	v_mov_b32_e32 v15, 0
	v_mov_b32_e32 v16, 0
	v_mov_b32_e32 v17, 0
	v_mov_b32_e32 v18, 0
	v_mov_b32_e32 v19, 0
	v_mov_b32_e32 v20, 0
	v_mov_b32_e32 v21, 0
	v_mov_b32_e32 v22, 0
	v_mov_b32_e32 v23, 0
	v_mov_b32_e32 v24, 0
	v_mov_b32_e32 v25, 0
	v_mov_b32_e32 v26, 0
	s_mov_b32 s5, s19
	v_lshlrev_b64 v[1:2], 4, v[1:2]
	v_add_co_u32 v27, vcc_lo, s10, v1
	v_add_co_ci_u32_e32 v28, vcc_lo, s11, v2, vcc_lo
	v_add_co_u32 v29, vcc_lo, s8, v1
	v_add_co_ci_u32_e32 v30, vcc_lo, s9, v2, vcc_lo
.LBB6_4:                                ; =>This Loop Header: Depth=1
                                        ;     Child Loop BB6_7 Depth 2
                                        ;     Child Loop BB6_12 Depth 2
                                        ;       Child Loop BB6_13 Depth 3
                                        ;     Child Loop BB6_16 Depth 2
                                        ;       Child Loop BB6_17 Depth 3
                                        ;     Child Loop BB6_22 Depth 2
                                        ;     Child Loop BB6_27 Depth 2
                                        ;       Child Loop BB6_28 Depth 3
                                        ;     Child Loop BB6_31 Depth 2
                                        ;       Child Loop BB6_32 Depth 3
	s_mul_hi_i32 s7, s17, s20
	s_mul_i32 s6, s17, s20
	v_xor_b32_e32 v42, 2, v39
	s_lshl_b64 s[6:7], s[6:7], 4
	v_add_co_u32 v1, vcc_lo, v27, s6
	v_add_co_ci_u32_e32 v2, vcc_lo, s7, v28, vcc_lo
	s_waitcnt_vscnt null, 0x0
	global_load_dwordx4 v[1:4], v[1:2], off
	s_waitcnt vmcnt(0)
	s_waitcnt_vscnt null, 0x0
	s_barrier
	buffer_gl0_inv
	s_and_saveexec_b32 s6, s1
	s_cbranch_execz .LBB6_11
; %bb.5:                                ;   in Loop: Header=BB6_4 Depth=1
	v_xor_b32_e32 v5, 1, v39
	s_lshl_b32 s8, s17, 8
	v_mov_b32_e32 v46, v0
	s_ashr_i32 s9, s8, 31
	s_mov_b32 s7, 0
	v_cmp_lt_u32_e32 vcc_lo, v5, v40
	s_lshl_b64 s[8:9], s[8:9], 2
	v_cndmask_b32_e32 v5, v39, v5, vcc_lo
	v_cmp_lt_u32_e32 vcc_lo, v42, v40
	v_lshlrev_b32_e32 v44, 2, v5
	v_cndmask_b32_e32 v6, v39, v42, vcc_lo
	v_add_co_u32 v41, vcc_lo, v63, s8
	v_add_co_ci_u32_e32 v43, vcc_lo, s9, v9, vcc_lo
	v_lshlrev_b32_e32 v45, 2, v6
	s_branch .LBB6_7
.LBB6_6:                                ;   in Loop: Header=BB6_7 Depth=2
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s8
	v_add_nc_u32_e32 v5, 0x80, v46
	v_cmp_lt_u32_e32 vcc_lo, 0x7f, v46
	v_mov_b32_e32 v46, v5
	s_or_b32 s7, vcc_lo, s7
	s_andn2_b32 exec_lo, exec_lo, s7
	s_cbranch_execz .LBB6_11
.LBB6_7:                                ;   Parent Loop BB6_4 Depth=1
                                        ; =>  This Inner Loop Header: Depth=2
	v_lshrrev_b32_e32 v47, 4, v46
	v_mov_b32_e32 v5, 0
	v_mov_b32_e32 v48, 0
	v_mov_b32_e32 v6, 0
	v_mov_b32_e32 v7, 0
	s_waitcnt lgkmcnt(1)
	v_add_nc_u32_e32 v49, s4, v47
	v_mov_b32_e32 v8, 0
	v_cmp_gt_i32_e32 vcc_lo, s16, v49
	s_and_saveexec_b32 s8, vcc_lo
	s_cbranch_execz .LBB6_9
; %bb.8:                                ;   in Loop: Header=BB6_7 Depth=2
	v_mad_i64_i32 v[5:6], s9, v49, s5, 0
	v_lshlrev_b64 v[5:6], 2, v[5:6]
	v_add_co_u32 v31, vcc_lo, v41, v5
	v_add_co_ci_u32_e32 v32, vcc_lo, v43, v6, vcc_lo
	s_clause 0x1
	s_waitcnt_vscnt null, 0x0
	global_load_dwordx4 v[5:8], v[31:32], off
	global_load_dwordx4 v[48:51], v[31:32], off offset:16
	s_waitcnt vmcnt(1)
	v_cvt_f16_f32_e32 v31, v5
	v_cvt_f16_f32_e32 v32, v7
	s_waitcnt vmcnt(0)
	v_cvt_f16_f32_e32 v33, v48
	v_cvt_f16_f32_e32 v52, v6
	v_add_f32_e32 v5, v5, v6
	v_add_f32_e32 v6, v7, v8
	v_add_f32_e32 v7, v48, v49
	v_add_f32_e32 v48, v50, v51
	v_cvt_f16_f32_e32 v34, v50
	v_cvt_f16_f32_e32 v8, v8
	v_cvt_f16_f32_e32 v49, v49
	v_cvt_f16_f32_e32 v50, v51
	v_add_f32_e32 v51, v5, v6
	v_add_f32_e32 v48, v7, v48
	v_pack_b32_f16 v5, v31, v32
	v_pack_b32_f16 v6, v33, v34
	v_pack_b32_f16 v7, v52, v8
	v_pack_b32_f16 v8, v49, v50
	v_add_f32_e32 v48, v51, v48
.LBB6_9:                                ;   in Loop: Header=BB6_7 Depth=2
	s_or_b32 exec_lo, exec_lo, s8
	s_waitcnt_vscnt null, 0x0
	ds_bpermute_b32 v31, v44, v48
	s_waitcnt lgkmcnt(0)
	v_add_f32_e32 v48, v48, v31
	v_lshl_add_u32 v31, v47, 8, v10
	ds_bpermute_b32 v49, v45, v48
	ds_write_b128 v31, v[5:8]
	s_and_saveexec_b32 s8, s2
	s_cbranch_execz .LBB6_6
; %bb.10:                               ;   in Loop: Header=BB6_7 Depth=2
	v_and_b32_e32 v5, 0x7ffffff0, v46
	s_waitcnt lgkmcnt(1)
	v_add_f32_e32 v6, v48, v49
	v_add_nc_u32_e32 v5, v35, v5
	ds_write_b32 v5, v6 offset:4096
	s_branch .LBB6_6
.LBB6_11:                               ;   in Loop: Header=BB6_4 Depth=1
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s6
	v_cvt_f32_f16_sdwa v41, v1 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:WORD_1
	v_cvt_f32_f16_e32 v1, v1
	s_lshl_b32 s6, s17, 3
	s_mov_b32 s8, 0
	s_mov_b32 s7, -1
	s_waitcnt lgkmcnt(0)
	s_barrier
	s_waitcnt_vscnt null, 0x0
	buffer_gl0_inv
.LBB6_12:                               ;   Parent Loop BB6_4 Depth=1
                                        ; =>  This Loop Header: Depth=2
                                        ;       Child Loop BB6_13 Depth 3
	v_mov_b32_e32 v45, 0
	v_mov_b32_e32 v48, 0
	v_mov_b32_e32 v49, 0
	v_mov_b32_e32 v50, 0
	v_mov_b32_e32 v51, 0
	v_mov_b32_e32 v52, 0
	v_mov_b32_e32 v53, 0
	v_mov_b32_e32 v54, 0
	v_mov_b32_e32 v55, 0
	v_mov_b32_e32 v56, 0
	v_mov_b32_e32 v57, 0
	v_mov_b32_e32 v58, 0
	v_mov_b32_e32 v47, 0
	v_mov_b32_e32 v46, 0
	v_mov_b32_e32 v44, 0
	v_mov_b32_e32 v43, 0
	s_lshl_b32 s9, s8, 2
	s_lshl_b32 s11, s8, 5
	s_xor_b32 s7, s7, -1
	s_or_b32 s10, s9, 8
	s_lshl_b32 s11, s11, 1
	s_mov_b32 s12, -1
	s_mov_b32 s13, 0
.LBB6_13:                               ;   Parent Loop BB6_4 Depth=1
                                        ;     Parent Loop BB6_12 Depth=2
                                        ; =>    This Inner Loop Header: Depth=3
	s_or_b32 s19, s13, s6
	s_lshl_b32 s13, s13, 5
	s_mul_hi_i32 s23, s19, s20
	s_mul_i32 s22, s19, s20
	s_or_b32 s13, s13, s11
	s_lshl_b64 s[22:23], s[22:23], 4
	v_add_co_u32 v5, vcc_lo, v29, s22
	v_add_co_ci_u32_e32 v6, vcc_lo, s23, v30, vcc_lo
	s_and_b32 vcc_lo, exec_lo, s12
	s_mov_b32 s12, 0
	s_waitcnt_vscnt null, 0x0
	global_load_dwordx4 v[5:8], v[5:6], off
	s_waitcnt vmcnt(0)
	v_lshrrev_b32_e32 v31, s9, v5
	v_lshrrev_b32_e32 v5, s10, v5
	;;#ASMSTART
	v_and_or_b32 v5, v5, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v59, v5, v38
	;;#ASMEND
	v_mov_b32_e32 v5, s13
	v_lshrrev_b32_e32 v32, s9, v6
	;;#ASMSTART
	v_and_or_b32 v31, v31, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v32, v32, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v61, v31, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v60, v32, v38
	;;#ASMEND
	ds_read_b128 v[31:34], v5
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v58, v61, v31, v58 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v58, v61, v31, v58 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v58, v60, v32, v58 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v58, v60, v32, v58 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	v_lshrrev_b32_e32 v6, s10, v6
	;;#ASMSTART
	v_fma_mix_f32 v58, v59, v33, v58 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v6, v6, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v58, v59, v33, v58 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v6, v6, v38
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v58, v6, v34, v58 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v58, v6, v34, v58 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:256
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v57, v61, v31, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v61, v31, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v60, v32, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v60, v32, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v59, v33, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v59, v33, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v6, v34, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v6, v34, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:512
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v56, v61, v31, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v61, v31, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v60, v32, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v60, v32, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v59, v33, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v59, v33, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v6, v34, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v6, v34, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:768
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v55, v61, v31, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v61, v31, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v60, v32, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v60, v32, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v59, v33, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v59, v33, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v6, v34, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v6, v34, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:1024
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v54, v61, v31, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v61, v31, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v60, v32, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v60, v32, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v59, v33, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v59, v33, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v6, v34, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v6, v34, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:1280
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v53, v61, v31, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v61, v31, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v60, v32, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v60, v32, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v59, v33, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v59, v33, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v6, v34, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v6, v34, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:1536
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v52, v61, v31, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v61, v31, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v60, v32, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v60, v32, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v59, v33, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v59, v33, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v6, v34, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v6, v34, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:1792
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v51, v61, v31, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v61, v31, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v60, v32, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v60, v32, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v59, v33, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v59, v33, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v6, v34, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v6, v34, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:2048
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v50, v61, v31, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v61, v31, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v60, v32, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v60, v32, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v59, v33, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v59, v33, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v6, v34, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v6, v34, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:2304
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v49, v61, v31, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v61, v31, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v60, v32, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v60, v32, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v59, v33, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v59, v33, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v6, v34, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v6, v34, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:2560
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v48, v61, v31, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v61, v31, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v60, v32, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v60, v32, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v59, v33, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v59, v33, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v6, v34, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v6, v34, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:2816
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v45, v61, v31, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v61, v31, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v60, v32, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v60, v32, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v59, v33, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v59, v33, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v6, v34, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v6, v34, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:3072
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v47, v61, v31, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v61, v31, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v60, v32, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v60, v32, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v59, v33, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v59, v33, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v6, v34, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v6, v34, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:3328
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v46, v61, v31, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v61, v31, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v60, v32, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v60, v32, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v59, v33, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v59, v33, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v6, v34, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v6, v34, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:3584
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v44, v61, v31, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v61, v31, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v60, v32, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v60, v32, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v59, v33, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v59, v33, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v6, v34, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v6, v34, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:3840
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v43, v61, v31, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v61, v31, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v60, v32, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v60, v32, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v59, v33, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v59, v33, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v6, v34, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	v_lshrrev_b32_e32 v31, s9, v8
	;;#ASMSTART
	v_fma_mix_f32 v43, v6, v34, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	v_lshrrev_b32_e32 v6, s9, v7
	;;#ASMSTART
	v_and_or_b32 v31, v31, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v6, v6, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v62, v6, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v61, v31, v38
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:16
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v58, v62, v31, v58 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v58, v62, v31, v58 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v58, v61, v32, v58 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	v_lshrrev_b32_e32 v7, s10, v7
	;;#ASMSTART
	v_fma_mix_f32 v58, v61, v32, v58 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v7, v7, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v60, v7, v38
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v58, v60, v33, v58 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	v_lshrrev_b32_e32 v8, s10, v8
	;;#ASMSTART
	v_fma_mix_f32 v58, v60, v33, v58 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v8, v8, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v59, v8, v38
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v58, v59, v34, v58 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v58, v59, v34, v58 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:272
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v57, v62, v31, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v62, v31, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v61, v32, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v61, v32, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v60, v33, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v60, v33, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v59, v34, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v59, v34, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:528
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v56, v62, v31, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v62, v31, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v61, v32, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v61, v32, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v60, v33, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v60, v33, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v59, v34, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v59, v34, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:784
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v55, v62, v31, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v62, v31, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v61, v32, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v61, v32, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v60, v33, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v60, v33, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v59, v34, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v59, v34, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:1040
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v54, v62, v31, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v62, v31, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v61, v32, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v61, v32, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v60, v33, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v60, v33, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v59, v34, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v59, v34, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:1296
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v53, v62, v31, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v62, v31, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v61, v32, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v61, v32, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v60, v33, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v60, v33, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v59, v34, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v59, v34, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:1552
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v52, v62, v31, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v62, v31, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v61, v32, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v61, v32, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v60, v33, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v60, v33, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v59, v34, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v59, v34, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:1808
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v51, v62, v31, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v62, v31, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v61, v32, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v61, v32, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v60, v33, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v60, v33, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v59, v34, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v59, v34, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:2064
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v50, v62, v31, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v62, v31, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v61, v32, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v61, v32, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v60, v33, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v60, v33, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v59, v34, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v59, v34, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:2320
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v49, v62, v31, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v62, v31, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v61, v32, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v61, v32, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v60, v33, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v60, v33, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v59, v34, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v59, v34, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:2576
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v48, v62, v31, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v62, v31, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v61, v32, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v61, v32, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v60, v33, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v60, v33, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v59, v34, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v59, v34, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:2832
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v45, v62, v31, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v62, v31, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v61, v32, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v61, v32, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v60, v33, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v60, v33, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v59, v34, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v59, v34, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:3088
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v47, v62, v31, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v62, v31, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v61, v32, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v61, v32, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v60, v33, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v60, v33, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v59, v34, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v59, v34, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:3344
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v46, v62, v31, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v62, v31, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v61, v32, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v61, v32, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v60, v33, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v60, v33, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v59, v34, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v59, v34, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:3600
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v44, v62, v31, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[5:8], v5 offset:3856
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v43, v62, v5, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v62, v31, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v62, v5, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v61, v32, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v61, v6, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v61, v32, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v61, v6, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v60, v33, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v60, v7, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v60, v33, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v60, v7, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	s_mov_b32 s13, 1
	;;#ASMSTART
	v_fma_mix_f32 v44, v59, v34, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v59, v8, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v59, v34, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v59, v8, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	s_cbranch_vccnz .LBB6_13
; %bb.14:                               ;   in Loop: Header=BB6_12 Depth=2
	s_lshl_b32 s9, s8, 3
	s_lshl2_add_u32 s8, s8, 0
	v_bfe_u32 v5, v2, s9, 6
	v_add_nc_u32_e64 v7, 0x1000, s8
	v_bfe_u32 v6, v3, s9, 6
	s_and_b32 s7, s7, exec_lo
	s_cselect_b32 s7, 1, 0
	v_cvt_f32_ubyte0_e32 v5, v5
	ds_read2_b32 v[31:32], v7 offset1:4
	v_cvt_f32_ubyte0_e32 v6, v6
	s_mov_b32 s8, 1
	s_cmp_lg_u32 s7, 1
	v_mul_f32_e32 v5, v1, v5
	s_mov_b32 s7, 0
	v_mul_f32_e64 v6, -v41, v6
	v_fmac_f32_e32 v26, v5, v58
	v_fmac_f32_e32 v25, v5, v57
	v_fmac_f32_e32 v24, v5, v56
	v_fmac_f32_e32 v23, v5, v55
	v_fmac_f32_e32 v22, v5, v54
	v_fmac_f32_e32 v21, v5, v53
	v_fmac_f32_e32 v20, v5, v52
	v_fmac_f32_e32 v19, v5, v51
	v_fmac_f32_e32 v18, v5, v50
	v_fmac_f32_e32 v17, v5, v49
	v_fmac_f32_e32 v16, v5, v48
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v26, v6, v31
	v_fmac_f32_e32 v25, v6, v32
	ds_read2_b32 v[31:32], v7 offset0:8 offset1:12
	v_fmac_f32_e32 v15, v5, v45
	v_fmac_f32_e32 v14, v5, v47
	v_fmac_f32_e32 v13, v5, v46
	v_fmac_f32_e32 v12, v5, v44
	v_fmac_f32_e32 v11, v5, v43
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v24, v6, v31
	v_fmac_f32_e32 v23, v6, v32
	ds_read2_b32 v[31:32], v7 offset0:16 offset1:20
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v22, v6, v31
	v_fmac_f32_e32 v21, v6, v32
	ds_read2_b32 v[31:32], v7 offset0:24 offset1:28
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v20, v6, v31
	v_fmac_f32_e32 v19, v6, v32
	ds_read2_b32 v[31:32], v7 offset0:32 offset1:36
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v18, v6, v31
	v_fmac_f32_e32 v17, v6, v32
	ds_read2_b32 v[31:32], v7 offset0:40 offset1:44
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v16, v6, v31
	v_fmac_f32_e32 v15, v6, v32
	ds_read2_b32 v[31:32], v7 offset0:48 offset1:52
	ds_read2_b32 v[7:8], v7 offset0:56 offset1:60
	s_waitcnt lgkmcnt(1)
	v_fmac_f32_e32 v14, v6, v31
	v_fmac_f32_e32 v13, v6, v32
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v12, v6, v7
	v_fmac_f32_e32 v11, v6, v8
	s_cbranch_scc1 .LBB6_12
; %bb.15:                               ;   in Loop: Header=BB6_4 Depth=1
	s_or_b32 s7, s6, 2
	s_mov_b32 s9, 0
	s_mov_b32 s8, -1
.LBB6_16:                               ;   Parent Loop BB6_4 Depth=1
                                        ; =>  This Loop Header: Depth=2
                                        ;       Child Loop BB6_17 Depth 3
	v_mov_b32_e32 v46, 0
	v_mov_b32_e32 v48, 0
	v_mov_b32_e32 v49, 0
	v_mov_b32_e32 v50, 0
	v_mov_b32_e32 v51, 0
	v_mov_b32_e32 v52, 0
	v_mov_b32_e32 v53, 0
	v_mov_b32_e32 v54, 0
	v_mov_b32_e32 v55, 0
	v_mov_b32_e32 v56, 0
	v_mov_b32_e32 v57, 0
	v_mov_b32_e32 v58, 0
	v_mov_b32_e32 v47, 0
	v_mov_b32_e32 v45, 0
	v_mov_b32_e32 v44, 0
	v_mov_b32_e32 v43, 0
	s_lshl_b32 s10, s9, 2
	s_xor_b32 s8, s8, -1
	s_lshl_b32 s11, s9, 5
	s_or_b32 s12, s10, 8
	s_mov_b32 s21, -1
	s_mov_b32 s19, 0
.LBB6_17:                               ;   Parent Loop BB6_4 Depth=1
                                        ;     Parent Loop BB6_16 Depth=2
                                        ; =>    This Inner Loop Header: Depth=3
	s_and_b32 s13, s21, exec_lo
	s_cselect_b32 s13, 1, 0
	s_or_b32 s21, s19, s7
	s_lshl4_add_u32 s19, s19, s11
	s_mul_hi_i32 s23, s21, s20
	s_mul_i32 s22, s21, s20
	s_lshl1_add_u32 s19, s19, 0
	s_lshl_b64 s[22:23], s[22:23], 4
	s_mov_b32 s21, 0
	v_add_co_u32 v5, vcc_lo, v29, s22
	v_add_co_ci_u32_e32 v6, vcc_lo, s23, v30, vcc_lo
	s_cmp_lg_u32 s13, 1
	s_waitcnt_vscnt null, 0x0
	global_load_dwordx4 v[5:8], v[5:6], off
	s_waitcnt vmcnt(0)
	v_lshrrev_b32_e32 v31, s10, v5
	v_lshrrev_b32_e32 v5, s12, v5
	;;#ASMSTART
	v_and_or_b32 v5, v5, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v59, v5, v38
	;;#ASMEND
	v_mov_b32_e32 v5, s19
	v_lshrrev_b32_e32 v32, s10, v6
	;;#ASMSTART
	v_and_or_b32 v31, v31, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v32, v32, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v61, v31, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v60, v32, v38
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:128
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v58, v61, v31, v58 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v58, v61, v31, v58 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v58, v60, v32, v58 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v58, v60, v32, v58 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	v_lshrrev_b32_e32 v6, s12, v6
	;;#ASMSTART
	v_fma_mix_f32 v58, v59, v33, v58 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v6, v6, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v58, v59, v33, v58 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v6, v6, v38
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v58, v6, v34, v58 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v58, v6, v34, v58 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:384
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v57, v61, v31, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v61, v31, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v60, v32, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v60, v32, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v59, v33, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v59, v33, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v6, v34, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v6, v34, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:640
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v56, v61, v31, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v61, v31, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v60, v32, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v60, v32, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v59, v33, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v59, v33, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v6, v34, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v6, v34, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:896
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v55, v61, v31, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v61, v31, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v60, v32, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v60, v32, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v59, v33, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v59, v33, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v6, v34, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v6, v34, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:1152
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v54, v61, v31, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v61, v31, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v60, v32, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v60, v32, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v59, v33, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v59, v33, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v6, v34, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v6, v34, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:1408
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v53, v61, v31, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v61, v31, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v60, v32, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v60, v32, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v59, v33, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v59, v33, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v6, v34, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v6, v34, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:1664
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v52, v61, v31, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v61, v31, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v60, v32, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v60, v32, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v59, v33, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v59, v33, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v6, v34, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v6, v34, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:1920
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v51, v61, v31, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v61, v31, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v60, v32, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v60, v32, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v59, v33, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v59, v33, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v6, v34, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v6, v34, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:2176
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v50, v61, v31, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v61, v31, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v60, v32, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v60, v32, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v59, v33, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v59, v33, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v6, v34, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v6, v34, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:2432
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v49, v61, v31, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v61, v31, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v60, v32, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v60, v32, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v59, v33, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v59, v33, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v6, v34, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v6, v34, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:2688
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v48, v61, v31, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v61, v31, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v60, v32, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v60, v32, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v59, v33, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v59, v33, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v6, v34, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v6, v34, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:2944
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v46, v61, v31, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v61, v31, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v60, v32, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v60, v32, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v59, v33, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v59, v33, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v6, v34, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v6, v34, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:3200
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v47, v61, v31, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v61, v31, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v60, v32, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v60, v32, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v59, v33, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v59, v33, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v6, v34, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v6, v34, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:3456
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v45, v61, v31, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v61, v31, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v60, v32, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v60, v32, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v59, v33, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v59, v33, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v6, v34, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v6, v34, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:3712
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v44, v61, v31, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v61, v31, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v60, v32, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v60, v32, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v59, v33, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v59, v33, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v6, v34, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v6, v34, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:3968
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v43, v61, v31, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v61, v31, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v60, v32, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v60, v32, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v59, v33, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v59, v33, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v6, v34, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	v_lshrrev_b32_e32 v31, s10, v8
	;;#ASMSTART
	v_fma_mix_f32 v43, v6, v34, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	v_lshrrev_b32_e32 v6, s10, v7
	;;#ASMSTART
	v_and_or_b32 v31, v31, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v6, v6, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v62, v6, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v61, v31, v38
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:144
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v58, v62, v31, v58 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v58, v62, v31, v58 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v58, v61, v32, v58 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	v_lshrrev_b32_e32 v7, s12, v7
	;;#ASMSTART
	v_fma_mix_f32 v58, v61, v32, v58 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v7, v7, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v60, v7, v38
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v58, v60, v33, v58 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	v_lshrrev_b32_e32 v8, s12, v8
	;;#ASMSTART
	v_fma_mix_f32 v58, v60, v33, v58 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v8, v8, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v59, v8, v38
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v58, v59, v34, v58 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v58, v59, v34, v58 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:400
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v57, v62, v31, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v62, v31, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v61, v32, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v61, v32, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v60, v33, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v60, v33, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v59, v34, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v59, v34, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:656
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v56, v62, v31, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v62, v31, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v61, v32, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v61, v32, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v60, v33, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v60, v33, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v59, v34, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v59, v34, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:912
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v55, v62, v31, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v62, v31, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v61, v32, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v61, v32, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v60, v33, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v60, v33, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v59, v34, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v59, v34, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:1168
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v54, v62, v31, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v62, v31, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v61, v32, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v61, v32, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v60, v33, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v60, v33, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v59, v34, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v59, v34, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:1424
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v53, v62, v31, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v62, v31, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v61, v32, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v61, v32, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v60, v33, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v60, v33, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v59, v34, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v59, v34, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:1680
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v52, v62, v31, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v62, v31, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v61, v32, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v61, v32, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v60, v33, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v60, v33, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v59, v34, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v59, v34, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:1936
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v51, v62, v31, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v62, v31, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v61, v32, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v61, v32, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v60, v33, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v60, v33, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v59, v34, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v59, v34, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:2192
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v50, v62, v31, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v62, v31, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v61, v32, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v61, v32, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v60, v33, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v60, v33, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v59, v34, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v59, v34, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:2448
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v49, v62, v31, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v62, v31, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v61, v32, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v61, v32, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v60, v33, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v60, v33, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v59, v34, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v59, v34, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:2704
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v48, v62, v31, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v62, v31, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v61, v32, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v61, v32, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v60, v33, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v60, v33, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v59, v34, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v59, v34, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:2960
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v46, v62, v31, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v62, v31, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v61, v32, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v61, v32, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v60, v33, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v60, v33, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v59, v34, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v59, v34, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:3216
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v47, v62, v31, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v62, v31, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v61, v32, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v61, v32, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v60, v33, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v60, v33, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v59, v34, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v59, v34, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:3472
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v45, v62, v31, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v62, v31, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v61, v32, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v61, v32, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v60, v33, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v60, v33, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v59, v34, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v59, v34, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:3728
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v44, v62, v31, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[5:8], v5 offset:3984
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v43, v62, v5, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v62, v31, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v62, v5, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v61, v32, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v61, v6, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v61, v32, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v61, v6, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v60, v33, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v60, v7, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v60, v33, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v60, v7, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	s_mov_b32 s19, 1
	;;#ASMSTART
	v_fma_mix_f32 v44, v59, v34, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v59, v8, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v59, v34, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v59, v8, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	s_cbranch_scc0 .LBB6_17
; %bb.18:                               ;   in Loop: Header=BB6_16 Depth=2
	s_lshl_b32 s10, s9, 3
	s_lshl2_add_u32 s9, s9, 0
	s_or_b32 s10, s10, 16
	v_add_nc_u32_e64 v7, 0x1000, s9
	v_bfe_u32 v5, v2, s10, 6
	v_bfe_u32 v6, v3, s10, 6
	s_mov_b32 s9, 1
	s_and_b32 vcc_lo, exec_lo, s8
	ds_read2_b32 v[31:32], v7 offset0:2 offset1:6
	v_cvt_f32_ubyte0_e32 v5, v5
	v_cvt_f32_ubyte0_e32 v6, v6
	s_mov_b32 s8, 0
	v_mul_f32_e32 v5, v1, v5
	v_mul_f32_e64 v6, -v41, v6
	v_fmac_f32_e32 v26, v5, v58
	v_fmac_f32_e32 v25, v5, v57
	v_fmac_f32_e32 v24, v5, v56
	v_fmac_f32_e32 v23, v5, v55
	v_fmac_f32_e32 v22, v5, v54
	v_fmac_f32_e32 v21, v5, v53
	v_fmac_f32_e32 v20, v5, v52
	v_fmac_f32_e32 v19, v5, v51
	v_fmac_f32_e32 v18, v5, v50
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v26, v6, v31
	v_fmac_f32_e32 v25, v6, v32
	ds_read2_b32 v[31:32], v7 offset0:10 offset1:14
	v_fmac_f32_e32 v17, v5, v49
	v_fmac_f32_e32 v16, v5, v48
	v_fmac_f32_e32 v15, v5, v46
	v_fmac_f32_e32 v14, v5, v47
	v_fmac_f32_e32 v13, v5, v45
	v_fmac_f32_e32 v12, v5, v44
	v_fmac_f32_e32 v11, v5, v43
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v24, v6, v31
	v_fmac_f32_e32 v23, v6, v32
	ds_read2_b32 v[31:32], v7 offset0:18 offset1:22
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v22, v6, v31
	v_fmac_f32_e32 v21, v6, v32
	ds_read2_b32 v[31:32], v7 offset0:26 offset1:30
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v20, v6, v31
	v_fmac_f32_e32 v19, v6, v32
	ds_read2_b32 v[31:32], v7 offset0:34 offset1:38
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v18, v6, v31
	v_fmac_f32_e32 v17, v6, v32
	ds_read2_b32 v[31:32], v7 offset0:42 offset1:46
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v16, v6, v31
	v_fmac_f32_e32 v15, v6, v32
	ds_read2_b32 v[31:32], v7 offset0:50 offset1:54
	ds_read2_b32 v[7:8], v7 offset0:58 offset1:62
	s_waitcnt lgkmcnt(1)
	v_fmac_f32_e32 v14, v6, v31
	v_fmac_f32_e32 v13, v6, v32
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v12, v6, v7
	v_fmac_f32_e32 v11, v6, v8
	s_cbranch_vccz .LBB6_16
; %bb.19:                               ;   in Loop: Header=BB6_4 Depth=1
	s_barrier
	s_waitcnt_vscnt null, 0x0
	buffer_gl0_inv
	s_and_saveexec_b32 s7, s1
	s_cbranch_execz .LBB6_26
; %bb.20:                               ;   in Loop: Header=BB6_4 Depth=1
	v_xor_b32_e32 v5, 1, v39
	s_lshl_b32 s8, s17, 8
	v_mov_b32_e32 v46, v0
	s_ashr_i32 s9, s8, 31
	s_lshl_b64 s[8:9], s[8:9], 2
	v_cmp_lt_u32_e32 vcc_lo, v5, v40
	v_cndmask_b32_e32 v5, v39, v5, vcc_lo
	v_cmp_lt_u32_e32 vcc_lo, v42, v40
	v_lshlrev_b32_e32 v44, 2, v5
	v_cndmask_b32_e32 v6, v39, v42, vcc_lo
	v_add_co_u32 v42, vcc_lo, v63, s8
	v_add_co_ci_u32_e32 v43, vcc_lo, s9, v9, vcc_lo
	v_lshlrev_b32_e32 v45, 2, v6
	s_mov_b32 s8, 0
	s_branch .LBB6_22
.LBB6_21:                               ;   in Loop: Header=BB6_22 Depth=2
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s9
	v_add_nc_u32_e32 v5, 0x80, v46
	v_cmp_lt_u32_e32 vcc_lo, 0x7f, v46
	v_mov_b32_e32 v46, v5
	s_or_b32 s8, vcc_lo, s8
	s_andn2_b32 exec_lo, exec_lo, s8
	s_cbranch_execz .LBB6_26
.LBB6_22:                               ;   Parent Loop BB6_4 Depth=1
                                        ; =>  This Inner Loop Header: Depth=2
	v_lshrrev_b32_e32 v47, 4, v46
	v_mov_b32_e32 v5, 0
	v_mov_b32_e32 v48, 0
	v_mov_b32_e32 v6, 0
	v_mov_b32_e32 v7, 0
	s_waitcnt lgkmcnt(1)
	v_add_nc_u32_e32 v49, s4, v47
	v_mov_b32_e32 v8, 0
	v_cmp_gt_i32_e32 vcc_lo, s16, v49
	s_and_saveexec_b32 s9, vcc_lo
	s_cbranch_execz .LBB6_24
; %bb.23:                               ;   in Loop: Header=BB6_22 Depth=2
	v_mad_i64_i32 v[5:6], s10, v49, s5, 0
	v_lshlrev_b64 v[5:6], 2, v[5:6]
	v_add_co_u32 v31, vcc_lo, v42, v5
	v_add_co_ci_u32_e32 v32, vcc_lo, v43, v6, vcc_lo
	s_clause 0x1
	s_waitcnt_vscnt null, 0x0
	global_load_dwordx4 v[5:8], v[31:32], off offset:512
	global_load_dwordx4 v[31:34], v[31:32], off offset:528
	s_waitcnt vmcnt(1)
	v_cvt_f16_f32_e32 v48, v5
	v_cvt_f16_f32_e32 v49, v7
	s_waitcnt vmcnt(0)
	v_cvt_f16_f32_e32 v50, v31
	v_cvt_f16_f32_e32 v52, v6
	v_add_f32_e32 v5, v5, v6
	v_add_f32_e32 v6, v7, v8
	v_add_f32_e32 v7, v31, v32
	v_add_f32_e32 v31, v33, v34
	v_cvt_f16_f32_e32 v51, v33
	v_cvt_f16_f32_e32 v8, v8
	v_cvt_f16_f32_e32 v32, v32
	v_cvt_f16_f32_e32 v33, v34
	v_add_f32_e32 v34, v5, v6
	v_add_f32_e32 v31, v7, v31
	v_pack_b32_f16 v5, v48, v49
	v_pack_b32_f16 v6, v50, v51
	v_pack_b32_f16 v7, v52, v8
	v_pack_b32_f16 v8, v32, v33
	v_add_f32_e32 v48, v34, v31
.LBB6_24:                               ;   in Loop: Header=BB6_22 Depth=2
	s_or_b32 exec_lo, exec_lo, s9
	s_waitcnt_vscnt null, 0x0
	ds_bpermute_b32 v31, v44, v48
	s_waitcnt lgkmcnt(0)
	v_add_f32_e32 v48, v48, v31
	v_lshl_add_u32 v31, v47, 8, v10
	ds_bpermute_b32 v49, v45, v48
	ds_write_b128 v31, v[5:8]
	s_and_saveexec_b32 s9, s2
	s_cbranch_execz .LBB6_21
; %bb.25:                               ;   in Loop: Header=BB6_22 Depth=2
	v_and_b32_e32 v5, 0x7ffffff0, v46
	s_waitcnt lgkmcnt(1)
	v_add_f32_e32 v6, v48, v49
	v_add_nc_u32_e32 v5, v35, v5
	ds_write_b32 v5, v6 offset:4096
	s_branch .LBB6_21
.LBB6_26:                               ;   in Loop: Header=BB6_4 Depth=1
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s7
	s_or_b32 s7, s6, 4
	s_mov_b32 s9, 0
	s_mov_b32 s8, -1
	s_waitcnt lgkmcnt(0)
	s_barrier
	s_waitcnt_vscnt null, 0x0
	buffer_gl0_inv
.LBB6_27:                               ;   Parent Loop BB6_4 Depth=1
                                        ; =>  This Loop Header: Depth=2
                                        ;       Child Loop BB6_28 Depth 3
	v_mov_b32_e32 v44, 0
	v_mov_b32_e32 v47, 0
	v_mov_b32_e32 v48, 0
	v_mov_b32_e32 v49, 0
	v_mov_b32_e32 v50, 0
	v_mov_b32_e32 v51, 0
	v_mov_b32_e32 v52, 0
	v_mov_b32_e32 v53, 0
	v_mov_b32_e32 v54, 0
	v_mov_b32_e32 v55, 0
	v_mov_b32_e32 v56, 0
	v_mov_b32_e32 v57, 0
	v_mov_b32_e32 v46, 0
	v_mov_b32_e32 v45, 0
	v_mov_b32_e32 v43, 0
	v_mov_b32_e32 v42, 0
	s_lshl_b32 s10, s9, 2
	s_lshl_b32 s12, s9, 5
	s_xor_b32 s8, s8, -1
	s_or_b32 s11, s10, 8
	s_lshl_b32 s12, s12, 1
	s_mov_b32 s13, -1
	s_mov_b32 s19, 0
.LBB6_28:                               ;   Parent Loop BB6_4 Depth=1
                                        ;     Parent Loop BB6_27 Depth=2
                                        ; =>    This Inner Loop Header: Depth=3
	s_or_b32 s21, s19, s7
	s_lshl_b32 s19, s19, 5
	s_mul_hi_i32 s23, s21, s20
	s_mul_i32 s22, s21, s20
	s_or_b32 s19, s19, s12
	s_lshl_b64 s[22:23], s[22:23], 4
	v_add_co_u32 v5, vcc_lo, v29, s22
	v_add_co_ci_u32_e32 v6, vcc_lo, s23, v30, vcc_lo
	s_and_b32 vcc_lo, exec_lo, s13
	s_mov_b32 s13, 0
	s_waitcnt_vscnt null, 0x0
	global_load_dwordx4 v[5:8], v[5:6], off
	s_waitcnt vmcnt(0)
	v_lshrrev_b32_e32 v31, s10, v5
	v_lshrrev_b32_e32 v5, s11, v5
	;;#ASMSTART
	v_and_or_b32 v5, v5, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v58, v5, v38
	;;#ASMEND
	v_mov_b32_e32 v5, s19
	v_lshrrev_b32_e32 v32, s10, v6
	;;#ASMSTART
	v_and_or_b32 v31, v31, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v32, v32, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v60, v31, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v59, v32, v38
	;;#ASMEND
	ds_read_b128 v[31:34], v5
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v57, v60, v31, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v60, v31, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v59, v32, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v59, v32, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	v_lshrrev_b32_e32 v6, s11, v6
	;;#ASMSTART
	v_fma_mix_f32 v57, v58, v33, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v6, v6, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v58, v33, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v6, v6, v38
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v6, v34, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v6, v34, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:256
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v56, v60, v31, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v60, v31, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v59, v32, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v59, v32, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v58, v33, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v58, v33, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v6, v34, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v6, v34, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:512
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v55, v60, v31, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v60, v31, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v59, v32, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v59, v32, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v58, v33, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v58, v33, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v6, v34, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v6, v34, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:768
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v54, v60, v31, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v60, v31, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v59, v32, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v59, v32, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v58, v33, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v58, v33, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v6, v34, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v6, v34, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:1024
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v53, v60, v31, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v60, v31, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v59, v32, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v59, v32, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v58, v33, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v58, v33, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v6, v34, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v6, v34, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:1280
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v52, v60, v31, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v60, v31, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v59, v32, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v59, v32, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v58, v33, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v58, v33, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v6, v34, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v6, v34, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:1536
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v51, v60, v31, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v60, v31, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v59, v32, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v59, v32, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v58, v33, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v58, v33, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v6, v34, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v6, v34, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:1792
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v50, v60, v31, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v60, v31, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v59, v32, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v59, v32, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v58, v33, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v58, v33, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v6, v34, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v6, v34, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:2048
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v49, v60, v31, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v60, v31, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v59, v32, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v59, v32, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v58, v33, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v58, v33, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v6, v34, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v6, v34, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:2304
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v48, v60, v31, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v60, v31, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v59, v32, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v59, v32, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v58, v33, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v58, v33, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v6, v34, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v6, v34, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:2560
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v47, v60, v31, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v60, v31, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v59, v32, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v59, v32, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v58, v33, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v58, v33, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v6, v34, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v6, v34, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:2816
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v44, v60, v31, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v60, v31, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v59, v32, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v59, v32, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v58, v33, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v58, v33, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v6, v34, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v6, v34, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:3072
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v46, v60, v31, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v60, v31, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v59, v32, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v59, v32, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v58, v33, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v58, v33, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v6, v34, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v6, v34, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:3328
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v45, v60, v31, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v60, v31, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v59, v32, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v59, v32, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v58, v33, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v58, v33, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v6, v34, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v6, v34, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:3584
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v43, v60, v31, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v60, v31, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v59, v32, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v59, v32, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v58, v33, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v58, v33, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v6, v34, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v6, v34, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:3840
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v42, v60, v31, v42 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v42, v60, v31, v42 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v42, v59, v32, v42 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v42, v59, v32, v42 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v42, v58, v33, v42 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v42, v58, v33, v42 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v42, v6, v34, v42 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	v_lshrrev_b32_e32 v31, s10, v8
	;;#ASMSTART
	v_fma_mix_f32 v42, v6, v34, v42 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	v_lshrrev_b32_e32 v6, s10, v7
	;;#ASMSTART
	v_and_or_b32 v31, v31, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v6, v6, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v61, v6, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v60, v31, v38
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:16
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v57, v61, v31, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v61, v31, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v60, v32, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	v_lshrrev_b32_e32 v7, s11, v7
	;;#ASMSTART
	v_fma_mix_f32 v57, v60, v32, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v7, v7, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v59, v7, v38
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v59, v33, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	v_lshrrev_b32_e32 v8, s11, v8
	;;#ASMSTART
	v_fma_mix_f32 v57, v59, v33, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v8, v8, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v58, v8, v38
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v58, v34, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v58, v34, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:272
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v56, v61, v31, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v61, v31, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v60, v32, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v60, v32, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v59, v33, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v59, v33, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v58, v34, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v58, v34, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:528
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v55, v61, v31, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v61, v31, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v60, v32, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v60, v32, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v59, v33, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v59, v33, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v58, v34, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v58, v34, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:784
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v54, v61, v31, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v61, v31, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v60, v32, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v60, v32, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v59, v33, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v59, v33, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v58, v34, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v58, v34, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:1040
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v53, v61, v31, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v61, v31, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v60, v32, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v60, v32, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v59, v33, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v59, v33, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v58, v34, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v58, v34, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:1296
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v52, v61, v31, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v61, v31, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v60, v32, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v60, v32, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v59, v33, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v59, v33, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v58, v34, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v58, v34, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:1552
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v51, v61, v31, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v61, v31, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v60, v32, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v60, v32, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v59, v33, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v59, v33, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v58, v34, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v58, v34, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:1808
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v50, v61, v31, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v61, v31, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v60, v32, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v60, v32, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v59, v33, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v59, v33, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v58, v34, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v58, v34, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:2064
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v49, v61, v31, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v61, v31, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v60, v32, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v60, v32, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v59, v33, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v59, v33, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v58, v34, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v58, v34, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:2320
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v48, v61, v31, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v61, v31, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v60, v32, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v60, v32, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v59, v33, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v59, v33, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v58, v34, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v58, v34, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:2576
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v47, v61, v31, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v61, v31, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v60, v32, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v60, v32, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v59, v33, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v59, v33, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v58, v34, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v58, v34, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:2832
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v44, v61, v31, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v61, v31, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v60, v32, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v60, v32, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v59, v33, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v59, v33, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v58, v34, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v58, v34, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:3088
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v46, v61, v31, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v61, v31, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v60, v32, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v60, v32, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v59, v33, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v59, v33, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v58, v34, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v58, v34, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:3344
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v45, v61, v31, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v61, v31, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v60, v32, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v60, v32, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v59, v33, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v59, v33, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v58, v34, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v58, v34, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:3600
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v43, v61, v31, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[5:8], v5 offset:3856
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v42, v61, v5, v42 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v61, v31, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v42, v61, v5, v42 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v60, v32, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v42, v60, v6, v42 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v60, v32, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v42, v60, v6, v42 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v59, v33, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v42, v59, v7, v42 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v59, v33, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v42, v59, v7, v42 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	s_mov_b32 s19, 1
	;;#ASMSTART
	v_fma_mix_f32 v43, v58, v34, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v42, v58, v8, v42 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v58, v34, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v42, v58, v8, v42 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	s_cbranch_vccnz .LBB6_28
; %bb.29:                               ;   in Loop: Header=BB6_27 Depth=2
	s_lshl_b32 s10, s9, 3
	s_lshl2_add_u32 s9, s9, 0
	s_or_b32 s11, s10, 6
	v_bfe_u32 v6, v4, s10, 4
	v_lshrrev_b32_e32 v5, s11, v2
	s_or_b32 s10, s10, 4
	s_and_b32 s8, s8, exec_lo
	v_bfe_u32 v7, v4, s10, 4
	s_cselect_b32 s8, 1, 0
	v_lshlrev_b32_e32 v5, 4, v5
	s_cmp_lg_u32 s8, 1
	s_mov_b32 s8, 0
	v_and_or_b32 v5, v5, 48, v6
	v_lshrrev_b32_e32 v6, s11, v3
	v_cvt_f32_ubyte0_e32 v5, v5
	v_lshlrev_b32_e32 v6, 4, v6
	v_mul_f32_e32 v5, v1, v5
	v_and_or_b32 v6, v6, 48, v7
	v_add_nc_u32_e64 v7, 0x1000, s9
	s_mov_b32 s9, 1
	v_fmac_f32_e32 v26, v5, v57
	v_cvt_f32_ubyte0_e32 v6, v6
	ds_read2_b32 v[31:32], v7 offset1:4
	v_fmac_f32_e32 v25, v5, v56
	v_fmac_f32_e32 v24, v5, v55
	v_fmac_f32_e32 v23, v5, v54
	v_mul_f32_e64 v6, -v41, v6
	v_fmac_f32_e32 v22, v5, v53
	v_fmac_f32_e32 v21, v5, v52
	v_fmac_f32_e32 v20, v5, v51
	v_fmac_f32_e32 v19, v5, v50
	v_fmac_f32_e32 v18, v5, v49
	v_fmac_f32_e32 v17, v5, v48
	v_fmac_f32_e32 v16, v5, v47
	v_fmac_f32_e32 v15, v5, v44
	v_fmac_f32_e32 v14, v5, v46
	v_fmac_f32_e32 v13, v5, v45
	v_fmac_f32_e32 v12, v5, v43
	v_fmac_f32_e32 v11, v5, v42
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v26, v6, v31
	v_fmac_f32_e32 v25, v6, v32
	ds_read2_b32 v[31:32], v7 offset0:8 offset1:12
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v24, v6, v31
	v_fmac_f32_e32 v23, v6, v32
	ds_read2_b32 v[31:32], v7 offset0:16 offset1:20
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v22, v6, v31
	v_fmac_f32_e32 v21, v6, v32
	ds_read2_b32 v[31:32], v7 offset0:24 offset1:28
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v20, v6, v31
	v_fmac_f32_e32 v19, v6, v32
	ds_read2_b32 v[31:32], v7 offset0:32 offset1:36
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v18, v6, v31
	v_fmac_f32_e32 v17, v6, v32
	ds_read2_b32 v[31:32], v7 offset0:40 offset1:44
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v16, v6, v31
	v_fmac_f32_e32 v15, v6, v32
	ds_read2_b32 v[31:32], v7 offset0:48 offset1:52
	ds_read2_b32 v[7:8], v7 offset0:56 offset1:60
	s_waitcnt lgkmcnt(1)
	v_fmac_f32_e32 v14, v6, v31
	v_fmac_f32_e32 v13, v6, v32
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v12, v6, v7
	v_fmac_f32_e32 v11, v6, v8
	s_cbranch_scc1 .LBB6_27
; %bb.30:                               ;   in Loop: Header=BB6_4 Depth=1
	s_or_b32 s6, s6, 6
	s_mov_b32 s7, -1
.LBB6_31:                               ;   Parent Loop BB6_4 Depth=1
                                        ; =>  This Loop Header: Depth=2
                                        ;       Child Loop BB6_32 Depth 3
	v_mov_b32_e32 v45, 0
	v_mov_b32_e32 v47, 0
	v_mov_b32_e32 v48, 0
	v_mov_b32_e32 v49, 0
	v_mov_b32_e32 v50, 0
	v_mov_b32_e32 v51, 0
	v_mov_b32_e32 v52, 0
	v_mov_b32_e32 v53, 0
	v_mov_b32_e32 v54, 0
	v_mov_b32_e32 v55, 0
	v_mov_b32_e32 v56, 0
	v_mov_b32_e32 v57, 0
	v_mov_b32_e32 v46, 0
	v_mov_b32_e32 v44, 0
	v_mov_b32_e32 v43, 0
	v_mov_b32_e32 v42, 0
	s_lshl_b32 s9, s8, 2
	s_xor_b32 s7, s7, -1
	s_lshl_b32 s10, s8, 5
	s_or_b32 s11, s9, 8
	s_mov_b32 s19, -1
	s_mov_b32 s13, 0
.LBB6_32:                               ;   Parent Loop BB6_4 Depth=1
                                        ;     Parent Loop BB6_31 Depth=2
                                        ; =>    This Inner Loop Header: Depth=3
	s_and_b32 s12, s19, exec_lo
	s_cselect_b32 s12, 1, 0
	s_or_b32 s19, s13, s6
	s_lshl4_add_u32 s13, s13, s10
	s_mul_hi_i32 s23, s19, s20
	s_mul_i32 s22, s19, s20
	s_lshl1_add_u32 s13, s13, 0
	s_lshl_b64 s[22:23], s[22:23], 4
	s_mov_b32 s19, 0
	v_add_co_u32 v5, vcc_lo, v29, s22
	v_add_co_ci_u32_e32 v6, vcc_lo, s23, v30, vcc_lo
	s_cmp_lg_u32 s12, 1
	s_waitcnt_vscnt null, 0x0
	global_load_dwordx4 v[5:8], v[5:6], off
	s_waitcnt vmcnt(0)
	v_lshrrev_b32_e32 v31, s9, v5
	v_lshrrev_b32_e32 v5, s11, v5
	;;#ASMSTART
	v_and_or_b32 v5, v5, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v58, v5, v38
	;;#ASMEND
	v_mov_b32_e32 v5, s13
	v_lshrrev_b32_e32 v32, s9, v6
	;;#ASMSTART
	v_and_or_b32 v31, v31, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v32, v32, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v60, v31, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v59, v32, v38
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:128
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v57, v60, v31, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v60, v31, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v59, v32, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v59, v32, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	v_lshrrev_b32_e32 v6, s11, v6
	;;#ASMSTART
	v_fma_mix_f32 v57, v58, v33, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v6, v6, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v58, v33, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v6, v6, v38
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v6, v34, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v6, v34, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:384
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v56, v60, v31, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v60, v31, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v59, v32, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v59, v32, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v58, v33, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v58, v33, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v6, v34, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v6, v34, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:640
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v55, v60, v31, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v60, v31, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v59, v32, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v59, v32, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v58, v33, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v58, v33, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v6, v34, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v6, v34, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:896
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v54, v60, v31, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v60, v31, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v59, v32, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v59, v32, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v58, v33, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v58, v33, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v6, v34, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v6, v34, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:1152
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v53, v60, v31, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v60, v31, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v59, v32, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v59, v32, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v58, v33, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v58, v33, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v6, v34, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v6, v34, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:1408
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v52, v60, v31, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v60, v31, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v59, v32, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v59, v32, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v58, v33, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v58, v33, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v6, v34, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v6, v34, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:1664
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v51, v60, v31, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v60, v31, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v59, v32, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v59, v32, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v58, v33, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v58, v33, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v6, v34, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v6, v34, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:1920
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v50, v60, v31, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v60, v31, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v59, v32, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v59, v32, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v58, v33, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v58, v33, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v6, v34, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v6, v34, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:2176
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v49, v60, v31, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v60, v31, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v59, v32, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v59, v32, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v58, v33, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v58, v33, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v6, v34, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v6, v34, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:2432
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v48, v60, v31, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v60, v31, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v59, v32, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v59, v32, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v58, v33, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v58, v33, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v6, v34, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v6, v34, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:2688
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v47, v60, v31, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v60, v31, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v59, v32, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v59, v32, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v58, v33, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v58, v33, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v6, v34, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v6, v34, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:2944
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v45, v60, v31, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v60, v31, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v59, v32, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v59, v32, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v58, v33, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v58, v33, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v6, v34, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v6, v34, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:3200
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v46, v60, v31, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v60, v31, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v59, v32, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v59, v32, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v58, v33, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v58, v33, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v6, v34, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v6, v34, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:3456
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v44, v60, v31, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v60, v31, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v59, v32, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v59, v32, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v58, v33, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v58, v33, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v6, v34, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v6, v34, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:3712
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v43, v60, v31, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v60, v31, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v59, v32, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v59, v32, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v58, v33, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v58, v33, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v6, v34, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v6, v34, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:3968
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v42, v60, v31, v42 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v42, v60, v31, v42 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v42, v59, v32, v42 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v42, v59, v32, v42 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v42, v58, v33, v42 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v42, v58, v33, v42 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v42, v6, v34, v42 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	v_lshrrev_b32_e32 v31, s9, v8
	;;#ASMSTART
	v_fma_mix_f32 v42, v6, v34, v42 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	v_lshrrev_b32_e32 v6, s9, v7
	;;#ASMSTART
	v_and_or_b32 v31, v31, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v6, v6, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v61, v6, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v60, v31, v38
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:144
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v57, v61, v31, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v61, v31, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v60, v32, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	v_lshrrev_b32_e32 v7, s11, v7
	;;#ASMSTART
	v_fma_mix_f32 v57, v60, v32, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v7, v7, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v59, v7, v38
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v59, v33, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	v_lshrrev_b32_e32 v8, s11, v8
	;;#ASMSTART
	v_fma_mix_f32 v57, v59, v33, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v8, v8, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v58, v8, v38
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v58, v34, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v58, v34, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:400
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v56, v61, v31, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v61, v31, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v60, v32, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v60, v32, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v59, v33, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v59, v33, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v58, v34, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v58, v34, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:656
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v55, v61, v31, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v61, v31, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v60, v32, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v60, v32, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v59, v33, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v59, v33, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v58, v34, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v58, v34, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:912
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v54, v61, v31, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v61, v31, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v60, v32, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v60, v32, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v59, v33, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v59, v33, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v58, v34, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v58, v34, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:1168
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v53, v61, v31, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v61, v31, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v60, v32, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v60, v32, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v59, v33, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v59, v33, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v58, v34, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v58, v34, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:1424
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v52, v61, v31, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v61, v31, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v60, v32, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v60, v32, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v59, v33, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v59, v33, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v58, v34, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v58, v34, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:1680
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v51, v61, v31, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v61, v31, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v60, v32, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v60, v32, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v59, v33, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v59, v33, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v58, v34, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v58, v34, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:1936
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v50, v61, v31, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v61, v31, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v60, v32, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v60, v32, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v59, v33, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v59, v33, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v58, v34, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v58, v34, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:2192
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v49, v61, v31, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v61, v31, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v60, v32, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v60, v32, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v59, v33, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v59, v33, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v58, v34, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v58, v34, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:2448
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v48, v61, v31, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v61, v31, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v60, v32, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v60, v32, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v59, v33, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v59, v33, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v58, v34, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v58, v34, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:2704
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v47, v61, v31, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v61, v31, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v60, v32, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v60, v32, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v59, v33, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v59, v33, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v58, v34, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v58, v34, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:2960
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v45, v61, v31, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v61, v31, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v60, v32, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v60, v32, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v59, v33, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v59, v33, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v58, v34, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v58, v34, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:3216
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v46, v61, v31, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v61, v31, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v60, v32, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v60, v32, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v59, v33, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v59, v33, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v58, v34, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v58, v34, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:3472
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v44, v61, v31, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v61, v31, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v60, v32, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v60, v32, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v59, v33, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v59, v33, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v58, v34, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v58, v34, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:3728
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v43, v61, v31, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[5:8], v5 offset:3984
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v42, v61, v5, v42 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v61, v31, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v42, v61, v5, v42 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v60, v32, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v42, v60, v6, v42 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v60, v32, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v42, v60, v6, v42 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v59, v33, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v42, v59, v7, v42 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v59, v33, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v42, v59, v7, v42 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	s_mov_b32 s13, 1
	;;#ASMSTART
	v_fma_mix_f32 v43, v58, v34, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v42, v58, v8, v42 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v58, v34, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v42, v58, v8, v42 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	s_cbranch_scc0 .LBB6_32
; %bb.33:                               ;   in Loop: Header=BB6_31 Depth=2
	s_lshl_b32 s9, s8, 3
	s_lshl2_add_u32 s8, s8, 0
	s_or_b32 s10, s9, 22
	s_or_b32 s11, s9, 16
	v_lshrrev_b32_e32 v5, s10, v2
	v_bfe_u32 v6, v4, s11, 4
	s_or_b32 s9, s9, 20
	s_and_b32 vcc_lo, exec_lo, s7
	v_bfe_u32 v7, v4, s9, 4
	v_lshlrev_b32_e32 v5, 4, v5
	s_mov_b32 s7, 0
	v_and_or_b32 v5, v5, 48, v6
	v_lshrrev_b32_e32 v6, s10, v3
	v_cvt_f32_ubyte0_e32 v5, v5
	v_lshlrev_b32_e32 v6, 4, v6
	v_mul_f32_e32 v5, v1, v5
	v_and_or_b32 v6, v6, 48, v7
	v_add_nc_u32_e64 v7, 0x1000, s8
	s_mov_b32 s8, 1
	v_fmac_f32_e32 v26, v5, v57
	v_cvt_f32_ubyte0_e32 v6, v6
	ds_read2_b32 v[31:32], v7 offset0:2 offset1:6
	v_fmac_f32_e32 v25, v5, v56
	v_fmac_f32_e32 v24, v5, v55
	v_fmac_f32_e32 v23, v5, v54
	v_mul_f32_e64 v6, -v41, v6
	v_fmac_f32_e32 v22, v5, v53
	v_fmac_f32_e32 v21, v5, v52
	v_fmac_f32_e32 v20, v5, v51
	v_fmac_f32_e32 v19, v5, v50
	v_fmac_f32_e32 v18, v5, v49
	v_fmac_f32_e32 v17, v5, v48
	v_fmac_f32_e32 v16, v5, v47
	v_fmac_f32_e32 v15, v5, v45
	v_fmac_f32_e32 v14, v5, v46
	v_fmac_f32_e32 v13, v5, v44
	v_fmac_f32_e32 v12, v5, v43
	v_fmac_f32_e32 v11, v5, v42
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v26, v6, v31
	v_fmac_f32_e32 v25, v6, v32
	ds_read2_b32 v[31:32], v7 offset0:10 offset1:14
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v24, v6, v31
	v_fmac_f32_e32 v23, v6, v32
	ds_read2_b32 v[31:32], v7 offset0:18 offset1:22
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v22, v6, v31
	v_fmac_f32_e32 v21, v6, v32
	ds_read2_b32 v[31:32], v7 offset0:26 offset1:30
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v20, v6, v31
	v_fmac_f32_e32 v19, v6, v32
	ds_read2_b32 v[31:32], v7 offset0:34 offset1:38
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v18, v6, v31
	v_fmac_f32_e32 v17, v6, v32
	ds_read2_b32 v[31:32], v7 offset0:42 offset1:46
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v16, v6, v31
	v_fmac_f32_e32 v15, v6, v32
	ds_read2_b32 v[31:32], v7 offset0:50 offset1:54
	ds_read2_b32 v[7:8], v7 offset0:58 offset1:62
	s_waitcnt lgkmcnt(1)
	v_fmac_f32_e32 v14, v6, v31
	v_fmac_f32_e32 v13, v6, v32
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v12, v6, v7
	v_fmac_f32_e32 v11, v6, v8
	s_cbranch_vccz .LBB6_31
; %bb.34:                               ;   in Loop: Header=BB6_4 Depth=1
	s_add_i32 s17, s17, 1
	s_cmp_eq_u32 s17, s18
	s_cbranch_scc0 .LBB6_4
; %bb.35:
	s_clause 0x1                            ; 8-byte Folded Reload
	s_waitcnt_vscnt null, 0x0
	buffer_load_dword v1, off, s[24:27], 0
	buffer_load_dword v2, off, s[24:27], 0 offset:4
.LBB6_36:
	s_waitcnt vmcnt(0)
	v_lshlrev_b64 v[0:1], 2, v[1:2]
	s_cmp_lt_i32 s4, s16
	s_cselect_b32 s1, -1, 0
	s_and_b32 s2, s0, s1
	s_waitcnt lgkmcnt(0)
	v_add_co_u32 v0, vcc_lo, s14, v0
	v_add_co_ci_u32_e32 v1, vcc_lo, s15, v1, vcc_lo
	s_and_saveexec_b32 s1, s2
	s_cbranch_execz .LBB6_38
; %bb.37:
	s_mul_hi_i32 s7, s3, s4
	s_mul_i32 s6, s3, s4
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v26, off
.LBB6_38:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s1
	s_or_b32 s2, s4, 1
	s_cmp_lt_i32 s2, s16
	s_cselect_b32 s1, -1, 0
	s_and_b32 s5, s0, s1
	s_and_saveexec_b32 s1, s5
	s_cbranch_execz .LBB6_40
; %bb.39:
	s_mul_hi_i32 s7, s3, s2
	s_mul_i32 s6, s3, s2
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v25, off
.LBB6_40:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s1
	s_or_b32 s2, s4, 2
	s_cmp_lt_i32 s2, s16
	s_cselect_b32 s1, -1, 0
	s_and_b32 s5, s0, s1
	s_and_saveexec_b32 s1, s5
	s_cbranch_execz .LBB6_42
; %bb.41:
	s_mul_hi_i32 s7, s3, s2
	s_mul_i32 s6, s3, s2
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v24, off
.LBB6_42:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s1
	s_or_b32 s2, s4, 3
	s_cmp_lt_i32 s2, s16
	s_cselect_b32 s1, -1, 0
	s_and_b32 s5, s0, s1
	s_and_saveexec_b32 s1, s5
	s_cbranch_execz .LBB6_44
; %bb.43:
	s_mul_hi_i32 s7, s3, s2
	s_mul_i32 s6, s3, s2
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v23, off
.LBB6_44:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s1
	s_or_b32 s2, s4, 4
	s_cmp_lt_i32 s2, s16
	s_cselect_b32 s1, -1, 0
	s_and_b32 s5, s0, s1
	s_and_saveexec_b32 s1, s5
	s_cbranch_execz .LBB6_46
; %bb.45:
	s_mul_hi_i32 s7, s3, s2
	s_mul_i32 s6, s3, s2
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v22, off
.LBB6_46:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s1
	s_or_b32 s2, s4, 5
	s_cmp_lt_i32 s2, s16
	s_cselect_b32 s1, -1, 0
	s_and_b32 s5, s0, s1
	s_and_saveexec_b32 s1, s5
	s_cbranch_execz .LBB6_48
; %bb.47:
	s_mul_hi_i32 s7, s3, s2
	s_mul_i32 s6, s3, s2
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v21, off
.LBB6_48:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s1
	s_or_b32 s2, s4, 6
	s_cmp_lt_i32 s2, s16
	s_cselect_b32 s1, -1, 0
	s_and_b32 s5, s0, s1
	s_and_saveexec_b32 s1, s5
	s_cbranch_execz .LBB6_50
; %bb.49:
	s_mul_hi_i32 s7, s3, s2
	s_mul_i32 s6, s3, s2
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v20, off
.LBB6_50:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s1
	s_or_b32 s2, s4, 7
	s_cmp_lt_i32 s2, s16
	s_cselect_b32 s1, -1, 0
	s_and_b32 s5, s0, s1
	s_and_saveexec_b32 s1, s5
	s_cbranch_execz .LBB6_52
; %bb.51:
	s_mul_hi_i32 s7, s3, s2
	s_mul_i32 s6, s3, s2
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v19, off
.LBB6_52:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s1
	s_or_b32 s2, s4, 8
	s_cmp_lt_i32 s2, s16
	s_cselect_b32 s1, -1, 0
	s_and_b32 s5, s0, s1
	s_and_saveexec_b32 s1, s5
	s_cbranch_execz .LBB6_54
; %bb.53:
	s_mul_hi_i32 s7, s3, s2
	s_mul_i32 s6, s3, s2
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v18, off
.LBB6_54:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s1
	s_or_b32 s2, s4, 9
	s_cmp_lt_i32 s2, s16
	s_cselect_b32 s1, -1, 0
	s_and_b32 s5, s0, s1
	s_and_saveexec_b32 s1, s5
	s_cbranch_execz .LBB6_56
; %bb.55:
	s_mul_hi_i32 s7, s3, s2
	s_mul_i32 s6, s3, s2
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v17, off
.LBB6_56:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s1
	s_or_b32 s2, s4, 10
	s_cmp_lt_i32 s2, s16
	s_cselect_b32 s1, -1, 0
	s_and_b32 s5, s0, s1
	s_and_saveexec_b32 s1, s5
	s_cbranch_execz .LBB6_58
; %bb.57:
	s_mul_hi_i32 s7, s3, s2
	s_mul_i32 s6, s3, s2
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v16, off
.LBB6_58:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s1
	s_or_b32 s2, s4, 11
	s_cmp_lt_i32 s2, s16
	s_cselect_b32 s1, -1, 0
	s_and_b32 s5, s0, s1
	s_and_saveexec_b32 s1, s5
	s_cbranch_execz .LBB6_60
; %bb.59:
	s_mul_hi_i32 s7, s3, s2
	s_mul_i32 s6, s3, s2
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v15, off
.LBB6_60:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s1
	s_or_b32 s2, s4, 12
	s_cmp_lt_i32 s2, s16
	s_cselect_b32 s1, -1, 0
	s_and_b32 s5, s0, s1
	s_and_saveexec_b32 s1, s5
	s_cbranch_execz .LBB6_62
; %bb.61:
	s_mul_hi_i32 s7, s3, s2
	s_mul_i32 s6, s3, s2
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v14, off
.LBB6_62:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s1
	s_or_b32 s2, s4, 13
	s_cmp_lt_i32 s2, s16
	s_cselect_b32 s1, -1, 0
	s_and_b32 s5, s0, s1
	s_and_saveexec_b32 s1, s5
	s_cbranch_execz .LBB6_64
; %bb.63:
	s_mul_hi_i32 s7, s3, s2
	s_mul_i32 s6, s3, s2
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v13, off
.LBB6_64:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s1
	s_or_b32 s2, s4, 14
	s_cmp_lt_i32 s2, s16
	s_cselect_b32 s1, -1, 0
	s_and_b32 s5, s0, s1
	s_and_saveexec_b32 s1, s5
	s_cbranch_execz .LBB6_66
; %bb.65:
	s_mul_hi_i32 s7, s3, s2
	s_mul_i32 s6, s3, s2
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v12, off
.LBB6_66:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s1
	s_or_b32 s4, s4, 15
	s_cmp_lt_i32 s4, s16
	s_cselect_b32 s1, -1, 0
	s_and_b32 s0, s0, s1
	s_and_saveexec_b32 s1, s0
	s_cbranch_execz .LBB6_68
; %bb.67:
	s_mul_hi_i32 s1, s3, s4
	s_mul_i32 s0, s3, s4
	s_lshl_b64 s[0:1], s[0:1], 2
	v_add_co_u32 v0, vcc_lo, v0, s0
	v_add_co_ci_u32_e32 v1, vcc_lo, s1, v1, vcc_lo
	global_store_dword v[0:1], v11, off
.LBB6_68:
	s_endpgm
.Lfunc_end6:
	.size	_ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi0ELi16ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii, .Lfunc_end6-_ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi0ELi16ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii
	.cfi_endproc
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel _ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi0ELi16ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii
		.amdhsa_group_segment_fixed_size 0
		.amdhsa_private_segment_fixed_size 12
		.amdhsa_kernarg_size 60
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
		.amdhsa_system_sgpr_private_segment_wavefront_offset 1
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 1
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 64
		.amdhsa_next_free_sgpr 28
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
	.section	.text._ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi0ELi16ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii,"axG",@progbits,_ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi0ELi16ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii,comdat
                                        ; -- End function
	.set .L_ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi0ELi16ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.num_vgpr, 64
	.set .L_ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi0ELi16ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.num_agpr, 0
	.set .L_ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi0ELi16ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.numbered_sgpr, 28
	.set .L_ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi0ELi16ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.num_named_barrier, 0
	.set .L_ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi0ELi16ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.private_seg_size, 12
	.set .L_ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi0ELi16ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.uses_vcc, 1
	.set .L_ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi0ELi16ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.uses_flat_scratch, 0
	.set .L_ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi0ELi16ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.has_dyn_sized_stack, 0
	.set .L_ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi0ELi16ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.has_recursion, 0
	.set .L_ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi0ELi16ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 28016
; TotalNumSgprs: 30
; NumVgprs: 64
; ScratchSize: 12
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 7
; NumSGPRsForWavesPerEU: 30
; NumVGPRsForWavesPerEU: 64
; Occupancy: 16
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 1
; COMPUTE_PGM_RSRC2:USER_SGPR: 6
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
	.section	.text._ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi1ELi16ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii,"axG",@progbits,_ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi1ELi16ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii,comdat
	.globl	_ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi1ELi16ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii ; -- Begin function _ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi1ELi16ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii
	.p2align	8
	.type	_ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi1ELi16ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii,@function
_ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi1ELi16ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii: ; @_ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi1ELi16ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii
	.cfi_startproc
; %bb.0:
	.cfi_escape 0x0f, 0x04, 0x30, 0x36, 0xe9, 0x02 ; CFA is 0 in private_wave aspace
	.cfi_undefined 16
	s_mov_b64 s[30:31], s[2:3]
	s_mov_b64 s[28:29], s[0:1]
	s_clause 0x1
	s_load_dwordx2 s[2:3], s[4:5], 0x30
	s_load_dwordx4 s[20:23], s[4:5], 0x20
	v_and_b32_e32 v1, 31, v0
	v_and_b32_e32 v2, 0x60, v0
	s_add_u32 s28, s28, s9
	s_addc_u32 s29, s29, 0
	s_lshl_b32 s0, s6, 7
	s_load_dwordx8 s[12:19], s[4:5], 0x0
	v_or3_b32 v1, s0, v2, v1
	v_mov_b32_e32 v26, 0
	v_mov_b32_e32 v25, 0
	v_mov_b32_e32 v24, 0
	v_mov_b32_e32 v23, 0
	v_mov_b32_e32 v22, 0
	v_mov_b32_e32 v21, 0
	v_mov_b32_e32 v20, 0
	v_mov_b32_e32 v19, 0
	v_mov_b32_e32 v18, 0
	v_mov_b32_e32 v17, 0
	v_mov_b32_e32 v16, 0
	s_waitcnt lgkmcnt(0)
	s_mul_i32 s6, s2, s8
	v_cmp_gt_i32_e64 s0, s20, v1
	s_add_i32 s1, s20, -1
	v_mov_b32_e32 v15, 0
	v_mov_b32_e32 v14, 0
	v_mov_b32_e32 v13, 0
	v_cndmask_b32_e64 v1, s1, v1, s0
	s_add_i32 s1, s6, s2
	v_mov_b32_e32 v12, 0
	v_mov_b32_e32 v11, 0
	s_lshl_b32 s5, s7, 4
	v_ashrrev_i32_e32 v2, 31, v1
	s_min_i32 s7, s1, s21
	s_ashr_i32 s4, s20, 31
	s_cmp_ge_i32 s6, s7
	s_cbranch_scc1 .LBB7_34
; %bb.1:
	buffer_store_dword v1, off, s[28:31], 0 ; 4-byte Folded Spill
	buffer_store_dword v2, off, s[28:31], 0 offset:4 ; 4-byte Folded Spill
	v_and_b32_e32 v3, 3, v0
	v_and_b32_e32 v4, 15, v0
	v_mbcnt_lo_u32_b32 v34, -1, 0
	v_cmp_gt_u32_e64 s1, 0x100, v0
	v_mov_b32_e32 v11, 0
	v_cmp_eq_u32_e64 s2, 0, v3
	v_lshlrev_b32_e32 v3, 5, v4
	v_lshl_add_u32 v33, v4, 4, 0
	v_add_nc_u32_e32 v35, 0, v4
	v_mov_b32_e32 v36, 0xf000f
	v_mov_b32_e32 v37, 0x64006400
	v_add_co_u32 v31, s9, s16, v3
	v_add_co_ci_u32_e64 v32, s9, s17, 0, s9
	v_mov_b32_e32 v38, 0xe400e400
	v_xor_b32_e32 v39, 1, v34
	v_bfi_b32 v40, v34, 0, 32
	v_xor_b32_e32 v41, 2, v34
	v_mov_b32_e32 v12, 0
	v_mov_b32_e32 v13, 0
	v_mov_b32_e32 v14, 0
	v_mov_b32_e32 v15, 0
	v_mov_b32_e32 v16, 0
	v_mov_b32_e32 v17, 0
	v_mov_b32_e32 v18, 0
	v_mov_b32_e32 v19, 0
	v_mov_b32_e32 v20, 0
	v_mov_b32_e32 v21, 0
	v_mov_b32_e32 v22, 0
	v_mov_b32_e32 v23, 0
	v_mov_b32_e32 v24, 0
	v_mov_b32_e32 v25, 0
	v_mov_b32_e32 v26, 0
	v_lshlrev_b64 v[1:2], 4, v[1:2]
	v_add_co_u32 v27, vcc_lo, s14, v1
	v_add_co_ci_u32_e32 v28, vcc_lo, s15, v2, vcc_lo
	v_add_co_u32 v29, vcc_lo, s12, v1
	v_add_co_ci_u32_e32 v30, vcc_lo, s13, v2, vcc_lo
.LBB7_2:                                ; =>This Loop Header: Depth=1
                                        ;     Child Loop BB7_5 Depth 2
                                        ;     Child Loop BB7_10 Depth 2
                                        ;       Child Loop BB7_11 Depth 3
                                        ;     Child Loop BB7_14 Depth 2
                                        ;       Child Loop BB7_15 Depth 3
                                        ;     Child Loop BB7_20 Depth 2
                                        ;     Child Loop BB7_25 Depth 2
                                        ;       Child Loop BB7_26 Depth 3
                                        ;     Child Loop BB7_29 Depth 2
                                        ;       Child Loop BB7_30 Depth 3
	s_mul_hi_i32 s11, s6, s20
	s_mul_i32 s10, s6, s20
	s_lshl_b64 s[10:11], s[10:11], 4
	v_add_co_u32 v1, vcc_lo, v27, s10
	v_add_co_ci_u32_e32 v2, vcc_lo, s11, v28, vcc_lo
	s_waitcnt_vscnt null, 0x0
	global_load_dwordx4 v[1:4], v[1:2], off
	s_waitcnt vmcnt(0)
	s_waitcnt_vscnt null, 0x0
	s_barrier
	buffer_gl0_inv
	s_and_saveexec_b32 s9, s1
	s_cbranch_execz .LBB7_9
; %bb.3:                                ;   in Loop: Header=BB7_2 Depth=1
	v_cmp_lt_u32_e32 vcc_lo, v39, v40
	s_lshl_b32 s10, s6, 8
	v_mov_b32_e32 v46, v0
	s_ashr_i32 s11, s10, 31
	s_lshl_b64 s[10:11], s[10:11], 2
	v_cndmask_b32_e32 v5, v34, v39, vcc_lo
	v_cmp_lt_u32_e32 vcc_lo, v41, v40
	v_lshlrev_b32_e32 v44, 2, v5
	v_cndmask_b32_e32 v6, v34, v41, vcc_lo
	v_add_co_u32 v42, vcc_lo, v31, s10
	v_add_co_ci_u32_e32 v43, vcc_lo, s11, v32, vcc_lo
	v_lshlrev_b32_e32 v45, 2, v6
	s_mov_b32 s10, 0
	s_branch .LBB7_5
.LBB7_4:                                ;   in Loop: Header=BB7_5 Depth=2
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s11
	v_add_nc_u32_e32 v5, 0x80, v46
	v_cmp_lt_u32_e32 vcc_lo, 0x7f, v46
	v_mov_b32_e32 v46, v5
	s_or_b32 s10, vcc_lo, s10
	s_andn2_b32 exec_lo, exec_lo, s10
	s_cbranch_execz .LBB7_9
.LBB7_5:                                ;   Parent Loop BB7_2 Depth=1
                                        ; =>  This Inner Loop Header: Depth=2
	v_lshrrev_b32_e32 v47, 4, v46
	v_mov_b32_e32 v5, 0
	v_mov_b32_e32 v48, 0
	v_mov_b32_e32 v6, 0
	v_mov_b32_e32 v7, 0
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v49, s5, v47
	v_mov_b32_e32 v8, 0
	v_cmp_gt_i32_e32 vcc_lo, s22, v49
	s_and_saveexec_b32 s11, vcc_lo
	s_cbranch_execz .LBB7_7
; %bb.6:                                ;   in Loop: Header=BB7_5 Depth=2
	v_mad_i64_i32 v[5:6], s12, v49, s3, 0
	v_lshlrev_b64 v[5:6], 2, v[5:6]
	v_add_co_u32 v48, vcc_lo, v42, v5
	v_add_co_ci_u32_e32 v49, vcc_lo, v43, v6, vcc_lo
	s_clause 0x1
	s_waitcnt_vscnt null, 0x0
	global_load_dwordx4 v[5:8], v[48:49], off
	global_load_dwordx4 v[48:51], v[48:49], off offset:16
	s_waitcnt vmcnt(1)
	v_cvt_f16_f32_e32 v52, v5
	v_cvt_f16_f32_e32 v53, v7
	s_waitcnt vmcnt(0)
	v_cvt_f16_f32_e32 v54, v48
	v_cvt_f16_f32_e32 v56, v6
	v_add_f32_e32 v5, v5, v6
	v_add_f32_e32 v6, v7, v8
	v_add_f32_e32 v7, v48, v49
	v_add_f32_e32 v48, v50, v51
	v_cvt_f16_f32_e32 v55, v50
	v_cvt_f16_f32_e32 v8, v8
	v_cvt_f16_f32_e32 v49, v49
	v_cvt_f16_f32_e32 v50, v51
	v_add_f32_e32 v51, v5, v6
	v_add_f32_e32 v48, v7, v48
	v_pack_b32_f16 v5, v52, v53
	v_pack_b32_f16 v6, v54, v55
	v_pack_b32_f16 v7, v56, v8
	v_pack_b32_f16 v8, v49, v50
	v_add_f32_e32 v48, v51, v48
.LBB7_7:                                ;   in Loop: Header=BB7_5 Depth=2
	s_or_b32 exec_lo, exec_lo, s11
	s_waitcnt_vscnt null, 0x0
	ds_bpermute_b32 v49, v44, v48
	v_lshl_add_u32 v47, v47, 8, v33
	ds_write_b128 v47, v[5:8]
	s_waitcnt lgkmcnt(1)
	v_add_f32_e32 v48, v48, v49
	ds_bpermute_b32 v49, v45, v48
	s_and_saveexec_b32 s11, s2
	s_cbranch_execz .LBB7_4
; %bb.8:                                ;   in Loop: Header=BB7_5 Depth=2
	v_and_b32_e32 v5, 0x7ffffff0, v46
	s_waitcnt lgkmcnt(0)
	v_add_f32_e32 v6, v48, v49
	v_add_nc_u32_e32 v5, v35, v5
	ds_write_b32 v5, v6 offset:4096
	s_branch .LBB7_4
.LBB7_9:                                ;   in Loop: Header=BB7_2 Depth=1
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s9
	v_cvt_f32_f16_sdwa v42, v1 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:WORD_1
	v_cvt_f32_f16_e32 v1, v1
	s_lshl_b32 s9, s6, 3
	s_mov_b32 s11, 0
	s_mov_b32 s10, -1
	s_waitcnt lgkmcnt(0)
	s_barrier
	s_waitcnt_vscnt null, 0x0
	buffer_gl0_inv
.LBB7_10:                               ;   Parent Loop BB7_2 Depth=1
                                        ; =>  This Loop Header: Depth=2
                                        ;       Child Loop BB7_11 Depth 3
	v_mov_b32_e32 v8, 0
	v_mov_b32_e32 v44, 0
	v_mov_b32_e32 v45, 0
	v_mov_b32_e32 v46, 0
	v_mov_b32_e32 v47, 0
	v_mov_b32_e32 v48, 0
	v_mov_b32_e32 v49, 0
	v_mov_b32_e32 v50, 0
	v_mov_b32_e32 v51, 0
	v_mov_b32_e32 v52, 0
	v_mov_b32_e32 v53, 0
	v_mov_b32_e32 v54, 0
	v_mov_b32_e32 v43, 0
	v_mov_b32_e32 v7, 0
	v_mov_b32_e32 v6, 0
	v_mov_b32_e32 v5, 0
	s_lshl_b32 s12, s11, 2
	s_lshl_b32 s14, s11, 5
	s_xor_b32 s10, s10, -1
	s_or_b32 s13, s12, 8
	s_lshl_b32 s14, s14, 1
	s_mov_b32 s15, -1
	s_mov_b32 s16, 0
.LBB7_11:                               ;   Parent Loop BB7_2 Depth=1
                                        ;     Parent Loop BB7_10 Depth=2
                                        ; =>    This Inner Loop Header: Depth=3
	s_or_b32 s21, s16, s9
	s_lshl_b32 s23, s16, 5
	s_mul_hi_i32 s17, s21, s20
	s_mul_i32 s16, s21, s20
	s_or_b32 s21, s23, s14
	s_lshl_b64 s[16:17], s[16:17], 4
	v_add_co_u32 v55, vcc_lo, v29, s16
	v_add_co_ci_u32_e32 v56, vcc_lo, s17, v30, vcc_lo
	s_and_b32 vcc_lo, exec_lo, s15
	s_mov_b32 s15, 0
	s_mov_b32 s16, 1
	s_waitcnt_vscnt null, 0x0
	global_load_dwordx4 v[55:58], v[55:56], off
	s_waitcnt vmcnt(0)
	v_lshrrev_b32_e32 v59, s12, v55
	v_lshrrev_b32_e32 v55, s13, v55
	;;#ASMSTART
	v_and_or_b32 v55, v55, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v10, v55, v38
	;;#ASMEND
	v_mov_b32_e32 v55, s21
	v_lshrrev_b32_e32 v60, s12, v56
	;;#ASMSTART
	v_and_or_b32 v59, v59, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v60, v60, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v63, v59, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v9, v60, v38
	;;#ASMEND
	ds_read_b128 v[59:62], v55
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v54, v63, v59, v54
	;;#ASMEND
	v_lshrrev_b32_e32 v56, s13, v56
	;;#ASMSTART
	v_pk_fma_f16 v54, v9, v60, v54
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v56, v56, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v54, v10, v61, v54
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v56, v56, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v54, v56, v62, v54
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:256
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v53, v63, v59, v53
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v53, v9, v60, v53
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v53, v10, v61, v53
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v53, v56, v62, v53
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:512
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v52, v63, v59, v52
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v52, v9, v60, v52
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v52, v10, v61, v52
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v52, v56, v62, v52
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:768
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v51, v63, v59, v51
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v51, v9, v60, v51
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v51, v10, v61, v51
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v51, v56, v62, v51
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:1024
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v50, v63, v59, v50
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v50, v9, v60, v50
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v50, v10, v61, v50
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v50, v56, v62, v50
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:1280
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v49, v63, v59, v49
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v49, v9, v60, v49
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v49, v10, v61, v49
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v49, v56, v62, v49
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:1536
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v48, v63, v59, v48
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v48, v9, v60, v48
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v48, v10, v61, v48
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v48, v56, v62, v48
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:1792
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v47, v63, v59, v47
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v47, v9, v60, v47
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v47, v10, v61, v47
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v47, v56, v62, v47
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:2048
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v46, v63, v59, v46
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v46, v9, v60, v46
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v46, v10, v61, v46
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v46, v56, v62, v46
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:2304
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v45, v63, v59, v45
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v45, v9, v60, v45
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v45, v10, v61, v45
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v45, v56, v62, v45
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:2560
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v44, v63, v59, v44
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v44, v9, v60, v44
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v44, v10, v61, v44
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v44, v56, v62, v44
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:2816
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v8, v63, v59, v8
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v8, v9, v60, v8
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v8, v10, v61, v8
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v8, v56, v62, v8
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:3072
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v43, v63, v59, v43
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v43, v9, v60, v43
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v43, v10, v61, v43
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v43, v56, v62, v43
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:3328
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v7, v63, v59, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v9, v60, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v10, v61, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v56, v62, v7
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:3584
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v6, v63, v59, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v9, v60, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v10, v61, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v56, v62, v6
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:3840
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v5, v63, v59, v5
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v5, v9, v60, v5
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v5, v10, v61, v5
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v5, v56, v62, v5
	;;#ASMEND
	v_lshrrev_b32_e32 v9, s12, v57
	v_lshrrev_b32_e32 v56, s13, v57
	v_lshrrev_b32_e32 v10, s12, v58
	v_lshrrev_b32_e32 v57, s13, v58
	;;#ASMSTART
	v_and_or_b32 v9, v9, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v58, v56, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v56, v9, v38
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:16
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v54, v56, v60, v54
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v10, v10, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v59, v57, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v57, v10, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v54, v57, v61, v54
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v58, v58, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v54, v58, v62, v54
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v59, v59, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v54, v59, v63, v54
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:272
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v53, v56, v60, v53
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v53, v57, v61, v53
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v53, v58, v62, v53
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v53, v59, v63, v53
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:528
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v52, v56, v60, v52
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v52, v57, v61, v52
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v52, v58, v62, v52
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v52, v59, v63, v52
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:784
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v51, v56, v60, v51
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v51, v57, v61, v51
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v51, v58, v62, v51
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v51, v59, v63, v51
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:1040
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v50, v56, v60, v50
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v50, v57, v61, v50
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v50, v58, v62, v50
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v50, v59, v63, v50
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:1296
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v49, v56, v60, v49
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v49, v57, v61, v49
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v49, v58, v62, v49
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v49, v59, v63, v49
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:1552
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v48, v56, v60, v48
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v48, v57, v61, v48
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v48, v58, v62, v48
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v48, v59, v63, v48
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:1808
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v47, v56, v60, v47
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v47, v57, v61, v47
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v47, v58, v62, v47
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v47, v59, v63, v47
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:2064
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v46, v56, v60, v46
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v46, v57, v61, v46
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v46, v58, v62, v46
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v46, v59, v63, v46
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:2320
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v45, v56, v60, v45
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v45, v57, v61, v45
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v45, v58, v62, v45
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v45, v59, v63, v45
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:2576
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v44, v56, v60, v44
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v44, v57, v61, v44
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v44, v58, v62, v44
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v44, v59, v63, v44
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:2832
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v8, v56, v60, v8
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v8, v57, v61, v8
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v8, v58, v62, v8
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v8, v59, v63, v8
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:3088
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v43, v56, v60, v43
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v43, v57, v61, v43
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v43, v58, v62, v43
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v43, v59, v63, v43
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:3344
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v7, v56, v60, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v57, v61, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v58, v62, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v59, v63, v7
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:3600
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v6, v56, v60, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v57, v61, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v58, v62, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v59, v63, v6
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:3856
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v5, v56, v60, v5
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v5, v57, v61, v5
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v5, v58, v62, v5
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v5, v59, v63, v5
	;;#ASMEND
	s_cbranch_vccnz .LBB7_11
; %bb.12:                               ;   in Loop: Header=BB7_10 Depth=2
	s_lshl_b32 s12, s11, 3
	s_lshl2_add_u32 s11, s11, 0
	v_bfe_u32 v9, v2, s12, 6
	s_and_b32 s10, s10, exec_lo
	s_cselect_b32 s10, 1, 0
	s_cmp_lg_u32 s10, 1
	v_cvt_f32_ubyte0_e32 v9, v9
	s_mov_b32 s10, 0
	v_mul_f32_e32 v55, v1, v9
	;;#ASMSTART
	v_fma_mix_f32 v26, v55, v54, v26 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v26, v55, v54, v26 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	v_add_nc_u32_e64 v54, 0x1000, s11
	;;#ASMSTART
	v_fma_mix_f32 v18, v55, v46, v18 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v17, v55, v45, v17 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v18, v55, v46, v18 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v17, v55, v45, v17 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[45:46], v54 offset0:32 offset1:36
	v_bfe_u32 v9, v3, s12, 6
	;;#ASMSTART
	v_fma_mix_f32 v25, v55, v53, v25 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v25, v55, v53, v25 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v24, v55, v52, v24 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v23, v55, v51, v23 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	v_cvt_f32_ubyte0_e32 v9, v9
	;;#ASMSTART
	v_fma_mix_f32 v22, v55, v50, v22 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v21, v55, v49, v21 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v20, v55, v48, v20 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v19, v55, v47, v19 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	v_mul_f32_e64 v53, -v42, v9
	;;#ASMSTART
	v_fma_mix_f32 v16, v55, v44, v16 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v15, v55, v8, v15 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v13, v55, v7, v13 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v12, v55, v6, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v11, v55, v5, v11 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[56:57], v54 offset1:4
	;;#ASMSTART
	v_fma_mix_f32 v24, v55, v52, v24 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v23, v55, v51, v23 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[51:52], v54 offset0:8 offset1:12
	;;#ASMSTART
	v_fma_mix_f32 v22, v55, v50, v22 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v21, v55, v49, v21 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[49:50], v54 offset0:16 offset1:20
	;;#ASMSTART
	v_fma_mix_f32 v20, v55, v48, v20 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v19, v55, v47, v19 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[47:48], v54 offset0:24 offset1:28
	s_waitcnt lgkmcnt(4)
	v_fmac_f32_e32 v18, v53, v45
	;;#ASMSTART
	v_fma_mix_f32 v16, v55, v44, v16 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v15, v55, v8, v15 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[44:45], v54 offset0:40 offset1:44
	;;#ASMSTART
	v_fma_mix_f32 v13, v55, v7, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[7:8], v54 offset0:48 offset1:52
	;;#ASMSTART
	v_fma_mix_f32 v12, v55, v6, v12 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v11, v55, v5, v11 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[5:6], v54 offset0:56 offset1:60
	;;#ASMSTART
	v_fma_mix_f32 v14, v55, v43, v14 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v14, v55, v43, v14 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	s_waitcnt lgkmcnt(6)
	v_fmac_f32_e32 v26, v53, v56
	v_fmac_f32_e32 v25, v53, v57
	s_waitcnt lgkmcnt(5)
	v_fmac_f32_e32 v24, v53, v51
	v_fmac_f32_e32 v23, v53, v52
	v_fmac_f32_e32 v17, v53, v46
	s_waitcnt lgkmcnt(4)
	v_fmac_f32_e32 v22, v53, v49
	v_fmac_f32_e32 v21, v53, v50
	s_mov_b32 s11, 1
	s_waitcnt lgkmcnt(3)
	v_fmac_f32_e32 v20, v53, v47
	v_fmac_f32_e32 v19, v53, v48
	s_waitcnt lgkmcnt(2)
	v_fmac_f32_e32 v16, v53, v44
	v_fmac_f32_e32 v15, v53, v45
	s_waitcnt lgkmcnt(1)
	v_fmac_f32_e32 v14, v53, v7
	v_fmac_f32_e32 v13, v53, v8
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v12, v53, v5
	v_fmac_f32_e32 v11, v53, v6
	s_cbranch_scc1 .LBB7_10
; %bb.13:                               ;   in Loop: Header=BB7_2 Depth=1
	s_or_b32 s10, s9, 2
	s_mov_b32 s12, 0
	s_mov_b32 s11, -1
.LBB7_14:                               ;   Parent Loop BB7_2 Depth=1
                                        ; =>  This Loop Header: Depth=2
                                        ;       Child Loop BB7_15 Depth 3
	v_mov_b32_e32 v8, 0
	v_mov_b32_e32 v44, 0
	v_mov_b32_e32 v45, 0
	v_mov_b32_e32 v46, 0
	v_mov_b32_e32 v47, 0
	v_mov_b32_e32 v48, 0
	v_mov_b32_e32 v49, 0
	v_mov_b32_e32 v50, 0
	v_mov_b32_e32 v51, 0
	v_mov_b32_e32 v52, 0
	v_mov_b32_e32 v53, 0
	v_mov_b32_e32 v54, 0
	v_mov_b32_e32 v43, 0
	v_mov_b32_e32 v7, 0
	v_mov_b32_e32 v6, 0
	v_mov_b32_e32 v5, 0
	s_lshl_b32 s13, s12, 2
	s_xor_b32 s11, s11, -1
	s_lshl_b32 s14, s12, 5
	s_or_b32 s15, s13, 8
	s_mov_b32 s21, -1
	s_mov_b32 s17, 0
.LBB7_15:                               ;   Parent Loop BB7_2 Depth=1
                                        ;     Parent Loop BB7_14 Depth=2
                                        ; =>    This Inner Loop Header: Depth=3
	s_and_b32 s16, s21, exec_lo
	s_cselect_b32 s16, 1, 0
	s_or_b32 s21, s17, s10
	s_lshl4_add_u32 s17, s17, s14
	s_mul_hi_i32 s25, s21, s20
	s_mul_i32 s24, s21, s20
	s_lshl1_add_u32 s17, s17, 0
	s_lshl_b64 s[24:25], s[24:25], 4
	s_mov_b32 s21, 0
	v_add_co_u32 v55, vcc_lo, v29, s24
	v_add_co_ci_u32_e32 v56, vcc_lo, s25, v30, vcc_lo
	s_cmp_lg_u32 s16, 1
	s_waitcnt_vscnt null, 0x0
	global_load_dwordx4 v[55:58], v[55:56], off
	s_waitcnt vmcnt(0)
	v_lshrrev_b32_e32 v9, s13, v55
	v_lshrrev_b32_e32 v55, s15, v55
	;;#ASMSTART
	v_and_or_b32 v55, v55, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v63, v55, v38
	;;#ASMEND
	v_mov_b32_e32 v55, s17
	;;#ASMSTART
	v_and_or_b32 v9, v9, v36, v37
	;;#ASMEND
	v_lshrrev_b32_e32 v10, s13, v56
	;;#ASMSTART
	v_and_or_b32 v10, v10, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v9, v9, v38
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:128
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v54, v9, v59, v54
	;;#ASMEND
	v_lshrrev_b32_e32 v56, s15, v56
	;;#ASMSTART
	v_pk_add_f16 v10, v10, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v54, v10, v60, v54
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v56, v56, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v54, v63, v61, v54
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v56, v56, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v54, v56, v62, v54
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:384
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v53, v9, v59, v53
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v53, v10, v60, v53
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v53, v63, v61, v53
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v53, v56, v62, v53
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:640
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v52, v9, v59, v52
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v52, v10, v60, v52
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v52, v63, v61, v52
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v52, v56, v62, v52
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:896
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v51, v9, v59, v51
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v51, v10, v60, v51
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v51, v63, v61, v51
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v51, v56, v62, v51
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:1152
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v50, v9, v59, v50
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v50, v10, v60, v50
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v50, v63, v61, v50
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v50, v56, v62, v50
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:1408
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v49, v9, v59, v49
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v49, v10, v60, v49
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v49, v63, v61, v49
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v49, v56, v62, v49
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:1664
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v48, v9, v59, v48
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v48, v10, v60, v48
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v48, v63, v61, v48
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v48, v56, v62, v48
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:1920
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v47, v9, v59, v47
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v47, v10, v60, v47
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v47, v63, v61, v47
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v47, v56, v62, v47
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:2176
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v46, v9, v59, v46
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v46, v10, v60, v46
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v46, v63, v61, v46
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v46, v56, v62, v46
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:2432
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v45, v9, v59, v45
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v45, v10, v60, v45
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v45, v63, v61, v45
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v45, v56, v62, v45
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:2688
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v44, v9, v59, v44
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v44, v10, v60, v44
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v44, v63, v61, v44
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v44, v56, v62, v44
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:2944
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v8, v9, v59, v8
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v8, v10, v60, v8
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v8, v63, v61, v8
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v8, v56, v62, v8
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:3200
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v43, v9, v59, v43
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v43, v10, v60, v43
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v43, v63, v61, v43
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v43, v56, v62, v43
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:3456
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v7, v9, v59, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v10, v60, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v63, v61, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v56, v62, v7
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:3712
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v6, v9, v59, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v10, v60, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v63, v61, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v56, v62, v6
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:3968
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v5, v9, v59, v5
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v5, v10, v60, v5
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v5, v63, v61, v5
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v5, v56, v62, v5
	;;#ASMEND
	v_lshrrev_b32_e32 v9, s13, v57
	v_lshrrev_b32_e32 v56, s15, v57
	v_lshrrev_b32_e32 v10, s13, v58
	v_lshrrev_b32_e32 v57, s15, v58
	;;#ASMSTART
	v_and_or_b32 v9, v9, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v58, v56, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v56, v9, v38
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:144
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v54, v56, v60, v54
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v10, v10, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v59, v57, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v57, v10, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v54, v57, v61, v54
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v58, v58, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v54, v58, v62, v54
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v59, v59, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v54, v59, v63, v54
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:400
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v53, v56, v60, v53
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v53, v57, v61, v53
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v53, v58, v62, v53
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v53, v59, v63, v53
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:656
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v52, v56, v60, v52
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v52, v57, v61, v52
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v52, v58, v62, v52
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v52, v59, v63, v52
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:912
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v51, v56, v60, v51
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v51, v57, v61, v51
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v51, v58, v62, v51
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v51, v59, v63, v51
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:1168
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v50, v56, v60, v50
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v50, v57, v61, v50
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v50, v58, v62, v50
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v50, v59, v63, v50
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:1424
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v49, v56, v60, v49
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v49, v57, v61, v49
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v49, v58, v62, v49
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v49, v59, v63, v49
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:1680
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v48, v56, v60, v48
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v48, v57, v61, v48
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v48, v58, v62, v48
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v48, v59, v63, v48
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:1936
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v47, v56, v60, v47
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v47, v57, v61, v47
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v47, v58, v62, v47
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v47, v59, v63, v47
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:2192
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v46, v56, v60, v46
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v46, v57, v61, v46
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v46, v58, v62, v46
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v46, v59, v63, v46
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:2448
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v45, v56, v60, v45
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v45, v57, v61, v45
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v45, v58, v62, v45
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v45, v59, v63, v45
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:2704
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v44, v56, v60, v44
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v44, v57, v61, v44
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v44, v58, v62, v44
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v44, v59, v63, v44
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:2960
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v8, v56, v60, v8
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v8, v57, v61, v8
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v8, v58, v62, v8
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v8, v59, v63, v8
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:3216
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v43, v56, v60, v43
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v43, v57, v61, v43
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v43, v58, v62, v43
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v43, v59, v63, v43
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:3472
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v7, v56, v60, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v57, v61, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v58, v62, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v59, v63, v7
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:3728
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v6, v56, v60, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v57, v61, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v58, v62, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v59, v63, v6
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:3984
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v5, v56, v60, v5
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v5, v57, v61, v5
	;;#ASMEND
	s_mov_b32 s17, 1
	;;#ASMSTART
	v_pk_fma_f16 v5, v58, v62, v5
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v5, v59, v63, v5
	;;#ASMEND
	s_cbranch_scc0 .LBB7_15
; %bb.16:                               ;   in Loop: Header=BB7_14 Depth=2
	s_lshl_b32 s13, s12, 3
	s_lshl2_add_u32 s12, s12, 0
	s_or_b32 s13, s13, 16
	s_and_b32 vcc_lo, exec_lo, s11
	v_bfe_u32 v9, v2, s13, 6
	s_mov_b32 s11, 0
	v_cvt_f32_ubyte0_e32 v9, v9
	v_mul_f32_e32 v55, v1, v9
	;;#ASMSTART
	v_fma_mix_f32 v26, v55, v54, v26 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v26, v55, v54, v26 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	v_add_nc_u32_e64 v54, 0x1000, s12
	;;#ASMSTART
	v_fma_mix_f32 v18, v55, v46, v18 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v17, v55, v45, v17 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v18, v55, v46, v18 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v17, v55, v45, v17 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[45:46], v54 offset0:34 offset1:38
	v_bfe_u32 v9, v3, s13, 6
	;;#ASMSTART
	v_fma_mix_f32 v25, v55, v53, v25 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v25, v55, v53, v25 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v24, v55, v52, v24 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v23, v55, v51, v23 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	v_cvt_f32_ubyte0_e32 v9, v9
	;;#ASMSTART
	v_fma_mix_f32 v22, v55, v50, v22 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v21, v55, v49, v21 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v20, v55, v48, v20 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v19, v55, v47, v19 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	v_mul_f32_e64 v53, -v42, v9
	;;#ASMSTART
	v_fma_mix_f32 v16, v55, v44, v16 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v15, v55, v8, v15 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v13, v55, v7, v13 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v12, v55, v6, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v11, v55, v5, v11 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[56:57], v54 offset0:2 offset1:6
	;;#ASMSTART
	v_fma_mix_f32 v24, v55, v52, v24 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v23, v55, v51, v23 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[51:52], v54 offset0:10 offset1:14
	;;#ASMSTART
	v_fma_mix_f32 v22, v55, v50, v22 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v21, v55, v49, v21 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[49:50], v54 offset0:18 offset1:22
	;;#ASMSTART
	v_fma_mix_f32 v20, v55, v48, v20 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v19, v55, v47, v19 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[47:48], v54 offset0:26 offset1:30
	s_waitcnt lgkmcnt(4)
	v_fmac_f32_e32 v18, v53, v45
	;;#ASMSTART
	v_fma_mix_f32 v16, v55, v44, v16 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v15, v55, v8, v15 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[44:45], v54 offset0:42 offset1:46
	;;#ASMSTART
	v_fma_mix_f32 v13, v55, v7, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[7:8], v54 offset0:50 offset1:54
	;;#ASMSTART
	v_fma_mix_f32 v12, v55, v6, v12 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v11, v55, v5, v11 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[5:6], v54 offset0:58 offset1:62
	;;#ASMSTART
	v_fma_mix_f32 v14, v55, v43, v14 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v14, v55, v43, v14 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	s_waitcnt lgkmcnt(6)
	v_fmac_f32_e32 v26, v53, v56
	v_fmac_f32_e32 v25, v53, v57
	s_waitcnt lgkmcnt(5)
	v_fmac_f32_e32 v24, v53, v51
	v_fmac_f32_e32 v23, v53, v52
	v_fmac_f32_e32 v17, v53, v46
	s_waitcnt lgkmcnt(4)
	v_fmac_f32_e32 v22, v53, v49
	v_fmac_f32_e32 v21, v53, v50
	s_mov_b32 s12, 1
	s_waitcnt lgkmcnt(3)
	v_fmac_f32_e32 v20, v53, v47
	v_fmac_f32_e32 v19, v53, v48
	s_waitcnt lgkmcnt(2)
	v_fmac_f32_e32 v16, v53, v44
	v_fmac_f32_e32 v15, v53, v45
	s_waitcnt lgkmcnt(1)
	v_fmac_f32_e32 v14, v53, v7
	v_fmac_f32_e32 v13, v53, v8
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v12, v53, v5
	v_fmac_f32_e32 v11, v53, v6
	s_cbranch_vccz .LBB7_14
; %bb.17:                               ;   in Loop: Header=BB7_2 Depth=1
	s_barrier
	s_waitcnt_vscnt null, 0x0
	buffer_gl0_inv
	s_and_saveexec_b32 s10, s1
	s_cbranch_execz .LBB7_24
; %bb.18:                               ;   in Loop: Header=BB7_2 Depth=1
	v_cmp_lt_u32_e32 vcc_lo, v39, v40
	s_lshl_b32 s12, s6, 8
	v_mov_b32_e32 v47, v0
	s_ashr_i32 s13, s12, 31
	s_lshl_b64 s[12:13], s[12:13], 2
	v_cndmask_b32_e32 v5, v34, v39, vcc_lo
	v_cmp_lt_u32_e32 vcc_lo, v41, v40
	v_lshlrev_b32_e32 v45, 2, v5
	v_cndmask_b32_e32 v6, v34, v41, vcc_lo
	v_add_co_u32 v43, vcc_lo, v31, s12
	v_add_co_ci_u32_e32 v44, vcc_lo, s13, v32, vcc_lo
	v_lshlrev_b32_e32 v46, 2, v6
	s_branch .LBB7_20
.LBB7_19:                               ;   in Loop: Header=BB7_20 Depth=2
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s12
	v_add_nc_u32_e32 v5, 0x80, v47
	v_cmp_lt_u32_e32 vcc_lo, 0x7f, v47
	v_mov_b32_e32 v47, v5
	s_or_b32 s11, vcc_lo, s11
	s_andn2_b32 exec_lo, exec_lo, s11
	s_cbranch_execz .LBB7_24
.LBB7_20:                               ;   Parent Loop BB7_2 Depth=1
                                        ; =>  This Inner Loop Header: Depth=2
	v_lshrrev_b32_e32 v48, 4, v47
	v_mov_b32_e32 v5, 0
	v_mov_b32_e32 v49, 0
	v_mov_b32_e32 v6, 0
	v_mov_b32_e32 v7, 0
	s_waitcnt lgkmcnt(1)
	v_add_nc_u32_e32 v50, s5, v48
	v_mov_b32_e32 v8, 0
	v_cmp_gt_i32_e32 vcc_lo, s22, v50
	s_and_saveexec_b32 s12, vcc_lo
	s_cbranch_execz .LBB7_22
; %bb.21:                               ;   in Loop: Header=BB7_20 Depth=2
	v_mad_i64_i32 v[5:6], s13, v50, s3, 0
	v_lshlrev_b64 v[5:6], 2, v[5:6]
	v_add_co_u32 v49, vcc_lo, v43, v5
	v_add_co_ci_u32_e32 v50, vcc_lo, v44, v6, vcc_lo
	s_clause 0x1
	s_waitcnt_vscnt null, 0x0
	global_load_dwordx4 v[5:8], v[49:50], off offset:512
	global_load_dwordx4 v[49:52], v[49:50], off offset:528
	s_waitcnt vmcnt(1)
	v_cvt_f16_f32_e32 v9, v5
	v_cvt_f16_f32_e32 v10, v7
	s_waitcnt vmcnt(0)
	v_cvt_f16_f32_e32 v53, v49
	v_cvt_f16_f32_e32 v55, v6
	v_add_f32_e32 v5, v5, v6
	v_add_f32_e32 v6, v7, v8
	v_add_f32_e32 v7, v49, v50
	v_add_f32_e32 v49, v51, v52
	v_cvt_f16_f32_e32 v54, v51
	v_cvt_f16_f32_e32 v8, v8
	v_cvt_f16_f32_e32 v50, v50
	v_cvt_f16_f32_e32 v51, v52
	v_add_f32_e32 v52, v5, v6
	v_add_f32_e32 v49, v7, v49
	v_pack_b32_f16 v5, v9, v10
	v_pack_b32_f16 v6, v53, v54
	v_pack_b32_f16 v7, v55, v8
	v_pack_b32_f16 v8, v50, v51
	v_add_f32_e32 v49, v52, v49
.LBB7_22:                               ;   in Loop: Header=BB7_20 Depth=2
	s_or_b32 exec_lo, exec_lo, s12
	s_waitcnt_vscnt null, 0x0
	ds_bpermute_b32 v9, v45, v49
	s_waitcnt lgkmcnt(0)
	v_add_f32_e32 v49, v49, v9
	v_lshl_add_u32 v9, v48, 8, v33
	ds_bpermute_b32 v50, v46, v49
	ds_write_b128 v9, v[5:8]
	s_and_saveexec_b32 s12, s2
	s_cbranch_execz .LBB7_19
; %bb.23:                               ;   in Loop: Header=BB7_20 Depth=2
	v_and_b32_e32 v5, 0x7ffffff0, v47
	s_waitcnt lgkmcnt(1)
	v_add_f32_e32 v6, v49, v50
	v_add_nc_u32_e32 v5, v35, v5
	ds_write_b32 v5, v6 offset:4096
	s_branch .LBB7_19
.LBB7_24:                               ;   in Loop: Header=BB7_2 Depth=1
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s10
	s_or_b32 s10, s9, 4
	s_mov_b32 s12, 0
	s_mov_b32 s11, -1
	s_waitcnt lgkmcnt(0)
	s_barrier
	s_waitcnt_vscnt null, 0x0
	buffer_gl0_inv
.LBB7_25:                               ;   Parent Loop BB7_2 Depth=1
                                        ; =>  This Loop Header: Depth=2
                                        ;       Child Loop BB7_26 Depth 3
	v_mov_b32_e32 v8, 0
	v_mov_b32_e32 v44, 0
	v_mov_b32_e32 v45, 0
	v_mov_b32_e32 v46, 0
	v_mov_b32_e32 v47, 0
	v_mov_b32_e32 v48, 0
	v_mov_b32_e32 v49, 0
	v_mov_b32_e32 v50, 0
	v_mov_b32_e32 v51, 0
	v_mov_b32_e32 v52, 0
	v_mov_b32_e32 v53, 0
	v_mov_b32_e32 v54, 0
	v_mov_b32_e32 v43, 0
	v_mov_b32_e32 v7, 0
	v_mov_b32_e32 v6, 0
	v_mov_b32_e32 v5, 0
	s_lshl_b32 s13, s12, 2
	s_lshl_b32 s15, s12, 5
	s_xor_b32 s11, s11, -1
	s_or_b32 s14, s13, 8
	s_lshl_b32 s15, s15, 1
	s_mov_b32 s16, -1
	s_mov_b32 s17, 0
.LBB7_26:                               ;   Parent Loop BB7_2 Depth=1
                                        ;     Parent Loop BB7_25 Depth=2
                                        ; =>    This Inner Loop Header: Depth=3
	s_or_b32 s21, s17, s10
	s_lshl_b32 s17, s17, 5
	s_mul_hi_i32 s25, s21, s20
	s_mul_i32 s24, s21, s20
	s_or_b32 s17, s17, s15
	s_lshl_b64 s[24:25], s[24:25], 4
	v_add_co_u32 v55, vcc_lo, v29, s24
	v_add_co_ci_u32_e32 v56, vcc_lo, s25, v30, vcc_lo
	s_and_b32 vcc_lo, exec_lo, s16
	s_mov_b32 s16, 0
	s_waitcnt_vscnt null, 0x0
	global_load_dwordx4 v[55:58], v[55:56], off
	s_waitcnt vmcnt(0)
	v_lshrrev_b32_e32 v9, s13, v55
	v_lshrrev_b32_e32 v55, s14, v55
	;;#ASMSTART
	v_and_or_b32 v55, v55, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v63, v55, v38
	;;#ASMEND
	v_mov_b32_e32 v55, s17
	;;#ASMSTART
	v_and_or_b32 v9, v9, v36, v37
	;;#ASMEND
	v_lshrrev_b32_e32 v10, s13, v56
	;;#ASMSTART
	v_and_or_b32 v10, v10, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v9, v9, v38
	;;#ASMEND
	ds_read_b128 v[59:62], v55
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v54, v9, v59, v54
	;;#ASMEND
	v_lshrrev_b32_e32 v56, s14, v56
	;;#ASMSTART
	v_pk_add_f16 v10, v10, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v54, v10, v60, v54
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v56, v56, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v54, v63, v61, v54
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v56, v56, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v54, v56, v62, v54
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:256
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v53, v9, v59, v53
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v53, v10, v60, v53
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v53, v63, v61, v53
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v53, v56, v62, v53
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:512
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v52, v9, v59, v52
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v52, v10, v60, v52
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v52, v63, v61, v52
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v52, v56, v62, v52
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:768
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v51, v9, v59, v51
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v51, v10, v60, v51
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v51, v63, v61, v51
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v51, v56, v62, v51
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:1024
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v50, v9, v59, v50
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v50, v10, v60, v50
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v50, v63, v61, v50
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v50, v56, v62, v50
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:1280
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v49, v9, v59, v49
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v49, v10, v60, v49
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v49, v63, v61, v49
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v49, v56, v62, v49
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:1536
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v48, v9, v59, v48
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v48, v10, v60, v48
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v48, v63, v61, v48
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v48, v56, v62, v48
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:1792
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v47, v9, v59, v47
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v47, v10, v60, v47
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v47, v63, v61, v47
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v47, v56, v62, v47
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:2048
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v46, v9, v59, v46
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v46, v10, v60, v46
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v46, v63, v61, v46
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v46, v56, v62, v46
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:2304
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v45, v9, v59, v45
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v45, v10, v60, v45
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v45, v63, v61, v45
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v45, v56, v62, v45
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:2560
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v44, v9, v59, v44
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v44, v10, v60, v44
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v44, v63, v61, v44
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v44, v56, v62, v44
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:2816
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v8, v9, v59, v8
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v8, v10, v60, v8
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v8, v63, v61, v8
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v8, v56, v62, v8
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:3072
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v43, v9, v59, v43
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v43, v10, v60, v43
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v43, v63, v61, v43
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v43, v56, v62, v43
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:3328
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v7, v9, v59, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v10, v60, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v63, v61, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v56, v62, v7
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:3584
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v6, v9, v59, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v10, v60, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v63, v61, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v56, v62, v6
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:3840
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v5, v9, v59, v5
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v5, v10, v60, v5
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v5, v63, v61, v5
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v5, v56, v62, v5
	;;#ASMEND
	v_lshrrev_b32_e32 v9, s13, v57
	v_lshrrev_b32_e32 v56, s14, v57
	v_lshrrev_b32_e32 v10, s13, v58
	v_lshrrev_b32_e32 v57, s14, v58
	;;#ASMSTART
	v_and_or_b32 v9, v9, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v58, v56, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v56, v9, v38
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:16
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v54, v56, v60, v54
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v10, v10, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v59, v57, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v57, v10, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v54, v57, v61, v54
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v58, v58, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v54, v58, v62, v54
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v59, v59, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v54, v59, v63, v54
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:272
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v53, v56, v60, v53
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v53, v57, v61, v53
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v53, v58, v62, v53
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v53, v59, v63, v53
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:528
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v52, v56, v60, v52
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v52, v57, v61, v52
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v52, v58, v62, v52
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v52, v59, v63, v52
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:784
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v51, v56, v60, v51
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v51, v57, v61, v51
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v51, v58, v62, v51
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v51, v59, v63, v51
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:1040
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v50, v56, v60, v50
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v50, v57, v61, v50
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v50, v58, v62, v50
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v50, v59, v63, v50
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:1296
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v49, v56, v60, v49
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v49, v57, v61, v49
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v49, v58, v62, v49
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v49, v59, v63, v49
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:1552
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v48, v56, v60, v48
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v48, v57, v61, v48
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v48, v58, v62, v48
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v48, v59, v63, v48
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:1808
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v47, v56, v60, v47
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v47, v57, v61, v47
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v47, v58, v62, v47
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v47, v59, v63, v47
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:2064
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v46, v56, v60, v46
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v46, v57, v61, v46
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v46, v58, v62, v46
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v46, v59, v63, v46
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:2320
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v45, v56, v60, v45
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v45, v57, v61, v45
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v45, v58, v62, v45
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v45, v59, v63, v45
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:2576
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v44, v56, v60, v44
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v44, v57, v61, v44
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v44, v58, v62, v44
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v44, v59, v63, v44
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:2832
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v8, v56, v60, v8
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v8, v57, v61, v8
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v8, v58, v62, v8
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v8, v59, v63, v8
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:3088
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v43, v56, v60, v43
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v43, v57, v61, v43
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v43, v58, v62, v43
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v43, v59, v63, v43
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:3344
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v7, v56, v60, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v57, v61, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v58, v62, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v59, v63, v7
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:3600
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v6, v56, v60, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v57, v61, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v58, v62, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v59, v63, v6
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:3856
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v5, v56, v60, v5
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v5, v57, v61, v5
	;;#ASMEND
	s_mov_b32 s17, 1
	;;#ASMSTART
	v_pk_fma_f16 v5, v58, v62, v5
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v5, v59, v63, v5
	;;#ASMEND
	s_cbranch_vccnz .LBB7_26
; %bb.27:                               ;   in Loop: Header=BB7_25 Depth=2
	s_lshl_b32 s13, s12, 3
	s_lshl2_add_u32 s12, s12, 0
	s_or_b32 s14, s13, 6
	v_bfe_u32 v10, v4, s13, 4
	v_lshrrev_b32_e32 v9, s14, v2
	s_or_b32 s13, s13, 4
	s_and_b32 s11, s11, exec_lo
	v_bfe_u32 v55, v4, s13, 4
	s_cselect_b32 s11, 1, 0
	v_lshlrev_b32_e32 v9, 4, v9
	s_cmp_lg_u32 s11, 1
	s_mov_b32 s11, 0
	v_and_or_b32 v9, v9, 48, v10
	v_lshrrev_b32_e32 v10, s14, v3
	v_cvt_f32_ubyte0_e32 v9, v9
	v_lshlrev_b32_e32 v10, 4, v10
	v_and_or_b32 v10, v10, 48, v55
	v_mul_f32_e32 v55, v1, v9
	;;#ASMSTART
	v_fma_mix_f32 v26, v55, v54, v26 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v26, v55, v54, v26 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	v_add_nc_u32_e64 v54, 0x1000, s12
	;;#ASMSTART
	v_fma_mix_f32 v18, v55, v46, v18 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v17, v55, v45, v17 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v18, v55, v46, v18 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v17, v55, v45, v17 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[45:46], v54 offset0:32 offset1:36
	v_cvt_f32_ubyte0_e32 v9, v10
	;;#ASMSTART
	v_fma_mix_f32 v25, v55, v53, v25 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v25, v55, v53, v25 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v24, v55, v52, v24 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v23, v55, v51, v23 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	v_mul_f32_e64 v53, -v42, v9
	;;#ASMSTART
	v_fma_mix_f32 v22, v55, v50, v22 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v21, v55, v49, v21 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v20, v55, v48, v20 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v19, v55, v47, v19 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v16, v55, v44, v16 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v15, v55, v8, v15 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v13, v55, v7, v13 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v12, v55, v6, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v11, v55, v5, v11 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[56:57], v54 offset1:4
	;;#ASMSTART
	v_fma_mix_f32 v24, v55, v52, v24 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v23, v55, v51, v23 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[51:52], v54 offset0:8 offset1:12
	;;#ASMSTART
	v_fma_mix_f32 v22, v55, v50, v22 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v21, v55, v49, v21 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[49:50], v54 offset0:16 offset1:20
	;;#ASMSTART
	v_fma_mix_f32 v20, v55, v48, v20 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v19, v55, v47, v19 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[47:48], v54 offset0:24 offset1:28
	s_waitcnt lgkmcnt(4)
	v_fmac_f32_e32 v18, v53, v45
	;;#ASMSTART
	v_fma_mix_f32 v16, v55, v44, v16 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v15, v55, v8, v15 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[44:45], v54 offset0:40 offset1:44
	;;#ASMSTART
	v_fma_mix_f32 v13, v55, v7, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[7:8], v54 offset0:48 offset1:52
	;;#ASMSTART
	v_fma_mix_f32 v12, v55, v6, v12 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v11, v55, v5, v11 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[5:6], v54 offset0:56 offset1:60
	;;#ASMSTART
	v_fma_mix_f32 v14, v55, v43, v14 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v14, v55, v43, v14 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	s_waitcnt lgkmcnt(6)
	v_fmac_f32_e32 v26, v53, v56
	v_fmac_f32_e32 v25, v53, v57
	s_waitcnt lgkmcnt(5)
	v_fmac_f32_e32 v24, v53, v51
	v_fmac_f32_e32 v23, v53, v52
	v_fmac_f32_e32 v17, v53, v46
	s_waitcnt lgkmcnt(4)
	v_fmac_f32_e32 v22, v53, v49
	v_fmac_f32_e32 v21, v53, v50
	s_mov_b32 s12, 1
	s_waitcnt lgkmcnt(3)
	v_fmac_f32_e32 v20, v53, v47
	v_fmac_f32_e32 v19, v53, v48
	s_waitcnt lgkmcnt(2)
	v_fmac_f32_e32 v16, v53, v44
	v_fmac_f32_e32 v15, v53, v45
	s_waitcnt lgkmcnt(1)
	v_fmac_f32_e32 v14, v53, v7
	v_fmac_f32_e32 v13, v53, v8
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v12, v53, v5
	v_fmac_f32_e32 v11, v53, v6
	s_cbranch_scc1 .LBB7_25
; %bb.28:                               ;   in Loop: Header=BB7_2 Depth=1
	s_or_b32 s9, s9, 6
	s_mov_b32 s10, -1
.LBB7_29:                               ;   Parent Loop BB7_2 Depth=1
                                        ; =>  This Loop Header: Depth=2
                                        ;       Child Loop BB7_30 Depth 3
	v_mov_b32_e32 v8, 0
	v_mov_b32_e32 v44, 0
	v_mov_b32_e32 v45, 0
	v_mov_b32_e32 v46, 0
	v_mov_b32_e32 v47, 0
	v_mov_b32_e32 v48, 0
	v_mov_b32_e32 v49, 0
	v_mov_b32_e32 v50, 0
	v_mov_b32_e32 v51, 0
	v_mov_b32_e32 v52, 0
	v_mov_b32_e32 v53, 0
	v_mov_b32_e32 v54, 0
	v_mov_b32_e32 v43, 0
	v_mov_b32_e32 v7, 0
	v_mov_b32_e32 v6, 0
	v_mov_b32_e32 v5, 0
	s_lshl_b32 s12, s11, 2
	s_xor_b32 s10, s10, -1
	s_lshl_b32 s13, s11, 5
	s_or_b32 s14, s12, 8
	s_mov_b32 s17, -1
	s_mov_b32 s16, 0
.LBB7_30:                               ;   Parent Loop BB7_2 Depth=1
                                        ;     Parent Loop BB7_29 Depth=2
                                        ; =>    This Inner Loop Header: Depth=3
	s_and_b32 s15, s17, exec_lo
	s_cselect_b32 s15, 1, 0
	s_or_b32 s21, s16, s9
	s_lshl4_add_u32 s23, s16, s13
	s_mul_hi_i32 s17, s21, s20
	s_mul_i32 s16, s21, s20
	s_lshl1_add_u32 s21, s23, 0
	s_lshl_b64 s[16:17], s[16:17], 4
	s_cmp_lg_u32 s15, 1
	v_add_co_u32 v55, vcc_lo, v29, s16
	v_add_co_ci_u32_e32 v56, vcc_lo, s17, v30, vcc_lo
	s_mov_b32 s17, 0
	s_mov_b32 s16, 1
	s_waitcnt_vscnt null, 0x0
	global_load_dwordx4 v[55:58], v[55:56], off
	s_waitcnt vmcnt(0)
	v_lshrrev_b32_e32 v9, s12, v55
	v_lshrrev_b32_e32 v55, s14, v55
	;;#ASMSTART
	v_and_or_b32 v55, v55, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v63, v55, v38
	;;#ASMEND
	v_mov_b32_e32 v55, s21
	;;#ASMSTART
	v_and_or_b32 v9, v9, v36, v37
	;;#ASMEND
	v_lshrrev_b32_e32 v10, s12, v56
	;;#ASMSTART
	v_and_or_b32 v10, v10, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v9, v9, v38
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:128
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v54, v9, v59, v54
	;;#ASMEND
	v_lshrrev_b32_e32 v56, s14, v56
	;;#ASMSTART
	v_pk_add_f16 v10, v10, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v54, v10, v60, v54
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v56, v56, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v54, v63, v61, v54
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v56, v56, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v54, v56, v62, v54
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:384
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v53, v9, v59, v53
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v53, v10, v60, v53
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v53, v63, v61, v53
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v53, v56, v62, v53
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:640
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v52, v9, v59, v52
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v52, v10, v60, v52
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v52, v63, v61, v52
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v52, v56, v62, v52
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:896
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v51, v9, v59, v51
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v51, v10, v60, v51
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v51, v63, v61, v51
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v51, v56, v62, v51
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:1152
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v50, v9, v59, v50
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v50, v10, v60, v50
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v50, v63, v61, v50
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v50, v56, v62, v50
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:1408
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v49, v9, v59, v49
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v49, v10, v60, v49
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v49, v63, v61, v49
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v49, v56, v62, v49
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:1664
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v48, v9, v59, v48
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v48, v10, v60, v48
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v48, v63, v61, v48
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v48, v56, v62, v48
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:1920
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v47, v9, v59, v47
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v47, v10, v60, v47
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v47, v63, v61, v47
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v47, v56, v62, v47
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:2176
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v46, v9, v59, v46
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v46, v10, v60, v46
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v46, v63, v61, v46
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v46, v56, v62, v46
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:2432
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v45, v9, v59, v45
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v45, v10, v60, v45
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v45, v63, v61, v45
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v45, v56, v62, v45
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:2688
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v44, v9, v59, v44
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v44, v10, v60, v44
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v44, v63, v61, v44
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v44, v56, v62, v44
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:2944
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v8, v9, v59, v8
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v8, v10, v60, v8
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v8, v63, v61, v8
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v8, v56, v62, v8
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:3200
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v43, v9, v59, v43
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v43, v10, v60, v43
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v43, v63, v61, v43
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v43, v56, v62, v43
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:3456
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v7, v9, v59, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v10, v60, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v63, v61, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v56, v62, v7
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:3712
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v6, v9, v59, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v10, v60, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v63, v61, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v56, v62, v6
	;;#ASMEND
	ds_read_b128 v[59:62], v55 offset:3968
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v5, v9, v59, v5
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v5, v10, v60, v5
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v5, v63, v61, v5
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v5, v56, v62, v5
	;;#ASMEND
	v_lshrrev_b32_e32 v9, s12, v57
	v_lshrrev_b32_e32 v56, s14, v57
	v_lshrrev_b32_e32 v10, s12, v58
	v_lshrrev_b32_e32 v57, s14, v58
	;;#ASMSTART
	v_and_or_b32 v9, v9, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v58, v56, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v56, v9, v38
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:144
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v54, v56, v60, v54
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v10, v10, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v59, v57, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v57, v10, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v54, v57, v61, v54
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v58, v58, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v54, v58, v62, v54
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v59, v59, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v54, v59, v63, v54
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:400
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v53, v56, v60, v53
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v53, v57, v61, v53
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v53, v58, v62, v53
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v53, v59, v63, v53
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:656
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v52, v56, v60, v52
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v52, v57, v61, v52
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v52, v58, v62, v52
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v52, v59, v63, v52
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:912
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v51, v56, v60, v51
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v51, v57, v61, v51
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v51, v58, v62, v51
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v51, v59, v63, v51
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:1168
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v50, v56, v60, v50
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v50, v57, v61, v50
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v50, v58, v62, v50
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v50, v59, v63, v50
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:1424
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v49, v56, v60, v49
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v49, v57, v61, v49
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v49, v58, v62, v49
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v49, v59, v63, v49
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:1680
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v48, v56, v60, v48
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v48, v57, v61, v48
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v48, v58, v62, v48
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v48, v59, v63, v48
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:1936
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v47, v56, v60, v47
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v47, v57, v61, v47
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v47, v58, v62, v47
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v47, v59, v63, v47
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:2192
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v46, v56, v60, v46
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v46, v57, v61, v46
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v46, v58, v62, v46
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v46, v59, v63, v46
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:2448
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v45, v56, v60, v45
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v45, v57, v61, v45
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v45, v58, v62, v45
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v45, v59, v63, v45
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:2704
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v44, v56, v60, v44
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v44, v57, v61, v44
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v44, v58, v62, v44
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v44, v59, v63, v44
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:2960
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v8, v56, v60, v8
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v8, v57, v61, v8
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v8, v58, v62, v8
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v8, v59, v63, v8
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:3216
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v43, v56, v60, v43
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v43, v57, v61, v43
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v43, v58, v62, v43
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v43, v59, v63, v43
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:3472
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v7, v56, v60, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v57, v61, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v58, v62, v7
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v7, v59, v63, v7
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:3728
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v6, v56, v60, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v57, v61, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v58, v62, v6
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v6, v59, v63, v6
	;;#ASMEND
	ds_read_b128 v[60:63], v55 offset:3984
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_pk_fma_f16 v5, v56, v60, v5
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v5, v57, v61, v5
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v5, v58, v62, v5
	;;#ASMEND
	;;#ASMSTART
	v_pk_fma_f16 v5, v59, v63, v5
	;;#ASMEND
	s_cbranch_scc0 .LBB7_30
; %bb.31:                               ;   in Loop: Header=BB7_29 Depth=2
	s_lshl_b32 s12, s11, 3
	s_lshl2_add_u32 s11, s11, 0
	s_or_b32 s13, s12, 22
	s_or_b32 s14, s12, 16
	v_lshrrev_b32_e32 v9, s13, v2
	v_bfe_u32 v10, v4, s14, 4
	s_or_b32 s12, s12, 20
	s_and_b32 vcc_lo, exec_lo, s10
	v_bfe_u32 v55, v4, s12, 4
	v_lshlrev_b32_e32 v9, 4, v9
	s_mov_b32 s10, 0
	v_and_or_b32 v9, v9, 48, v10
	v_lshrrev_b32_e32 v10, s13, v3
	v_cvt_f32_ubyte0_e32 v9, v9
	v_lshlrev_b32_e32 v10, 4, v10
	v_and_or_b32 v10, v10, 48, v55
	v_mul_f32_e32 v55, v1, v9
	;;#ASMSTART
	v_fma_mix_f32 v26, v55, v54, v26 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v26, v55, v54, v26 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	v_add_nc_u32_e64 v54, 0x1000, s11
	;;#ASMSTART
	v_fma_mix_f32 v18, v55, v46, v18 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v17, v55, v45, v17 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v18, v55, v46, v18 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v17, v55, v45, v17 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[45:46], v54 offset0:34 offset1:38
	v_cvt_f32_ubyte0_e32 v9, v10
	;;#ASMSTART
	v_fma_mix_f32 v25, v55, v53, v25 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v25, v55, v53, v25 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v24, v55, v52, v24 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v23, v55, v51, v23 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	v_mul_f32_e64 v53, -v42, v9
	;;#ASMSTART
	v_fma_mix_f32 v22, v55, v50, v22 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v21, v55, v49, v21 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v20, v55, v48, v20 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v19, v55, v47, v19 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v16, v55, v44, v16 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v15, v55, v8, v15 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v13, v55, v7, v13 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v12, v55, v6, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v11, v55, v5, v11 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[56:57], v54 offset0:2 offset1:6
	;;#ASMSTART
	v_fma_mix_f32 v24, v55, v52, v24 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v23, v55, v51, v23 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[51:52], v54 offset0:10 offset1:14
	;;#ASMSTART
	v_fma_mix_f32 v22, v55, v50, v22 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v21, v55, v49, v21 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[49:50], v54 offset0:18 offset1:22
	;;#ASMSTART
	v_fma_mix_f32 v20, v55, v48, v20 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v19, v55, v47, v19 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[47:48], v54 offset0:26 offset1:30
	s_waitcnt lgkmcnt(4)
	v_fmac_f32_e32 v18, v53, v45
	;;#ASMSTART
	v_fma_mix_f32 v16, v55, v44, v16 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v15, v55, v8, v15 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[44:45], v54 offset0:42 offset1:46
	;;#ASMSTART
	v_fma_mix_f32 v13, v55, v7, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[7:8], v54 offset0:50 offset1:54
	;;#ASMSTART
	v_fma_mix_f32 v12, v55, v6, v12 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v11, v55, v5, v11 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	ds_read2_b32 v[5:6], v54 offset0:58 offset1:62
	;;#ASMSTART
	v_fma_mix_f32 v14, v55, v43, v14 op_sel:[0,0,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v14, v55, v43, v14 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	;;#ASMEND
	s_waitcnt lgkmcnt(6)
	v_fmac_f32_e32 v26, v53, v56
	v_fmac_f32_e32 v25, v53, v57
	s_waitcnt lgkmcnt(5)
	v_fmac_f32_e32 v24, v53, v51
	v_fmac_f32_e32 v23, v53, v52
	v_fmac_f32_e32 v17, v53, v46
	s_waitcnt lgkmcnt(4)
	v_fmac_f32_e32 v22, v53, v49
	v_fmac_f32_e32 v21, v53, v50
	s_mov_b32 s11, 1
	s_waitcnt lgkmcnt(3)
	v_fmac_f32_e32 v20, v53, v47
	v_fmac_f32_e32 v19, v53, v48
	s_waitcnt lgkmcnt(2)
	v_fmac_f32_e32 v16, v53, v44
	v_fmac_f32_e32 v15, v53, v45
	s_waitcnt lgkmcnt(1)
	v_fmac_f32_e32 v14, v53, v7
	v_fmac_f32_e32 v13, v53, v8
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v12, v53, v5
	v_fmac_f32_e32 v11, v53, v6
	s_cbranch_vccz .LBB7_29
; %bb.32:                               ;   in Loop: Header=BB7_2 Depth=1
	s_add_i32 s6, s6, 1
	s_cmp_eq_u32 s6, s7
	s_cbranch_scc0 .LBB7_2
; %bb.33:
	s_clause 0x1                            ; 8-byte Folded Reload
	s_waitcnt_vscnt null, 0x0
	buffer_load_dword v1, off, s[28:31], 0
	buffer_load_dword v2, off, s[28:31], 0 offset:4
.LBB7_34:
	s_waitcnt vmcnt(0)
	v_lshlrev_b64 v[0:1], 2, v[1:2]
	s_cmp_lt_i32 s5, s22
	s_mul_hi_i32 s1, s22, s8
	s_cselect_b32 s3, -1, 0
	s_mul_i32 s2, s22, s8
	s_and_b32 s6, s0, s3
	v_add_co_u32 v0, vcc_lo, s18, v0
	v_add_co_ci_u32_e32 v1, vcc_lo, s19, v1, vcc_lo
	s_and_saveexec_b32 s3, s6
	s_cbranch_execz .LBB7_36
; %bb.35:
	s_ashr_i32 s6, s5, 31
	s_add_u32 s7, s2, s5
	s_addc_u32 s6, s1, s6
	s_mul_i32 s8, s7, s4
	s_mul_hi_u32 s9, s7, s20
	s_add_i32 s8, s9, s8
	s_mul_i32 s9, s6, s20
	s_mul_i32 s6, s7, s20
	s_add_i32 s7, s8, s9
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v26, off
.LBB7_36:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s3
	s_or_b32 s6, s5, 1
	s_cmp_lt_i32 s6, s22
	s_cselect_b32 s3, -1, 0
	s_and_b32 s7, s0, s3
	s_and_saveexec_b32 s3, s7
	s_cbranch_execz .LBB7_38
; %bb.37:
	s_ashr_i32 s7, s6, 31
	s_add_u32 s6, s2, s6
	s_addc_u32 s7, s1, s7
	s_mul_i32 s8, s6, s4
	s_mul_hi_u32 s9, s6, s20
	s_mul_i32 s7, s7, s20
	s_add_i32 s8, s9, s8
	s_mul_i32 s6, s6, s20
	s_add_i32 s7, s8, s7
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v25, off
.LBB7_38:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s3
	s_or_b32 s6, s5, 2
	s_cmp_lt_i32 s6, s22
	s_cselect_b32 s3, -1, 0
	s_and_b32 s7, s0, s3
	s_and_saveexec_b32 s3, s7
	s_cbranch_execz .LBB7_40
; %bb.39:
	s_ashr_i32 s7, s6, 31
	s_add_u32 s6, s2, s6
	s_addc_u32 s7, s1, s7
	s_mul_i32 s8, s6, s4
	s_mul_hi_u32 s9, s6, s20
	s_mul_i32 s7, s7, s20
	s_add_i32 s8, s9, s8
	s_mul_i32 s6, s6, s20
	s_add_i32 s7, s8, s7
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v24, off
.LBB7_40:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s3
	s_or_b32 s6, s5, 3
	s_cmp_lt_i32 s6, s22
	s_cselect_b32 s3, -1, 0
	s_and_b32 s7, s0, s3
	s_and_saveexec_b32 s3, s7
	s_cbranch_execz .LBB7_42
; %bb.41:
	s_ashr_i32 s7, s6, 31
	s_add_u32 s6, s2, s6
	s_addc_u32 s7, s1, s7
	s_mul_i32 s8, s6, s4
	s_mul_hi_u32 s9, s6, s20
	s_mul_i32 s7, s7, s20
	s_add_i32 s8, s9, s8
	s_mul_i32 s6, s6, s20
	s_add_i32 s7, s8, s7
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v23, off
.LBB7_42:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s3
	s_or_b32 s6, s5, 4
	s_cmp_lt_i32 s6, s22
	s_cselect_b32 s3, -1, 0
	s_and_b32 s7, s0, s3
	s_and_saveexec_b32 s3, s7
	s_cbranch_execz .LBB7_44
; %bb.43:
	s_ashr_i32 s7, s6, 31
	s_add_u32 s6, s2, s6
	s_addc_u32 s7, s1, s7
	s_mul_i32 s8, s6, s4
	s_mul_hi_u32 s9, s6, s20
	s_mul_i32 s7, s7, s20
	s_add_i32 s8, s9, s8
	s_mul_i32 s6, s6, s20
	s_add_i32 s7, s8, s7
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v22, off
.LBB7_44:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s3
	s_or_b32 s6, s5, 5
	s_cmp_lt_i32 s6, s22
	s_cselect_b32 s3, -1, 0
	s_and_b32 s7, s0, s3
	s_and_saveexec_b32 s3, s7
	s_cbranch_execz .LBB7_46
; %bb.45:
	s_ashr_i32 s7, s6, 31
	s_add_u32 s6, s2, s6
	s_addc_u32 s7, s1, s7
	s_mul_i32 s8, s6, s4
	s_mul_hi_u32 s9, s6, s20
	s_mul_i32 s7, s7, s20
	s_add_i32 s8, s9, s8
	s_mul_i32 s6, s6, s20
	s_add_i32 s7, s8, s7
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v21, off
.LBB7_46:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s3
	s_or_b32 s6, s5, 6
	s_cmp_lt_i32 s6, s22
	s_cselect_b32 s3, -1, 0
	s_and_b32 s7, s0, s3
	s_and_saveexec_b32 s3, s7
	s_cbranch_execz .LBB7_48
; %bb.47:
	s_ashr_i32 s7, s6, 31
	s_add_u32 s6, s2, s6
	s_addc_u32 s7, s1, s7
	s_mul_i32 s8, s6, s4
	s_mul_hi_u32 s9, s6, s20
	s_mul_i32 s7, s7, s20
	s_add_i32 s8, s9, s8
	s_mul_i32 s6, s6, s20
	s_add_i32 s7, s8, s7
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v20, off
.LBB7_48:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s3
	s_or_b32 s6, s5, 7
	s_cmp_lt_i32 s6, s22
	s_cselect_b32 s3, -1, 0
	s_and_b32 s7, s0, s3
	s_and_saveexec_b32 s3, s7
	s_cbranch_execz .LBB7_50
; %bb.49:
	s_ashr_i32 s7, s6, 31
	s_add_u32 s6, s2, s6
	s_addc_u32 s7, s1, s7
	s_mul_i32 s8, s6, s4
	s_mul_hi_u32 s9, s6, s20
	s_mul_i32 s7, s7, s20
	s_add_i32 s8, s9, s8
	s_mul_i32 s6, s6, s20
	s_add_i32 s7, s8, s7
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v19, off
.LBB7_50:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s3
	s_or_b32 s6, s5, 8
	s_cmp_lt_i32 s6, s22
	s_cselect_b32 s3, -1, 0
	s_and_b32 s7, s0, s3
	s_and_saveexec_b32 s3, s7
	s_cbranch_execz .LBB7_52
; %bb.51:
	s_ashr_i32 s7, s6, 31
	s_add_u32 s6, s2, s6
	s_addc_u32 s7, s1, s7
	s_mul_i32 s8, s6, s4
	s_mul_hi_u32 s9, s6, s20
	s_mul_i32 s7, s7, s20
	s_add_i32 s8, s9, s8
	s_mul_i32 s6, s6, s20
	s_add_i32 s7, s8, s7
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v18, off
.LBB7_52:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s3
	s_or_b32 s6, s5, 9
	s_cmp_lt_i32 s6, s22
	s_cselect_b32 s3, -1, 0
	s_and_b32 s7, s0, s3
	s_and_saveexec_b32 s3, s7
	s_cbranch_execz .LBB7_54
; %bb.53:
	s_ashr_i32 s7, s6, 31
	s_add_u32 s6, s2, s6
	s_addc_u32 s7, s1, s7
	s_mul_i32 s8, s6, s4
	s_mul_hi_u32 s9, s6, s20
	s_mul_i32 s7, s7, s20
	s_add_i32 s8, s9, s8
	s_mul_i32 s6, s6, s20
	s_add_i32 s7, s8, s7
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v17, off
.LBB7_54:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s3
	s_or_b32 s6, s5, 10
	s_cmp_lt_i32 s6, s22
	s_cselect_b32 s3, -1, 0
	s_and_b32 s7, s0, s3
	s_and_saveexec_b32 s3, s7
	s_cbranch_execz .LBB7_56
; %bb.55:
	s_ashr_i32 s7, s6, 31
	s_add_u32 s6, s2, s6
	s_addc_u32 s7, s1, s7
	s_mul_i32 s8, s6, s4
	s_mul_hi_u32 s9, s6, s20
	s_mul_i32 s7, s7, s20
	s_add_i32 s8, s9, s8
	s_mul_i32 s6, s6, s20
	s_add_i32 s7, s8, s7
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v16, off
.LBB7_56:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s3
	s_or_b32 s6, s5, 11
	s_cmp_lt_i32 s6, s22
	s_cselect_b32 s3, -1, 0
	s_and_b32 s7, s0, s3
	s_and_saveexec_b32 s3, s7
	s_cbranch_execz .LBB7_58
; %bb.57:
	s_ashr_i32 s7, s6, 31
	s_add_u32 s6, s2, s6
	s_addc_u32 s7, s1, s7
	s_mul_i32 s8, s6, s4
	s_mul_hi_u32 s9, s6, s20
	s_mul_i32 s7, s7, s20
	s_add_i32 s8, s9, s8
	s_mul_i32 s6, s6, s20
	s_add_i32 s7, s8, s7
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v15, off
.LBB7_58:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s3
	s_or_b32 s6, s5, 12
	s_cmp_lt_i32 s6, s22
	s_cselect_b32 s3, -1, 0
	s_and_b32 s7, s0, s3
	s_and_saveexec_b32 s3, s7
	s_cbranch_execz .LBB7_60
; %bb.59:
	s_ashr_i32 s7, s6, 31
	s_add_u32 s6, s2, s6
	s_addc_u32 s7, s1, s7
	s_mul_i32 s8, s6, s4
	s_mul_hi_u32 s9, s6, s20
	s_mul_i32 s7, s7, s20
	s_add_i32 s8, s9, s8
	s_mul_i32 s6, s6, s20
	s_add_i32 s7, s8, s7
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v14, off
.LBB7_60:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s3
	s_or_b32 s6, s5, 13
	s_cmp_lt_i32 s6, s22
	s_cselect_b32 s3, -1, 0
	s_and_b32 s7, s0, s3
	s_and_saveexec_b32 s3, s7
	s_cbranch_execz .LBB7_62
; %bb.61:
	s_ashr_i32 s7, s6, 31
	s_add_u32 s6, s2, s6
	s_addc_u32 s7, s1, s7
	s_mul_i32 s8, s6, s4
	s_mul_hi_u32 s9, s6, s20
	s_mul_i32 s7, s7, s20
	s_add_i32 s8, s9, s8
	s_mul_i32 s6, s6, s20
	s_add_i32 s7, s8, s7
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v13, off
.LBB7_62:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s3
	s_or_b32 s6, s5, 14
	s_cmp_lt_i32 s6, s22
	s_cselect_b32 s3, -1, 0
	s_and_b32 s7, s0, s3
	s_and_saveexec_b32 s3, s7
	s_cbranch_execz .LBB7_64
; %bb.63:
	s_ashr_i32 s7, s6, 31
	s_add_u32 s6, s2, s6
	s_addc_u32 s7, s1, s7
	s_mul_i32 s8, s6, s4
	s_mul_hi_u32 s9, s6, s20
	s_mul_i32 s7, s7, s20
	s_add_i32 s8, s9, s8
	s_mul_i32 s6, s6, s20
	s_add_i32 s7, s8, s7
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v12, off
.LBB7_64:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s3
	s_or_b32 s5, s5, 15
	s_cmp_lt_i32 s5, s22
	s_cselect_b32 s3, -1, 0
	s_and_b32 s0, s0, s3
	s_and_saveexec_b32 s3, s0
	s_cbranch_execz .LBB7_66
; %bb.65:
	s_ashr_i32 s0, s5, 31
	s_add_u32 s2, s2, s5
	s_addc_u32 s0, s1, s0
	s_mul_i32 s3, s2, s4
	s_mul_hi_u32 s4, s2, s20
	s_add_i32 s1, s4, s3
	s_mul_i32 s3, s0, s20
	s_mul_i32 s0, s2, s20
	s_add_i32 s1, s1, s3
	s_lshl_b64 s[0:1], s[0:1], 2
	v_add_co_u32 v0, vcc_lo, v0, s0
	v_add_co_ci_u32_e32 v1, vcc_lo, s1, v1, vcc_lo
	global_store_dword v[0:1], v11, off
.LBB7_66:
	s_endpgm
.Lfunc_end7:
	.size	_ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi1ELi16ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii, .Lfunc_end7-_ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi1ELi16ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii
	.cfi_endproc
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel _ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi1ELi16ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii
		.amdhsa_group_segment_fixed_size 0
		.amdhsa_private_segment_fixed_size 12
		.amdhsa_kernarg_size 60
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
		.amdhsa_system_sgpr_private_segment_wavefront_offset 1
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 1
		.amdhsa_system_sgpr_workgroup_id_z 1
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 64
		.amdhsa_next_free_sgpr 32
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
	.section	.text._ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi1ELi16ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii,"axG",@progbits,_ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi1ELi16ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii,comdat
                                        ; -- End function
	.set .L_ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi1ELi16ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.num_vgpr, 64
	.set .L_ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi1ELi16ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.num_agpr, 0
	.set .L_ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi1ELi16ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.numbered_sgpr, 32
	.set .L_ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi1ELi16ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.num_named_barrier, 0
	.set .L_ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi1ELi16ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.private_seg_size, 12
	.set .L_ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi1ELi16ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.uses_vcc, 1
	.set .L_ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi1ELi16ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.uses_flat_scratch, 0
	.set .L_ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi1ELi16ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.has_dyn_sized_stack, 0
	.set .L_ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi1ELi16ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.has_recursion, 0
	.set .L_ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi1ELi16ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 20496
; TotalNumSgprs: 34
; NumVgprs: 64
; ScratchSize: 12
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 7
; NumSGPRsForWavesPerEU: 34
; NumVGPRsForWavesPerEU: 64
; Occupancy: 16
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 1
; COMPUTE_PGM_RSRC2:USER_SGPR: 6
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 1
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
	.section	.text._ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi1ELi16ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii,"axG",@progbits,_ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi1ELi16ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii,comdat
	.globl	_ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi1ELi16ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii ; -- Begin function _ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi1ELi16ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii
	.p2align	8
	.type	_ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi1ELi16ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii,@function
_ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi1ELi16ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii: ; @_ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi1ELi16ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii
	.cfi_startproc
; %bb.0:
	.cfi_escape 0x0f, 0x04, 0x30, 0x36, 0xe9, 0x02 ; CFA is 0 in private_wave aspace
	.cfi_undefined 16
	s_mov_b64 s[30:31], s[2:3]
	s_mov_b64 s[28:29], s[0:1]
	s_clause 0x1
	s_load_dwordx2 s[2:3], s[4:5], 0x30
	s_load_dwordx4 s[20:23], s[4:5], 0x20
	v_and_b32_e32 v1, 31, v0
	v_and_b32_e32 v2, 0x60, v0
	s_add_u32 s28, s28, s9
	s_addc_u32 s29, s29, 0
	s_lshl_b32 s0, s6, 7
	s_load_dwordx8 s[12:19], s[4:5], 0x0
	v_or3_b32 v1, s0, v2, v1
	v_mov_b32_e32 v26, 0
	v_mov_b32_e32 v25, 0
	v_mov_b32_e32 v24, 0
	v_mov_b32_e32 v23, 0
	v_mov_b32_e32 v22, 0
	v_mov_b32_e32 v21, 0
	v_mov_b32_e32 v20, 0
	v_mov_b32_e32 v19, 0
	v_mov_b32_e32 v18, 0
	v_mov_b32_e32 v17, 0
	v_mov_b32_e32 v16, 0
	s_waitcnt lgkmcnt(0)
	s_mul_i32 s6, s2, s8
	v_cmp_gt_i32_e64 s0, s20, v1
	s_add_i32 s1, s20, -1
	v_mov_b32_e32 v15, 0
	v_mov_b32_e32 v14, 0
	v_mov_b32_e32 v13, 0
	v_cndmask_b32_e64 v1, s1, v1, s0
	s_add_i32 s1, s6, s2
	v_mov_b32_e32 v12, 0
	v_mov_b32_e32 v11, 0
	s_lshl_b32 s5, s7, 4
	v_ashrrev_i32_e32 v2, 31, v1
	s_min_i32 s7, s1, s21
	s_ashr_i32 s4, s20, 31
	s_cmp_ge_i32 s6, s7
	s_cbranch_scc1 .LBB8_34
; %bb.1:
	buffer_store_dword v1, off, s[28:31], 0 ; 4-byte Folded Spill
	buffer_store_dword v2, off, s[28:31], 0 offset:4 ; 4-byte Folded Spill
	v_and_b32_e32 v3, 3, v0
	v_and_b32_e32 v4, 15, v0
	v_mbcnt_lo_u32_b32 v39, -1, 0
	v_cmp_gt_u32_e64 s1, 0x100, v0
	v_mov_b32_e32 v11, 0
	v_cmp_eq_u32_e64 s2, 0, v3
	v_lshlrev_b32_e32 v3, 5, v4
	v_lshl_add_u32 v10, v4, 4, 0
	v_add_nc_u32_e32 v35, 0, v4
	v_mov_b32_e32 v36, 0xf000f
	v_mov_b32_e32 v37, 0x64006400
	v_add_co_u32 v63, s9, s16, v3
	v_add_co_ci_u32_e64 v9, s9, s17, 0, s9
	v_mov_b32_e32 v38, 0xe400e400
	v_bfi_b32 v40, v39, 0, 32
	v_xor_b32_e32 v41, 2, v39
	v_mov_b32_e32 v12, 0
	v_mov_b32_e32 v13, 0
	v_mov_b32_e32 v14, 0
	v_mov_b32_e32 v15, 0
	v_mov_b32_e32 v16, 0
	v_mov_b32_e32 v17, 0
	v_mov_b32_e32 v18, 0
	v_mov_b32_e32 v19, 0
	v_mov_b32_e32 v20, 0
	v_mov_b32_e32 v21, 0
	v_mov_b32_e32 v22, 0
	v_mov_b32_e32 v23, 0
	v_mov_b32_e32 v24, 0
	v_mov_b32_e32 v25, 0
	v_mov_b32_e32 v26, 0
	v_lshlrev_b64 v[1:2], 4, v[1:2]
	v_add_co_u32 v27, vcc_lo, s14, v1
	v_add_co_ci_u32_e32 v28, vcc_lo, s15, v2, vcc_lo
	v_add_co_u32 v29, vcc_lo, s12, v1
	v_add_co_ci_u32_e32 v30, vcc_lo, s13, v2, vcc_lo
.LBB8_2:                                ; =>This Loop Header: Depth=1
                                        ;     Child Loop BB8_5 Depth 2
                                        ;     Child Loop BB8_10 Depth 2
                                        ;       Child Loop BB8_11 Depth 3
                                        ;     Child Loop BB8_14 Depth 2
                                        ;       Child Loop BB8_15 Depth 3
                                        ;     Child Loop BB8_20 Depth 2
                                        ;     Child Loop BB8_25 Depth 2
                                        ;       Child Loop BB8_26 Depth 3
                                        ;     Child Loop BB8_29 Depth 2
                                        ;       Child Loop BB8_30 Depth 3
	s_mul_hi_i32 s11, s6, s20
	s_mul_i32 s10, s6, s20
	s_lshl_b64 s[10:11], s[10:11], 4
	v_add_co_u32 v1, vcc_lo, v27, s10
	v_add_co_ci_u32_e32 v2, vcc_lo, s11, v28, vcc_lo
	s_waitcnt_vscnt null, 0x0
	global_load_dwordx4 v[1:4], v[1:2], off
	s_waitcnt vmcnt(0)
	s_waitcnt_vscnt null, 0x0
	s_barrier
	buffer_gl0_inv
	s_and_saveexec_b32 s9, s1
	s_cbranch_execz .LBB8_9
; %bb.3:                                ;   in Loop: Header=BB8_2 Depth=1
	v_xor_b32_e32 v5, 1, v39
	s_lshl_b32 s10, s6, 8
	v_mov_b32_e32 v46, v0
	s_ashr_i32 s11, s10, 31
	s_lshl_b64 s[10:11], s[10:11], 2
	v_cmp_lt_u32_e32 vcc_lo, v5, v40
	v_cndmask_b32_e32 v5, v39, v5, vcc_lo
	v_cmp_lt_u32_e32 vcc_lo, v41, v40
	v_lshlrev_b32_e32 v44, 2, v5
	v_cndmask_b32_e32 v6, v39, v41, vcc_lo
	v_add_co_u32 v42, vcc_lo, v63, s10
	v_add_co_ci_u32_e32 v43, vcc_lo, s11, v9, vcc_lo
	v_lshlrev_b32_e32 v45, 2, v6
	s_mov_b32 s10, 0
	s_branch .LBB8_5
.LBB8_4:                                ;   in Loop: Header=BB8_5 Depth=2
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s11
	v_add_nc_u32_e32 v5, 0x80, v46
	v_cmp_lt_u32_e32 vcc_lo, 0x7f, v46
	v_mov_b32_e32 v46, v5
	s_or_b32 s10, vcc_lo, s10
	s_andn2_b32 exec_lo, exec_lo, s10
	s_cbranch_execz .LBB8_9
.LBB8_5:                                ;   Parent Loop BB8_2 Depth=1
                                        ; =>  This Inner Loop Header: Depth=2
	v_lshrrev_b32_e32 v47, 4, v46
	v_mov_b32_e32 v5, 0
	v_mov_b32_e32 v48, 0
	v_mov_b32_e32 v6, 0
	v_mov_b32_e32 v7, 0
	s_waitcnt lgkmcnt(1)
	v_add_nc_u32_e32 v49, s5, v47
	v_mov_b32_e32 v8, 0
	v_cmp_gt_i32_e32 vcc_lo, s22, v49
	s_and_saveexec_b32 s11, vcc_lo
	s_cbranch_execz .LBB8_7
; %bb.6:                                ;   in Loop: Header=BB8_5 Depth=2
	v_mad_i64_i32 v[5:6], s12, v49, s3, 0
	v_lshlrev_b64 v[5:6], 2, v[5:6]
	v_add_co_u32 v31, vcc_lo, v42, v5
	v_add_co_ci_u32_e32 v32, vcc_lo, v43, v6, vcc_lo
	s_clause 0x1
	s_waitcnt_vscnt null, 0x0
	global_load_dwordx4 v[5:8], v[31:32], off
	global_load_dwordx4 v[48:51], v[31:32], off offset:16
	s_waitcnt vmcnt(1)
	v_cvt_f16_f32_e32 v31, v5
	v_cvt_f16_f32_e32 v32, v7
	s_waitcnt vmcnt(0)
	v_cvt_f16_f32_e32 v33, v48
	v_cvt_f16_f32_e32 v52, v6
	v_add_f32_e32 v5, v5, v6
	v_add_f32_e32 v6, v7, v8
	v_add_f32_e32 v7, v48, v49
	v_add_f32_e32 v48, v50, v51
	v_cvt_f16_f32_e32 v34, v50
	v_cvt_f16_f32_e32 v8, v8
	v_cvt_f16_f32_e32 v49, v49
	v_cvt_f16_f32_e32 v50, v51
	v_add_f32_e32 v51, v5, v6
	v_add_f32_e32 v48, v7, v48
	v_pack_b32_f16 v5, v31, v32
	v_pack_b32_f16 v6, v33, v34
	v_pack_b32_f16 v7, v52, v8
	v_pack_b32_f16 v8, v49, v50
	v_add_f32_e32 v48, v51, v48
.LBB8_7:                                ;   in Loop: Header=BB8_5 Depth=2
	s_or_b32 exec_lo, exec_lo, s11
	s_waitcnt_vscnt null, 0x0
	ds_bpermute_b32 v31, v44, v48
	s_waitcnt lgkmcnt(0)
	v_add_f32_e32 v48, v48, v31
	v_lshl_add_u32 v31, v47, 8, v10
	ds_bpermute_b32 v49, v45, v48
	ds_write_b128 v31, v[5:8]
	s_and_saveexec_b32 s11, s2
	s_cbranch_execz .LBB8_4
; %bb.8:                                ;   in Loop: Header=BB8_5 Depth=2
	v_and_b32_e32 v5, 0x7ffffff0, v46
	s_waitcnt lgkmcnt(1)
	v_add_f32_e32 v6, v48, v49
	v_add_nc_u32_e32 v5, v35, v5
	ds_write_b32 v5, v6 offset:4096
	s_branch .LBB8_4
.LBB8_9:                                ;   in Loop: Header=BB8_2 Depth=1
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s9
	v_cvt_f32_f16_sdwa v42, v1 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:WORD_1
	v_cvt_f32_f16_e32 v1, v1
	s_lshl_b32 s9, s6, 3
	s_mov_b32 s11, 0
	s_mov_b32 s10, -1
	s_waitcnt lgkmcnt(0)
	s_barrier
	s_waitcnt_vscnt null, 0x0
	buffer_gl0_inv
.LBB8_10:                               ;   Parent Loop BB8_2 Depth=1
                                        ; =>  This Loop Header: Depth=2
                                        ;       Child Loop BB8_11 Depth 3
	v_mov_b32_e32 v45, 0
	v_mov_b32_e32 v48, 0
	v_mov_b32_e32 v49, 0
	v_mov_b32_e32 v50, 0
	v_mov_b32_e32 v51, 0
	v_mov_b32_e32 v52, 0
	v_mov_b32_e32 v53, 0
	v_mov_b32_e32 v54, 0
	v_mov_b32_e32 v55, 0
	v_mov_b32_e32 v56, 0
	v_mov_b32_e32 v57, 0
	v_mov_b32_e32 v58, 0
	v_mov_b32_e32 v47, 0
	v_mov_b32_e32 v46, 0
	v_mov_b32_e32 v44, 0
	v_mov_b32_e32 v43, 0
	s_lshl_b32 s12, s11, 2
	s_lshl_b32 s14, s11, 5
	s_xor_b32 s10, s10, -1
	s_or_b32 s13, s12, 8
	s_lshl_b32 s14, s14, 1
	s_mov_b32 s15, -1
	s_mov_b32 s16, 0
.LBB8_11:                               ;   Parent Loop BB8_2 Depth=1
                                        ;     Parent Loop BB8_10 Depth=2
                                        ; =>    This Inner Loop Header: Depth=3
	s_or_b32 s21, s16, s9
	s_lshl_b32 s23, s16, 5
	s_mul_hi_i32 s17, s21, s20
	s_mul_i32 s16, s21, s20
	s_or_b32 s21, s23, s14
	s_lshl_b64 s[16:17], s[16:17], 4
	v_add_co_u32 v5, vcc_lo, v29, s16
	v_add_co_ci_u32_e32 v6, vcc_lo, s17, v30, vcc_lo
	s_and_b32 vcc_lo, exec_lo, s15
	s_mov_b32 s15, 0
	s_mov_b32 s16, 1
	s_waitcnt_vscnt null, 0x0
	global_load_dwordx4 v[5:8], v[5:6], off
	s_waitcnt vmcnt(0)
	v_lshrrev_b32_e32 v31, s12, v5
	v_lshrrev_b32_e32 v5, s13, v5
	;;#ASMSTART
	v_and_or_b32 v5, v5, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v59, v5, v38
	;;#ASMEND
	v_mov_b32_e32 v5, s21
	v_lshrrev_b32_e32 v32, s12, v6
	;;#ASMSTART
	v_and_or_b32 v31, v31, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v32, v32, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v61, v31, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v60, v32, v38
	;;#ASMEND
	ds_read_b128 v[31:34], v5
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v58, v61, v31, v58 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v58, v61, v31, v58 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v58, v60, v32, v58 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v58, v60, v32, v58 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	v_lshrrev_b32_e32 v6, s13, v6
	;;#ASMSTART
	v_fma_mix_f32 v58, v59, v33, v58 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v6, v6, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v58, v59, v33, v58 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v6, v6, v38
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v58, v6, v34, v58 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v58, v6, v34, v58 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:256
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v57, v61, v31, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v61, v31, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v60, v32, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v60, v32, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v59, v33, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v59, v33, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v6, v34, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v6, v34, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:512
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v56, v61, v31, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v61, v31, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v60, v32, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v60, v32, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v59, v33, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v59, v33, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v6, v34, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v6, v34, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:768
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v55, v61, v31, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v61, v31, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v60, v32, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v60, v32, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v59, v33, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v59, v33, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v6, v34, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v6, v34, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:1024
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v54, v61, v31, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v61, v31, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v60, v32, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v60, v32, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v59, v33, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v59, v33, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v6, v34, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v6, v34, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:1280
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v53, v61, v31, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v61, v31, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v60, v32, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v60, v32, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v59, v33, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v59, v33, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v6, v34, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v6, v34, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:1536
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v52, v61, v31, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v61, v31, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v60, v32, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v60, v32, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v59, v33, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v59, v33, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v6, v34, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v6, v34, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:1792
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v51, v61, v31, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v61, v31, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v60, v32, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v60, v32, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v59, v33, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v59, v33, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v6, v34, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v6, v34, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:2048
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v50, v61, v31, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v61, v31, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v60, v32, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v60, v32, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v59, v33, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v59, v33, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v6, v34, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v6, v34, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:2304
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v49, v61, v31, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v61, v31, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v60, v32, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v60, v32, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v59, v33, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v59, v33, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v6, v34, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v6, v34, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:2560
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v48, v61, v31, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v61, v31, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v60, v32, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v60, v32, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v59, v33, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v59, v33, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v6, v34, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v6, v34, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:2816
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v45, v61, v31, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v61, v31, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v60, v32, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v60, v32, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v59, v33, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v59, v33, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v6, v34, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v6, v34, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:3072
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v47, v61, v31, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v61, v31, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v60, v32, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v60, v32, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v59, v33, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v59, v33, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v6, v34, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v6, v34, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:3328
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v46, v61, v31, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v61, v31, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v60, v32, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v60, v32, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v59, v33, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v59, v33, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v6, v34, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v6, v34, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:3584
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v44, v61, v31, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v61, v31, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v60, v32, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v60, v32, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v59, v33, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v59, v33, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v6, v34, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v6, v34, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:3840
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v43, v61, v31, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v61, v31, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v60, v32, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v60, v32, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v59, v33, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v59, v33, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v6, v34, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	v_lshrrev_b32_e32 v31, s12, v8
	;;#ASMSTART
	v_fma_mix_f32 v43, v6, v34, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	v_lshrrev_b32_e32 v6, s12, v7
	;;#ASMSTART
	v_and_or_b32 v31, v31, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v6, v6, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v62, v6, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v61, v31, v38
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:16
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v58, v62, v31, v58 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v58, v62, v31, v58 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v58, v61, v32, v58 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	v_lshrrev_b32_e32 v7, s13, v7
	;;#ASMSTART
	v_fma_mix_f32 v58, v61, v32, v58 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v7, v7, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v60, v7, v38
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v58, v60, v33, v58 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	v_lshrrev_b32_e32 v8, s13, v8
	;;#ASMSTART
	v_fma_mix_f32 v58, v60, v33, v58 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v8, v8, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v59, v8, v38
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v58, v59, v34, v58 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v58, v59, v34, v58 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:272
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v57, v62, v31, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v62, v31, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v61, v32, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v61, v32, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v60, v33, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v60, v33, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v59, v34, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v59, v34, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:528
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v56, v62, v31, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v62, v31, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v61, v32, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v61, v32, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v60, v33, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v60, v33, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v59, v34, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v59, v34, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:784
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v55, v62, v31, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v62, v31, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v61, v32, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v61, v32, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v60, v33, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v60, v33, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v59, v34, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v59, v34, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:1040
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v54, v62, v31, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v62, v31, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v61, v32, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v61, v32, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v60, v33, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v60, v33, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v59, v34, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v59, v34, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:1296
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v53, v62, v31, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v62, v31, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v61, v32, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v61, v32, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v60, v33, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v60, v33, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v59, v34, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v59, v34, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:1552
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v52, v62, v31, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v62, v31, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v61, v32, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v61, v32, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v60, v33, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v60, v33, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v59, v34, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v59, v34, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:1808
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v51, v62, v31, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v62, v31, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v61, v32, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v61, v32, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v60, v33, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v60, v33, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v59, v34, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v59, v34, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:2064
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v50, v62, v31, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v62, v31, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v61, v32, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v61, v32, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v60, v33, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v60, v33, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v59, v34, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v59, v34, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:2320
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v49, v62, v31, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v62, v31, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v61, v32, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v61, v32, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v60, v33, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v60, v33, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v59, v34, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v59, v34, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:2576
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v48, v62, v31, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v62, v31, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v61, v32, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v61, v32, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v60, v33, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v60, v33, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v59, v34, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v59, v34, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:2832
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v45, v62, v31, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v62, v31, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v61, v32, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v61, v32, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v60, v33, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v60, v33, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v59, v34, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v59, v34, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:3088
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v47, v62, v31, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v62, v31, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v61, v32, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v61, v32, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v60, v33, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v60, v33, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v59, v34, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v59, v34, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:3344
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v46, v62, v31, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v62, v31, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v61, v32, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v61, v32, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v60, v33, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v60, v33, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v59, v34, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v59, v34, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:3600
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v44, v62, v31, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[5:8], v5 offset:3856
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v43, v62, v5, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v62, v31, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v62, v5, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v61, v32, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v61, v6, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v61, v32, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v61, v6, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v60, v33, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v60, v7, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v60, v33, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v60, v7, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v59, v34, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v59, v8, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v59, v34, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v59, v8, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	s_cbranch_vccnz .LBB8_11
; %bb.12:                               ;   in Loop: Header=BB8_10 Depth=2
	s_lshl_b32 s12, s11, 3
	s_lshl2_add_u32 s11, s11, 0
	v_bfe_u32 v5, v2, s12, 6
	v_add_nc_u32_e64 v7, 0x1000, s11
	v_bfe_u32 v6, v3, s12, 6
	s_and_b32 s10, s10, exec_lo
	s_cselect_b32 s10, 1, 0
	v_cvt_f32_ubyte0_e32 v5, v5
	ds_read2_b32 v[31:32], v7 offset1:4
	v_cvt_f32_ubyte0_e32 v6, v6
	s_mov_b32 s11, 1
	s_cmp_lg_u32 s10, 1
	v_mul_f32_e32 v5, v1, v5
	s_mov_b32 s10, 0
	v_mul_f32_e64 v6, -v42, v6
	v_fmac_f32_e32 v26, v5, v58
	v_fmac_f32_e32 v25, v5, v57
	v_fmac_f32_e32 v24, v5, v56
	v_fmac_f32_e32 v23, v5, v55
	v_fmac_f32_e32 v22, v5, v54
	v_fmac_f32_e32 v21, v5, v53
	v_fmac_f32_e32 v20, v5, v52
	v_fmac_f32_e32 v19, v5, v51
	v_fmac_f32_e32 v18, v5, v50
	v_fmac_f32_e32 v17, v5, v49
	v_fmac_f32_e32 v16, v5, v48
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v26, v6, v31
	v_fmac_f32_e32 v25, v6, v32
	ds_read2_b32 v[31:32], v7 offset0:8 offset1:12
	v_fmac_f32_e32 v15, v5, v45
	v_fmac_f32_e32 v14, v5, v47
	v_fmac_f32_e32 v13, v5, v46
	v_fmac_f32_e32 v12, v5, v44
	v_fmac_f32_e32 v11, v5, v43
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v24, v6, v31
	v_fmac_f32_e32 v23, v6, v32
	ds_read2_b32 v[31:32], v7 offset0:16 offset1:20
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v22, v6, v31
	v_fmac_f32_e32 v21, v6, v32
	ds_read2_b32 v[31:32], v7 offset0:24 offset1:28
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v20, v6, v31
	v_fmac_f32_e32 v19, v6, v32
	ds_read2_b32 v[31:32], v7 offset0:32 offset1:36
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v18, v6, v31
	v_fmac_f32_e32 v17, v6, v32
	ds_read2_b32 v[31:32], v7 offset0:40 offset1:44
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v16, v6, v31
	v_fmac_f32_e32 v15, v6, v32
	ds_read2_b32 v[31:32], v7 offset0:48 offset1:52
	ds_read2_b32 v[7:8], v7 offset0:56 offset1:60
	s_waitcnt lgkmcnt(1)
	v_fmac_f32_e32 v14, v6, v31
	v_fmac_f32_e32 v13, v6, v32
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v12, v6, v7
	v_fmac_f32_e32 v11, v6, v8
	s_cbranch_scc1 .LBB8_10
; %bb.13:                               ;   in Loop: Header=BB8_2 Depth=1
	s_or_b32 s10, s9, 2
	s_mov_b32 s12, 0
	s_mov_b32 s11, -1
.LBB8_14:                               ;   Parent Loop BB8_2 Depth=1
                                        ; =>  This Loop Header: Depth=2
                                        ;       Child Loop BB8_15 Depth 3
	v_mov_b32_e32 v46, 0
	v_mov_b32_e32 v48, 0
	v_mov_b32_e32 v49, 0
	v_mov_b32_e32 v50, 0
	v_mov_b32_e32 v51, 0
	v_mov_b32_e32 v52, 0
	v_mov_b32_e32 v53, 0
	v_mov_b32_e32 v54, 0
	v_mov_b32_e32 v55, 0
	v_mov_b32_e32 v56, 0
	v_mov_b32_e32 v57, 0
	v_mov_b32_e32 v58, 0
	v_mov_b32_e32 v47, 0
	v_mov_b32_e32 v45, 0
	v_mov_b32_e32 v44, 0
	v_mov_b32_e32 v43, 0
	s_lshl_b32 s13, s12, 2
	s_xor_b32 s11, s11, -1
	s_lshl_b32 s14, s12, 5
	s_or_b32 s15, s13, 8
	s_mov_b32 s21, -1
	s_mov_b32 s17, 0
.LBB8_15:                               ;   Parent Loop BB8_2 Depth=1
                                        ;     Parent Loop BB8_14 Depth=2
                                        ; =>    This Inner Loop Header: Depth=3
	s_and_b32 s16, s21, exec_lo
	s_cselect_b32 s16, 1, 0
	s_or_b32 s21, s17, s10
	s_lshl4_add_u32 s17, s17, s14
	s_mul_hi_i32 s25, s21, s20
	s_mul_i32 s24, s21, s20
	s_lshl1_add_u32 s17, s17, 0
	s_lshl_b64 s[24:25], s[24:25], 4
	s_mov_b32 s21, 0
	v_add_co_u32 v5, vcc_lo, v29, s24
	v_add_co_ci_u32_e32 v6, vcc_lo, s25, v30, vcc_lo
	s_cmp_lg_u32 s16, 1
	s_waitcnt_vscnt null, 0x0
	global_load_dwordx4 v[5:8], v[5:6], off
	s_waitcnt vmcnt(0)
	v_lshrrev_b32_e32 v31, s13, v5
	v_lshrrev_b32_e32 v5, s15, v5
	;;#ASMSTART
	v_and_or_b32 v5, v5, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v59, v5, v38
	;;#ASMEND
	v_mov_b32_e32 v5, s17
	v_lshrrev_b32_e32 v32, s13, v6
	;;#ASMSTART
	v_and_or_b32 v31, v31, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v32, v32, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v61, v31, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v60, v32, v38
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:128
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v58, v61, v31, v58 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v58, v61, v31, v58 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v58, v60, v32, v58 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v58, v60, v32, v58 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	v_lshrrev_b32_e32 v6, s15, v6
	;;#ASMSTART
	v_fma_mix_f32 v58, v59, v33, v58 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v6, v6, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v58, v59, v33, v58 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v6, v6, v38
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v58, v6, v34, v58 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v58, v6, v34, v58 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:384
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v57, v61, v31, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v61, v31, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v60, v32, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v60, v32, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v59, v33, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v59, v33, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v6, v34, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v6, v34, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:640
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v56, v61, v31, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v61, v31, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v60, v32, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v60, v32, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v59, v33, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v59, v33, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v6, v34, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v6, v34, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:896
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v55, v61, v31, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v61, v31, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v60, v32, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v60, v32, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v59, v33, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v59, v33, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v6, v34, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v6, v34, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:1152
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v54, v61, v31, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v61, v31, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v60, v32, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v60, v32, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v59, v33, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v59, v33, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v6, v34, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v6, v34, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:1408
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v53, v61, v31, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v61, v31, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v60, v32, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v60, v32, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v59, v33, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v59, v33, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v6, v34, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v6, v34, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:1664
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v52, v61, v31, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v61, v31, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v60, v32, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v60, v32, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v59, v33, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v59, v33, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v6, v34, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v6, v34, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:1920
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v51, v61, v31, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v61, v31, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v60, v32, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v60, v32, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v59, v33, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v59, v33, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v6, v34, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v6, v34, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:2176
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v50, v61, v31, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v61, v31, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v60, v32, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v60, v32, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v59, v33, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v59, v33, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v6, v34, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v6, v34, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:2432
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v49, v61, v31, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v61, v31, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v60, v32, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v60, v32, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v59, v33, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v59, v33, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v6, v34, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v6, v34, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:2688
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v48, v61, v31, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v61, v31, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v60, v32, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v60, v32, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v59, v33, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v59, v33, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v6, v34, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v6, v34, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:2944
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v46, v61, v31, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v61, v31, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v60, v32, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v60, v32, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v59, v33, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v59, v33, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v6, v34, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v6, v34, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:3200
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v47, v61, v31, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v61, v31, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v60, v32, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v60, v32, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v59, v33, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v59, v33, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v6, v34, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v6, v34, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:3456
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v45, v61, v31, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v61, v31, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v60, v32, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v60, v32, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v59, v33, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v59, v33, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v6, v34, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v6, v34, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:3712
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v44, v61, v31, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v61, v31, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v60, v32, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v60, v32, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v59, v33, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v59, v33, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v6, v34, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v6, v34, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:3968
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v43, v61, v31, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v61, v31, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v60, v32, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v60, v32, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v59, v33, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v59, v33, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v6, v34, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	v_lshrrev_b32_e32 v31, s13, v8
	;;#ASMSTART
	v_fma_mix_f32 v43, v6, v34, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	v_lshrrev_b32_e32 v6, s13, v7
	;;#ASMSTART
	v_and_or_b32 v31, v31, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v6, v6, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v62, v6, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v61, v31, v38
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:144
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v58, v62, v31, v58 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v58, v62, v31, v58 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v58, v61, v32, v58 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	v_lshrrev_b32_e32 v7, s15, v7
	;;#ASMSTART
	v_fma_mix_f32 v58, v61, v32, v58 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v7, v7, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v60, v7, v38
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v58, v60, v33, v58 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	v_lshrrev_b32_e32 v8, s15, v8
	;;#ASMSTART
	v_fma_mix_f32 v58, v60, v33, v58 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v8, v8, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v59, v8, v38
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v58, v59, v34, v58 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v58, v59, v34, v58 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:400
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v57, v62, v31, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v62, v31, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v61, v32, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v61, v32, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v60, v33, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v60, v33, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v59, v34, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v59, v34, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:656
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v56, v62, v31, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v62, v31, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v61, v32, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v61, v32, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v60, v33, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v60, v33, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v59, v34, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v59, v34, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:912
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v55, v62, v31, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v62, v31, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v61, v32, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v61, v32, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v60, v33, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v60, v33, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v59, v34, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v59, v34, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:1168
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v54, v62, v31, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v62, v31, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v61, v32, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v61, v32, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v60, v33, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v60, v33, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v59, v34, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v59, v34, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:1424
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v53, v62, v31, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v62, v31, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v61, v32, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v61, v32, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v60, v33, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v60, v33, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v59, v34, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v59, v34, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:1680
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v52, v62, v31, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v62, v31, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v61, v32, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v61, v32, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v60, v33, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v60, v33, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v59, v34, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v59, v34, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:1936
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v51, v62, v31, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v62, v31, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v61, v32, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v61, v32, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v60, v33, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v60, v33, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v59, v34, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v59, v34, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:2192
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v50, v62, v31, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v62, v31, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v61, v32, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v61, v32, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v60, v33, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v60, v33, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v59, v34, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v59, v34, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:2448
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v49, v62, v31, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v62, v31, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v61, v32, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v61, v32, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v60, v33, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v60, v33, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v59, v34, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v59, v34, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:2704
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v48, v62, v31, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v62, v31, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v61, v32, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v61, v32, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v60, v33, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v60, v33, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v59, v34, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v59, v34, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:2960
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v46, v62, v31, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v62, v31, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v61, v32, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v61, v32, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v60, v33, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v60, v33, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v59, v34, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v59, v34, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:3216
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v47, v62, v31, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v62, v31, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v61, v32, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v61, v32, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v60, v33, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v60, v33, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v59, v34, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v59, v34, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:3472
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v45, v62, v31, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v62, v31, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v61, v32, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v61, v32, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v60, v33, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v60, v33, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v59, v34, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v59, v34, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:3728
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v44, v62, v31, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[5:8], v5 offset:3984
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v43, v62, v5, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v62, v31, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v62, v5, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v61, v32, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v61, v6, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v61, v32, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v61, v6, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v60, v33, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v60, v7, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v60, v33, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v60, v7, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	s_mov_b32 s17, 1
	;;#ASMSTART
	v_fma_mix_f32 v44, v59, v34, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v59, v8, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v59, v34, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v59, v8, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	s_cbranch_scc0 .LBB8_15
; %bb.16:                               ;   in Loop: Header=BB8_14 Depth=2
	s_lshl_b32 s13, s12, 3
	s_lshl2_add_u32 s12, s12, 0
	s_or_b32 s13, s13, 16
	v_add_nc_u32_e64 v7, 0x1000, s12
	v_bfe_u32 v5, v2, s13, 6
	v_bfe_u32 v6, v3, s13, 6
	s_mov_b32 s12, 1
	s_and_b32 vcc_lo, exec_lo, s11
	ds_read2_b32 v[31:32], v7 offset0:2 offset1:6
	v_cvt_f32_ubyte0_e32 v5, v5
	v_cvt_f32_ubyte0_e32 v6, v6
	s_mov_b32 s11, 0
	v_mul_f32_e32 v5, v1, v5
	v_mul_f32_e64 v6, -v42, v6
	v_fmac_f32_e32 v26, v5, v58
	v_fmac_f32_e32 v25, v5, v57
	v_fmac_f32_e32 v24, v5, v56
	v_fmac_f32_e32 v23, v5, v55
	v_fmac_f32_e32 v22, v5, v54
	v_fmac_f32_e32 v21, v5, v53
	v_fmac_f32_e32 v20, v5, v52
	v_fmac_f32_e32 v19, v5, v51
	v_fmac_f32_e32 v18, v5, v50
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v26, v6, v31
	v_fmac_f32_e32 v25, v6, v32
	ds_read2_b32 v[31:32], v7 offset0:10 offset1:14
	v_fmac_f32_e32 v17, v5, v49
	v_fmac_f32_e32 v16, v5, v48
	v_fmac_f32_e32 v15, v5, v46
	v_fmac_f32_e32 v14, v5, v47
	v_fmac_f32_e32 v13, v5, v45
	v_fmac_f32_e32 v12, v5, v44
	v_fmac_f32_e32 v11, v5, v43
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v24, v6, v31
	v_fmac_f32_e32 v23, v6, v32
	ds_read2_b32 v[31:32], v7 offset0:18 offset1:22
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v22, v6, v31
	v_fmac_f32_e32 v21, v6, v32
	ds_read2_b32 v[31:32], v7 offset0:26 offset1:30
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v20, v6, v31
	v_fmac_f32_e32 v19, v6, v32
	ds_read2_b32 v[31:32], v7 offset0:34 offset1:38
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v18, v6, v31
	v_fmac_f32_e32 v17, v6, v32
	ds_read2_b32 v[31:32], v7 offset0:42 offset1:46
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v16, v6, v31
	v_fmac_f32_e32 v15, v6, v32
	ds_read2_b32 v[31:32], v7 offset0:50 offset1:54
	ds_read2_b32 v[7:8], v7 offset0:58 offset1:62
	s_waitcnt lgkmcnt(1)
	v_fmac_f32_e32 v14, v6, v31
	v_fmac_f32_e32 v13, v6, v32
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v12, v6, v7
	v_fmac_f32_e32 v11, v6, v8
	s_cbranch_vccz .LBB8_14
; %bb.17:                               ;   in Loop: Header=BB8_2 Depth=1
	s_barrier
	s_waitcnt_vscnt null, 0x0
	buffer_gl0_inv
	s_and_saveexec_b32 s10, s1
	s_cbranch_execz .LBB8_24
; %bb.18:                               ;   in Loop: Header=BB8_2 Depth=1
	v_xor_b32_e32 v5, 1, v39
	s_lshl_b32 s12, s6, 8
	v_mov_b32_e32 v47, v0
	s_ashr_i32 s13, s12, 31
	s_lshl_b64 s[12:13], s[12:13], 2
	v_cmp_lt_u32_e32 vcc_lo, v5, v40
	v_cndmask_b32_e32 v5, v39, v5, vcc_lo
	v_cmp_lt_u32_e32 vcc_lo, v41, v40
	v_lshlrev_b32_e32 v45, 2, v5
	v_cndmask_b32_e32 v6, v39, v41, vcc_lo
	v_add_co_u32 v43, vcc_lo, v63, s12
	v_add_co_ci_u32_e32 v44, vcc_lo, s13, v9, vcc_lo
	v_lshlrev_b32_e32 v46, 2, v6
	s_branch .LBB8_20
.LBB8_19:                               ;   in Loop: Header=BB8_20 Depth=2
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s12
	v_add_nc_u32_e32 v5, 0x80, v47
	v_cmp_lt_u32_e32 vcc_lo, 0x7f, v47
	v_mov_b32_e32 v47, v5
	s_or_b32 s11, vcc_lo, s11
	s_andn2_b32 exec_lo, exec_lo, s11
	s_cbranch_execz .LBB8_24
.LBB8_20:                               ;   Parent Loop BB8_2 Depth=1
                                        ; =>  This Inner Loop Header: Depth=2
	v_lshrrev_b32_e32 v48, 4, v47
	v_mov_b32_e32 v5, 0
	v_mov_b32_e32 v49, 0
	v_mov_b32_e32 v6, 0
	v_mov_b32_e32 v7, 0
	s_waitcnt lgkmcnt(1)
	v_add_nc_u32_e32 v50, s5, v48
	v_mov_b32_e32 v8, 0
	v_cmp_gt_i32_e32 vcc_lo, s22, v50
	s_and_saveexec_b32 s12, vcc_lo
	s_cbranch_execz .LBB8_22
; %bb.21:                               ;   in Loop: Header=BB8_20 Depth=2
	v_mad_i64_i32 v[5:6], s13, v50, s3, 0
	v_lshlrev_b64 v[5:6], 2, v[5:6]
	v_add_co_u32 v31, vcc_lo, v43, v5
	v_add_co_ci_u32_e32 v32, vcc_lo, v44, v6, vcc_lo
	s_clause 0x1
	s_waitcnt_vscnt null, 0x0
	global_load_dwordx4 v[5:8], v[31:32], off offset:512
	global_load_dwordx4 v[31:34], v[31:32], off offset:528
	s_waitcnt vmcnt(1)
	v_cvt_f16_f32_e32 v49, v5
	v_cvt_f16_f32_e32 v50, v7
	s_waitcnt vmcnt(0)
	v_cvt_f16_f32_e32 v51, v31
	v_cvt_f16_f32_e32 v53, v6
	v_add_f32_e32 v5, v5, v6
	v_add_f32_e32 v6, v7, v8
	v_add_f32_e32 v7, v31, v32
	v_add_f32_e32 v31, v33, v34
	v_cvt_f16_f32_e32 v52, v33
	v_cvt_f16_f32_e32 v8, v8
	v_cvt_f16_f32_e32 v32, v32
	v_cvt_f16_f32_e32 v33, v34
	v_add_f32_e32 v34, v5, v6
	v_add_f32_e32 v31, v7, v31
	v_pack_b32_f16 v5, v49, v50
	v_pack_b32_f16 v6, v51, v52
	v_pack_b32_f16 v7, v53, v8
	v_pack_b32_f16 v8, v32, v33
	v_add_f32_e32 v49, v34, v31
.LBB8_22:                               ;   in Loop: Header=BB8_20 Depth=2
	s_or_b32 exec_lo, exec_lo, s12
	s_waitcnt_vscnt null, 0x0
	ds_bpermute_b32 v31, v45, v49
	s_waitcnt lgkmcnt(0)
	v_add_f32_e32 v49, v49, v31
	v_lshl_add_u32 v31, v48, 8, v10
	ds_bpermute_b32 v50, v46, v49
	ds_write_b128 v31, v[5:8]
	s_and_saveexec_b32 s12, s2
	s_cbranch_execz .LBB8_19
; %bb.23:                               ;   in Loop: Header=BB8_20 Depth=2
	v_and_b32_e32 v5, 0x7ffffff0, v47
	s_waitcnt lgkmcnt(1)
	v_add_f32_e32 v6, v49, v50
	v_add_nc_u32_e32 v5, v35, v5
	ds_write_b32 v5, v6 offset:4096
	s_branch .LBB8_19
.LBB8_24:                               ;   in Loop: Header=BB8_2 Depth=1
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s10
	s_or_b32 s10, s9, 4
	s_mov_b32 s12, 0
	s_mov_b32 s11, -1
	s_waitcnt lgkmcnt(0)
	s_barrier
	s_waitcnt_vscnt null, 0x0
	buffer_gl0_inv
.LBB8_25:                               ;   Parent Loop BB8_2 Depth=1
                                        ; =>  This Loop Header: Depth=2
                                        ;       Child Loop BB8_26 Depth 3
	v_mov_b32_e32 v45, 0
	v_mov_b32_e32 v48, 0
	v_mov_b32_e32 v49, 0
	v_mov_b32_e32 v50, 0
	v_mov_b32_e32 v51, 0
	v_mov_b32_e32 v52, 0
	v_mov_b32_e32 v53, 0
	v_mov_b32_e32 v54, 0
	v_mov_b32_e32 v55, 0
	v_mov_b32_e32 v56, 0
	v_mov_b32_e32 v57, 0
	v_mov_b32_e32 v58, 0
	v_mov_b32_e32 v47, 0
	v_mov_b32_e32 v46, 0
	v_mov_b32_e32 v44, 0
	v_mov_b32_e32 v43, 0
	s_lshl_b32 s13, s12, 2
	s_lshl_b32 s15, s12, 5
	s_xor_b32 s11, s11, -1
	s_or_b32 s14, s13, 8
	s_lshl_b32 s15, s15, 1
	s_mov_b32 s16, -1
	s_mov_b32 s17, 0
.LBB8_26:                               ;   Parent Loop BB8_2 Depth=1
                                        ;     Parent Loop BB8_25 Depth=2
                                        ; =>    This Inner Loop Header: Depth=3
	s_or_b32 s21, s17, s10
	s_lshl_b32 s17, s17, 5
	s_mul_hi_i32 s25, s21, s20
	s_mul_i32 s24, s21, s20
	s_or_b32 s17, s17, s15
	s_lshl_b64 s[24:25], s[24:25], 4
	v_add_co_u32 v5, vcc_lo, v29, s24
	v_add_co_ci_u32_e32 v6, vcc_lo, s25, v30, vcc_lo
	s_and_b32 vcc_lo, exec_lo, s16
	s_mov_b32 s16, 0
	s_waitcnt_vscnt null, 0x0
	global_load_dwordx4 v[5:8], v[5:6], off
	s_waitcnt vmcnt(0)
	v_lshrrev_b32_e32 v31, s13, v5
	v_lshrrev_b32_e32 v5, s14, v5
	;;#ASMSTART
	v_and_or_b32 v5, v5, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v59, v5, v38
	;;#ASMEND
	v_mov_b32_e32 v5, s17
	v_lshrrev_b32_e32 v32, s13, v6
	;;#ASMSTART
	v_and_or_b32 v31, v31, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v32, v32, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v61, v31, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v60, v32, v38
	;;#ASMEND
	ds_read_b128 v[31:34], v5
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v58, v61, v31, v58 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v58, v61, v31, v58 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v58, v60, v32, v58 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v58, v60, v32, v58 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	v_lshrrev_b32_e32 v6, s14, v6
	;;#ASMSTART
	v_fma_mix_f32 v58, v59, v33, v58 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v6, v6, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v58, v59, v33, v58 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v6, v6, v38
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v58, v6, v34, v58 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v58, v6, v34, v58 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:256
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v57, v61, v31, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v61, v31, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v60, v32, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v60, v32, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v59, v33, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v59, v33, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v6, v34, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v6, v34, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:512
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v56, v61, v31, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v61, v31, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v60, v32, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v60, v32, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v59, v33, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v59, v33, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v6, v34, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v6, v34, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:768
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v55, v61, v31, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v61, v31, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v60, v32, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v60, v32, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v59, v33, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v59, v33, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v6, v34, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v6, v34, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:1024
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v54, v61, v31, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v61, v31, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v60, v32, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v60, v32, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v59, v33, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v59, v33, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v6, v34, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v6, v34, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:1280
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v53, v61, v31, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v61, v31, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v60, v32, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v60, v32, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v59, v33, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v59, v33, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v6, v34, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v6, v34, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:1536
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v52, v61, v31, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v61, v31, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v60, v32, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v60, v32, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v59, v33, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v59, v33, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v6, v34, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v6, v34, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:1792
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v51, v61, v31, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v61, v31, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v60, v32, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v60, v32, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v59, v33, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v59, v33, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v6, v34, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v6, v34, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:2048
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v50, v61, v31, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v61, v31, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v60, v32, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v60, v32, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v59, v33, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v59, v33, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v6, v34, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v6, v34, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:2304
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v49, v61, v31, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v61, v31, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v60, v32, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v60, v32, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v59, v33, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v59, v33, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v6, v34, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v6, v34, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:2560
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v48, v61, v31, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v61, v31, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v60, v32, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v60, v32, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v59, v33, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v59, v33, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v6, v34, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v6, v34, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:2816
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v45, v61, v31, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v61, v31, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v60, v32, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v60, v32, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v59, v33, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v59, v33, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v6, v34, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v6, v34, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:3072
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v47, v61, v31, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v61, v31, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v60, v32, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v60, v32, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v59, v33, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v59, v33, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v6, v34, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v6, v34, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:3328
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v46, v61, v31, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v61, v31, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v60, v32, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v60, v32, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v59, v33, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v59, v33, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v6, v34, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v6, v34, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:3584
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v44, v61, v31, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v61, v31, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v60, v32, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v60, v32, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v59, v33, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v59, v33, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v6, v34, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v6, v34, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:3840
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v43, v61, v31, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v61, v31, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v60, v32, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v60, v32, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v59, v33, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v59, v33, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v6, v34, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	v_lshrrev_b32_e32 v31, s13, v8
	;;#ASMSTART
	v_fma_mix_f32 v43, v6, v34, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	v_lshrrev_b32_e32 v6, s13, v7
	;;#ASMSTART
	v_and_or_b32 v31, v31, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v6, v6, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v62, v6, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v61, v31, v38
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:16
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v58, v62, v31, v58 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v58, v62, v31, v58 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v58, v61, v32, v58 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	v_lshrrev_b32_e32 v7, s14, v7
	;;#ASMSTART
	v_fma_mix_f32 v58, v61, v32, v58 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v7, v7, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v60, v7, v38
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v58, v60, v33, v58 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	v_lshrrev_b32_e32 v8, s14, v8
	;;#ASMSTART
	v_fma_mix_f32 v58, v60, v33, v58 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v8, v8, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v59, v8, v38
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v58, v59, v34, v58 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v58, v59, v34, v58 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:272
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v57, v62, v31, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v62, v31, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v61, v32, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v61, v32, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v60, v33, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v60, v33, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v59, v34, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v59, v34, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:528
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v56, v62, v31, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v62, v31, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v61, v32, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v61, v32, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v60, v33, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v60, v33, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v59, v34, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v59, v34, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:784
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v55, v62, v31, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v62, v31, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v61, v32, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v61, v32, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v60, v33, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v60, v33, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v59, v34, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v59, v34, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:1040
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v54, v62, v31, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v62, v31, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v61, v32, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v61, v32, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v60, v33, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v60, v33, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v59, v34, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v59, v34, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:1296
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v53, v62, v31, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v62, v31, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v61, v32, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v61, v32, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v60, v33, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v60, v33, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v59, v34, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v59, v34, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:1552
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v52, v62, v31, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v62, v31, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v61, v32, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v61, v32, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v60, v33, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v60, v33, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v59, v34, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v59, v34, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:1808
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v51, v62, v31, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v62, v31, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v61, v32, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v61, v32, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v60, v33, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v60, v33, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v59, v34, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v59, v34, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:2064
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v50, v62, v31, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v62, v31, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v61, v32, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v61, v32, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v60, v33, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v60, v33, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v59, v34, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v59, v34, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:2320
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v49, v62, v31, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v62, v31, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v61, v32, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v61, v32, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v60, v33, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v60, v33, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v59, v34, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v59, v34, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:2576
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v48, v62, v31, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v62, v31, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v61, v32, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v61, v32, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v60, v33, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v60, v33, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v59, v34, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v59, v34, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:2832
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v45, v62, v31, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v62, v31, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v61, v32, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v61, v32, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v60, v33, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v60, v33, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v59, v34, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v59, v34, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:3088
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v47, v62, v31, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v62, v31, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v61, v32, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v61, v32, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v60, v33, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v60, v33, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v59, v34, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v59, v34, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:3344
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v46, v62, v31, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v62, v31, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v61, v32, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v61, v32, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v60, v33, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v60, v33, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v59, v34, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v59, v34, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:3600
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v44, v62, v31, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[5:8], v5 offset:3856
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v43, v62, v5, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v62, v31, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v62, v5, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v61, v32, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v61, v6, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v61, v32, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v61, v6, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v60, v33, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v60, v7, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v60, v33, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v60, v7, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	s_mov_b32 s17, 1
	;;#ASMSTART
	v_fma_mix_f32 v44, v59, v34, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v59, v8, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v59, v34, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v59, v8, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	s_cbranch_vccnz .LBB8_26
; %bb.27:                               ;   in Loop: Header=BB8_25 Depth=2
	s_lshl_b32 s13, s12, 3
	s_lshl2_add_u32 s12, s12, 0
	s_or_b32 s14, s13, 6
	v_bfe_u32 v6, v4, s13, 4
	v_lshrrev_b32_e32 v5, s14, v2
	s_or_b32 s13, s13, 4
	s_and_b32 s11, s11, exec_lo
	v_bfe_u32 v7, v4, s13, 4
	s_cselect_b32 s11, 1, 0
	v_lshlrev_b32_e32 v5, 4, v5
	s_cmp_lg_u32 s11, 1
	s_mov_b32 s11, 0
	v_and_or_b32 v5, v5, 48, v6
	v_lshrrev_b32_e32 v6, s14, v3
	v_cvt_f32_ubyte0_e32 v5, v5
	v_lshlrev_b32_e32 v6, 4, v6
	v_mul_f32_e32 v5, v1, v5
	v_and_or_b32 v6, v6, 48, v7
	v_add_nc_u32_e64 v7, 0x1000, s12
	s_mov_b32 s12, 1
	v_fmac_f32_e32 v26, v5, v58
	v_cvt_f32_ubyte0_e32 v6, v6
	ds_read2_b32 v[31:32], v7 offset1:4
	v_fmac_f32_e32 v25, v5, v57
	v_fmac_f32_e32 v24, v5, v56
	v_fmac_f32_e32 v23, v5, v55
	v_mul_f32_e64 v6, -v42, v6
	v_fmac_f32_e32 v22, v5, v54
	v_fmac_f32_e32 v21, v5, v53
	v_fmac_f32_e32 v20, v5, v52
	v_fmac_f32_e32 v19, v5, v51
	v_fmac_f32_e32 v18, v5, v50
	v_fmac_f32_e32 v17, v5, v49
	v_fmac_f32_e32 v16, v5, v48
	v_fmac_f32_e32 v15, v5, v45
	v_fmac_f32_e32 v14, v5, v47
	v_fmac_f32_e32 v13, v5, v46
	v_fmac_f32_e32 v12, v5, v44
	v_fmac_f32_e32 v11, v5, v43
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v26, v6, v31
	v_fmac_f32_e32 v25, v6, v32
	ds_read2_b32 v[31:32], v7 offset0:8 offset1:12
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v24, v6, v31
	v_fmac_f32_e32 v23, v6, v32
	ds_read2_b32 v[31:32], v7 offset0:16 offset1:20
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v22, v6, v31
	v_fmac_f32_e32 v21, v6, v32
	ds_read2_b32 v[31:32], v7 offset0:24 offset1:28
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v20, v6, v31
	v_fmac_f32_e32 v19, v6, v32
	ds_read2_b32 v[31:32], v7 offset0:32 offset1:36
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v18, v6, v31
	v_fmac_f32_e32 v17, v6, v32
	ds_read2_b32 v[31:32], v7 offset0:40 offset1:44
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v16, v6, v31
	v_fmac_f32_e32 v15, v6, v32
	ds_read2_b32 v[31:32], v7 offset0:48 offset1:52
	ds_read2_b32 v[7:8], v7 offset0:56 offset1:60
	s_waitcnt lgkmcnt(1)
	v_fmac_f32_e32 v14, v6, v31
	v_fmac_f32_e32 v13, v6, v32
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v12, v6, v7
	v_fmac_f32_e32 v11, v6, v8
	s_cbranch_scc1 .LBB8_25
; %bb.28:                               ;   in Loop: Header=BB8_2 Depth=1
	s_or_b32 s9, s9, 6
	s_mov_b32 s10, -1
.LBB8_29:                               ;   Parent Loop BB8_2 Depth=1
                                        ; =>  This Loop Header: Depth=2
                                        ;       Child Loop BB8_30 Depth 3
	v_mov_b32_e32 v46, 0
	v_mov_b32_e32 v48, 0
	v_mov_b32_e32 v49, 0
	v_mov_b32_e32 v50, 0
	v_mov_b32_e32 v51, 0
	v_mov_b32_e32 v52, 0
	v_mov_b32_e32 v53, 0
	v_mov_b32_e32 v54, 0
	v_mov_b32_e32 v55, 0
	v_mov_b32_e32 v56, 0
	v_mov_b32_e32 v57, 0
	v_mov_b32_e32 v58, 0
	v_mov_b32_e32 v47, 0
	v_mov_b32_e32 v45, 0
	v_mov_b32_e32 v44, 0
	v_mov_b32_e32 v43, 0
	s_lshl_b32 s12, s11, 2
	s_xor_b32 s10, s10, -1
	s_lshl_b32 s13, s11, 5
	s_or_b32 s14, s12, 8
	s_mov_b32 s17, -1
	s_mov_b32 s16, 0
.LBB8_30:                               ;   Parent Loop BB8_2 Depth=1
                                        ;     Parent Loop BB8_29 Depth=2
                                        ; =>    This Inner Loop Header: Depth=3
	s_and_b32 s15, s17, exec_lo
	s_cselect_b32 s15, 1, 0
	s_or_b32 s21, s16, s9
	s_lshl4_add_u32 s23, s16, s13
	s_mul_hi_i32 s17, s21, s20
	s_mul_i32 s16, s21, s20
	s_lshl1_add_u32 s21, s23, 0
	s_lshl_b64 s[16:17], s[16:17], 4
	s_cmp_lg_u32 s15, 1
	v_add_co_u32 v5, vcc_lo, v29, s16
	v_add_co_ci_u32_e32 v6, vcc_lo, s17, v30, vcc_lo
	s_mov_b32 s17, 0
	s_mov_b32 s16, 1
	s_waitcnt_vscnt null, 0x0
	global_load_dwordx4 v[5:8], v[5:6], off
	s_waitcnt vmcnt(0)
	v_lshrrev_b32_e32 v31, s12, v5
	v_lshrrev_b32_e32 v5, s14, v5
	;;#ASMSTART
	v_and_or_b32 v5, v5, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v59, v5, v38
	;;#ASMEND
	v_mov_b32_e32 v5, s21
	v_lshrrev_b32_e32 v32, s12, v6
	;;#ASMSTART
	v_and_or_b32 v31, v31, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v32, v32, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v61, v31, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v60, v32, v38
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:128
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v58, v61, v31, v58 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v58, v61, v31, v58 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v58, v60, v32, v58 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v58, v60, v32, v58 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	v_lshrrev_b32_e32 v6, s14, v6
	;;#ASMSTART
	v_fma_mix_f32 v58, v59, v33, v58 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v6, v6, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v58, v59, v33, v58 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v6, v6, v38
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v58, v6, v34, v58 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v58, v6, v34, v58 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:384
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v57, v61, v31, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v61, v31, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v60, v32, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v60, v32, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v59, v33, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v59, v33, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v6, v34, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v6, v34, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:640
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v56, v61, v31, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v61, v31, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v60, v32, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v60, v32, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v59, v33, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v59, v33, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v6, v34, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v6, v34, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:896
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v55, v61, v31, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v61, v31, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v60, v32, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v60, v32, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v59, v33, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v59, v33, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v6, v34, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v6, v34, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:1152
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v54, v61, v31, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v61, v31, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v60, v32, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v60, v32, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v59, v33, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v59, v33, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v6, v34, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v6, v34, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:1408
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v53, v61, v31, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v61, v31, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v60, v32, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v60, v32, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v59, v33, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v59, v33, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v6, v34, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v6, v34, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:1664
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v52, v61, v31, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v61, v31, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v60, v32, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v60, v32, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v59, v33, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v59, v33, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v6, v34, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v6, v34, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:1920
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v51, v61, v31, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v61, v31, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v60, v32, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v60, v32, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v59, v33, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v59, v33, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v6, v34, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v6, v34, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:2176
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v50, v61, v31, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v61, v31, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v60, v32, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v60, v32, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v59, v33, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v59, v33, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v6, v34, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v6, v34, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:2432
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v49, v61, v31, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v61, v31, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v60, v32, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v60, v32, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v59, v33, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v59, v33, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v6, v34, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v6, v34, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:2688
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v48, v61, v31, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v61, v31, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v60, v32, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v60, v32, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v59, v33, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v59, v33, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v6, v34, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v6, v34, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:2944
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v46, v61, v31, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v61, v31, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v60, v32, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v60, v32, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v59, v33, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v59, v33, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v6, v34, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v6, v34, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:3200
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v47, v61, v31, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v61, v31, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v60, v32, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v60, v32, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v59, v33, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v59, v33, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v6, v34, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v6, v34, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:3456
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v45, v61, v31, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v61, v31, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v60, v32, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v60, v32, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v59, v33, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v59, v33, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v6, v34, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v6, v34, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:3712
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v44, v61, v31, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v61, v31, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v60, v32, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v60, v32, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v59, v33, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v59, v33, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v6, v34, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v6, v34, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:3968
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v43, v61, v31, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v61, v31, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v60, v32, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v60, v32, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v59, v33, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v59, v33, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v6, v34, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	v_lshrrev_b32_e32 v31, s12, v8
	;;#ASMSTART
	v_fma_mix_f32 v43, v6, v34, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	v_lshrrev_b32_e32 v6, s12, v7
	;;#ASMSTART
	v_and_or_b32 v31, v31, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v6, v6, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v62, v6, v38
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v61, v31, v38
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:144
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v58, v62, v31, v58 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v58, v62, v31, v58 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v58, v61, v32, v58 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	v_lshrrev_b32_e32 v7, s14, v7
	;;#ASMSTART
	v_fma_mix_f32 v58, v61, v32, v58 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v7, v7, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v60, v7, v38
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v58, v60, v33, v58 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	v_lshrrev_b32_e32 v8, s14, v8
	;;#ASMSTART
	v_fma_mix_f32 v58, v60, v33, v58 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_and_or_b32 v8, v8, v36, v37
	;;#ASMEND
	;;#ASMSTART
	v_pk_add_f16 v59, v8, v38
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v58, v59, v34, v58 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v58, v59, v34, v58 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:400
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v57, v62, v31, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v62, v31, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v61, v32, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v61, v32, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v60, v33, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v60, v33, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v59, v34, v57 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v57, v59, v34, v57 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:656
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v56, v62, v31, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v62, v31, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v61, v32, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v61, v32, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v60, v33, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v60, v33, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v59, v34, v56 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v56, v59, v34, v56 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:912
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v55, v62, v31, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v62, v31, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v61, v32, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v61, v32, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v60, v33, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v60, v33, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v59, v34, v55 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v55, v59, v34, v55 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:1168
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v54, v62, v31, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v62, v31, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v61, v32, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v61, v32, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v60, v33, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v60, v33, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v59, v34, v54 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v54, v59, v34, v54 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:1424
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v53, v62, v31, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v62, v31, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v61, v32, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v61, v32, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v60, v33, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v60, v33, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v59, v34, v53 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v53, v59, v34, v53 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:1680
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v52, v62, v31, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v62, v31, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v61, v32, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v61, v32, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v60, v33, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v60, v33, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v59, v34, v52 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v52, v59, v34, v52 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:1936
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v51, v62, v31, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v62, v31, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v61, v32, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v61, v32, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v60, v33, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v60, v33, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v59, v34, v51 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v51, v59, v34, v51 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:2192
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v50, v62, v31, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v62, v31, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v61, v32, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v61, v32, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v60, v33, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v60, v33, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v59, v34, v50 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v50, v59, v34, v50 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:2448
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v49, v62, v31, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v62, v31, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v61, v32, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v61, v32, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v60, v33, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v60, v33, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v59, v34, v49 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v49, v59, v34, v49 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:2704
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v48, v62, v31, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v62, v31, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v61, v32, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v61, v32, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v60, v33, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v60, v33, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v59, v34, v48 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v48, v59, v34, v48 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:2960
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v46, v62, v31, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v62, v31, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v61, v32, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v61, v32, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v60, v33, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v60, v33, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v59, v34, v46 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v46, v59, v34, v46 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:3216
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v47, v62, v31, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v62, v31, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v61, v32, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v61, v32, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v60, v33, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v60, v33, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v59, v34, v47 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v47, v59, v34, v47 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:3472
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v45, v62, v31, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v62, v31, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v61, v32, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v61, v32, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v60, v33, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v60, v33, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v59, v34, v45 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v45, v59, v34, v45 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[31:34], v5 offset:3728
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v44, v62, v31, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	ds_read_b128 v[5:8], v5 offset:3984
	s_waitcnt lgkmcnt(0)
	;;#ASMSTART
	v_fma_mix_f32 v43, v62, v5, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v62, v31, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v62, v5, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v61, v32, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v61, v6, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v61, v32, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v61, v6, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v60, v33, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v60, v7, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v60, v33, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v60, v7, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v59, v34, v44 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v59, v8, v43 op_sel:[0,0,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v44, v59, v34, v44 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	;;#ASMSTART
	v_fma_mix_f32 v43, v59, v8, v43 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	;;#ASMEND
	s_cbranch_scc0 .LBB8_30
; %bb.31:                               ;   in Loop: Header=BB8_29 Depth=2
	s_lshl_b32 s12, s11, 3
	s_lshl2_add_u32 s11, s11, 0
	s_or_b32 s13, s12, 22
	s_or_b32 s14, s12, 16
	v_lshrrev_b32_e32 v5, s13, v2
	v_bfe_u32 v6, v4, s14, 4
	s_or_b32 s12, s12, 20
	s_and_b32 vcc_lo, exec_lo, s10
	v_bfe_u32 v7, v4, s12, 4
	v_lshlrev_b32_e32 v5, 4, v5
	s_mov_b32 s10, 0
	v_and_or_b32 v5, v5, 48, v6
	v_lshrrev_b32_e32 v6, s13, v3
	v_cvt_f32_ubyte0_e32 v5, v5
	v_lshlrev_b32_e32 v6, 4, v6
	v_mul_f32_e32 v5, v1, v5
	v_and_or_b32 v6, v6, 48, v7
	v_add_nc_u32_e64 v7, 0x1000, s11
	s_mov_b32 s11, 1
	v_fmac_f32_e32 v26, v5, v58
	v_cvt_f32_ubyte0_e32 v6, v6
	ds_read2_b32 v[31:32], v7 offset0:2 offset1:6
	v_fmac_f32_e32 v25, v5, v57
	v_fmac_f32_e32 v24, v5, v56
	v_fmac_f32_e32 v23, v5, v55
	v_mul_f32_e64 v6, -v42, v6
	v_fmac_f32_e32 v22, v5, v54
	v_fmac_f32_e32 v21, v5, v53
	v_fmac_f32_e32 v20, v5, v52
	v_fmac_f32_e32 v19, v5, v51
	v_fmac_f32_e32 v18, v5, v50
	v_fmac_f32_e32 v17, v5, v49
	v_fmac_f32_e32 v16, v5, v48
	v_fmac_f32_e32 v15, v5, v46
	v_fmac_f32_e32 v14, v5, v47
	v_fmac_f32_e32 v13, v5, v45
	v_fmac_f32_e32 v12, v5, v44
	v_fmac_f32_e32 v11, v5, v43
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v26, v6, v31
	v_fmac_f32_e32 v25, v6, v32
	ds_read2_b32 v[31:32], v7 offset0:10 offset1:14
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v24, v6, v31
	v_fmac_f32_e32 v23, v6, v32
	ds_read2_b32 v[31:32], v7 offset0:18 offset1:22
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v22, v6, v31
	v_fmac_f32_e32 v21, v6, v32
	ds_read2_b32 v[31:32], v7 offset0:26 offset1:30
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v20, v6, v31
	v_fmac_f32_e32 v19, v6, v32
	ds_read2_b32 v[31:32], v7 offset0:34 offset1:38
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v18, v6, v31
	v_fmac_f32_e32 v17, v6, v32
	ds_read2_b32 v[31:32], v7 offset0:42 offset1:46
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v16, v6, v31
	v_fmac_f32_e32 v15, v6, v32
	ds_read2_b32 v[31:32], v7 offset0:50 offset1:54
	ds_read2_b32 v[7:8], v7 offset0:58 offset1:62
	s_waitcnt lgkmcnt(1)
	v_fmac_f32_e32 v14, v6, v31
	v_fmac_f32_e32 v13, v6, v32
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v12, v6, v7
	v_fmac_f32_e32 v11, v6, v8
	s_cbranch_vccz .LBB8_29
; %bb.32:                               ;   in Loop: Header=BB8_2 Depth=1
	s_add_i32 s6, s6, 1
	s_cmp_eq_u32 s6, s7
	s_cbranch_scc0 .LBB8_2
; %bb.33:
	s_clause 0x1                            ; 8-byte Folded Reload
	s_waitcnt_vscnt null, 0x0
	buffer_load_dword v1, off, s[28:31], 0
	buffer_load_dword v2, off, s[28:31], 0 offset:4
.LBB8_34:
	s_waitcnt vmcnt(0)
	v_lshlrev_b64 v[0:1], 2, v[1:2]
	s_cmp_lt_i32 s5, s22
	s_mul_hi_i32 s1, s22, s8
	s_cselect_b32 s3, -1, 0
	s_mul_i32 s2, s22, s8
	s_and_b32 s6, s0, s3
	v_add_co_u32 v0, vcc_lo, s18, v0
	v_add_co_ci_u32_e32 v1, vcc_lo, s19, v1, vcc_lo
	s_and_saveexec_b32 s3, s6
	s_cbranch_execz .LBB8_36
; %bb.35:
	s_ashr_i32 s6, s5, 31
	s_add_u32 s7, s2, s5
	s_addc_u32 s6, s1, s6
	s_mul_i32 s8, s7, s4
	s_mul_hi_u32 s9, s7, s20
	s_add_i32 s8, s9, s8
	s_mul_i32 s9, s6, s20
	s_mul_i32 s6, s7, s20
	s_add_i32 s7, s8, s9
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v26, off
.LBB8_36:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s3
	s_or_b32 s6, s5, 1
	s_cmp_lt_i32 s6, s22
	s_cselect_b32 s3, -1, 0
	s_and_b32 s7, s0, s3
	s_and_saveexec_b32 s3, s7
	s_cbranch_execz .LBB8_38
; %bb.37:
	s_ashr_i32 s7, s6, 31
	s_add_u32 s6, s2, s6
	s_addc_u32 s7, s1, s7
	s_mul_i32 s8, s6, s4
	s_mul_hi_u32 s9, s6, s20
	s_mul_i32 s7, s7, s20
	s_add_i32 s8, s9, s8
	s_mul_i32 s6, s6, s20
	s_add_i32 s7, s8, s7
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v25, off
.LBB8_38:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s3
	s_or_b32 s6, s5, 2
	s_cmp_lt_i32 s6, s22
	s_cselect_b32 s3, -1, 0
	s_and_b32 s7, s0, s3
	s_and_saveexec_b32 s3, s7
	s_cbranch_execz .LBB8_40
; %bb.39:
	s_ashr_i32 s7, s6, 31
	s_add_u32 s6, s2, s6
	s_addc_u32 s7, s1, s7
	s_mul_i32 s8, s6, s4
	s_mul_hi_u32 s9, s6, s20
	s_mul_i32 s7, s7, s20
	s_add_i32 s8, s9, s8
	s_mul_i32 s6, s6, s20
	s_add_i32 s7, s8, s7
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v24, off
.LBB8_40:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s3
	s_or_b32 s6, s5, 3
	s_cmp_lt_i32 s6, s22
	s_cselect_b32 s3, -1, 0
	s_and_b32 s7, s0, s3
	s_and_saveexec_b32 s3, s7
	s_cbranch_execz .LBB8_42
; %bb.41:
	s_ashr_i32 s7, s6, 31
	s_add_u32 s6, s2, s6
	s_addc_u32 s7, s1, s7
	s_mul_i32 s8, s6, s4
	s_mul_hi_u32 s9, s6, s20
	s_mul_i32 s7, s7, s20
	s_add_i32 s8, s9, s8
	s_mul_i32 s6, s6, s20
	s_add_i32 s7, s8, s7
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v23, off
.LBB8_42:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s3
	s_or_b32 s6, s5, 4
	s_cmp_lt_i32 s6, s22
	s_cselect_b32 s3, -1, 0
	s_and_b32 s7, s0, s3
	s_and_saveexec_b32 s3, s7
	s_cbranch_execz .LBB8_44
; %bb.43:
	s_ashr_i32 s7, s6, 31
	s_add_u32 s6, s2, s6
	s_addc_u32 s7, s1, s7
	s_mul_i32 s8, s6, s4
	s_mul_hi_u32 s9, s6, s20
	s_mul_i32 s7, s7, s20
	s_add_i32 s8, s9, s8
	s_mul_i32 s6, s6, s20
	s_add_i32 s7, s8, s7
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v22, off
.LBB8_44:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s3
	s_or_b32 s6, s5, 5
	s_cmp_lt_i32 s6, s22
	s_cselect_b32 s3, -1, 0
	s_and_b32 s7, s0, s3
	s_and_saveexec_b32 s3, s7
	s_cbranch_execz .LBB8_46
; %bb.45:
	s_ashr_i32 s7, s6, 31
	s_add_u32 s6, s2, s6
	s_addc_u32 s7, s1, s7
	s_mul_i32 s8, s6, s4
	s_mul_hi_u32 s9, s6, s20
	s_mul_i32 s7, s7, s20
	s_add_i32 s8, s9, s8
	s_mul_i32 s6, s6, s20
	s_add_i32 s7, s8, s7
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v21, off
.LBB8_46:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s3
	s_or_b32 s6, s5, 6
	s_cmp_lt_i32 s6, s22
	s_cselect_b32 s3, -1, 0
	s_and_b32 s7, s0, s3
	s_and_saveexec_b32 s3, s7
	s_cbranch_execz .LBB8_48
; %bb.47:
	s_ashr_i32 s7, s6, 31
	s_add_u32 s6, s2, s6
	s_addc_u32 s7, s1, s7
	s_mul_i32 s8, s6, s4
	s_mul_hi_u32 s9, s6, s20
	s_mul_i32 s7, s7, s20
	s_add_i32 s8, s9, s8
	s_mul_i32 s6, s6, s20
	s_add_i32 s7, s8, s7
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v20, off
.LBB8_48:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s3
	s_or_b32 s6, s5, 7
	s_cmp_lt_i32 s6, s22
	s_cselect_b32 s3, -1, 0
	s_and_b32 s7, s0, s3
	s_and_saveexec_b32 s3, s7
	s_cbranch_execz .LBB8_50
; %bb.49:
	s_ashr_i32 s7, s6, 31
	s_add_u32 s6, s2, s6
	s_addc_u32 s7, s1, s7
	s_mul_i32 s8, s6, s4
	s_mul_hi_u32 s9, s6, s20
	s_mul_i32 s7, s7, s20
	s_add_i32 s8, s9, s8
	s_mul_i32 s6, s6, s20
	s_add_i32 s7, s8, s7
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v19, off
.LBB8_50:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s3
	s_or_b32 s6, s5, 8
	s_cmp_lt_i32 s6, s22
	s_cselect_b32 s3, -1, 0
	s_and_b32 s7, s0, s3
	s_and_saveexec_b32 s3, s7
	s_cbranch_execz .LBB8_52
; %bb.51:
	s_ashr_i32 s7, s6, 31
	s_add_u32 s6, s2, s6
	s_addc_u32 s7, s1, s7
	s_mul_i32 s8, s6, s4
	s_mul_hi_u32 s9, s6, s20
	s_mul_i32 s7, s7, s20
	s_add_i32 s8, s9, s8
	s_mul_i32 s6, s6, s20
	s_add_i32 s7, s8, s7
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v18, off
.LBB8_52:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s3
	s_or_b32 s6, s5, 9
	s_cmp_lt_i32 s6, s22
	s_cselect_b32 s3, -1, 0
	s_and_b32 s7, s0, s3
	s_and_saveexec_b32 s3, s7
	s_cbranch_execz .LBB8_54
; %bb.53:
	s_ashr_i32 s7, s6, 31
	s_add_u32 s6, s2, s6
	s_addc_u32 s7, s1, s7
	s_mul_i32 s8, s6, s4
	s_mul_hi_u32 s9, s6, s20
	s_mul_i32 s7, s7, s20
	s_add_i32 s8, s9, s8
	s_mul_i32 s6, s6, s20
	s_add_i32 s7, s8, s7
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v17, off
.LBB8_54:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s3
	s_or_b32 s6, s5, 10
	s_cmp_lt_i32 s6, s22
	s_cselect_b32 s3, -1, 0
	s_and_b32 s7, s0, s3
	s_and_saveexec_b32 s3, s7
	s_cbranch_execz .LBB8_56
; %bb.55:
	s_ashr_i32 s7, s6, 31
	s_add_u32 s6, s2, s6
	s_addc_u32 s7, s1, s7
	s_mul_i32 s8, s6, s4
	s_mul_hi_u32 s9, s6, s20
	s_mul_i32 s7, s7, s20
	s_add_i32 s8, s9, s8
	s_mul_i32 s6, s6, s20
	s_add_i32 s7, s8, s7
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v16, off
.LBB8_56:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s3
	s_or_b32 s6, s5, 11
	s_cmp_lt_i32 s6, s22
	s_cselect_b32 s3, -1, 0
	s_and_b32 s7, s0, s3
	s_and_saveexec_b32 s3, s7
	s_cbranch_execz .LBB8_58
; %bb.57:
	s_ashr_i32 s7, s6, 31
	s_add_u32 s6, s2, s6
	s_addc_u32 s7, s1, s7
	s_mul_i32 s8, s6, s4
	s_mul_hi_u32 s9, s6, s20
	s_mul_i32 s7, s7, s20
	s_add_i32 s8, s9, s8
	s_mul_i32 s6, s6, s20
	s_add_i32 s7, s8, s7
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v15, off
.LBB8_58:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s3
	s_or_b32 s6, s5, 12
	s_cmp_lt_i32 s6, s22
	s_cselect_b32 s3, -1, 0
	s_and_b32 s7, s0, s3
	s_and_saveexec_b32 s3, s7
	s_cbranch_execz .LBB8_60
; %bb.59:
	s_ashr_i32 s7, s6, 31
	s_add_u32 s6, s2, s6
	s_addc_u32 s7, s1, s7
	s_mul_i32 s8, s6, s4
	s_mul_hi_u32 s9, s6, s20
	s_mul_i32 s7, s7, s20
	s_add_i32 s8, s9, s8
	s_mul_i32 s6, s6, s20
	s_add_i32 s7, s8, s7
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v14, off
.LBB8_60:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s3
	s_or_b32 s6, s5, 13
	s_cmp_lt_i32 s6, s22
	s_cselect_b32 s3, -1, 0
	s_and_b32 s7, s0, s3
	s_and_saveexec_b32 s3, s7
	s_cbranch_execz .LBB8_62
; %bb.61:
	s_ashr_i32 s7, s6, 31
	s_add_u32 s6, s2, s6
	s_addc_u32 s7, s1, s7
	s_mul_i32 s8, s6, s4
	s_mul_hi_u32 s9, s6, s20
	s_mul_i32 s7, s7, s20
	s_add_i32 s8, s9, s8
	s_mul_i32 s6, s6, s20
	s_add_i32 s7, s8, s7
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v13, off
.LBB8_62:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s3
	s_or_b32 s6, s5, 14
	s_cmp_lt_i32 s6, s22
	s_cselect_b32 s3, -1, 0
	s_and_b32 s7, s0, s3
	s_and_saveexec_b32 s3, s7
	s_cbranch_execz .LBB8_64
; %bb.63:
	s_ashr_i32 s7, s6, 31
	s_add_u32 s6, s2, s6
	s_addc_u32 s7, s1, s7
	s_mul_i32 s8, s6, s4
	s_mul_hi_u32 s9, s6, s20
	s_mul_i32 s7, s7, s20
	s_add_i32 s8, s9, s8
	s_mul_i32 s6, s6, s20
	s_add_i32 s7, s8, s7
	s_lshl_b64 s[6:7], s[6:7], 2
	v_add_co_u32 v2, vcc_lo, v0, s6
	v_add_co_ci_u32_e32 v3, vcc_lo, s7, v1, vcc_lo
	global_store_dword v[2:3], v12, off
.LBB8_64:
	s_waitcnt_depctr depctr_vm_vsrc(0)
	s_or_b32 exec_lo, exec_lo, s3
	s_or_b32 s5, s5, 15
	s_cmp_lt_i32 s5, s22
	s_cselect_b32 s3, -1, 0
	s_and_b32 s0, s0, s3
	s_and_saveexec_b32 s3, s0
	s_cbranch_execz .LBB8_66
; %bb.65:
	s_ashr_i32 s0, s5, 31
	s_add_u32 s2, s2, s5
	s_addc_u32 s0, s1, s0
	s_mul_i32 s3, s2, s4
	s_mul_hi_u32 s4, s2, s20
	s_add_i32 s1, s4, s3
	s_mul_i32 s3, s0, s20
	s_mul_i32 s0, s2, s20
	s_add_i32 s1, s1, s3
	s_lshl_b64 s[0:1], s[0:1], 2
	v_add_co_u32 v0, vcc_lo, v0, s0
	v_add_co_ci_u32_e32 v1, vcc_lo, s1, v1, vcc_lo
	global_store_dword v[0:1], v11, off
.LBB8_66:
	s_endpgm
.Lfunc_end8:
	.size	_ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi1ELi16ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii, .Lfunc_end8-_ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi1ELi16ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii
	.cfi_endproc
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel _ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi1ELi16ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii
		.amdhsa_group_segment_fixed_size 0
		.amdhsa_private_segment_fixed_size 12
		.amdhsa_kernarg_size 60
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
		.amdhsa_system_sgpr_private_segment_wavefront_offset 1
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 1
		.amdhsa_system_sgpr_workgroup_id_z 1
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 64
		.amdhsa_next_free_sgpr 32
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
	.section	.text._ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi1ELi16ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii,"axG",@progbits,_ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi1ELi16ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii,comdat
                                        ; -- End function
	.set .L_ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi1ELi16ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.num_vgpr, 64
	.set .L_ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi1ELi16ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.num_agpr, 0
	.set .L_ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi1ELi16ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.numbered_sgpr, 32
	.set .L_ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi1ELi16ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.num_named_barrier, 0
	.set .L_ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi1ELi16ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.private_seg_size, 12
	.set .L_ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi1ELi16ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.uses_vcc, 1
	.set .L_ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi1ELi16ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.uses_flat_scratch, 0
	.set .L_ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi1ELi16ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.has_dyn_sized_stack, 0
	.set .L_ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi1ELi16ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.has_recursion, 0
	.set .L_ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi1ELi16ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 28436
; TotalNumSgprs: 34
; NumVgprs: 64
; ScratchSize: 12
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 7
; NumSGPRsForWavesPerEU: 34
; NumVGPRsForWavesPerEU: 64
; Occupancy: 16
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 1
; COMPUTE_PGM_RSRC2:USER_SGPR: 6
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 1
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
	.section	.AMDGPU.gpr_maximums,"",@progbits
	.set amdgpu.max_num_vgpr, 0
	.set amdgpu.max_num_agpr, 0
	.set amdgpu.max_num_sgpr, 0
	.set amdgpu.max_num_named_barrier, 0
	.section	.AMDGPU.csdata,"",@progbits
	.hidden	_ZTVSo                          ; @_ZTVSo
	.type	_ZTVSo,@object
	.section	.rodata._ZTVSo,"aG",@progbits,_ZTVSo,comdat
	.weak	_ZTVSo
	.p2align	3, 0x0
_ZTVSo:
	.quad	16
	.quad	0
	.quad	0
	.quad	0
	.quad	0
	.quad	-16
	.quad	-16
	.quad	0
	.quad	0
	.quad	0
	.size	_ZTVSo, 80

	.hidden	_ZTVSt13basic_ostreamIwSt11char_traitsIwEE ; @_ZTVSt13basic_ostreamIwSt11char_traitsIwEE
	.type	_ZTVSt13basic_ostreamIwSt11char_traitsIwEE,@object
	.section	.rodata._ZTVSt13basic_ostreamIwSt11char_traitsIwEE,"aG",@progbits,_ZTVSt13basic_ostreamIwSt11char_traitsIwEE,comdat
	.weak	_ZTVSt13basic_ostreamIwSt11char_traitsIwEE
	.p2align	3, 0x0
_ZTVSt13basic_ostreamIwSt11char_traitsIwEE:
	.quad	16
	.quad	0
	.quad	0
	.quad	0
	.quad	0
	.quad	-16
	.quad	-16
	.quad	0
	.quad	0
	.quad	0
	.size	_ZTVSt13basic_ostreamIwSt11char_traitsIwEE, 80

	.hidden	_ZTVSi                          ; @_ZTVSi
	.type	_ZTVSi,@object
	.section	.rodata._ZTVSi,"aG",@progbits,_ZTVSi,comdat
	.weak	_ZTVSi
	.p2align	3, 0x0
_ZTVSi:
	.quad	24
	.quad	0
	.quad	0
	.quad	0
	.quad	0
	.quad	-24
	.quad	-24
	.quad	0
	.quad	0
	.quad	0
	.size	_ZTVSi, 80

	.hidden	_ZTVSt13basic_istreamIwSt11char_traitsIwEE ; @_ZTVSt13basic_istreamIwSt11char_traitsIwEE
	.type	_ZTVSt13basic_istreamIwSt11char_traitsIwEE,@object
	.section	.rodata._ZTVSt13basic_istreamIwSt11char_traitsIwEE,"aG",@progbits,_ZTVSt13basic_istreamIwSt11char_traitsIwEE,comdat
	.weak	_ZTVSt13basic_istreamIwSt11char_traitsIwEE
	.p2align	3, 0x0
_ZTVSt13basic_istreamIwSt11char_traitsIwEE:
	.quad	24
	.quad	0
	.quad	0
	.quad	0
	.quad	0
	.quad	-24
	.quad	-24
	.quad	0
	.quad	0
	.quad	0
	.size	_ZTVSt13basic_istreamIwSt11char_traitsIwEE, 80

	.hidden	_ZTVSd                          ; @_ZTVSd
	.type	_ZTVSd,@object
	.section	.rodata._ZTVSd,"aG",@progbits,_ZTVSd,comdat
	.weak	_ZTVSd
	.p2align	3, 0x0
_ZTVSd:
	.quad	32
	.quad	0
	.quad	0
	.quad	0
	.quad	0
	.quad	32
	.quad	0
	.quad	0
	.quad	0
	.quad	0
	.quad	16
	.quad	-16
	.quad	0
	.quad	0
	.quad	0
	.quad	-32
	.quad	-32
	.quad	0
	.quad	0
	.quad	0
	.size	_ZTVSd, 160

	.hidden	_ZTCSd0_Si                      ; @_ZTCSd0_Si
	.type	_ZTCSd0_Si,@object
	.section	.rodata._ZTCSd0_Si,"aG",@progbits,_ZTCSd0_Si,comdat
	.weak	_ZTCSd0_Si
	.p2align	3, 0x0
_ZTCSd0_Si:
	.quad	32
	.quad	0
	.quad	0
	.quad	0
	.quad	0
	.quad	-32
	.quad	-32
	.quad	0
	.quad	0
	.quad	0
	.size	_ZTCSd0_Si, 80

	.hidden	_ZTCSd16_So                     ; @_ZTCSd16_So
	.type	_ZTCSd16_So,@object
	.section	.rodata._ZTCSd16_So,"aG",@progbits,_ZTCSd16_So,comdat
	.weak	_ZTCSd16_So
	.p2align	3, 0x0
_ZTCSd16_So:
	.quad	16
	.quad	0
	.quad	0
	.quad	0
	.quad	0
	.quad	-16
	.quad	-16
	.quad	0
	.quad	0
	.quad	0
	.size	_ZTCSd16_So, 80

	.hidden	_ZTVSt14basic_iostreamIwSt11char_traitsIwEE ; @_ZTVSt14basic_iostreamIwSt11char_traitsIwEE
	.type	_ZTVSt14basic_iostreamIwSt11char_traitsIwEE,@object
	.section	.rodata._ZTVSt14basic_iostreamIwSt11char_traitsIwEE,"aG",@progbits,_ZTVSt14basic_iostreamIwSt11char_traitsIwEE,comdat
	.weak	_ZTVSt14basic_iostreamIwSt11char_traitsIwEE
	.p2align	3, 0x0
_ZTVSt14basic_iostreamIwSt11char_traitsIwEE:
	.quad	32
	.quad	0
	.quad	0
	.quad	0
	.quad	0
	.quad	32
	.quad	0
	.quad	0
	.quad	0
	.quad	0
	.quad	16
	.quad	-16
	.quad	0
	.quad	0
	.quad	0
	.quad	-32
	.quad	-32
	.quad	0
	.quad	0
	.quad	0
	.size	_ZTVSt14basic_iostreamIwSt11char_traitsIwEE, 160

	.hidden	_ZTCSt14basic_iostreamIwSt11char_traitsIwEE0_St13basic_istreamIwS1_E ; @_ZTCSt14basic_iostreamIwSt11char_traitsIwEE0_St13basic_istreamIwS1_E
	.type	_ZTCSt14basic_iostreamIwSt11char_traitsIwEE0_St13basic_istreamIwS1_E,@object
	.section	.rodata._ZTCSt14basic_iostreamIwSt11char_traitsIwEE0_St13basic_istreamIwS1_E,"aG",@progbits,_ZTCSt14basic_iostreamIwSt11char_traitsIwEE0_St13basic_istreamIwS1_E,comdat
	.weak	_ZTCSt14basic_iostreamIwSt11char_traitsIwEE0_St13basic_istreamIwS1_E
	.p2align	3, 0x0
_ZTCSt14basic_iostreamIwSt11char_traitsIwEE0_St13basic_istreamIwS1_E:
	.quad	32
	.quad	0
	.quad	0
	.quad	0
	.quad	0
	.quad	-32
	.quad	-32
	.quad	0
	.quad	0
	.quad	0
	.size	_ZTCSt14basic_iostreamIwSt11char_traitsIwEE0_St13basic_istreamIwS1_E, 80

	.hidden	_ZTCSt14basic_iostreamIwSt11char_traitsIwEE16_St13basic_ostreamIwS1_E ; @_ZTCSt14basic_iostreamIwSt11char_traitsIwEE16_St13basic_ostreamIwS1_E
	.type	_ZTCSt14basic_iostreamIwSt11char_traitsIwEE16_St13basic_ostreamIwS1_E,@object
	.section	.rodata._ZTCSt14basic_iostreamIwSt11char_traitsIwEE16_St13basic_ostreamIwS1_E,"aG",@progbits,_ZTCSt14basic_iostreamIwSt11char_traitsIwEE16_St13basic_ostreamIwS1_E,comdat
	.weak	_ZTCSt14basic_iostreamIwSt11char_traitsIwEE16_St13basic_ostreamIwS1_E
	.p2align	3, 0x0
_ZTCSt14basic_iostreamIwSt11char_traitsIwEE16_St13basic_ostreamIwS1_E:
	.quad	16
	.quad	0
	.quad	0
	.quad	0
	.quad	0
	.quad	-16
	.quad	-16
	.quad	0
	.quad	0
	.quad	0
	.size	_ZTCSt14basic_iostreamIwSt11char_traitsIwEE16_St13basic_ostreamIwS1_E, 80

	.type	__hip_cuid_c10f8f3715f589cc,@object ; @__hip_cuid_c10f8f3715f589cc
	.section	.bss,"aw",@nobits
	.globl	__hip_cuid_c10f8f3715f589cc
__hip_cuid_c10f8f3715f589cc:
	.byte	0                               ; 0x0
	.size	__hip_cuid_c10f8f3715f589cc, 1

	.ident	"AMD clang version 23.0.0git (https://github.com/ROCm/llvm-project.git 0bace1908348b840e6aa1b4b6e12151dae208158)"
	.section	".note.GNU-stack","",@progbits
	.addrsig
	.addrsig_sym __hip_cuid_c10f8f3715f589cc
	.amdgpu_metadata
---
amdhsa.kernels:
  - .args:
      - .actual_access:  write_only
        .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .actual_access:  read_only
        .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .offset:         16
        .size:           4
        .value_kind:     by_value
      - .offset:         20
        .size:           4
        .value_kind:     by_value
      - .offset:         24
        .size:           4
        .value_kind:     by_value
      - .offset:         28
        .size:           4
        .value_kind:     by_value
      - .offset:         32
        .size:           4
        .value_kind:     hidden_block_count_x
      - .offset:         36
        .size:           4
        .value_kind:     hidden_block_count_y
      - .offset:         40
        .size:           4
        .value_kind:     hidden_block_count_z
      - .offset:         44
        .size:           2
        .value_kind:     hidden_group_size_x
      - .offset:         46
        .size:           2
        .value_kind:     hidden_group_size_y
      - .offset:         48
        .size:           2
        .value_kind:     hidden_group_size_z
      - .offset:         50
        .size:           2
        .value_kind:     hidden_remainder_x
      - .offset:         52
        .size:           2
        .value_kind:     hidden_remainder_y
      - .offset:         54
        .size:           2
        .value_kind:     hidden_remainder_z
      - .offset:         72
        .size:           8
        .value_kind:     hidden_global_offset_x
      - .offset:         80
        .size:           8
        .value_kind:     hidden_global_offset_y
      - .offset:         88
        .size:           8
        .value_kind:     hidden_global_offset_z
      - .offset:         96
        .size:           2
        .value_kind:     hidden_grid_dims
    .gfx1250_revision: B0
    .group_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .kernarg_segment_size: 288
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 1024
    .name:           _ZL15mmq_q4kt_reducePfPKfiiii
    .private_segment_fixed_size: 0
    .sgpr_count:     15
    .sgpr_spill_count: 0
    .symbol:         _ZL15mmq_q4kt_reducePfPKfiiii.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     6
    .vgpr_spill_count: 0
    .wavefront_size: 32
    .workgroup_processor_mode: 1
  - .args:
      - .actual_access:  read_only
        .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .actual_access:  read_only
        .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .actual_access:  read_only
        .address_space:  global
        .offset:         16
        .size:           8
        .value_kind:     global_buffer
      - .actual_access:  write_only
        .address_space:  global
        .offset:         24
        .size:           8
        .value_kind:     global_buffer
      - .offset:         32
        .size:           4
        .value_kind:     by_value
      - .offset:         36
        .size:           4
        .value_kind:     by_value
      - .offset:         40
        .size:           4
        .value_kind:     by_value
      - .offset:         44
        .size:           4
        .value_kind:     by_value
      - .offset:         48
        .size:           4
        .value_kind:     by_value
      - .offset:         52
        .size:           4
        .value_kind:     by_value
      - .offset:         56
        .size:           4
        .value_kind:     by_value
    .gfx1250_revision: B0
    .group_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .kernarg_segment_size: 60
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 128
    .name:           _ZL15mmq_q4kt_kernelILi128ELi16ELi256ELi1ELi0ELi16ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii
    .private_segment_fixed_size: 12
    .sgpr_count:     30
    .sgpr_spill_count: 0
    .symbol:         _ZL15mmq_q4kt_kernelILi128ELi16ELi256ELi1ELi0ELi16ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     64
    .vgpr_spill_count: 2
    .wavefront_size: 32
    .workgroup_processor_mode: 1
  - .args:
      - .actual_access:  read_only
        .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .actual_access:  read_only
        .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .actual_access:  read_only
        .address_space:  global
        .offset:         16
        .size:           8
        .value_kind:     global_buffer
      - .actual_access:  write_only
        .address_space:  global
        .offset:         24
        .size:           8
        .value_kind:     global_buffer
      - .offset:         32
        .size:           4
        .value_kind:     by_value
      - .offset:         36
        .size:           4
        .value_kind:     by_value
      - .offset:         40
        .size:           4
        .value_kind:     by_value
      - .offset:         44
        .size:           4
        .value_kind:     by_value
      - .offset:         48
        .size:           4
        .value_kind:     by_value
      - .offset:         52
        .size:           4
        .value_kind:     by_value
      - .offset:         56
        .size:           4
        .value_kind:     by_value
    .gfx1250_revision: B0
    .group_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .kernarg_segment_size: 60
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 128
    .name:           _ZL15mmq_q4kt_kernelILi128ELi16ELi256ELi1ELi0ELi16ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii
    .private_segment_fixed_size: 12
    .sgpr_count:     30
    .sgpr_spill_count: 0
    .symbol:         _ZL15mmq_q4kt_kernelILi128ELi16ELi256ELi1ELi0ELi16ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     64
    .vgpr_spill_count: 2
    .wavefront_size: 32
    .workgroup_processor_mode: 1
  - .args:
      - .actual_access:  read_only
        .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .actual_access:  read_only
        .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .actual_access:  read_only
        .address_space:  global
        .offset:         16
        .size:           8
        .value_kind:     global_buffer
      - .actual_access:  write_only
        .address_space:  global
        .offset:         24
        .size:           8
        .value_kind:     global_buffer
      - .offset:         32
        .size:           4
        .value_kind:     by_value
      - .offset:         36
        .size:           4
        .value_kind:     by_value
      - .offset:         40
        .size:           4
        .value_kind:     by_value
      - .offset:         44
        .size:           4
        .value_kind:     by_value
      - .offset:         48
        .size:           4
        .value_kind:     by_value
      - .offset:         52
        .size:           4
        .value_kind:     by_value
      - .offset:         56
        .size:           4
        .value_kind:     by_value
    .gfx1250_revision: B0
    .group_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .kernarg_segment_size: 60
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 128
    .name:           _ZL15mmq_q4kt_kernelILi128ELi8ELi128ELi1ELi0ELi20ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii
    .private_segment_fixed_size: 0
    .sgpr_count:     26
    .sgpr_spill_count: 0
    .symbol:         _ZL15mmq_q4kt_kernelILi128ELi8ELi128ELi1ELi0ELi20ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     47
    .vgpr_spill_count: 0
    .wavefront_size: 32
    .workgroup_processor_mode: 1
  - .args:
      - .actual_access:  read_only
        .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .actual_access:  read_only
        .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .actual_access:  read_only
        .address_space:  global
        .offset:         16
        .size:           8
        .value_kind:     global_buffer
      - .actual_access:  write_only
        .address_space:  global
        .offset:         24
        .size:           8
        .value_kind:     global_buffer
      - .offset:         32
        .size:           4
        .value_kind:     by_value
      - .offset:         36
        .size:           4
        .value_kind:     by_value
      - .offset:         40
        .size:           4
        .value_kind:     by_value
      - .offset:         44
        .size:           4
        .value_kind:     by_value
      - .offset:         48
        .size:           4
        .value_kind:     by_value
      - .offset:         52
        .size:           4
        .value_kind:     by_value
      - .offset:         56
        .size:           4
        .value_kind:     by_value
    .gfx1250_revision: B0
    .group_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .kernarg_segment_size: 60
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 128
    .name:           _ZL15mmq_q4kt_kernelILi128ELi8ELi128ELi1ELi0ELi20ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii
    .private_segment_fixed_size: 0
    .sgpr_count:     26
    .sgpr_spill_count: 0
    .symbol:         _ZL15mmq_q4kt_kernelILi128ELi8ELi128ELi1ELi0ELi20ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     48
    .vgpr_spill_count: 0
    .wavefront_size: 32
    .workgroup_processor_mode: 1
  - .args:
      - .actual_access:  read_only
        .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .actual_access:  read_only
        .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .actual_access:  read_only
        .address_space:  global
        .offset:         16
        .size:           8
        .value_kind:     global_buffer
      - .actual_access:  write_only
        .address_space:  global
        .offset:         24
        .size:           8
        .value_kind:     global_buffer
      - .offset:         32
        .size:           4
        .value_kind:     by_value
      - .offset:         36
        .size:           4
        .value_kind:     by_value
      - .offset:         40
        .size:           4
        .value_kind:     by_value
      - .offset:         44
        .size:           4
        .value_kind:     by_value
      - .offset:         48
        .size:           4
        .value_kind:     by_value
      - .offset:         52
        .size:           4
        .value_kind:     by_value
      - .offset:         56
        .size:           4
        .value_kind:     by_value
    .gfx1250_revision: B0
    .group_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .kernarg_segment_size: 60
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 128
    .name:           _ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi0ELi16ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii
    .private_segment_fixed_size: 12
    .sgpr_count:     30
    .sgpr_spill_count: 0
    .symbol:         _ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi0ELi16ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     64
    .vgpr_spill_count: 2
    .wavefront_size: 32
    .workgroup_processor_mode: 1
  - .args:
      - .actual_access:  read_only
        .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .actual_access:  read_only
        .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .actual_access:  read_only
        .address_space:  global
        .offset:         16
        .size:           8
        .value_kind:     global_buffer
      - .actual_access:  write_only
        .address_space:  global
        .offset:         24
        .size:           8
        .value_kind:     global_buffer
      - .offset:         32
        .size:           4
        .value_kind:     by_value
      - .offset:         36
        .size:           4
        .value_kind:     by_value
      - .offset:         40
        .size:           4
        .value_kind:     by_value
      - .offset:         44
        .size:           4
        .value_kind:     by_value
      - .offset:         48
        .size:           4
        .value_kind:     by_value
      - .offset:         52
        .size:           4
        .value_kind:     by_value
      - .offset:         56
        .size:           4
        .value_kind:     by_value
    .gfx1250_revision: B0
    .group_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .kernarg_segment_size: 60
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 128
    .name:           _ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi0ELi16ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii
    .private_segment_fixed_size: 12
    .sgpr_count:     30
    .sgpr_spill_count: 0
    .symbol:         _ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi0ELi16ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     64
    .vgpr_spill_count: 2
    .wavefront_size: 32
    .workgroup_processor_mode: 1
  - .args:
      - .actual_access:  read_only
        .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .actual_access:  read_only
        .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .actual_access:  read_only
        .address_space:  global
        .offset:         16
        .size:           8
        .value_kind:     global_buffer
      - .actual_access:  write_only
        .address_space:  global
        .offset:         24
        .size:           8
        .value_kind:     global_buffer
      - .offset:         32
        .size:           4
        .value_kind:     by_value
      - .offset:         36
        .size:           4
        .value_kind:     by_value
      - .offset:         40
        .size:           4
        .value_kind:     by_value
      - .offset:         44
        .size:           4
        .value_kind:     by_value
      - .offset:         48
        .size:           4
        .value_kind:     by_value
      - .offset:         52
        .size:           4
        .value_kind:     by_value
      - .offset:         56
        .size:           4
        .value_kind:     by_value
    .gfx1250_revision: B0
    .group_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .kernarg_segment_size: 60
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 128
    .name:           _ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi1ELi16ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii
    .private_segment_fixed_size: 12
    .sgpr_count:     34
    .sgpr_spill_count: 0
    .symbol:         _ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi1ELi16ELi1EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     64
    .vgpr_spill_count: 2
    .wavefront_size: 32
    .workgroup_processor_mode: 1
  - .args:
      - .actual_access:  read_only
        .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .actual_access:  read_only
        .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .actual_access:  read_only
        .address_space:  global
        .offset:         16
        .size:           8
        .value_kind:     global_buffer
      - .actual_access:  write_only
        .address_space:  global
        .offset:         24
        .size:           8
        .value_kind:     global_buffer
      - .offset:         32
        .size:           4
        .value_kind:     by_value
      - .offset:         36
        .size:           4
        .value_kind:     by_value
      - .offset:         40
        .size:           4
        .value_kind:     by_value
      - .offset:         44
        .size:           4
        .value_kind:     by_value
      - .offset:         48
        .size:           4
        .value_kind:     by_value
      - .offset:         52
        .size:           4
        .value_kind:     by_value
      - .offset:         56
        .size:           4
        .value_kind:     by_value
    .gfx1250_revision: B0
    .group_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .kernarg_segment_size: 60
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 128
    .name:           _ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi1ELi16ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii
    .private_segment_fixed_size: 12
    .sgpr_count:     34
    .sgpr_spill_count: 0
    .symbol:         _ZL15mmq_q4kt_kernelILi128ELi16ELi128ELi1ELi1ELi16ELi0EEvPK15HIP_vector_typeIjLj4EES3_PKfPfiiiiiii.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     64
    .vgpr_spill_count: 2
    .wavefront_size: 32
    .workgroup_processor_mode: 1
amdhsa.target:   amdgcn-amd-amdhsa-unknown-gfx1010
amdhsa.version:
  - 1
  - 2
...

	.end_amdgpu_metadata
