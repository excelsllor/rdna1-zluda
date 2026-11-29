	.text
	.globl _loop
_loop:
	global_load_dwordx4 v[10:13], v[4:5], off
	global_load_dwordx4 v[14:17], v[2:3], off
	v_add_nc_u32_e32 v9, 32, v9
	v_add_co_u32 v4, s0, 0x200, v4
	v_add_co_ci_u32_e64 v5, s0, 0, v5, s0
	v_add_co_u32 v2, s0, 0x200, v2
	v_cmp_le_i32_e64 s1, s5, v9
	v_add_co_ci_u32_e64 v3, s0, 0, v3, s0
	s_or_b32 s7, s1, s7
	s_waitcnt vmcnt(0)
	v_fma_mix_f32 v18, v10, v14, 0 op_sel_hi:[1,1,0]
	v_fma_mix_f32 v10, v10, v14, v18 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	v_fma_mix_f32 v10, v11, v15, v10 op_sel_hi:[1,1,0]
	v_fma_mix_f32 v10, v11, v15, v10 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	v_fma_mix_f32 v10, v12, v16, v10 op_sel_hi:[1,1,0]
	v_fma_mix_f32 v10, v12, v16, v10 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	v_fma_mix_f32 v10, v13, v17, v10 op_sel_hi:[1,1,0]
	v_fma_mix_f32 v10, v13, v17, v10 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	v_add_f32_e32 v8, v8, v10
	s_andn2_b32 exec_lo, exec_lo, s7
	s_cbranch_execnz 65498
