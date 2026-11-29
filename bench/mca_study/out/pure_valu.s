	.text
	.globl _loop
_loop:
	v_fma_mix_f32 v18, v10, v14, 0 op_sel_hi:[1,1,0]
	v_fma_mix_f32 v10, v10, v14, v18 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	v_fma_mix_f32 v10, v11, v15, v10 op_sel_hi:[1,1,0]
	v_fma_mix_f32 v10, v11, v15, v10 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	v_fma_mix_f32 v10, v12, v16, v10 op_sel_hi:[1,1,0]
	v_fma_mix_f32 v10, v12, v16, v10 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	v_fma_mix_f32 v10, v13, v17, v10 op_sel_hi:[1,1,0]
	v_fma_mix_f32 v10, v13, v17, v10 op_sel:[1,1,0] op_sel_hi:[1,1,0]
	v_add_f32_e32 v8, v8, v10
