	.text
	.globl _t
_t:
	global_load_dwordx4 v[10:13], v[4:5], off
	global_load_dwordx4 v[14:17], v[2:3], off
	s_waitcnt vmcnt(0)
	v_add_f32_e32 v8, v8, v10
