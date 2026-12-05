; ModuleID = 'llvm-link'
source_filename = "llvm-link"
target datalayout = "e-m:e-p:64:64-p1:64:64-p2:32:32-p3:32:32-p4:64:64-p5:32:32-p6:32:32-p7:160:256:256:32-p8:128:128:128:48-p9:192:256:256:32-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-v2048:2048-n32:64-S32-A5-G1-ni:7:8:9"
target triple = "amdgcn-amd-amdhsa"

%struct.heap_s = type { [16 x %struct.start_s], [16 x %struct.start_s], [16 x %struct.start_s], [16 x %struct.rtcsample_s], [16 x %struct.rtcsample_s], [16 x [256 x %struct.sdata_s]], i64, i64, i64, [14 x i64], i64 }
%struct.start_s = type { i32, [15 x i64] }
%struct.rtcsample_s = type { i64, [15 x i64] }
%struct.sdata_s = type { i64, i64, i32 }
%struct.header_t = type { i64, i64, i32, i32 }
%struct.payload_t = type { [64 x [8 x i64]] }

@global_smem = external addrspace(3) global [0 x i8], align 16
@__oclc_unsafe_math_opt = hidden addrspace(4) constant i32 0
@__oclc_correctly_rounded_sqrt32 = hidden addrspace(4) constant i32 1
@__oclc_finite_only_opt = hidden addrspace(4) constant i32 0
@__ZLUDA_PTX_IMPL_ATTRIBUTE_CLOCK_RATE = hidden addrspace(4) constant i32 1815000
@get_heap_ptr.heap = internal addrspace(1) global %struct.heap_s zeroinitializer, align 8
@__oclc_ISA_version = hidden addrspace(4) constant i32 10100
@__oclc_wavefrontsize64 = hidden addrspace(4) constant i32 0
@__oclc_wavefrontsize_log2 = hidden addrspace(4) constant i32 5
@__oclc_ABI_version = hidden addrspace(4) constant i32 500

; Function Attrs: denormal_fpenv(preservesign, float: ieee)
define amdgpu_kernel void @triage_probe(ptr addrspace(4) byref(i64) %0, ptr addrspace(4) byref(i64) %1, ptr addrspace(4) byref(i32) %2, ptr addrspace(4) byref(i64) %3) #0 {
  %5 = alloca i1, align 1, addrspace(5)
  %6 = alloca i1, align 1, addrspace(5)
  %7 = alloca i1, align 1, addrspace(5)
  %8 = alloca i1, align 1, addrspace(5)
  %9 = alloca i1, align 1, addrspace(5)
  %10 = alloca i1, align 1, addrspace(5)
  %11 = alloca i1, align 1, addrspace(5)
  %12 = alloca i32, align 4, addrspace(5)
  %13 = alloca i32, align 4, addrspace(5)
  %14 = alloca i32, align 4, addrspace(5)
  %15 = alloca i32, align 4, addrspace(5)
  %16 = alloca i32, align 4, addrspace(5)
  %17 = alloca i32, align 4, addrspace(5)
  %18 = alloca i32, align 4, addrspace(5)
  %19 = alloca i32, align 4, addrspace(5)
  %20 = alloca i32, align 4, addrspace(5)
  %21 = alloca i32, align 4, addrspace(5)
  %22 = alloca i32, align 4, addrspace(5)
  %23 = alloca i32, align 4, addrspace(5)
  %24 = alloca i32, align 4, addrspace(5)
  %25 = alloca i32, align 4, addrspace(5)
  %26 = alloca i32, align 4, addrspace(5)
  %27 = alloca i32, align 4, addrspace(5)
  %28 = alloca i32, align 4, addrspace(5)
  %29 = alloca i32, align 4, addrspace(5)
  %30 = alloca i32, align 4, addrspace(5)
  %31 = alloca i32, align 4, addrspace(5)
  %32 = alloca i32, align 4, addrspace(5)
  %33 = alloca i32, align 4, addrspace(5)
  %34 = alloca i32, align 4, addrspace(5)
  %35 = alloca i32, align 4, addrspace(5)
  %36 = alloca i32, align 4, addrspace(5)
  %37 = alloca i32, align 4, addrspace(5)
  %38 = alloca i32, align 4, addrspace(5)
  %39 = alloca i32, align 4, addrspace(5)
  %40 = alloca i32, align 4, addrspace(5)
  %41 = alloca i32, align 4, addrspace(5)
  %42 = alloca i32, align 4, addrspace(5)
  %43 = alloca i32, align 4, addrspace(5)
  %44 = alloca i32, align 4, addrspace(5)
  %45 = alloca i32, align 4, addrspace(5)
  %46 = alloca i32, align 4, addrspace(5)
  %47 = alloca i32, align 4, addrspace(5)
  %48 = alloca i32, align 4, addrspace(5)
  %49 = alloca i32, align 4, addrspace(5)
  %50 = alloca i32, align 4, addrspace(5)
  %51 = alloca float, align 4, addrspace(5)
  %52 = alloca float, align 4, addrspace(5)
  %53 = alloca float, align 4, addrspace(5)
  %54 = alloca float, align 4, addrspace(5)
  %55 = alloca float, align 4, addrspace(5)
  %56 = alloca float, align 4, addrspace(5)
  %57 = alloca float, align 4, addrspace(5)
  %58 = alloca float, align 4, addrspace(5)
  %59 = alloca float, align 4, addrspace(5)
  %60 = alloca float, align 4, addrspace(5)
  %61 = alloca float, align 4, addrspace(5)
  %62 = alloca float, align 4, addrspace(5)
  %63 = alloca float, align 4, addrspace(5)
  %64 = alloca float, align 4, addrspace(5)
  %65 = alloca float, align 4, addrspace(5)
  %66 = alloca float, align 4, addrspace(5)
  %67 = alloca float, align 4, addrspace(5)
  %68 = alloca float, align 4, addrspace(5)
  %69 = alloca float, align 4, addrspace(5)
  %70 = alloca float, align 4, addrspace(5)
  %71 = alloca float, align 4, addrspace(5)
  %72 = alloca float, align 4, addrspace(5)
  %73 = alloca float, align 4, addrspace(5)
  %74 = alloca i64, align 8, addrspace(5)
  %75 = alloca i64, align 8, addrspace(5)
  %76 = alloca i64, align 8, addrspace(5)
  %77 = alloca i64, align 8, addrspace(5)
  %78 = alloca i64, align 8, addrspace(5)
  %79 = alloca i64, align 8, addrspace(5)
  br label %80

80:                                               ; preds = %4
  br label %81

81:                                               ; preds = %80
  call void @llvm.amdgcn.s.dcache.inv()
  br label %82

82:                                               ; preds = %81
  %83 = load i64, ptr addrspace(4) %0, align 8
  store i64 %83, ptr addrspace(5) %77, align 8
  %84 = load i64, ptr addrspace(4) %1, align 8
  store i64 %84, ptr addrspace(5) %78, align 8
  br label %85

85:                                               ; preds = %82
  %86 = call i32 @__zluda_ptx_impl_sreg_ctaid(i8 0)
  store i32 %86, ptr addrspace(5) %25, align 4
  %87 = load i32, ptr addrspace(5) %25, align 4
  %88 = shl i32 %87, 8
  %89 = select i1 false, i32 0, i32 %88
  store i32 %89, ptr addrspace(5) %26, align 4
  %90 = load i32, ptr addrspace(4) %2, align 4
  store i32 %90, ptr addrspace(5) %27, align 4
  %91 = call i32 @__zluda_ptx_impl_sreg_tid(i8 0)
  store i32 %91, ptr addrspace(5) %28, align 4
  %92 = load i32, ptr addrspace(5) %28, align 4
  %93 = and i32 %92, 31
  store i32 %93, ptr addrspace(5) %29, align 4
  %94 = load i32, ptr addrspace(5) %28, align 4
  %95 = shl i32 %94, 1
  %96 = select i1 false, i32 0, i32 %95
  store i32 %96, ptr addrspace(5) %30, align 4
  %97 = load i32, ptr addrspace(5) %30, align 4
  %98 = and i32 %97, 254
  store i32 %98, ptr addrspace(5) %31, align 4
  %99 = load i32, ptr addrspace(5) %31, align 4
  %100 = load i32, ptr addrspace(5) %26, align 4
  %101 = or i32 %99, %100
  store i32 %101, ptr addrspace(5) %32, align 4
  %102 = load i32, ptr addrspace(5) %32, align 4
  %103 = load i32, ptr addrspace(5) %27, align 4
  %104 = icmp slt i32 %102, %103
  store i1 %104, ptr addrspace(5) %6, align 1
  %105 = load i32, ptr addrspace(5) %32, align 4
  %106 = sext i32 %105 to i64
  %107 = mul i64 %106, 4
  store i64 %107, ptr addrspace(5) %79, align 8
  %108 = load i64, ptr addrspace(5) %77, align 8
  %109 = load i64, ptr addrspace(5) %79, align 8
  %110 = add i64 %108, %109
  store i64 %110, ptr addrspace(5) %75, align 8
  store i32 0, ptr addrspace(5) %15, align 4
  %111 = load i32, ptr addrspace(5) %15, align 4
  store i32 %111, ptr addrspace(5) %13, align 4
  %112 = load i32, ptr addrspace(5) %15, align 4
  store i32 %112, ptr addrspace(5) %14, align 4
  %113 = load i1, ptr addrspace(5) %6, align 1
  br i1 %113, label %114, label %121

114:                                              ; preds = %85
  %115 = load i64, ptr addrspace(5) %75, align 8
  %116 = inttoptr i64 %115 to ptr addrspace(1)
  %117 = getelementptr inbounds i8, ptr addrspace(1) %116, i64 0
  %118 = load <2 x i32>, ptr addrspace(1) %117, align 8
  %119 = extractelement <2 x i32> %118, i8 0
  %120 = extractelement <2 x i32> %118, i8 1
  store i32 %119, ptr addrspace(5) %13, align 4
  store i32 %120, ptr addrspace(5) %14, align 4
  br label %121

121:                                              ; preds = %114, %85
  %122 = load i32, ptr addrspace(5) %13, align 4
  %123 = bitcast i32 %122 to float
  store float %123, ptr addrspace(5) %52, align 4
  %124 = load i32, ptr addrspace(5) %14, align 4
  %125 = bitcast i32 %124 to float
  store float %125, ptr addrspace(5) %53, align 4
  br label %126

126:                                              ; preds = %121
  %127 = load float, ptr addrspace(5) %52, align 4
  %128 = load float, ptr addrspace(5) %53, align 4
  %129 = fadd reassoc contract float %127, %128
  store float %129, ptr addrspace(5) %54, align 4
  %130 = load float, ptr addrspace(5) %54, align 4
  %131 = bitcast float %130 to i32
  store i32 %131, ptr addrspace(5) %33, align 4
  %132 = load i32, ptr addrspace(5) %33, align 4
  %133 = call i32 @__zluda_ptx_impl_shfl_sync_bfly_b32(i32 %132, i32 16, i32 31, i32 -1)
  store i32 %133, ptr addrspace(5) %34, align 4
  %134 = load i32, ptr addrspace(5) %34, align 4
  %135 = bitcast i32 %134 to float
  store float %135, ptr addrspace(5) %55, align 4
  %136 = load float, ptr addrspace(5) %54, align 4
  %137 = load float, ptr addrspace(5) %55, align 4
  %138 = fadd reassoc contract float %136, %137
  store float %138, ptr addrspace(5) %56, align 4
  %139 = load float, ptr addrspace(5) %56, align 4
  %140 = bitcast float %139 to i32
  store i32 %140, ptr addrspace(5) %35, align 4
  %141 = load i32, ptr addrspace(5) %35, align 4
  %142 = call i32 @__zluda_ptx_impl_shfl_sync_bfly_b32(i32 %141, i32 8, i32 31, i32 -1)
  store i32 %142, ptr addrspace(5) %36, align 4
  %143 = load i32, ptr addrspace(5) %36, align 4
  %144 = bitcast i32 %143 to float
  store float %144, ptr addrspace(5) %57, align 4
  %145 = load float, ptr addrspace(5) %56, align 4
  %146 = load float, ptr addrspace(5) %57, align 4
  %147 = fadd reassoc contract float %145, %146
  store float %147, ptr addrspace(5) %58, align 4
  %148 = load float, ptr addrspace(5) %58, align 4
  %149 = bitcast float %148 to i32
  store i32 %149, ptr addrspace(5) %37, align 4
  %150 = load i32, ptr addrspace(5) %37, align 4
  %151 = call i32 @__zluda_ptx_impl_shfl_sync_bfly_b32(i32 %150, i32 4, i32 31, i32 -1)
  store i32 %151, ptr addrspace(5) %38, align 4
  %152 = load i32, ptr addrspace(5) %38, align 4
  %153 = bitcast i32 %152 to float
  store float %153, ptr addrspace(5) %59, align 4
  %154 = load float, ptr addrspace(5) %58, align 4
  %155 = load float, ptr addrspace(5) %59, align 4
  %156 = fadd reassoc contract float %154, %155
  store float %156, ptr addrspace(5) %60, align 4
  %157 = load float, ptr addrspace(5) %60, align 4
  %158 = bitcast float %157 to i32
  store i32 %158, ptr addrspace(5) %39, align 4
  %159 = load i32, ptr addrspace(5) %39, align 4
  %160 = call i32 @__zluda_ptx_impl_shfl_sync_bfly_b32(i32 %159, i32 2, i32 31, i32 -1)
  store i32 %160, ptr addrspace(5) %40, align 4
  %161 = load i32, ptr addrspace(5) %40, align 4
  %162 = bitcast i32 %161 to float
  store float %162, ptr addrspace(5) %61, align 4
  %163 = load float, ptr addrspace(5) %60, align 4
  %164 = load float, ptr addrspace(5) %61, align 4
  %165 = fadd reassoc contract float %163, %164
  store float %165, ptr addrspace(5) %62, align 4
  %166 = load float, ptr addrspace(5) %62, align 4
  %167 = bitcast float %166 to i32
  store i32 %167, ptr addrspace(5) %41, align 4
  %168 = load i32, ptr addrspace(5) %41, align 4
  %169 = call i32 @__zluda_ptx_impl_shfl_sync_bfly_b32(i32 %168, i32 1, i32 31, i32 -1)
  store i32 %169, ptr addrspace(5) %42, align 4
  %170 = load i32, ptr addrspace(5) %42, align 4
  %171 = bitcast i32 %170 to float
  store float %171, ptr addrspace(5) %63, align 4
  %172 = load float, ptr addrspace(5) %62, align 4
  %173 = load float, ptr addrspace(5) %63, align 4
  %174 = fadd reassoc contract float %172, %173
  store float %174, ptr addrspace(5) %64, align 4
  %175 = load i32, ptr addrspace(5) %29, align 4
  %176 = icmp eq i32 %175, 0
  store i1 %176, ptr addrspace(5) %7, align 1
  %177 = load i32, ptr addrspace(5) %28, align 4
  %178 = lshr i32 %177, 3
  %179 = select i1 false, i32 0, i32 %178
  store i32 %179, ptr addrspace(5) %43, align 4
  %180 = load i32, ptr addrspace(5) %43, align 4
  %181 = and i32 %180, 12
  store i32 %181, ptr addrspace(5) %44, align 4
  store i32 ptrtoint (ptr addrspace(3) @global_smem to i32), ptr addrspace(5) %45, align 4
  %182 = load i32, ptr addrspace(5) %45, align 4
  %183 = load i32, ptr addrspace(5) %44, align 4
  %184 = add i32 %182, %183
  store i32 %184, ptr addrspace(5) %17, align 4
  %185 = load float, ptr addrspace(5) %64, align 4
  %186 = bitcast float %185 to i32
  store i32 %186, ptr addrspace(5) %18, align 4
  %187 = load i1, ptr addrspace(5) %7, align 1
  br i1 %187, label %188, label %193

188:                                              ; preds = %126
  %189 = load i32, ptr addrspace(5) %17, align 4
  %190 = inttoptr i32 %189 to ptr addrspace(3)
  %191 = getelementptr inbounds i8, ptr addrspace(3) %190, i64 0
  %192 = load i32, ptr addrspace(5) %18, align 4
  store i32 %192, ptr addrspace(3) %191, align 4
  br label %193

193:                                              ; preds = %188, %126
  call void @__zluda_ptx_impl_bar_sync(i32 0)
  %194 = load i32, ptr addrspace(5) %28, align 4
  %195 = icmp slt i32 %194, 4
  store i1 %195, ptr addrspace(5) %8, align 1
  %196 = load i32, ptr addrspace(5) %28, align 4
  %197 = shl i32 %196, 2
  %198 = select i1 false, i32 0, i32 %197
  store i32 %198, ptr addrspace(5) %46, align 4
  %199 = load i32, ptr addrspace(5) %45, align 4
  %200 = load i32, ptr addrspace(5) %46, align 4
  %201 = add i32 %199, %200
  store i32 %201, ptr addrspace(5) %20, align 4
  %202 = load i1, ptr addrspace(5) %8, align 1
  br i1 %202, label %203, label %208

203:                                              ; preds = %193
  %204 = load i32, ptr addrspace(5) %20, align 4
  %205 = inttoptr i32 %204 to ptr addrspace(3)
  %206 = getelementptr inbounds i8, ptr addrspace(3) %205, i64 0
  %207 = load i32, ptr addrspace(3) %206, align 4
  store i32 %207, ptr addrspace(5) %19, align 4
  br label %208

208:                                              ; preds = %203, %193
  %209 = load i32, ptr addrspace(5) %19, align 4
  %210 = bitcast i32 %209 to float
  store float %210, ptr addrspace(5) %65, align 4
  %211 = load i32, ptr addrspace(5) %19, align 4
  %212 = call i32 @__zluda_ptx_impl_shfl_sync_bfly_b32(i32 %211, i32 2, i32 31, i32 -1)
  store i32 %212, ptr addrspace(5) %47, align 4
  %213 = load i32, ptr addrspace(5) %47, align 4
  %214 = bitcast i32 %213 to float
  store float %214, ptr addrspace(5) %66, align 4
  %215 = load float, ptr addrspace(5) %65, align 4
  %216 = load float, ptr addrspace(5) %66, align 4
  %217 = fadd reassoc contract float %215, %216
  store float %217, ptr addrspace(5) %67, align 4
  %218 = load float, ptr addrspace(5) %67, align 4
  %219 = bitcast float %218 to i32
  store i32 %219, ptr addrspace(5) %48, align 4
  %220 = load i32, ptr addrspace(5) %48, align 4
  %221 = call i32 @__zluda_ptx_impl_shfl_sync_bfly_b32(i32 %220, i32 1, i32 31, i32 -1)
  store i32 %221, ptr addrspace(5) %49, align 4
  %222 = load i32, ptr addrspace(5) %49, align 4
  %223 = bitcast i32 %222 to float
  store float %223, ptr addrspace(5) %68, align 4
  %224 = load float, ptr addrspace(5) %67, align 4
  %225 = load float, ptr addrspace(5) %68, align 4
  %226 = fadd reassoc contract float %224, %225
  store float %226, ptr addrspace(5) %69, align 4
  %227 = load i32, ptr addrspace(5) %28, align 4
  %228 = and i32 %227, 3
  store i32 %228, ptr addrspace(5) %50, align 4
  %229 = load i32, ptr addrspace(5) %50, align 4
  %230 = icmp eq i32 %229, 0
  store i1 %230, ptr addrspace(5) %11, align 1
  %231 = load i1, ptr addrspace(5) %8, align 1
  %232 = load i1, ptr addrspace(5) %11, align 1
  %233 = and i1 %231, %232
  store i1 %233, ptr addrspace(5) %9, align 1
  %234 = load float, ptr addrspace(5) %69, align 4
  %235 = bitcast float %234 to i32
  store i32 %235, ptr addrspace(5) %22, align 4
  %236 = load i1, ptr addrspace(5) %9, align 1
  br i1 %236, label %237, label %242

237:                                              ; preds = %208
  %238 = load i32, ptr addrspace(5) %20, align 4
  %239 = inttoptr i32 %238 to ptr addrspace(3)
  %240 = getelementptr inbounds i8, ptr addrspace(3) %239, i64 0
  %241 = load i32, ptr addrspace(5) %22, align 4
  store i32 %241, ptr addrspace(3) %240, align 4
  br label %242

242:                                              ; preds = %237, %208
  call void @__zluda_ptx_impl_bar_sync(i32 0)
  %243 = load float, ptr addrspace(3) @global_smem, align 4
  store float %243, ptr addrspace(5) %70, align 4
  br label %244

244:                                              ; preds = %242
  %245 = load float, ptr addrspace(5) %70, align 4
  %246 = call float @llvm.fabs.f32(float %245)
  store float %246, ptr addrspace(5) %71, align 4
  %247 = load float, ptr addrspace(5) %71, align 4
  %248 = fadd reassoc contract float %247, 1.000000e+00
  store float %248, ptr addrspace(5) %72, align 4
  %249 = load float, ptr addrspace(5) %70, align 4
  %250 = load float, ptr addrspace(5) %72, align 4
  %251 = call float @__zluda_ptx_impl_div_full_f32(float %249, float %250)
  store float %251, ptr addrspace(5) %73, align 4
  %252 = load i64, ptr addrspace(5) %78, align 8
  %253 = load i64, ptr addrspace(5) %79, align 8
  %254 = add i64 %252, %253
  store i64 %254, ptr addrspace(5) %76, align 8
  %255 = load float, ptr addrspace(5) %73, align 4
  %256 = bitcast float %255 to i32
  store i32 %256, ptr addrspace(5) %23, align 4
  %257 = load i1, ptr addrspace(5) %6, align 1
  br i1 %257, label %258, label %266

258:                                              ; preds = %244
  %259 = load i64, ptr addrspace(5) %76, align 8
  %260 = inttoptr i64 %259 to ptr addrspace(1)
  %261 = getelementptr inbounds i8, ptr addrspace(1) %260, i64 0
  %262 = load i32, ptr addrspace(5) %23, align 4
  %263 = load i32, ptr addrspace(5) %23, align 4
  %264 = insertelement <2 x i32> undef, i32 %262, i8 0
  %265 = insertelement <2 x i32> %264, i32 %263, i8 1
  store <2 x i32> %265, ptr addrspace(1) %261, align 8
  br label %266

266:                                              ; preds = %258, %244
  ret void
}

; Function Attrs: nocallback nofree nosync nounwind willreturn
declare void @llvm.amdgcn.s.dcache.inv() #1

; Function Attrs: nocallback nocreateundeforpoison nofree nosync nounwind speculatable willreturn memory(none)
declare float @llvm.fabs.f32(float) #2

; Function Attrs: convergent mustprogress nounwind denormal_fpenv(dynamic) uwtable
define linkonce_odr hidden i32 @__zluda_ptx_impl_sreg_tid(i8 noundef zeroext %0) #3 {
  %2 = zext i8 %0 to i32
  %3 = tail call i64 @__ockl_get_local_id(i32 noundef %2) #22
  %4 = trunc i64 %3 to i32
  ret i32 %4
}

; Function Attrs: convergent mustprogress nounwind denormal_fpenv(dynamic) uwtable
define linkonce_odr hidden i32 @__zluda_ptx_impl_sreg_ctaid(i8 noundef zeroext %0) #3 {
  %2 = zext i8 %0 to i32
  %3 = tail call i64 @__ockl_get_group_id(i32 noundef %2) #22
  %4 = trunc i64 %3 to i32
  ret i32 %4
}

; Function Attrs: convergent mustprogress norecurse nounwind willreturn denormal_fpenv(dynamic) uwtable
define linkonce_odr hidden void @__zluda_ptx_impl_bar_sync(i32 %0) #4 {
  fence syncscope("workgroup") seq_cst
  tail call void @llvm.amdgcn.s.barrier()
  ret void
}

; Function Attrs: convergent nocallback nofree nounwind willreturn
declare void @llvm.amdgcn.s.barrier() #5

; Function Attrs: convergent mustprogress nofree norecurse nounwind willreturn denormal_fpenv(dynamic) memory(none) uwtable
define linkonce_odr hidden i32 @__zluda_ptx_impl_shfl_sync_bfly_b32(i32 noundef %0, i32 noundef %1, i32 noundef %2, i32 %3) #6 {
  %5 = lshr i32 %2, 8
  %6 = and i32 %2, 31
  %7 = tail call noundef range(i32 0, 33) i32 @llvm.amdgcn.mbcnt.lo(i32 -1, i32 0)
  %8 = and i32 %7, 31
  %9 = and i32 %8, %5
  %10 = xor i32 %5, -1
  %11 = and i32 %6, %10
  %12 = or disjoint i32 %9, %11
  %13 = xor i32 %7, %1
  %14 = and i32 %13, 31
  %15 = icmp samesign ugt i32 %14, %12
  %16 = select i1 %15, i32 %8, i32 %14
  %17 = and i32 %7, 32
  %18 = or disjoint i32 %16, %17
  %19 = shl nuw nsw i32 %18, 2
  %20 = tail call i32 @llvm.amdgcn.ds.bpermute(i32 %19, i32 %0)
  ret i32 %20
}

; Function Attrs: nocallback nocreateundeforpoison nofree nosync nounwind willreturn memory(none)
declare i32 @llvm.amdgcn.mbcnt.lo(i32, i32) #7

; Function Attrs: convergent nocallback nofree nounwind willreturn memory(none)
declare i32 @llvm.amdgcn.ds.bpermute(i32, i32) #8

; Function Attrs: mustprogress nofree norecurse nosync nounwind willreturn denormal_fpenv(dynamic) memory(none) uwtable
define linkonce_odr hidden noundef float @__zluda_ptx_impl_div_full_f32(float noundef %0, float noundef %1) #9 {
  %3 = tail call contract float @llvm.amdgcn.frexp.mant.f32(float %1)
  %4 = tail call i32 @llvm.amdgcn.frexp.exp.i32.f32(float %1)
  %5 = tail call contract float @llvm.amdgcn.rcp.f32(float %3)
  %6 = tail call contract float @llvm.amdgcn.frexp.mant.f32(float %0)
  %7 = tail call i32 @llvm.amdgcn.frexp.exp.i32.f32(float %0)
  %8 = fmul contract float %6, %5
  %9 = sub i32 %7, %4
  %10 = tail call contract float @llvm.ldexp.f32.i32(float %8, i32 %9)
  ret float %10
}

; Function Attrs: nocallback nocreateundeforpoison nofree nosync nounwind speculatable willreturn memory(none)
declare float @llvm.amdgcn.frexp.mant.f32(float) #2

; Function Attrs: nocallback nocreateundeforpoison nofree nosync nounwind speculatable willreturn memory(none)
declare i32 @llvm.amdgcn.frexp.exp.i32.f32(float) #2

; Function Attrs: nocallback nocreateundeforpoison nofree nosync nounwind speculatable willreturn memory(none)
declare float @llvm.amdgcn.rcp.f32(float) #2

; Function Attrs: nocallback nocreateundeforpoison nofree nosync nounwind speculatable willreturn memory(none)
declare float @llvm.ldexp.f32.i32(float, i32) #2

; Function Attrs: convergent norecurse nounwind denormal_fpenv(dynamic)
define weak hidden i64 @__ockl_devmem_request(i64 noundef %0, i64 noundef %1) local_unnamed_addr #10 {
  %3 = tail call <2 x i64> @__ockl_hostcall_preview(i32 noundef 3, i64 noundef %0, i64 noundef %1, i64 noundef 0, i64 noundef 0, i64 noundef 0, i64 noundef 0, i64 noundef 0, i64 noundef 0) #23
  %4 = extractelement <2 x i64> %3, i64 0
  ret i64 %4
}

; Function Attrs: cold convergent norecurse nounwind denormal_fpenv(dynamic)
define linkonce_odr hidden <2 x i64> @__ockl_hostcall_preview(i32 noundef %0, i64 noundef %1, i64 noundef %2, i64 noundef %3, i64 noundef %4, i64 noundef %5, i64 noundef %6, i64 noundef %7, i64 noundef %8) local_unnamed_addr #11 {
  %10 = load i32, ptr addrspace(4) @__oclc_ABI_version, align 4, !tbaa !10
  %11 = icmp slt i32 %10, 500
  %12 = tail call ptr addrspace(4) @llvm.amdgcn.implicitarg.ptr()
  %13 = select i1 %11, i64 24, i64 80
  %14 = getelementptr inbounds nuw i8, ptr addrspace(4) %12, i64 %13
  %15 = load i64, ptr addrspace(4) %14, align 8, !tbaa !11
  %16 = inttoptr i64 %15 to ptr addrspace(1)
  %17 = addrspacecast ptr addrspace(1) %16 to ptr
  %18 = tail call <2 x i64> @__ockl_hostcall_internal(ptr noundef %17, i32 noundef %0, i64 noundef %1, i64 noundef %2, i64 noundef %3, i64 noundef %4, i64 noundef %5, i64 noundef %6, i64 noundef %7, i64 noundef %8) #24
  ret <2 x i64> %18
}

; Function Attrs: nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef align 4 ptr addrspace(4) @llvm.amdgcn.implicitarg.ptr() #12

; Function Attrs: convergent norecurse nounwind denormal_fpenv(dynamic)
define linkonce_odr hidden <2 x i64> @__ockl_hostcall_internal(ptr noundef captures(none) %0, i32 noundef %1, i64 noundef %2, i64 noundef %3, i64 noundef %4, i64 noundef %5, i64 noundef %6, i64 noundef %7, i64 noundef %8, i64 noundef %9) local_unnamed_addr #10 {
  %11 = tail call i32 @__ockl_lane_u32() #23
  %12 = tail call i32 @llvm.amdgcn.readfirstlane.i32(i32 %11)
  %13 = addrspacecast ptr %0 to ptr addrspace(1)
  %14 = icmp eq i32 %11, %12
  br i1 %14, label %15, label %37

15:                                               ; preds = %10
  %16 = getelementptr inbounds nuw i8, ptr addrspace(1) %13, i64 24
  %17 = load atomic i64, ptr addrspace(1) %16 syncscope("one-as") acquire, align 8
  %18 = getelementptr i8, ptr addrspace(1) %13, i64 40
  %19 = load ptr addrspace(1), ptr addrspace(1) %13, align 8, !tbaa !13
  %20 = load i64, ptr addrspace(1) %18, align 8, !tbaa !17
  %21 = and i64 %20, %17
  %22 = getelementptr inbounds nuw %struct.header_t, ptr addrspace(1) %19, i64 %21
  %23 = load atomic i64, ptr addrspace(1) %22 syncscope("one-as") monotonic, align 8
  %24 = cmpxchg ptr addrspace(1) %16, i64 %17, i64 %23 syncscope("one-as") acquire monotonic, align 8
  %25 = extractvalue { i64, i1 } %24, 1
  %26 = extractvalue { i64, i1 } %24, 0
  br i1 %25, label %37, label %27

27:                                               ; preds = %27, %15
  %28 = phi i64 [ %36, %27 ], [ %26, %15 ]
  tail call void @llvm.amdgcn.s.sleep(i32 1)
  %29 = load ptr addrspace(1), ptr addrspace(1) %13, align 8, !tbaa !13
  %30 = load i64, ptr addrspace(1) %18, align 8, !tbaa !17
  %31 = and i64 %30, %28
  %32 = getelementptr inbounds nuw %struct.header_t, ptr addrspace(1) %29, i64 %31
  %33 = load atomic i64, ptr addrspace(1) %32 syncscope("one-as") monotonic, align 8
  %34 = cmpxchg ptr addrspace(1) %16, i64 %28, i64 %33 syncscope("one-as") acquire monotonic, align 8
  %35 = extractvalue { i64, i1 } %34, 1
  %36 = extractvalue { i64, i1 } %34, 0
  br i1 %35, label %37, label %27

37:                                               ; preds = %27, %15, %10
  %38 = phi i64 [ 0, %10 ], [ %26, %15 ], [ %36, %27 ]
  %39 = tail call i64 @llvm.amdgcn.readfirstlane.i64(i64 %38)
  %40 = load ptr addrspace(1), ptr addrspace(1) %13, align 8, !tbaa !13
  %41 = getelementptr i8, ptr addrspace(1) %13, i64 40
  %42 = load i64, ptr addrspace(1) %41, align 8, !tbaa !17
  %43 = and i64 %42, %39
  %44 = getelementptr inbounds nuw %struct.header_t, ptr addrspace(1) %40, i64 %43
  %45 = getelementptr i8, ptr addrspace(1) %13, i64 8
  %46 = load ptr addrspace(1), ptr addrspace(1) %45, align 8, !tbaa !18
  %47 = getelementptr inbounds nuw %struct.payload_t, ptr addrspace(1) %46, i64 %43
  %48 = tail call i64 @llvm.amdgcn.ballot.i64(i1 true)
  br i1 %14, label %49, label %53

49:                                               ; preds = %37
  %50 = getelementptr inbounds nuw i8, ptr addrspace(1) %44, i64 16
  %51 = getelementptr inbounds nuw i8, ptr addrspace(1) %44, i64 8
  %52 = getelementptr inbounds nuw i8, ptr addrspace(1) %44, i64 20
  store i32 %1, ptr addrspace(1) %50, align 8, !tbaa !19
  store i64 %48, ptr addrspace(1) %51, align 8, !tbaa !21
  store i32 1, ptr addrspace(1) %52, align 4, !tbaa !22
  br label %53

53:                                               ; preds = %49, %37
  %54 = zext i32 %11 to i64
  %55 = getelementptr inbounds nuw [8 x i64], ptr addrspace(1) %47, i64 %54
  store i64 %2, ptr addrspace(1) %55, align 8, !tbaa !11
  %56 = getelementptr inbounds nuw i8, ptr addrspace(1) %55, i64 8
  store i64 %3, ptr addrspace(1) %56, align 8, !tbaa !11
  %57 = getelementptr inbounds nuw i8, ptr addrspace(1) %55, i64 16
  store i64 %4, ptr addrspace(1) %57, align 8, !tbaa !11
  %58 = getelementptr inbounds nuw i8, ptr addrspace(1) %55, i64 24
  store i64 %5, ptr addrspace(1) %58, align 8, !tbaa !11
  %59 = getelementptr inbounds nuw i8, ptr addrspace(1) %55, i64 32
  store i64 %6, ptr addrspace(1) %59, align 8, !tbaa !11
  %60 = getelementptr inbounds nuw i8, ptr addrspace(1) %55, i64 40
  store i64 %7, ptr addrspace(1) %60, align 8, !tbaa !11
  %61 = getelementptr inbounds nuw i8, ptr addrspace(1) %55, i64 48
  store i64 %8, ptr addrspace(1) %61, align 8, !tbaa !11
  %62 = getelementptr inbounds nuw i8, ptr addrspace(1) %55, i64 56
  store i64 %9, ptr addrspace(1) %62, align 8, !tbaa !11
  br i1 %14, label %63, label %79

63:                                               ; preds = %53
  %64 = getelementptr inbounds nuw i8, ptr addrspace(1) %13, i64 32
  %65 = load atomic i64, ptr addrspace(1) %64 syncscope("one-as") monotonic, align 8
  %66 = load i64, ptr addrspace(1) %41, align 8, !tbaa !17
  %67 = and i64 %66, %39
  %68 = getelementptr inbounds nuw %struct.header_t, ptr addrspace(1) %40, i64 %67
  store i64 %65, ptr addrspace(1) %68, align 8, !tbaa !23
  %69 = cmpxchg ptr addrspace(1) %64, i64 %65, i64 %39 syncscope("one-as") release monotonic, align 8
  %70 = extractvalue { i64, i1 } %69, 1
  br i1 %70, label %76, label %71

71:                                               ; preds = %71, %63
  %72 = phi { i64, i1 } [ %74, %71 ], [ %69, %63 ]
  %73 = extractvalue { i64, i1 } %72, 0
  tail call void @llvm.amdgcn.s.sleep(i32 1)
  store i64 %73, ptr addrspace(1) %68, align 8, !tbaa !23
  %74 = cmpxchg ptr addrspace(1) %64, i64 %73, i64 %39 syncscope("one-as") release monotonic, align 8
  %75 = extractvalue { i64, i1 } %74, 1
  br i1 %75, label %76, label %71

76:                                               ; preds = %71, %63
  %77 = getelementptr inbounds nuw i8, ptr addrspace(1) %13, i64 16
  %78 = load i64, ptr addrspace(1) %77, align 8
  tail call void @__ockl_hsa_signal_add(i64 %78, i64 noundef 1, i32 noundef 3) #23
  br label %79

79:                                               ; preds = %76, %53
  %80 = getelementptr inbounds nuw i8, ptr addrspace(1) %44, i64 20
  br label %81

81:                                               ; preds = %89, %79
  br i1 %14, label %82, label %85

82:                                               ; preds = %81
  %83 = load atomic i32, ptr addrspace(1) %80 syncscope("one-as") acquire, align 4
  %84 = and i32 %83, 1
  br label %85

85:                                               ; preds = %82, %81
  %86 = phi i32 [ %84, %82 ], [ 1, %81 ]
  %87 = tail call i32 @llvm.amdgcn.readfirstlane.i32(i32 %86)
  %88 = icmp eq i32 %87, 0
  br i1 %88, label %90, label %89

89:                                               ; preds = %85
  tail call void @llvm.amdgcn.s.sleep(i32 1)
  br label %81

90:                                               ; preds = %85
  %91 = load i64, ptr addrspace(1) %55, align 8, !tbaa !11
  %92 = load i64, ptr addrspace(1) %56, align 8, !tbaa !11
  br i1 %14, label %93, label %111

93:                                               ; preds = %90
  %94 = load i64, ptr addrspace(1) %41, align 8, !tbaa !17
  %95 = add i64 %94, 1
  %96 = add i64 %95, %39
  %97 = icmp eq i64 %96, 0
  %98 = select i1 %97, i64 %95, i64 %96
  %99 = getelementptr inbounds nuw i8, ptr addrspace(1) %13, i64 24
  %100 = load atomic i64, ptr addrspace(1) %99 syncscope("one-as") monotonic, align 8
  %101 = load ptr addrspace(1), ptr addrspace(1) %13, align 8, !tbaa !13
  %102 = and i64 %98, %94
  %103 = getelementptr inbounds nuw %struct.header_t, ptr addrspace(1) %101, i64 %102
  store i64 %100, ptr addrspace(1) %103, align 8, !tbaa !23
  %104 = cmpxchg ptr addrspace(1) %99, i64 %100, i64 %98 syncscope("one-as") release monotonic, align 8
  %105 = extractvalue { i64, i1 } %104, 1
  br i1 %105, label %111, label %106

106:                                              ; preds = %106, %93
  %107 = phi { i64, i1 } [ %109, %106 ], [ %104, %93 ]
  %108 = extractvalue { i64, i1 } %107, 0
  tail call void @llvm.amdgcn.s.sleep(i32 1)
  store i64 %108, ptr addrspace(1) %103, align 8, !tbaa !23
  %109 = cmpxchg ptr addrspace(1) %99, i64 %108, i64 %98 syncscope("one-as") release monotonic, align 8
  %110 = extractvalue { i64, i1 } %109, 1
  br i1 %110, label %111, label %106

111:                                              ; preds = %106, %93, %90
  %112 = insertelement <2 x i64> poison, i64 %91, i64 0
  %113 = insertelement <2 x i64> %112, i64 %92, i64 1
  ret <2 x i64> %113
}

; Function Attrs: alwaysinline mustprogress nofree norecurse nosync nounwind willreturn denormal_fpenv(dynamic) memory(none)
define linkonce_odr hidden i32 @__ockl_lane_u32() local_unnamed_addr #13 {
  %1 = tail call i32 @llvm.amdgcn.mbcnt.lo(i32 -1, i32 0)
  %2 = tail call i32 @llvm.amdgcn.mbcnt.hi(i32 -1, i32 %1)
  ret i32 %2
}

; Function Attrs: convergent nocallback nocreateundeforpoison nofree nounwind willreturn memory(none)
declare i32 @llvm.amdgcn.readfirstlane.i32(i32) #14

; Function Attrs: nocallback nofree nosync nounwind willreturn
declare void @llvm.amdgcn.s.sleep(i32 immarg) #1

; Function Attrs: convergent nocallback nocreateundeforpoison nofree nounwind willreturn memory(none)
declare i64 @llvm.amdgcn.readfirstlane.i64(i64) #14

; Function Attrs: convergent nocallback nocreateundeforpoison nofree nounwind willreturn memory(none)
declare i64 @llvm.amdgcn.ballot.i64(i1) #14

; Function Attrs: convergent mustprogress norecurse nounwind willreturn denormal_fpenv(dynamic)
define linkonce_odr hidden void @__ockl_hsa_signal_add(i64 %0, i64 noundef %1, i32 noundef %2) local_unnamed_addr #15 {
  %4 = inttoptr i64 %0 to ptr addrspace(1)
  %5 = getelementptr inbounds nuw i8, ptr addrspace(1) %4, i64 8
  switch i32 %2, label %6 [
    i32 1, label %8
    i32 2, label %8
    i32 3, label %10
    i32 4, label %12
    i32 5, label %14
  ]

6:                                                ; preds = %3
  %7 = atomicrmw add ptr addrspace(1) %5, i64 %1 syncscope("one-as") monotonic, align 8, !amdgpu.no.fine.grained.memory !24, !amdgpu.no.remote.memory !24
  br label %16

8:                                                ; preds = %3, %3
  %9 = atomicrmw add ptr addrspace(1) %5, i64 %1 syncscope("one-as") acquire, align 8, !amdgpu.no.fine.grained.memory !24, !amdgpu.no.remote.memory !24
  br label %16

10:                                               ; preds = %3
  %11 = atomicrmw add ptr addrspace(1) %5, i64 %1 syncscope("one-as") release, align 8, !amdgpu.no.fine.grained.memory !24, !amdgpu.no.remote.memory !24
  br label %16

12:                                               ; preds = %3
  %13 = atomicrmw add ptr addrspace(1) %5, i64 %1 syncscope("one-as") acq_rel, align 8, !amdgpu.no.fine.grained.memory !24, !amdgpu.no.remote.memory !24
  br label %16

14:                                               ; preds = %3
  %15 = atomicrmw add ptr addrspace(1) %5, i64 %1 seq_cst, align 8, !amdgpu.no.fine.grained.memory !24, !amdgpu.no.remote.memory !24
  br label %16

16:                                               ; preds = %14, %12, %10, %8, %6
  %17 = getelementptr inbounds nuw i8, ptr addrspace(1) %4, i64 16
  %18 = load i64, ptr addrspace(1) %17, align 16, !tbaa !25
  %19 = icmp eq i64 %18, 0
  br i1 %19, label %34, label %20

20:                                               ; preds = %16
  %21 = inttoptr i64 %18 to ptr addrspace(1)
  %22 = getelementptr inbounds nuw i8, ptr addrspace(1) %4, i64 24
  %23 = load i32, ptr addrspace(1) %22, align 8, !tbaa !27
  %24 = zext i32 %23 to i64
  store atomic i64 %24, ptr addrspace(1) %21 syncscope("one-as") release, align 8
  %25 = load i32, ptr addrspace(4) @__oclc_ISA_version, align 4, !tbaa !10
  %26 = icmp slt i32 %25, 9000
  %27 = icmp samesign ult i32 %25, 10000
  %28 = icmp samesign ult i32 %25, 11000
  %29 = select i1 %28, i32 8388607, i32 16777215
  %30 = select i1 %27, i32 16777215, i32 %29
  %31 = select i1 %26, i32 255, i32 %30
  %32 = and i32 %31, %23
  %33 = tail call i32 @llvm.amdgcn.readfirstlane.i32(i32 %32)
  tail call void @llvm.amdgcn.s.sendmsg(i32 1, i32 %33)
  br label %34

34:                                               ; preds = %20, %16
  ret void
}

; Function Attrs: nocallback nounwind willreturn
declare void @llvm.amdgcn.s.sendmsg(i32 immarg, i32) #16

; Function Attrs: nocallback nocreateundeforpoison nofree nosync nounwind willreturn memory(none)
declare i32 @llvm.amdgcn.mbcnt.hi(i32, i32) #7

; Function Attrs: convergent norecurse nounwind denormal_fpenv(dynamic)
define weak hidden void @__ockl_dm_init_v1(i64 noundef %0, i64 noundef %1, i32 noundef %2, i32 noundef %3) local_unnamed_addr #10 {
  %5 = tail call i64 @__ockl_get_local_id(i32 noundef 0) #25
  %6 = icmp eq i32 %2, 0
  br i1 %6, label %43, label %7

7:                                                ; preds = %4
  %8 = shl i64 %5, 4
  %9 = and i64 %8, 4294967280
  %10 = add i64 %9, %0
  %11 = inttoptr i64 %10 to ptr addrspace(1)
  store <4 x i32> zeroinitializer, ptr addrspace(1) %11, align 16, !tbaa !28
  %12 = getelementptr inbounds nuw i8, ptr addrspace(1) %11, i64 4096
  store <4 x i32> zeroinitializer, ptr addrspace(1) %12, align 16, !tbaa !28
  %13 = getelementptr inbounds nuw i8, ptr addrspace(1) %11, i64 8192
  store <4 x i32> zeroinitializer, ptr addrspace(1) %13, align 16, !tbaa !28
  %14 = getelementptr inbounds nuw i8, ptr addrspace(1) %11, i64 12288
  store <4 x i32> zeroinitializer, ptr addrspace(1) %14, align 16, !tbaa !28
  %15 = getelementptr inbounds nuw i8, ptr addrspace(1) %11, i64 16384
  store <4 x i32> zeroinitializer, ptr addrspace(1) %15, align 16, !tbaa !28
  %16 = getelementptr inbounds nuw i8, ptr addrspace(1) %11, i64 20480
  store <4 x i32> zeroinitializer, ptr addrspace(1) %16, align 16, !tbaa !28
  %17 = getelementptr inbounds nuw i8, ptr addrspace(1) %11, i64 24576
  store <4 x i32> zeroinitializer, ptr addrspace(1) %17, align 16, !tbaa !28
  %18 = getelementptr inbounds nuw i8, ptr addrspace(1) %11, i64 28672
  store <4 x i32> zeroinitializer, ptr addrspace(1) %18, align 16, !tbaa !28
  %19 = getelementptr inbounds nuw i8, ptr addrspace(1) %11, i64 32768
  store <4 x i32> zeroinitializer, ptr addrspace(1) %19, align 16, !tbaa !28
  %20 = getelementptr inbounds nuw i8, ptr addrspace(1) %11, i64 36864
  store <4 x i32> zeroinitializer, ptr addrspace(1) %20, align 16, !tbaa !28
  %21 = getelementptr inbounds nuw i8, ptr addrspace(1) %11, i64 40960
  store <4 x i32> zeroinitializer, ptr addrspace(1) %21, align 16, !tbaa !28
  %22 = getelementptr inbounds nuw i8, ptr addrspace(1) %11, i64 45056
  store <4 x i32> zeroinitializer, ptr addrspace(1) %22, align 16, !tbaa !28
  %23 = getelementptr inbounds nuw i8, ptr addrspace(1) %11, i64 49152
  store <4 x i32> zeroinitializer, ptr addrspace(1) %23, align 16, !tbaa !28
  %24 = getelementptr inbounds nuw i8, ptr addrspace(1) %11, i64 53248
  store <4 x i32> zeroinitializer, ptr addrspace(1) %24, align 16, !tbaa !28
  %25 = getelementptr inbounds nuw i8, ptr addrspace(1) %11, i64 57344
  store <4 x i32> zeroinitializer, ptr addrspace(1) %25, align 16, !tbaa !28
  %26 = getelementptr inbounds nuw i8, ptr addrspace(1) %11, i64 61440
  store <4 x i32> zeroinitializer, ptr addrspace(1) %26, align 16, !tbaa !28
  %27 = getelementptr inbounds nuw i8, ptr addrspace(1) %11, i64 65536
  store <4 x i32> zeroinitializer, ptr addrspace(1) %27, align 16, !tbaa !28
  %28 = getelementptr inbounds nuw i8, ptr addrspace(1) %11, i64 69632
  store <4 x i32> zeroinitializer, ptr addrspace(1) %28, align 16, !tbaa !28
  %29 = getelementptr inbounds nuw i8, ptr addrspace(1) %11, i64 73728
  store <4 x i32> zeroinitializer, ptr addrspace(1) %29, align 16, !tbaa !28
  %30 = getelementptr inbounds nuw i8, ptr addrspace(1) %11, i64 77824
  store <4 x i32> zeroinitializer, ptr addrspace(1) %30, align 16, !tbaa !28
  %31 = getelementptr inbounds nuw i8, ptr addrspace(1) %11, i64 81920
  store <4 x i32> zeroinitializer, ptr addrspace(1) %31, align 16, !tbaa !28
  %32 = getelementptr inbounds nuw i8, ptr addrspace(1) %11, i64 86016
  store <4 x i32> zeroinitializer, ptr addrspace(1) %32, align 16, !tbaa !28
  %33 = getelementptr inbounds nuw i8, ptr addrspace(1) %11, i64 90112
  store <4 x i32> zeroinitializer, ptr addrspace(1) %33, align 16, !tbaa !28
  %34 = getelementptr inbounds nuw i8, ptr addrspace(1) %11, i64 94208
  store <4 x i32> zeroinitializer, ptr addrspace(1) %34, align 16, !tbaa !28
  %35 = getelementptr inbounds nuw i8, ptr addrspace(1) %11, i64 98304
  store <4 x i32> zeroinitializer, ptr addrspace(1) %35, align 16, !tbaa !28
  %36 = getelementptr inbounds nuw i8, ptr addrspace(1) %11, i64 102400
  store <4 x i32> zeroinitializer, ptr addrspace(1) %36, align 16, !tbaa !28
  %37 = getelementptr inbounds nuw i8, ptr addrspace(1) %11, i64 106496
  store <4 x i32> zeroinitializer, ptr addrspace(1) %37, align 16, !tbaa !28
  %38 = getelementptr inbounds nuw i8, ptr addrspace(1) %11, i64 110592
  store <4 x i32> zeroinitializer, ptr addrspace(1) %38, align 16, !tbaa !28
  %39 = getelementptr inbounds nuw i8, ptr addrspace(1) %11, i64 114688
  store <4 x i32> zeroinitializer, ptr addrspace(1) %39, align 16, !tbaa !28
  %40 = getelementptr inbounds nuw i8, ptr addrspace(1) %11, i64 118784
  store <4 x i32> zeroinitializer, ptr addrspace(1) %40, align 16, !tbaa !28
  %41 = getelementptr inbounds nuw i8, ptr addrspace(1) %11, i64 122880
  store <4 x i32> zeroinitializer, ptr addrspace(1) %41, align 16, !tbaa !28
  %42 = getelementptr inbounds nuw i8, ptr addrspace(1) %11, i64 126976
  store <4 x i32> zeroinitializer, ptr addrspace(1) %42, align 16, !tbaa !28
  br label %43

43:                                               ; preds = %7, %4
  fence syncscope("agent") release, !mmra !29
  tail call void @llvm.amdgcn.s.barrier()
  %44 = and i64 %5, 4294967295
  %45 = icmp eq i64 %44, 0
  br i1 %45, label %46, label %54

46:                                               ; preds = %43
  %47 = inttoptr i64 %0 to ptr addrspace(1)
  %48 = getelementptr inbounds nuw i8, ptr addrspace(1) %47, i64 108544
  store atomic i64 %1, ptr addrspace(1) %48 syncscope("agent-one-as") monotonic, align 8
  %49 = zext i32 %3 to i64
  %50 = shl nuw nsw i64 %49, 21
  %51 = add i64 %50, %1
  %52 = getelementptr inbounds nuw i8, ptr addrspace(1) %47, i64 108552
  store i64 %51, ptr addrspace(1) %52, align 8, !tbaa !30
  %53 = getelementptr inbounds nuw i8, ptr addrspace(1) %47, i64 108560
  store i64 %1, ptr addrspace(1) %53, align 8, !tbaa !32
  br label %54

54:                                               ; preds = %46, %43
  ret void
}

; Function Attrs: mustprogress nofree norecurse nosync nounwind willreturn denormal_fpenv(dynamic) memory(none)
define linkonce_odr hidden range(i64 0, 1024) i64 @__ockl_get_local_id(i32 noundef %0) local_unnamed_addr #17 {
  switch i32 %0, label %8 [
    i32 0, label %2
    i32 1, label %4
    i32 2, label %6
  ]

2:                                                ; preds = %1
  %3 = tail call i32 @llvm.amdgcn.workitem.id.x()
  br label %8

4:                                                ; preds = %1
  %5 = tail call i32 @llvm.amdgcn.workitem.id.y()
  br label %8

6:                                                ; preds = %1
  %7 = tail call i32 @llvm.amdgcn.workitem.id.z()
  br label %8

8:                                                ; preds = %6, %4, %2, %1
  %9 = phi i32 [ %3, %2 ], [ %5, %4 ], [ %7, %6 ], [ 0, %1 ]
  %10 = zext nneg i32 %9 to i64
  ret i64 %10
}

; Function Attrs: nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef range(i32 0, 1024) i32 @llvm.amdgcn.workitem.id.x() #12

; Function Attrs: nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef range(i32 0, 1024) i32 @llvm.amdgcn.workitem.id.y() #12

; Function Attrs: nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef range(i32 0, 1024) i32 @llvm.amdgcn.workitem.id.z() #12

; Function Attrs: cold convergent norecurse nounwind optsize denormal_fpenv(dynamic)
define weak hidden void @__ockl_dm_trim(ptr noundef %0) local_unnamed_addr #18 {
  %2 = addrspacecast ptr %0 to ptr addrspace(3)
  %3 = load i8, ptr addrspace(4) @__oclc_wavefrontsize64, align 1, !tbaa !33, !range !35, !noundef !24
  %4 = trunc nuw i8 %3 to i1
  %5 = select i1 %4, i32 128, i32 64
  %6 = getelementptr inbounds nuw i32, ptr addrspace(3) %2, i32 %5
  %7 = load i32, ptr addrspace(4) @__oclc_ABI_version, align 4, !tbaa !10
  %8 = icmp slt i32 %7, 500
  br i1 %8, label %14, label %9

9:                                                ; preds = %1
  %10 = tail call ptr addrspace(4) @llvm.amdgcn.implicitarg.ptr()
  %11 = getelementptr inbounds nuw i8, ptr addrspace(4) %10, i64 96
  %12 = load i64, ptr addrspace(4) %11, align 8, !tbaa !11
  %13 = inttoptr i64 %12 to ptr addrspace(1)
  br label %14

14:                                               ; preds = %9, %1
  %15 = phi ptr addrspace(1) [ %13, %9 ], [ @get_heap_ptr.heap, %1 ]
  %16 = getelementptr inbounds nuw i8, ptr addrspace(1) %15, i64 108560
  %17 = load i64, ptr addrspace(1) %16, align 8, !tbaa !32
  %18 = getelementptr inbounds nuw i8, ptr addrspace(1) %15, i64 108552
  %19 = load i64, ptr addrspace(1) %18, align 8, !tbaa !30
  %20 = tail call i32 @__ockl_lane_u32() #23
  %21 = icmp eq i32 %20, 0
  %22 = getelementptr inbounds nuw i8, ptr addrspace(1) %15, i64 2048
  %23 = select i1 %4, i32 64, i32 32
  %24 = select i1 %4, i32 -64, i32 -32
  %25 = getelementptr inbounds nuw i8, ptr addrspace(1) %15, i64 10240
  %26 = getelementptr i32, ptr addrspace(3) %2, i32 %20
  %27 = getelementptr i32, ptr addrspace(3) %6, i32 %20
  br label %29

28:                                               ; preds = %264
  ret void

29:                                               ; preds = %264, %14
  %30 = phi i32 [ 0, %14 ], [ %265, %264 ]
  br i1 %21, label %31, label %35

31:                                               ; preds = %29
  %32 = zext nneg i32 %30 to i64
  %33 = getelementptr inbounds nuw %struct.start_s, ptr addrspace(1) %22, i64 %32
  %34 = load atomic i32, ptr addrspace(1) %33 syncscope("agent-one-as") monotonic, align 8
  br label %35

35:                                               ; preds = %31, %29
  %36 = phi i32 [ %34, %31 ], [ 0, %29 ]
  %37 = tail call i32 @llvm.amdgcn.readfirstlane.i32(i32 %36)
  %38 = icmp eq i32 %37, 0
  br i1 %38, label %264, label %39

39:                                               ; preds = %35
  %40 = add i32 %37, -1
  %41 = and i32 %40, %24
  %42 = zext nneg i32 %30 to i64
  %43 = getelementptr inbounds nuw [256 x %struct.sdata_s], ptr addrspace(1) %25, i64 %42
  br label %44

44:                                               ; preds = %222, %39
  %45 = phi i32 [ 0, %39 ], [ %224, %222 ]
  %46 = phi i32 [ 0, %39 ], [ %219, %222 ]
  %47 = phi i32 [ %41, %39 ], [ %157, %222 ]
  %48 = phi i32 [ 0, %39 ], [ %223, %222 ]
  %49 = phi i32 [ 0, %39 ], [ %101, %222 ]
  %50 = icmp ult i32 %49, %37
  %51 = icmp ult i32 %45, %23
  %52 = select i1 %50, i1 %51, i1 false
  br i1 %52, label %53, label %99

53:                                               ; preds = %89, %44
  %54 = phi i32 [ %95, %89 ], [ %49, %44 ]
  %55 = phi i32 [ %94, %89 ], [ %45, %44 ]
  %56 = add i32 %54, %20
  %57 = icmp ult i32 %56, %37
  br i1 %57, label %58, label %89

58:                                               ; preds = %53
  %59 = icmp ugt i32 %56, 255
  br i1 %59, label %60, label %68

60:                                               ; preds = %58
  %61 = and i32 %56, 255
  %62 = add i32 %56, -256
  %63 = lshr i32 %62, 8
  %64 = zext nneg i32 %63 to i64
  %65 = getelementptr inbounds nuw %struct.sdata_s, ptr addrspace(1) %43, i64 %64
  %66 = load atomic i64, ptr addrspace(1) %65 syncscope("agent-one-as") monotonic, align 8
  %67 = inttoptr i64 %66 to ptr addrspace(1)
  br label %68

68:                                               ; preds = %60, %58
  %69 = phi i32 [ %61, %60 ], [ %56, %58 ]
  %70 = phi ptr addrspace(1) [ %67, %60 ], [ %43, %58 ]
  %71 = zext nneg i32 %69 to i64
  %72 = getelementptr inbounds nuw %struct.sdata_s, ptr addrspace(1) %70, i64 %71
  %73 = getelementptr inbounds nuw i8, ptr addrspace(1) %72, i64 16
  %74 = load atomic i32, ptr addrspace(1) %73 syncscope("agent-one-as") monotonic, align 8
  %75 = getelementptr inbounds nuw i8, ptr addrspace(1) %72, i64 8
  %76 = load atomic i64, ptr addrspace(1) %75 syncscope("agent-one-as") monotonic, align 8
  %77 = icmp eq i32 %74, 0
  %78 = icmp ne i64 %76, 0
  %79 = icmp ult i64 %76, %17
  %80 = icmp uge i64 %76, %19
  %81 = or i1 %79, %80
  %82 = and i1 %78, %81
  %83 = select i1 %77, i1 %82, i1 false
  br i1 %83, label %84, label %89

84:                                               ; preds = %68
  %85 = tail call i64 @__ockl_devmem_request(i64 noundef %76, i64 noundef 0) #23
  store atomic i64 0, ptr addrspace(1) %75 syncscope("agent-one-as") monotonic, align 8
  store atomic i32 0, ptr addrspace(1) %73 syncscope("agent-one-as") monotonic, align 8
  %86 = tail call i32 @__ockl_activelane_u32() #23
  %87 = getelementptr i32, ptr addrspace(3) %2, i32 %55
  %88 = getelementptr i32, ptr addrspace(3) %87, i32 %86
  store i32 %56, ptr addrspace(3) %88, align 4, !tbaa !10
  br label %89

89:                                               ; preds = %84, %68, %53
  %90 = phi i1 [ false, %53 ], [ true, %84 ], [ false, %68 ]
  %91 = tail call i64 @llvm.amdgcn.ballot.i64(i1 %90)
  %92 = tail call range(i64 0, 65) i64 @llvm.ctpop.i64(i64 %91)
  %93 = trunc nuw nsw i64 %92 to i32
  %94 = add nuw nsw i32 %55, %93
  %95 = add i32 %54, %23
  %96 = icmp ult i32 %95, %37
  %97 = icmp ult i32 %94, %23
  %98 = select i1 %96, i1 %97, i1 false
  br i1 %98, label %53, label %99

99:                                               ; preds = %89, %44
  %100 = phi i32 [ %45, %44 ], [ %94, %89 ]
  %101 = phi i32 [ %49, %44 ], [ %95, %89 ]
  %102 = phi i1 [ %50, %44 ], [ %96, %89 ]
  %103 = icmp eq i32 %100, 0
  br i1 %103, label %229, label %104

104:                                              ; preds = %99
  %105 = icmp ult i32 %47, %37
  %106 = icmp ult i32 %48, %23
  %107 = select i1 %105, i1 %106, i1 false
  br i1 %107, label %108, label %156

108:                                              ; preds = %145, %104
  %109 = phi i32 [ %151, %145 ], [ %48, %104 ]
  %110 = phi i32 [ %152, %145 ], [ %47, %104 ]
  %111 = add i32 %110, %20
  %112 = icmp ult i32 %111, %37
  br i1 %112, label %113, label %145

113:                                              ; preds = %108
  %114 = icmp ugt i32 %111, 255
  br i1 %114, label %115, label %123

115:                                              ; preds = %113
  %116 = and i32 %111, 255
  %117 = add i32 %111, -256
  %118 = lshr i32 %117, 8
  %119 = zext nneg i32 %118 to i64
  %120 = getelementptr inbounds nuw %struct.sdata_s, ptr addrspace(1) %43, i64 %119
  %121 = load atomic i64, ptr addrspace(1) %120 syncscope("agent-one-as") monotonic, align 8
  %122 = inttoptr i64 %121 to ptr addrspace(1)
  br label %123

123:                                              ; preds = %115, %113
  %124 = phi i32 [ %116, %115 ], [ %111, %113 ]
  %125 = phi ptr addrspace(1) [ %122, %115 ], [ %43, %113 ]
  %126 = zext nneg i32 %124 to i64
  %127 = getelementptr inbounds nuw %struct.sdata_s, ptr addrspace(1) %125, i64 %126
  %128 = getelementptr inbounds nuw i8, ptr addrspace(1) %127, i64 8
  %129 = load atomic i64, ptr addrspace(1) %128 syncscope("agent-one-as") monotonic, align 8
  %130 = getelementptr inbounds nuw i8, ptr addrspace(1) %127, i64 16
  %131 = load atomic i32, ptr addrspace(1) %130 syncscope("agent-one-as") monotonic, align 8
  %132 = icmp ne i32 %131, 0
  %133 = icmp uge i64 %129, %17
  %134 = icmp ult i64 %129, %19
  %135 = and i1 %133, %134
  %136 = select i1 %132, i1 true, i1 %135
  br i1 %136, label %137, label %141

137:                                              ; preds = %123
  %138 = tail call i32 @__ockl_activelane_u32() #23
  %139 = getelementptr i32, ptr addrspace(3) %6, i32 %109
  %140 = getelementptr i32, ptr addrspace(3) %139, i32 %138
  store i32 %111, ptr addrspace(3) %140, align 4, !tbaa !10
  br label %145

141:                                              ; preds = %123
  %142 = icmp eq i64 %129, 0
  br i1 %142, label %145, label %143

143:                                              ; preds = %141
  %144 = tail call i64 @__ockl_devmem_request(i64 noundef %129, i64 noundef 0) #23
  store atomic i64 0, ptr addrspace(1) %128 syncscope("agent-one-as") monotonic, align 8
  store atomic i32 0, ptr addrspace(1) %130 syncscope("agent-one-as") monotonic, align 8
  br label %145

145:                                              ; preds = %143, %141, %137, %108
  %146 = phi i1 [ false, %108 ], [ false, %141 ], [ false, %143 ], [ true, %137 ]
  %147 = tail call i64 @llvm.amdgcn.ballot.i64(i1 %146)
  %148 = tail call range(i64 0, 65) i64 @llvm.ctpop.i64(i64 %147)
  %149 = trunc nuw nsw i64 %148 to i32
  %150 = getelementptr inbounds nuw i32, ptr addrspace(3) %6, i32 %109
  tail call fastcc void @reverse_la(ptr addrspace(3) noundef nonnull %150, i32 noundef %20, i32 noundef %149) #23
  %151 = add nuw nsw i32 %109, %149
  %152 = sub i32 %110, %23
  %153 = icmp ult i32 %152, %37
  %154 = icmp ult i32 %151, %23
  %155 = select i1 %153, i1 %154, i1 false
  br i1 %155, label %108, label %156

156:                                              ; preds = %145, %104
  %157 = phi i32 [ %47, %104 ], [ %152, %145 ]
  %158 = phi i32 [ %48, %104 ], [ %151, %145 ]
  %159 = icmp eq i32 %158, 0
  br i1 %159, label %229, label %160

160:                                              ; preds = %156
  %161 = tail call i32 @llvm.umin.i32(i32 %100, i32 %158)
  %162 = tail call i32 @llvm.umin.i32(i32 %23, i32 %161)
  %163 = icmp ult i32 %20, %162
  br i1 %163, label %164, label %168

164:                                              ; preds = %160
  %165 = load i32, ptr addrspace(3) %26, align 4, !tbaa !10
  %166 = load i32, ptr addrspace(3) %27, align 4, !tbaa !10
  %167 = icmp ult i32 %165, %166
  br label %168

168:                                              ; preds = %164, %160
  %169 = phi i1 [ false, %160 ], [ %167, %164 ]
  br i1 %169, label %170, label %209

170:                                              ; preds = %168
  %171 = load i32, ptr addrspace(3) %26, align 4, !tbaa !10
  %172 = icmp ugt i32 %171, 255
  br i1 %172, label %173, label %181

173:                                              ; preds = %170
  %174 = and i32 %171, 255
  %175 = add i32 %171, -256
  %176 = lshr i32 %175, 8
  %177 = zext nneg i32 %176 to i64
  %178 = getelementptr inbounds nuw %struct.sdata_s, ptr addrspace(1) %43, i64 %177
  %179 = load atomic i64, ptr addrspace(1) %178 syncscope("agent-one-as") monotonic, align 8
  %180 = inttoptr i64 %179 to ptr addrspace(1)
  br label %181

181:                                              ; preds = %173, %170
  %182 = phi i32 [ %174, %173 ], [ %171, %170 ]
  %183 = phi ptr addrspace(1) [ %180, %173 ], [ %43, %170 ]
  %184 = zext nneg i32 %182 to i64
  %185 = getelementptr inbounds nuw %struct.sdata_s, ptr addrspace(1) %183, i64 %184
  %186 = load i32, ptr addrspace(3) %27, align 4, !tbaa !10
  %187 = icmp ugt i32 %186, 255
  br i1 %187, label %188, label %196

188:                                              ; preds = %181
  %189 = and i32 %186, 255
  %190 = add i32 %186, -256
  %191 = lshr i32 %190, 8
  %192 = zext nneg i32 %191 to i64
  %193 = getelementptr inbounds nuw %struct.sdata_s, ptr addrspace(1) %43, i64 %192
  %194 = load atomic i64, ptr addrspace(1) %193 syncscope("agent-one-as") monotonic, align 8
  %195 = inttoptr i64 %194 to ptr addrspace(1)
  br label %196

196:                                              ; preds = %188, %181
  %197 = phi i32 [ %189, %188 ], [ %186, %181 ]
  %198 = phi ptr addrspace(1) [ %195, %188 ], [ %43, %181 ]
  %199 = zext nneg i32 %197 to i64
  %200 = getelementptr inbounds nuw %struct.sdata_s, ptr addrspace(1) %198, i64 %199
  %201 = getelementptr inbounds nuw i8, ptr addrspace(1) %200, i64 8
  %202 = load atomic i64, ptr addrspace(1) %201 syncscope("agent-one-as") monotonic, align 8
  %203 = inttoptr i64 %202 to ptr addrspace(1)
  %204 = getelementptr inbounds nuw i8, ptr addrspace(1) %203, i64 4
  store i32 %171, ptr addrspace(1) %204, align 4, !tbaa !36
  %205 = getelementptr inbounds nuw i8, ptr addrspace(1) %185, i64 8
  store atomic i64 %202, ptr addrspace(1) %205 syncscope("agent-one-as") monotonic, align 8
  %206 = getelementptr inbounds nuw i8, ptr addrspace(1) %185, i64 16
  %207 = getelementptr inbounds nuw i8, ptr addrspace(1) %200, i64 16
  %208 = load atomic i32, ptr addrspace(1) %207 syncscope("agent-one-as") monotonic, align 8
  store atomic i32 %208, ptr addrspace(1) %206 syncscope("agent-one-as") monotonic, align 8
  store atomic i64 0, ptr addrspace(1) %201 syncscope("agent-one-as") monotonic, align 8
  store atomic i32 0, ptr addrspace(1) %207 syncscope("agent-one-as") monotonic, align 8
  br label %209

209:                                              ; preds = %196, %168
  %210 = tail call i64 @llvm.amdgcn.ballot.i64(i1 %169)
  %211 = tail call range(i64 0, 65) i64 @llvm.ctpop.i64(i64 %210)
  %212 = trunc nuw nsw i64 %211 to i32
  %213 = icmp eq i64 %210, 0
  br i1 %213, label %218, label %214

214:                                              ; preds = %209
  %215 = getelementptr i32, ptr addrspace(3) %2, i32 %212
  %216 = getelementptr i8, ptr addrspace(3) %215, i32 -4
  %217 = load i32, ptr addrspace(3) %216, align 4, !tbaa !10
  br label %218

218:                                              ; preds = %214, %209
  %219 = phi i32 [ %217, %214 ], [ %46, %209 ]
  %220 = icmp eq i32 %162, %212
  %221 = and i1 %102, %220
  br i1 %221, label %222, label %229

222:                                              ; preds = %218
  %223 = sub i32 %158, %162
  %224 = sub i32 %100, %162
  %225 = getelementptr i32, ptr addrspace(3) %27, i32 %162
  %226 = getelementptr i32, ptr addrspace(3) %26, i32 %162
  %227 = load i32, ptr addrspace(3) %226, align 4, !tbaa !10
  store i32 %227, ptr addrspace(3) %26, align 4, !tbaa !10
  %228 = load i32, ptr addrspace(3) %225, align 4, !tbaa !10
  store i32 %228, ptr addrspace(3) %27, align 4, !tbaa !10
  br label %44

229:                                              ; preds = %218, %156, %99
  %230 = phi i32 [ %46, %99 ], [ %46, %156 ], [ %219, %218 ]
  %231 = and i32 %230, %24
  br label %232

232:                                              ; preds = %254, %229
  %233 = phi i32 [ %231, %229 ], [ %259, %254 ]
  %234 = add i32 %233, %20
  %235 = icmp ult i32 %234, %37
  br i1 %235, label %236, label %254

236:                                              ; preds = %232
  %237 = icmp ugt i32 %234, 255
  br i1 %237, label %238, label %246

238:                                              ; preds = %236
  %239 = and i32 %234, 255
  %240 = add i32 %234, -256
  %241 = lshr i32 %240, 8
  %242 = zext nneg i32 %241 to i64
  %243 = getelementptr inbounds nuw %struct.sdata_s, ptr addrspace(1) %43, i64 %242
  %244 = load atomic i64, ptr addrspace(1) %243 syncscope("agent-one-as") monotonic, align 8
  %245 = inttoptr i64 %244 to ptr addrspace(1)
  br label %246

246:                                              ; preds = %238, %236
  %247 = phi i32 [ %239, %238 ], [ %234, %236 ]
  %248 = phi ptr addrspace(1) [ %245, %238 ], [ %43, %236 ]
  %249 = zext nneg i32 %247 to i64
  %250 = getelementptr inbounds nuw %struct.sdata_s, ptr addrspace(1) %248, i64 %249
  %251 = getelementptr inbounds nuw i8, ptr addrspace(1) %250, i64 8
  %252 = load atomic i64, ptr addrspace(1) %251 syncscope("agent-one-as") monotonic, align 8
  %253 = icmp ne i64 %252, 0
  br label %254

254:                                              ; preds = %246, %232
  %255 = phi i1 [ %253, %246 ], [ false, %232 ]
  %256 = tail call i64 @llvm.amdgcn.ballot.i64(i1 %255)
  %257 = tail call range(i64 0, 65) i64 @llvm.ctpop.i64(i64 %256)
  %258 = trunc nuw nsw i64 %257 to i32
  %259 = add i32 %233, %258
  %260 = icmp eq i32 %23, %258
  br i1 %260, label %232, label %261

261:                                              ; preds = %254
  br i1 %21, label %262, label %264

262:                                              ; preds = %261
  %263 = getelementptr inbounds nuw %struct.start_s, ptr addrspace(1) %22, i64 %42
  store atomic i32 %259, ptr addrspace(1) %263 syncscope("agent-one-as") monotonic, align 8
  br label %264

264:                                              ; preds = %262, %261, %35
  %265 = add nuw nsw i32 %30, 1
  %266 = icmp eq i32 %265, 16
  br i1 %266, label %28, label %29
}

; Function Attrs: convergent mustprogress nofree norecurse nounwind willreturn denormal_fpenv(dynamic) memory(none)
define linkonce_odr hidden i32 @__ockl_activelane_u32() local_unnamed_addr #19 {
  %1 = tail call i64 @llvm.amdgcn.ballot.i64(i1 true)
  %2 = lshr i64 %1, 32
  %3 = trunc nuw i64 %2 to i32
  %4 = tail call i32 @llvm.amdgcn.ballot.i32(i1 true)
  %5 = tail call i32 @llvm.amdgcn.mbcnt.lo(i32 %4, i32 0)
  %6 = tail call i32 @llvm.amdgcn.mbcnt.hi(i32 %3, i32 %5)
  ret i32 %6
}

; Function Attrs: nocallback nocreateundeforpoison nofree nosync nounwind speculatable willreturn memory(none)
declare i64 @llvm.ctpop.i64(i64) #2

; Function Attrs: convergent mustprogress nofree norecurse nounwind willreturn denormal_fpenv(dynamic) memory(argmem: readwrite)
define internal fastcc void @reverse_la(ptr addrspace(3) noundef captures(none) %0, i32 noundef %1, i32 noundef range(i32 0, 65) %2) unnamed_addr #20 {
  %4 = icmp ult i32 %1, %2
  br i1 %4, label %5, label %12

5:                                                ; preds = %3
  %6 = getelementptr inbounds nuw i32, ptr addrspace(3) %0, i32 %1
  %7 = xor i32 %1, -1
  %8 = add nsw i32 %2, %7
  %9 = shl nsw i32 %8, 2
  %10 = load i32, ptr addrspace(3) %6, align 4, !tbaa !10
  %11 = tail call i32 @llvm.amdgcn.ds.bpermute(i32 %9, i32 %10)
  store i32 %11, ptr addrspace(3) %6, align 4, !tbaa !10
  br label %12

12:                                               ; preds = %5, %3
  ret void
}

; Function Attrs: nocallback nocreateundeforpoison nofree nosync nounwind speculatable willreturn memory(none)
declare i32 @llvm.umin.i32(i32, i32) #2

; Function Attrs: convergent nocallback nocreateundeforpoison nofree nounwind willreturn memory(none)
declare i32 @llvm.amdgcn.ballot.i32(i1) #14

; Function Attrs: convergent norecurse nounwind denormal_fpenv(dynamic)
define weak hidden void @__ockl_sanitizer_report(i64 noundef %0, i64 noundef %1, i64 noundef %2, i64 noundef %3, i64 noundef %4, i64 noundef %5, i64 noundef %6, i64 noundef %7) local_unnamed_addr #10 {
  %9 = tail call <2 x i64> @__ockl_hostcall_preview(i32 noundef 4, i64 noundef %0, i64 noundef %1, i64 noundef %2, i64 noundef %3, i64 noundef %4, i64 noundef %5, i64 noundef %6, i64 noundef %7) #23
  ret void
}

; Function Attrs: mustprogress nofree norecurse nosync nounwind willreturn denormal_fpenv(dynamic) memory(none)
define linkonce_odr hidden range(i64 0, 4294967296) i64 @__ockl_get_group_id(i32 noundef %0) local_unnamed_addr #21 {
  switch i32 %0, label %8 [
    i32 0, label %2
    i32 1, label %4
    i32 2, label %6
  ]

2:                                                ; preds = %1
  %3 = tail call i32 @llvm.amdgcn.workgroup.id.x()
  br label %8

4:                                                ; preds = %1
  %5 = tail call i32 @llvm.amdgcn.workgroup.id.y()
  br label %8

6:                                                ; preds = %1
  %7 = tail call i32 @llvm.amdgcn.workgroup.id.z()
  br label %8

8:                                                ; preds = %6, %4, %2, %1
  %9 = phi i32 [ %3, %2 ], [ %5, %4 ], [ %7, %6 ], [ 0, %1 ]
  %10 = zext i32 %9 to i64
  ret i64 %10
}

; Function Attrs: nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef i32 @llvm.amdgcn.workgroup.id.x() #12

; Function Attrs: nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef i32 @llvm.amdgcn.workgroup.id.y() #12

; Function Attrs: nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef i32 @llvm.amdgcn.workgroup.id.z() #12

attributes #0 = { denormal_fpenv(preservesign, float: ieee) "amdgpu-flat-work-group-size"="128,128" "amdgpu-ieee"="false" "amdgpu-unsafe-fp-atomics"="true" "no-trapping-math"="true" "target-features"="+wavefrontsize32,-wavefrontsize64,+cumode" "uniform-work-group-size"="true" }
attributes #1 = { nocallback nofree nosync nounwind willreturn }
attributes #2 = { nocallback nocreateundeforpoison nofree nosync nounwind speculatable willreturn memory(none) }
attributes #3 = { convergent mustprogress nounwind denormal_fpenv(dynamic) uwtable "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="gfx1030" "uniform-work-group-size" }
attributes #4 = { convergent mustprogress norecurse nounwind willreturn denormal_fpenv(dynamic) uwtable "amdgpu-no-cluster-id-x" "amdgpu-no-cluster-id-y" "amdgpu-no-cluster-id-z" "amdgpu-no-completion-action" "amdgpu-no-default-queue" "amdgpu-no-dispatch-id" "amdgpu-no-dispatch-ptr" "amdgpu-no-flat-scratch-init" "amdgpu-no-heap-ptr" "amdgpu-no-hostcall-ptr" "amdgpu-no-implicitarg-ptr" "amdgpu-no-lds-kernel-id" "amdgpu-no-multigrid-sync-arg" "amdgpu-no-queue-ptr" "amdgpu-no-workgroup-id-x" "amdgpu-no-workgroup-id-y" "amdgpu-no-workgroup-id-z" "amdgpu-no-workitem-id-x" "amdgpu-no-workitem-id-y" "amdgpu-no-workitem-id-z" "amdgpu-no-wwm" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="gfx1030" "uniform-work-group-size" }
attributes #5 = { convergent nocallback nofree nounwind willreturn }
attributes #6 = { convergent mustprogress nofree norecurse nounwind willreturn denormal_fpenv(dynamic) memory(none) uwtable "amdgpu-no-cluster-id-x" "amdgpu-no-cluster-id-y" "amdgpu-no-cluster-id-z" "amdgpu-no-completion-action" "amdgpu-no-default-queue" "amdgpu-no-dispatch-id" "amdgpu-no-dispatch-ptr" "amdgpu-no-flat-scratch-init" "amdgpu-no-heap-ptr" "amdgpu-no-hostcall-ptr" "amdgpu-no-implicitarg-ptr" "amdgpu-no-lds-kernel-id" "amdgpu-no-multigrid-sync-arg" "amdgpu-no-queue-ptr" "amdgpu-no-workgroup-id-x" "amdgpu-no-workgroup-id-y" "amdgpu-no-workgroup-id-z" "amdgpu-no-workitem-id-x" "amdgpu-no-workitem-id-y" "amdgpu-no-workitem-id-z" "amdgpu-no-wwm" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="gfx1030" "uniform-work-group-size" }
attributes #7 = { nocallback nocreateundeforpoison nofree nosync nounwind willreturn memory(none) }
attributes #8 = { convergent nocallback nofree nounwind willreturn memory(none) }
attributes #9 = { mustprogress nofree norecurse nosync nounwind willreturn denormal_fpenv(dynamic) memory(none) uwtable "amdgpu-no-cluster-id-x" "amdgpu-no-cluster-id-y" "amdgpu-no-cluster-id-z" "amdgpu-no-completion-action" "amdgpu-no-default-queue" "amdgpu-no-dispatch-id" "amdgpu-no-dispatch-ptr" "amdgpu-no-flat-scratch-init" "amdgpu-no-heap-ptr" "amdgpu-no-hostcall-ptr" "amdgpu-no-implicitarg-ptr" "amdgpu-no-lds-kernel-id" "amdgpu-no-multigrid-sync-arg" "amdgpu-no-queue-ptr" "amdgpu-no-workgroup-id-x" "amdgpu-no-workgroup-id-y" "amdgpu-no-workgroup-id-z" "amdgpu-no-workitem-id-x" "amdgpu-no-workitem-id-y" "amdgpu-no-workitem-id-z" "amdgpu-no-wwm" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="gfx1030" "uniform-work-group-size" }
attributes #10 = { convergent norecurse nounwind denormal_fpenv(dynamic) "no-trapping-math"="true" "stack-protector-buffer-size"="8" }
attributes #11 = { cold convergent norecurse nounwind denormal_fpenv(dynamic) "no-trapping-math"="true" "stack-protector-buffer-size"="8" }
attributes #12 = { nocallback nofree nosync nounwind speculatable willreturn memory(none) }
attributes #13 = { alwaysinline mustprogress nofree norecurse nosync nounwind willreturn denormal_fpenv(dynamic) memory(none) "amdgpu-agpr-alloc"="0" "amdgpu-no-cluster-id-x" "amdgpu-no-cluster-id-y" "amdgpu-no-cluster-id-z" "amdgpu-no-completion-action" "amdgpu-no-default-queue" "amdgpu-no-dispatch-id" "amdgpu-no-dispatch-ptr" "amdgpu-no-flat-scratch-init" "amdgpu-no-heap-ptr" "amdgpu-no-hostcall-ptr" "amdgpu-no-implicitarg-ptr" "amdgpu-no-lds-kernel-id" "amdgpu-no-multigrid-sync-arg" "amdgpu-no-queue-ptr" "amdgpu-no-workgroup-id-x" "amdgpu-no-workgroup-id-y" "amdgpu-no-workgroup-id-z" "amdgpu-no-workitem-id-x" "amdgpu-no-workitem-id-y" "amdgpu-no-workitem-id-z" "no-trapping-math"="true" "stack-protector-buffer-size"="8" }
attributes #14 = { convergent nocallback nocreateundeforpoison nofree nounwind willreturn memory(none) }
attributes #15 = { convergent mustprogress norecurse nounwind willreturn denormal_fpenv(dynamic) "amdgpu-agpr-alloc"="0" "amdgpu-no-cluster-id-x" "amdgpu-no-cluster-id-y" "amdgpu-no-cluster-id-z" "amdgpu-no-completion-action" "amdgpu-no-default-queue" "amdgpu-no-dispatch-id" "amdgpu-no-dispatch-ptr" "amdgpu-no-flat-scratch-init" "amdgpu-no-heap-ptr" "amdgpu-no-hostcall-ptr" "amdgpu-no-implicitarg-ptr" "amdgpu-no-lds-kernel-id" "amdgpu-no-multigrid-sync-arg" "amdgpu-no-queue-ptr" "amdgpu-no-workgroup-id-x" "amdgpu-no-workgroup-id-y" "amdgpu-no-workgroup-id-z" "amdgpu-no-workitem-id-x" "amdgpu-no-workitem-id-y" "amdgpu-no-workitem-id-z" "no-trapping-math"="true" "stack-protector-buffer-size"="8" }
attributes #16 = { nocallback nounwind willreturn }
attributes #17 = { mustprogress nofree norecurse nosync nounwind willreturn denormal_fpenv(dynamic) memory(none) "amdgpu-agpr-alloc"="0" "amdgpu-no-cluster-id-x" "amdgpu-no-cluster-id-y" "amdgpu-no-cluster-id-z" "amdgpu-no-completion-action" "amdgpu-no-default-queue" "amdgpu-no-dispatch-id" "amdgpu-no-dispatch-ptr" "amdgpu-no-flat-scratch-init" "amdgpu-no-heap-ptr" "amdgpu-no-hostcall-ptr" "amdgpu-no-implicitarg-ptr" "amdgpu-no-lds-kernel-id" "amdgpu-no-multigrid-sync-arg" "amdgpu-no-queue-ptr" "amdgpu-no-workgroup-id-x" "amdgpu-no-workgroup-id-y" "amdgpu-no-workgroup-id-z" "no-trapping-math"="true" "stack-protector-buffer-size"="8" }
attributes #18 = { cold convergent norecurse nounwind optsize denormal_fpenv(dynamic) "no-trapping-math"="true" "stack-protector-buffer-size"="8" }
attributes #19 = { convergent mustprogress nofree norecurse nounwind willreturn denormal_fpenv(dynamic) memory(none) "amdgpu-agpr-alloc"="0" "amdgpu-no-cluster-id-x" "amdgpu-no-cluster-id-y" "amdgpu-no-cluster-id-z" "amdgpu-no-completion-action" "amdgpu-no-default-queue" "amdgpu-no-dispatch-id" "amdgpu-no-dispatch-ptr" "amdgpu-no-flat-scratch-init" "amdgpu-no-heap-ptr" "amdgpu-no-hostcall-ptr" "amdgpu-no-implicitarg-ptr" "amdgpu-no-lds-kernel-id" "amdgpu-no-multigrid-sync-arg" "amdgpu-no-queue-ptr" "amdgpu-no-workgroup-id-x" "amdgpu-no-workgroup-id-y" "amdgpu-no-workgroup-id-z" "amdgpu-no-workitem-id-x" "amdgpu-no-workitem-id-y" "amdgpu-no-workitem-id-z" "no-trapping-math"="true" "stack-protector-buffer-size"="8" }
attributes #20 = { convergent mustprogress nofree norecurse nounwind willreturn denormal_fpenv(dynamic) memory(argmem: readwrite) "amdgpu-agpr-alloc"="0" "amdgpu-no-cluster-id-x" "amdgpu-no-cluster-id-y" "amdgpu-no-cluster-id-z" "amdgpu-no-completion-action" "amdgpu-no-default-queue" "amdgpu-no-dispatch-id" "amdgpu-no-dispatch-ptr" "amdgpu-no-flat-scratch-init" "amdgpu-no-heap-ptr" "amdgpu-no-hostcall-ptr" "amdgpu-no-implicitarg-ptr" "amdgpu-no-lds-kernel-id" "amdgpu-no-multigrid-sync-arg" "amdgpu-no-queue-ptr" "amdgpu-no-workgroup-id-x" "amdgpu-no-workgroup-id-y" "amdgpu-no-workgroup-id-z" "amdgpu-no-workitem-id-x" "amdgpu-no-workitem-id-y" "amdgpu-no-workitem-id-z" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-features"="+gfx8-insts" }
attributes #21 = { mustprogress nofree norecurse nosync nounwind willreturn denormal_fpenv(dynamic) memory(none) "amdgpu-agpr-alloc"="0" "amdgpu-no-cluster-id-x" "amdgpu-no-cluster-id-y" "amdgpu-no-cluster-id-z" "amdgpu-no-completion-action" "amdgpu-no-default-queue" "amdgpu-no-dispatch-id" "amdgpu-no-dispatch-ptr" "amdgpu-no-flat-scratch-init" "amdgpu-no-heap-ptr" "amdgpu-no-hostcall-ptr" "amdgpu-no-implicitarg-ptr" "amdgpu-no-lds-kernel-id" "amdgpu-no-multigrid-sync-arg" "amdgpu-no-queue-ptr" "amdgpu-no-workitem-id-x" "amdgpu-no-workitem-id-y" "amdgpu-no-workitem-id-z" "no-trapping-math"="true" "stack-protector-buffer-size"="8" }
attributes #22 = { convergent nounwind "uniform-work-group-size" }
attributes #23 = { convergent nounwind }
attributes #24 = { cold convergent nounwind }
attributes #25 = { convergent nounwind willreturn memory(none) }

!llvm.ident = !{!0, !1}
!opencl.ocl.version = !{!2}
!llvm.errno.tbaa = !{!3}
!llvm.module.flags = !{!8, !9}

!0 = !{!"AMD clang version 23.0.0git (https://github.com/ROCm/llvm-project.git 0bace1908348b840e6aa1b4b6e12151dae208158)"}
!1 = !{!"AMD clang version 22.0.0git (https://github.com/RadeonOpenCompute/llvm-project roc-7.2.4 26084 f58b06dce1f9c15707c5f808fd002e18c2accf7e)"}
!2 = !{i32 2, i32 0}
!3 = !{!4, !5, i64 0}
!4 = !{!"__libc_errno", !5, i64 0}
!5 = !{!"int", !6, i64 0}
!6 = !{!"omnipotent char", !7, i64 0}
!7 = !{!"Simple C/C++ TBAA"}
!8 = !{i32 1, !"wchar_size", i32 4}
!9 = !{i32 8, !"PIC Level", i32 2}
!10 = !{!5, !5, i64 0}
!11 = !{!12, !12, i64 0}
!12 = !{!"long", !6, i64 0}
!13 = !{!14, !15, i64 0}
!14 = !{!"", !15, i64 0, !15, i64 8, !16, i64 16, !12, i64 24, !12, i64 32, !12, i64 40}
!15 = !{!"any pointer", !6, i64 0}
!16 = !{!"hsa_signal_s", !12, i64 0}
!17 = !{!14, !12, i64 40}
!18 = !{!14, !15, i64 8}
!19 = !{!20, !5, i64 16}
!20 = !{!"", !12, i64 0, !12, i64 8, !5, i64 16, !5, i64 20}
!21 = !{!20, !12, i64 8}
!22 = !{!20, !5, i64 20}
!23 = !{!20, !12, i64 0}
!24 = !{}
!25 = !{!26, !12, i64 16}
!26 = !{!"amd_signal_s", !12, i64 0, !6, i64 8, !12, i64 16, !5, i64 24, !5, i64 28, !12, i64 32, !12, i64 40, !6, i64 48, !6, i64 56}
!27 = !{!26, !5, i64 24}
!28 = !{!6, !6, i64 0}
!29 = !{!"amdgpu-synchronize-as", !"global"}
!30 = !{!31, !12, i64 108552}
!31 = !{!"heap_s", !6, i64 0, !6, i64 2048, !6, i64 4096, !6, i64 6144, !6, i64 8192, !6, i64 10240, !6, i64 108544, !12, i64 108552, !12, i64 108560, !6, i64 108568, !6, i64 108680}
!32 = !{!31, !12, i64 108560}
!33 = !{!34, !34, i64 0}
!34 = !{!"bool", !6, i64 0}
!35 = !{i8 0, i8 2}
!36 = !{!37, !5, i64 4}
!37 = !{!"slab_s", !5, i64 0, !5, i64 4, !6, i64 8, !5, i64 12, !6, i64 16}
