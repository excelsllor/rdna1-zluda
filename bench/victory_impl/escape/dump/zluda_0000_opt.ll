; ModuleID = 'llvm-link'
source_filename = "llvm-link"
target datalayout = "e-m:e-p:64:64-p1:64:64-p2:32:32-p3:32:32-p4:64:64-p5:32:32-p6:32:32-p7:160:256:256:32-p8:128:128:128:48-p9:192:256:256:32-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-v2048:2048-n32:64-S32-A5-G1-ni:7:8:9"
target triple = "amdgcn-amd-amdhsa"

@global_smem = external addrspace(3) global [0 x i8], align 16

; Function Attrs: mustprogress norecurse nounwind willreturn denormal_fpenv(preservesign, float: ieee)
define amdgpu_kernel void @triage_probe(ptr addrspace(4) nofree readonly byref(i64) captures(none) %0, ptr addrspace(4) nofree readonly byref(i64) captures(none) %1, ptr addrspace(4) nofree readonly byref(i32) captures(none) %2, ptr addrspace(4) nofree readnone byref(i64) captures(none) %3) local_unnamed_addr #0 {
  tail call void @llvm.amdgcn.s.dcache.inv()
  %5 = load i64, ptr addrspace(4) %1, align 8, !amdgpu.noclobber !10
  %6 = tail call noundef i32 @llvm.amdgcn.workgroup.id.x()
  %7 = shl i32 %6, 8
  %8 = load i32, ptr addrspace(4) %2, align 4, !amdgpu.noclobber !10
  %9 = tail call noundef range(i32 0, 1024) i32 @llvm.amdgcn.workitem.id.x()
  %10 = and i32 %9, 31
  %11 = shl nuw nsw i32 %9, 1
  %12 = and i32 %11, 254
  %13 = or disjoint i32 %12, %7
  %14 = icmp slt i32 %13, %8
  %15 = sext i32 %13 to i64
  %16 = shl nsw i64 %15, 2
  br i1 %14, label %17, label %25

17:                                               ; preds = %4
  %18 = load i64, ptr addrspace(4) %0, align 8, !amdgpu.noclobber !10
  %19 = add i64 %18, %16
  %20 = inttoptr i64 %19 to ptr addrspace(1)
  %21 = load <2 x float>, ptr addrspace(1) %20, align 8
  %22 = extractelement <2 x float> %21, i64 0
  %23 = extractelement <2 x float> %21, i64 1
  %24 = fadd reassoc contract float %22, %23
  br label %25

25:                                               ; preds = %17, %4
  %26 = phi float [ %24, %17 ], [ 0.000000e+00, %4 ]
  %27 = bitcast float %26 to i32
  %28 = tail call i32 @llvm.amdgcn.permlanex16.i32(i32 poison, i32 %27, i32 1985229328, i32 -19088744, i1 false, i1 false)
  %29 = bitcast i32 %28 to float
  %30 = fadd reassoc contract float %26, %29
  %31 = bitcast float %30 to i32
  %32 = tail call i32 @llvm.amdgcn.update.dpp.i32(i32 poison, i32 %31, i32 296, i32 15, i32 15, i1 true)
  %33 = bitcast i32 %32 to float
  %34 = fadd reassoc contract float %30, %33
  %35 = bitcast float %34 to i32
  %36 = tail call i32 @llvm.amdgcn.update.dpp.i32(i32 poison, i32 %35, i32 356, i32 15, i32 15, i1 true)
  %37 = bitcast i32 %36 to float
  %38 = fadd reassoc contract float %34, %37
  %39 = bitcast float %38 to i32
  %40 = tail call i32 @llvm.amdgcn.update.dpp.i32(i32 poison, i32 %39, i32 78, i32 15, i32 15, i1 true)
  %41 = bitcast i32 %40 to float
  %42 = fadd reassoc contract float %38, %41
  %43 = bitcast float %42 to i32
  %44 = tail call i32 @llvm.amdgcn.update.dpp.i32(i32 poison, i32 %43, i32 177, i32 15, i32 15, i1 true)
  %45 = icmp eq i32 %10, 0
  br i1 %45, label %46, label %53

46:                                               ; preds = %25
  %47 = lshr exact i32 %9, 3
  %48 = and i32 %47, 12
  %49 = or disjoint i32 %48, ptrtoint (ptr addrspace(3) @global_smem to i32)
  %50 = inttoptr i32 %49 to ptr addrspace(3)
  %51 = bitcast i32 %44 to float
  %52 = fadd reassoc contract float %42, %51
  store float %52, ptr addrspace(3) %50, align 4
  br label %53

53:                                               ; preds = %46, %25
  fence syncscope("workgroup") seq_cst
  tail call void @llvm.amdgcn.s.barrier()
  %54 = icmp samesign ult i32 %9, 4
  %55 = shl nuw nsw i32 %9, 2
  %56 = or disjoint i32 %55, ptrtoint (ptr addrspace(3) @global_smem to i32)
  tail call void @llvm.assume(i1 %54)
  %57 = inttoptr i32 %56 to ptr addrspace(3)
  %58 = load i32, ptr addrspace(3) %57, align 4
  %59 = bitcast i32 %58 to float
  %60 = tail call i32 @llvm.amdgcn.update.dpp.i32(i32 poison, i32 %58, i32 78, i32 15, i32 15, i1 true)
  %61 = bitcast i32 %60 to float
  %62 = fadd reassoc contract float %59, %61
  %63 = bitcast float %62 to i32
  %64 = tail call i32 @llvm.amdgcn.update.dpp.i32(i32 poison, i32 %63, i32 177, i32 15, i32 15, i1 true)
  %65 = icmp eq i32 %9, 0
  br i1 %65, label %66, label %69

66:                                               ; preds = %53
  %67 = bitcast i32 %64 to float
  %68 = fadd reassoc contract float %62, %67
  store float %68, ptr addrspace(3) %57, align 4
  br label %69

69:                                               ; preds = %66, %53
  fence syncscope("workgroup") seq_cst
  tail call void @llvm.amdgcn.s.barrier()
  br i1 %14, label %70, label %87

70:                                               ; preds = %69
  %71 = load float, ptr addrspace(3) @global_smem, align 16
  %72 = tail call float @llvm.fabs.f32(float %71)
  %73 = fadd reassoc contract float %72, 1.000000e+00
  %74 = tail call contract float @llvm.amdgcn.frexp.mant.f32(float %73)
  %75 = tail call i32 @llvm.amdgcn.frexp.exp.i32.f32(float %73)
  %76 = tail call contract float @llvm.amdgcn.rcp.f32(float %74)
  %77 = tail call contract float @llvm.amdgcn.frexp.mant.f32(float %71)
  %78 = tail call i32 @llvm.amdgcn.frexp.exp.i32.f32(float %71)
  %79 = fmul contract float %77, %76
  %80 = sub i32 %78, %75
  %81 = tail call contract noundef float @llvm.ldexp.f32.i32(float %79, i32 %80)
  %82 = add i64 %5, %16
  %83 = inttoptr i64 %82 to ptr addrspace(1)
  %84 = insertelement <2 x float> poison, float %81, i64 0
  %85 = bitcast <2 x float> %84 to <2 x i32>
  %86 = shufflevector <2 x i32> %85, <2 x i32> poison, <2 x i32> zeroinitializer
  store <2 x i32> %86, ptr addrspace(1) %83, align 8
  br label %87

87:                                               ; preds = %70, %69
  ret void
}

; Function Attrs: mustprogress nocallback nofree nosync nounwind willreturn
declare void @llvm.amdgcn.s.dcache.inv() #1

; Function Attrs: mustprogress nocallback nocreateundeforpoison nofree nosync nounwind speculatable willreturn memory(none)
declare float @llvm.fabs.f32(float) #2

; Function Attrs: convergent mustprogress nocallback nofree nounwind willreturn
declare void @llvm.amdgcn.s.barrier() #3

; Function Attrs: mustprogress nocallback nocreateundeforpoison nofree nosync nounwind speculatable willreturn memory(none)
declare float @llvm.amdgcn.frexp.mant.f32(float) #2

; Function Attrs: mustprogress nocallback nocreateundeforpoison nofree nosync nounwind speculatable willreturn memory(none)
declare i32 @llvm.amdgcn.frexp.exp.i32.f32(float) #2

; Function Attrs: mustprogress nocallback nocreateundeforpoison nofree nosync nounwind speculatable willreturn memory(none)
declare float @llvm.amdgcn.rcp.f32(float) #2

; Function Attrs: mustprogress nocallback nocreateundeforpoison nofree nosync nounwind speculatable willreturn memory(none)
declare float @llvm.ldexp.f32.i32(float, i32) #2

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef range(i32 0, 1024) i32 @llvm.amdgcn.workitem.id.x() #4

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef i32 @llvm.amdgcn.workgroup.id.x() #4

; Function Attrs: nocallback nofree nosync nounwind willreturn memory(inaccessiblemem: write)
declare void @llvm.assume(i1 noundef) #5

; Function Attrs: convergent nocallback nofree nounwind willreturn memory(none)
declare i32 @llvm.amdgcn.permlanex16.i32(i32, i32, i32, i32, i1 immarg, i1 immarg) #6

; Function Attrs: convergent nocallback nofree nounwind willreturn memory(none)
declare i32 @llvm.amdgcn.update.dpp.i32(i32, i32, i32 immarg, i32 immarg, i32 immarg, i1 immarg) #6

attributes #0 = { mustprogress norecurse nounwind willreturn denormal_fpenv(preservesign, float: ieee) "amdgpu-flat-work-group-size"="128,128" "amdgpu-ieee"="false" "amdgpu-no-cluster-id-x" "amdgpu-no-cluster-id-y" "amdgpu-no-cluster-id-z" "amdgpu-no-completion-action" "amdgpu-no-default-queue" "amdgpu-no-dispatch-id" "amdgpu-no-dispatch-ptr" "amdgpu-no-flat-scratch-init" "amdgpu-no-heap-ptr" "amdgpu-no-hostcall-ptr" "amdgpu-no-implicitarg-ptr" "amdgpu-no-lds-kernel-id" "amdgpu-no-multigrid-sync-arg" "amdgpu-no-queue-ptr" "amdgpu-no-workgroup-id-x" "amdgpu-no-workgroup-id-y" "amdgpu-no-workgroup-id-z" "amdgpu-no-workitem-id-x" "amdgpu-no-workitem-id-y" "amdgpu-no-workitem-id-z" "amdgpu-no-wwm" "amdgpu-unsafe-fp-atomics"="true" "no-trapping-math"="true" "target-features"="+wavefrontsize32,-wavefrontsize64,+cumode" "uniform-work-group-size" }
attributes #1 = { mustprogress nocallback nofree nosync nounwind willreturn }
attributes #2 = { mustprogress nocallback nocreateundeforpoison nofree nosync nounwind speculatable willreturn memory(none) }
attributes #3 = { convergent mustprogress nocallback nofree nounwind willreturn }
attributes #4 = { mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none) }
attributes #5 = { nocallback nofree nosync nounwind willreturn memory(inaccessiblemem: write) }
attributes #6 = { convergent nocallback nofree nounwind willreturn memory(none) }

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
!10 = !{}
