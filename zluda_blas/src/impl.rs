fn blas_debug(msg: &str) {
    if std::env::var_os("ZLUDA_CUBLAS_DEBUG").is_some() {
        eprintln!("zluda_blas: {}", msg);
    }
}
use cuda_types::cublas::*;
use hip_runtime_sys::hipStream_t;
use libloading::Library;
use rocblas_sys::*;
use std::ffi::OsStr;
use std::{mem, ptr, sync::OnceLock};
use zluda_common::os;
use zluda_common::{constants, from_cuda_object, ZludaObject};

use crate::gemv;

pub(crate) fn rocblas() -> Result<&'static super::RocblasVtable, rocblas_error> {
    static LOCK: OnceLock<Result<super::RocblasVtable, rocblas_error>> = OnceLock::new();
    let unwrapped: &Result<super::RocblasVtable, rocblas_error> =
        LOCK.get_or_init(|| unsafe { super::RocblasVtable::new() });
    unwrapped.as_ref().map_err(|x| *x)
}

// This is repr(c) because it needs to be compatible with BlasHandle in zluda_blaslt.
#[repr(C)]
pub struct Handle {
    blas_lt: usize,
    blas_lt_library: Library,
    rocm_handle: rocblas_handle,
}

impl ZludaObject for Handle {
    const COOKIE: usize = constants::BLAS_HANDLE_COOKIE;
    type Error = cublasError_t;
    type CudaHandle = cublasHandle_t;
    fn drop_checked(&mut self) -> cublasStatus_t {
        unsafe {
            self.blas_lt_library
                .get::<unsafe extern "system" fn(usize) -> cublasStatus_t>(b"cublasLtDestroy\0")
        }
        // Ignore any errors from destroying embedded blas_lt handle. It may have already been destroyed.
        .map(|cublaslt_destroy| unsafe { cublaslt_destroy(self.blas_lt) })
        .ok();
        unsafe { rocblas()?.rocblas_destroy_handle(self.rocm_handle) }?;
        Ok(())
    }
}

from_cuda_object!(Handle);

#[cfg(debug_assertions)]
pub(crate) fn unimplemented() -> cublasStatus_t {
    unimplemented!()
}

#[cfg(not(debug_assertions))]
pub(crate) fn unimplemented() -> cublasStatus_t {
    cublasStatus_t::ERROR_NOT_SUPPORTED
}

#[cfg(windows)]
pub(crate) fn get_cublaslt_file_name(file: &OsStr) -> Option<String> {
    let file = file.to_string_lossy().to_lowercase();
    if file.starts_with("cublas") {
        Some("cublasLt".to_owned() + &file["cublas".len()..])
    } else {
        None
    }
}

#[cfg(unix)]
pub(crate) fn get_cublaslt_file_name(_file: &OsStr) -> Option<&'static str> {
    Some("libcublaslt.so\0")
}

pub(crate) fn create_v2(handle: &mut cublasHandle_t) -> cublasStatus_t {
    let mut self_path = os::self_path().ok_or(cublasError_t::INTERNAL_ERROR)?;
    let file = self_path.file_name().ok_or(cublasError_t::INTERNAL_ERROR)?;
    let cublaslt_file_name = get_cublaslt_file_name(file).ok_or(cublasError_t::INTERNAL_ERROR)?;
    self_path.pop();
    self_path.push(cublaslt_file_name);
    let blas_lt_library = unsafe { libloading::Library::new(self_path) }
        .map_err(|_| cublasError_t::INTERNAL_ERROR)?;
    let mut blas_lt: usize = 0;
    let cublaslt_create = unsafe {
        blas_lt_library
            .get::<unsafe extern "system" fn(*mut usize) -> cublasStatus_t>(b"cublasLtCreate\0")
    }
    .map_err(|_| cublasError_t::INTERNAL_ERROR)?;
    unsafe { (cublaslt_create)(&mut blas_lt) }?;
    let mut rocm_handle = rocblas_handle(ptr::null_mut());
    unsafe { rocblas()?.rocblas_create_handle(&mut rocm_handle) }?;
    *handle = Handle::wrap(Handle {
        blas_lt: blas_lt as usize,
        blas_lt_library,
        rocm_handle,
    });
    Ok(())
}

pub(crate) fn get_status_name(status: cublasStatus_t) -> *const ::core::ffi::c_char {
    match status {
        cublasStatus_t::SUCCESS => c"CUBLAS_STATUS_SUCCESS".as_ptr(),
        cublasStatus_t::ERROR_NOT_INITIALIZED => c"CUBLAS_STATUS_NOT_INITIALIZED".as_ptr(),
        cublasStatus_t::ERROR_ALLOC_FAILED => c"CUBLAS_STATUS_ALLOC_FAILED".as_ptr(),
        cublasStatus_t::ERROR_INVALID_VALUE => c"CUBLAS_STATUS_INVALID_VALUE".as_ptr(),
        cublasStatus_t::ERROR_ARCH_MISMATCH => c"CUBLAS_STATUS_ARCH_MISMATCH".as_ptr(),
        cublasStatus_t::ERROR_MAPPING_ERROR => c"CUBLAS_STATUS_MAPPING_ERROR".as_ptr(),
        cublasStatus_t::ERROR_EXECUTION_FAILED => c"CUBLAS_STATUS_EXECUTION_FAILED".as_ptr(),
        cublasStatus_t::ERROR_INTERNAL_ERROR => c"CUBLAS_STATUS_INTERNAL_ERROR".as_ptr(),
        cublasStatus_t::ERROR_NOT_SUPPORTED => c"CUBLAS_STATUS_NOT_SUPPORTED".as_ptr(),
        cublasStatus_t::ERROR_LICENSE_ERROR => c"CUBLAS_STATUS_LICENSE_ERROR".as_ptr(),
        _ => c"CUBLAS_STATUS_UNKNOWN".as_ptr(),
    }
}

pub(crate) fn get_status_string(status: cublasStatus_t) -> *const ::core::ffi::c_char {
    if cfg!(windows) && status.is_err() && status.err() == rocblas().err().map(Into::into) {
        return c"rocblas.dll could not be found. Please install HIP SDK: https://zluda.readthedocs.io/latest/hip_sdk.html".as_ptr();
    }
    get_status_name(status)
}

pub(crate) fn xerbla(_sr_name: *const ::core::ffi::c_char, _info: ::core::ffi::c_int) -> () {
    // cuBLAS error callback: keep the process alive, just report on stderr.
    eprintln!("zluda: cublas xerbla called");
}

pub(crate) fn get_cudart_version() -> usize {
    11080
}

pub(crate) fn set_math_mode(handle: &Handle, mode: rocblas_math_mode) -> cublasStatus_t {
    unsafe { rocblas()?.rocblas_set_math_mode(handle.rocm_handle, mode) }?;
    Ok(())
}

pub(crate) fn sgemm_strided_batched(
    handle: &Handle,
    transa: rocblas_operation,
    transb: rocblas_operation,
    m: ::core::ffi::c_int,
    n: ::core::ffi::c_int,
    k: ::core::ffi::c_int,
    alpha: *const f32,
    a: *const f32,
    lda: ::core::ffi::c_int,
    stride_a: ::core::ffi::c_longlong,
    b: *const f32,
    ldb: ::core::ffi::c_int,
    stride_b: ::core::ffi::c_longlong,
    beta: *const f32,
    c: *mut f32,
    ldc: ::core::ffi::c_int,
    stride_c: ::core::ffi::c_longlong,
    batch_count: ::core::ffi::c_int,
) -> cublasStatus_t {
    unsafe {
    #[cfg(windows)]
    if crate::graph_hook::capture_active() {
        crate::graph_hook::record_sgemm_strided_batched(
            handle.rocm_handle.0 as usize,
            transa.0 as i32,
            transb.0 as i32,
            m,
            n,
            k,
            alpha as *const ::core::ffi::c_void,
            a as *const ::core::ffi::c_void,
            lda,
            stride_a,
            b as *const ::core::ffi::c_void,
            ldb,
            stride_b,
            beta as *const ::core::ffi::c_void,
            c as *mut ::core::ffi::c_void,
            ldc,
            stride_c,
            batch_count,
        );
    }
        rocblas()?.rocblas_sgemm_strided_batched(
            handle.rocm_handle,
            transa,
            transb,
            m,
            n,
            k,
            alpha,
            a,
            lda,
            stride_a,
            b,
            ldb,
            stride_b,
            beta,
            c,
            ldc,
            stride_c,
            batch_count,
        )
    }.map_err(|e| { blas_debug(&format!("strsm/dtrsm rocblas error: {:?}", e)); e })?;
    Ok(())
}

pub(crate) fn sgemm_v2(
    handle: &Handle,
    transa: rocblas_operation,
    transb: rocblas_operation,
    m: ::core::ffi::c_int,
    n: ::core::ffi::c_int,
    k: ::core::ffi::c_int,
    alpha: *const f32,
    a: *const f32,
    lda: ::core::ffi::c_int,
    b: *const f32,
    ldb: ::core::ffi::c_int,
    beta: *const f32,
    c: *mut f32,
    ldc: ::core::ffi::c_int,
) -> cublasStatus_t {
    unsafe {
    #[cfg(windows)]
    if crate::graph_hook::capture_active() {
        crate::graph_hook::record_sgemm(
            handle.rocm_handle.0 as usize,
            transa.0 as i32,
            transb.0 as i32,
            m,
            n,
            k,
            alpha as *const ::core::ffi::c_void,
            a as *const ::core::ffi::c_void,
            lda,
            b as *const ::core::ffi::c_void,
            ldb,
            beta as *const ::core::ffi::c_void,
            c as *mut ::core::ffi::c_void,
            ldc,
        );
    }
        rocblas()?.rocblas_sgemm(
            handle.rocm_handle,
            transa,
            transb,
            m,
            n,
            k,
            alpha,
            a,
            lda,
            b,
            ldb,
            beta,
            c,
            ldc,
        )
    }.map_err(|e| { blas_debug(&format!("strsm/dtrsm rocblas error: {:?}", e)); e })?;
    Ok(())
}

pub(crate) fn destroy_v2(handle: cublasHandle_t) -> cublasStatus_t {
    zluda_common::drop_checked::<Handle>(handle)
}

pub(crate) unsafe fn set_pointer_mode_v2(
    handle: &Handle,
    mode: rocblas_pointer_mode,
) -> rocblas_status {
    rocblas()?.rocblas_set_pointer_mode(handle.rocm_handle, mode)
}

pub(crate) unsafe fn set_stream_v2(handle: &Handle, stream: hipStream_t) -> rocblas_status {
    rocblas()?.rocblas_set_stream(handle.rocm_handle, stream)
}

pub(crate) unsafe fn set_workspace_v2(
    handle: &Handle,
    workspace: *mut ::core::ffi::c_void,
    size: usize,
) -> rocblas_status {
    rocblas()?.rocblas_set_workspace(handle.rocm_handle, workspace, size)
}

pub(crate) unsafe fn get_math_mode(handle: &Handle, mode: &mut cublasMath_t) -> rocblas_status {
    let mut roc_mode = mem::zeroed();
    rocblas()?.rocblas_get_math_mode(handle.rocm_handle, &mut roc_mode)?;
    *mode = zluda_common::FromCuda::from_cuda(&roc_mode)?;
    Ok(())
}

/// Р СџРЎР‚Р С•Р В±РЎС“Р ВµРЎвЂљ РЎС“Р Р†Р ВµРЎРѓРЎвЂљР С‘ matvec (M == 1) Р Р† РЎРѓР С•Р В±РЎРѓРЎвЂљР Р†Р ВµР Р…Р Р…Р С•Р Вµ РЎРЏР Т‘РЎР‚Р С•.
///
/// Р СџР С•Р Т‘Р Т‘Р ВµРЎР‚Р В¶Р С‘Р Р†Р В°РЎР‹РЎвЂљРЎРѓРЎРЏ Р С•Р В±Р В° РЎР‚Р В°РЎРѓР С”Р В»Р В°Р Т‘Р В°, Р Р† Р С”Р С•РЎвЂљР С•РЎР‚РЎвЂ№РЎвЂ¦ PyTorch Р С—РЎР‚Р С‘РЎРѓРЎвЂ№Р В»Р В°Р ВµРЎвЂљ matvec:
/// `C(1 x n) = x(1 x k) * w(k x n)` (`torch.mv`) Р С‘ `C(m x 1) = w(m x k) * x(k x 1)`
/// (`F.linear`/`addmm` Р С—РЎР‚Р С‘ M == 1).
///
/// `None` РІР‚вЂќ РЎРѓР В»РЎС“РЎвЂЎР В°Р в„– Р Р…Р Вµ Р Р…Р В°РЎв‚¬ (Р С‘Р В»Р С‘ РЎРЏР Т‘РЎР‚Р С• Р Р…Р Вµ Р В·Р В°Р С—РЎС“РЎРѓРЎвЂљР С‘Р В»Р С•РЎРѓРЎРЉ), Р Р†РЎвЂ№Р В·РЎвЂ№Р Р†Р В°РЎР‹РЎвЂ°Р В°РЎРЏ РЎРѓРЎвЂљР С•РЎР‚Р С•Р Р…Р В° Р С•Р В±РЎРЏР В·Р В°Р Р…Р В°
/// Р С—Р С•Р в„–РЎвЂљР С‘ Р Р† rocBLAS. `Some(status)` РІР‚вЂќ РЎР‚Р ВµР В·РЎС“Р В»РЎРЉРЎвЂљР В°РЎвЂљ РЎС“Р В¶Р Вµ Р С—Р С•Р В»РЎС“РЎвЂЎР ВµР Р… (РЎРѓР ВµР в„–РЎвЂЎР В°РЎРѓ Р Р†РЎРѓР ВµР С–Р Т‘Р В° `Ok(())`).
#[allow(clippy::too_many_arguments)]
unsafe fn try_gemv_m1(
    handle: &Handle,
    transa: rocblas_operation,
    transb: rocblas_operation,
    m: ::core::ffi::c_int,
    n: ::core::ffi::c_int,
    k: ::core::ffi::c_int,
    alpha: *const ::core::ffi::c_void,
    a: *const ::core::ffi::c_void,
    a_type: rocblas_datatype,
    lda: ::core::ffi::c_int,
    b: *const ::core::ffi::c_void,
    b_type: rocblas_datatype,
    ldb: ::core::ffi::c_int,
    beta: *const ::core::ffi::c_void,
    c: *mut ::core::ffi::c_void,
    c_type: rocblas_datatype,
    ldc: ::core::ffi::c_int,
    compute_type: rocblas_datatype,
) -> Option<rocblas_status> {
    if gemv::trace() && (m == 1 || n == 1) {
        eprintln!(
            "zluda: gemv probe: m={m} n={n} k={k} transa={transa:?} transb={transb:?} \
             lda={lda} ldb={ldb} ldc={ldc} a={a_type:?} b={b_type:?} c={c_type:?} \
             compute={compute_type:?} alpha_null={} beta_null={}",
            alpha.is_null(),
            beta.is_null()
        );
    }
    if !gemv::enabled() {
        return None;
    }
    if alpha.is_null() || a.is_null() || b.is_null() || c.is_null() {
        return None;
    }
    let dtype = gemv::dtype_from_rocblas(a_type)?;
    if b_type != a_type || c_type != a_type {
        return None;
    }
    // COMPUTE_16F/64F Р С•РЎвЂљРЎРѓР ВµР С”Р В°Р ВµР С: РЎС“ Р Р…Р С‘РЎвЂ¦ Р Т‘РЎР‚РЎС“Р С–Р С•Р в„– РЎвЂљР С‘Р С— alpha/beta.
    if compute_type != rocblas_datatype::rocblas_datatype_f32_r || k <= 0 {
        return None;
    }
    let vector_width = dtype.vector_width();
    if k % vector_width != 0 {
        return None;
    }

    // Р вЂќР Р†Р В° РЎвЂћР В°Р С”РЎвЂљР С‘РЎвЂЎР ВµРЎРѓР С”Р С‘РЎвЂ¦ РЎР‚Р В°РЎРѓР С”Р В»Р В°Р Т‘Р В°, Р С”Р С•РЎвЂљР С•РЎР‚РЎвЂ№Р Вµ PyTorch Р С—РЎР‚Р С‘РЎРѓРЎвЂ№Р В»Р В°Р ВµРЎвЂљ Р Р† cublasGemmEx; Р С•Р В±Р В°
    // РЎРѓР Р†Р С•Р Т‘РЎРЏРЎвЂљРЎРѓРЎРЏ Р С” Р С•Р Т‘Р Р…Р С•Р СРЎС“ РЎРЏР Т‘РЎР‚РЎС“ y[j] = alpha * dot(w[j, 0..k], x) + beta * y[j]:
    //
    //   mv (torch.mv): C(1 x n) = A(1 x k) * B(k x n), transa = transb = N,
    //      A = x (lda == 1, Р Р…Р ВµР С—РЎР‚Р ВµРЎР‚РЎвЂ№Р Р†Р Р…РЎвЂ№Р в„– Р Р†Р ВµР С”РЎвЂљР С•РЎР‚), B = w (РЎРѓРЎвЂљРЎР‚Р С•Р С”Р В° j = b[j*ldb..]),
    //      y[j] = c[j*ldc]           -> w = b, x = a, ldw = ldb, inc_y = ldc
    //   addmm (F.linear Р С—РЎР‚Р С‘ M == 1): C(m x 1) = A(m x k) * B(k x 1),
    //      transa = T (A = w, РЎРѓРЎвЂљРЎР‚Р С•Р С”Р В° j = a[j*lda..]), transb = N (B = x),
    //      C РІР‚вЂќ Р С•Р Т‘Р С‘Р Р… РЎРѓРЎвЂљР С•Р В»Р В±Р ВµРЎвЂ , РЎРЊР В»Р ВµР СР ВµР Р…РЎвЂљРЎвЂ№ c[j] -> w = a, x = b, ldw = lda, inc_y = 1
    //
    // Р СџРЎР‚Р С•Р Р†Р ВµРЎР‚Р С”Р В° lda == 1 (Р В° Р Р…Р Вµ lda == k): Р С—РЎР‚Р С‘ m == 1 Р С‘ transa == N РЎРЊР В»Р ВµР СР ВµР Р…РЎвЂљ
    // A(0, j) Р В»Р ВµР В¶Р С‘РЎвЂљ Р С—Р С• Р В°Р Т‘РЎР‚Р ВµРЎРѓРЎС“ j * lda, РЎвЂљ.Р Вµ. Р Р…Р ВµР С—РЎР‚Р ВµРЎР‚РЎвЂ№Р Р†Р Р…РЎвЂ№Р в„– x РЎвЂљРЎР‚Р ВµР В±РЎС“Р ВµРЎвЂљ РЎР‚Р С•Р Р†Р Р…Р С• lda == 1.
    let (layout, w, x, y, n_out, ldw, inc_y) = if m == 1
        && transa == rocblas_operation::rocblas_operation_none
        && transb == rocblas_operation::rocblas_operation_none
        && lda == 1
        && n > 1
        && ldb >= k
        && ldc >= 1
    {
        ("mv", b, a, c, n, ldb, ldc)
    } else if n == 1
        && transa == rocblas_operation::rocblas_operation_transpose
        && transb == rocblas_operation::rocblas_operation_none
        && lda >= k
        && m > 0
        && ldb >= k
        && ldc >= m
    {
        ("addmm", a, b, c, m, lda, 1)
    } else {
        return None;
    };
    // Р РЋРЎвЂљРЎР‚Р С•Р С”Р С‘ w Р Р…Р ВµР С—РЎР‚Р ВµРЎР‚РЎвЂ№Р Р†Р Р…РЎвЂ№ Р С‘ Р Р…Р В°РЎвЂЎР С‘Р Р…Р В°РЎР‹РЎвЂљРЎРѓРЎРЏ РЎРѓ 16-Р В±Р В°Р в„–РЎвЂљР С•Р Р†Р С•Р в„– Р С–РЎР‚Р В°Р Р…Р С‘РЎвЂ РЎвЂ№.
    if ldw % vector_width != 0 {
        return None;
    }
    if (w as usize) % 16 != 0 || (x as usize) % 16 != 0 {
        return None;
    }

    let rocblas = rocblas().ok()?;

    // pointer mode Р В¶Р С‘Р Р†РЎвЂРЎвЂљ Р Р† rocBLAS-РЎвЂ¦РЎРЊР Р…Р Т‘Р В»Р Вµ (Р ВµР С–Р С• Р Р†РЎвЂ№РЎРѓРЎвЂљР В°Р Р†Р В»РЎРЏР ВµРЎвЂљ cublasSetPointerMode_v2).
    let mut pointer_mode = rocblas_pointer_mode::rocblas_pointer_mode_host;
    if rocblas
        .rocblas_get_pointer_mode(handle.rocm_handle, &mut pointer_mode)
        .is_err()
        || pointer_mode != rocblas_pointer_mode::rocblas_pointer_mode_host
    {
        return None;
    }

    // Р СћР С•РЎвЂљ Р В¶Р Вµ stream, РЎвЂЎРЎвЂљР С• Р С‘РЎРѓР С—Р С•Р В»РЎРЉР В·Р С•Р Р†Р В°Р В» Р В±РЎвЂ№ rocBLAS.
    let mut stream = hipStream_t(ptr::null_mut());
    if rocblas
        .rocblas_get_stream(handle.rocm_handle, &mut stream)
        .is_err()
    {
        return None;
    }

    // Р вЂќР В»РЎРЏ COMPUTE_32F alpha/beta РІР‚вЂќ РЎРЊРЎвЂљР С• float (Р Р…Р Вµ Р В·Р В°Р Р†Р С‘РЎРѓР С‘РЎвЂљ Р С•РЎвЂљ РЎвЂљР С‘Р С—Р В° A/B).
    let alpha = *(alpha as *const f32);
    let beta = if beta.is_null() {
        0.0
    } else {
        *(beta as *const f32)
    };

    if gemv::trace() {
        eprintln!(
            "zluda: gemv m1 -> hip kernel ({layout}): n={n_out} k={k} ldw={ldw} \
             inc_y={inc_y} alpha={alpha} beta={beta} stream={:?} {dtype:?}",
            stream.0
        );
    }

    if gemv::launch(stream, dtype, w, x, y, n_out, k, ldw, inc_y, alpha, beta).is_err() {
        return None;
    }
    // ZLUDA's graph recorder cannot see this HIP kernel either, so record the
    // equivalent library call for the replay plan.
    #[cfg(windows)]
    if crate::graph_hook::capture_active() {
        crate::graph_hook::record_gemv_m1(
            a_type.0 as i32,
            w,
            x,
            y,
            n_out,
            k,
            ldw,
            inc_y,
            alpha,
            beta,
        );
    }
    Some(Ok(()))
}

pub(crate) unsafe fn gemm_ex(
    handle: &Handle,
    transa: rocblas_operation,
    transb: rocblas_operation,
    m: ::core::ffi::c_int,
    n: ::core::ffi::c_int,
    k: ::core::ffi::c_int,
    alpha: *const ::core::ffi::c_void,
    a: *const ::core::ffi::c_void,
    a_type: rocblas_datatype,
    lda: ::core::ffi::c_int,
    b: *const ::core::ffi::c_void,
    b_type: rocblas_datatype,
    ldb: ::core::ffi::c_int,
    beta: *const ::core::ffi::c_void,
    c: *mut ::core::ffi::c_void,
    c_type: rocblas_datatype,
    ldc: ::core::ffi::c_int,
    compute_type: rocblas_datatype,
    algo: rocblas_gemm_algo,
) -> rocblas_status {
    if let Some(status) = try_gemv_m1(
        handle, transa, transb, m, n, k, alpha, a, a_type, lda, b, b_type, ldb, beta, c, c_type,
        ldc, compute_type,
    ) {
        return status;
    }
    // The rocBLAS kernels launched below are invisible to ZLUDA's capture
    // recorder, which only sees launches made through the CUDA driver API.
    // While a graph capture is active, record this GEMM so the graph replay can
    // re-issue it. See zluda/src/impl/graph.rs.
    #[cfg(windows)]
    if crate::graph_hook::capture_active() {
        crate::graph_hook::record_gemm_ex(
            handle.rocm_handle.0 as usize,
            transa.0 as i32,
            transb.0 as i32,
            m,
            n,
            k,
            alpha,
            a,
            a_type.0 as i32,
            lda,
            b,
            b_type.0 as i32,
            ldb,
            beta,
            c,
            c_type.0 as i32,
            ldc,
            compute_type.0 as i32,
            algo.0 as i32,
        );
    }
    rocblas()?.rocblas_gemm_ex(
        handle.rocm_handle,
        transa,
        transb,
        m,
        n,
        k,
        alpha,
        a,
        a_type,
        lda,
        b,
        b_type,
        ldb,
        beta,
        c,
        c_type,
        ldc,
        c,
        c_type,
        ldc,
        compute_type,
        algo,
        0,
        0,
    )
}

pub(crate) unsafe fn hgemm(
    handle: &Handle,
    transa: rocblas_operation,
    transb: rocblas_operation,
    m: ::core::ffi::c_int,
    n: ::core::ffi::c_int,
    k: ::core::ffi::c_int,
    alpha: *const cuda_types::cublas::__half,
    a: *const cuda_types::cublas::__half,
    lda: ::core::ffi::c_int,
    b: *const cuda_types::cublas::__half,
    ldb: ::core::ffi::c_int,
    beta: *const cuda_types::cublas::__half,
    c: *mut cuda_types::cublas::__half,
    ldc: ::core::ffi::c_int,
) -> rocblas_status {
    #[cfg(windows)]
    if crate::graph_hook::capture_active() {
        crate::graph_hook::record_hgemm(
            handle.rocm_handle.0 as usize,
            transa.0 as i32,
            transb.0 as i32,
            m,
            n,
            k,
            alpha as *const ::core::ffi::c_void,
            a as *const ::core::ffi::c_void,
            lda,
            b as *const ::core::ffi::c_void,
            ldb,
            beta as *const ::core::ffi::c_void,
            c as *mut ::core::ffi::c_void,
            ldc,
        );
    }
    rocblas()?.rocblas_hgemm(
        handle.rocm_handle,
        transa,
        transb,
        m,
        n,
        k,
        alpha.cast(),
        a.cast(),
        lda,
        b.cast(),
        ldb,
        beta.cast(),
        c.cast(),
        ldc,
    )
}

pub(crate) unsafe fn gemm_batched_ex(
    handle: &Handle,
    transa: rocblas_operation,
    transb: rocblas_operation,
    m: ::core::ffi::c_int,
    n: ::core::ffi::c_int,
    k: ::core::ffi::c_int,
    alpha: *const ::core::ffi::c_void,
    a_array: *const *const ::core::ffi::c_void,
    a_type: rocblas_datatype,
    lda: ::core::ffi::c_int,
    b_array: *const *const ::core::ffi::c_void,
    b_type: rocblas_datatype,
    ldb: ::core::ffi::c_int,
    beta: *const ::core::ffi::c_void,
    c_array: *const *mut ::core::ffi::c_void,
    c_type: rocblas_datatype,
    ldc: ::core::ffi::c_int,
    batch_count: ::core::ffi::c_int,
    compute_type: rocblas_datatype,
    algo: rocblas_gemm_algo,
) -> rocblas_status {
    // Same as the strided variant: batch_count == 1 is a plain matvec.
    if batch_count == 1 && !a_array.is_null() && !b_array.is_null() && !c_array.is_null() {
        if let Some(status) = try_gemv_m1(
            handle, transa, transb, m, n, k, alpha, *a_array, a_type, lda, *b_array, b_type, ldb,
            beta, *c_array, c_type, ldc, compute_type,
        ) {
            return status;
        }
    }
    #[cfg(windows)]
    if crate::graph_hook::capture_active() {
        crate::graph_hook::record_gemm_batched_ex(
            handle.rocm_handle.0 as usize,
            transa.0 as i32,
            transb.0 as i32,
            m,
            n,
            k,
            alpha,
            a_array,
            a_type.0 as i32,
            lda,
            b_array,
            b_type.0 as i32,
            ldb,
            beta,
            c_array,
            c_type.0 as i32,
            ldc,
            batch_count,
            compute_type.0 as i32,
            algo.0 as i32,
        );
    }    rocblas()?.rocblas_gemm_batched_ex(
        handle.rocm_handle,
        transa,
        transb,
        m,
        n,
        k,
        alpha,
        a_array.cast(),
        a_type,
        lda,
        b_array.cast(),
        b_type,
        ldb,
        beta,
        c_array.cast(),
        c_type,
        ldc,
        c_array.cast_mut().cast(),
        c_type,
        ldc,
        batch_count,
        compute_type,
        algo,
        -1,
        0,
    )
}

pub(crate) unsafe fn gemm_strided_batched_ex(
    handle: &Handle,
    transa: rocblas_operation,
    transb: rocblas_operation,
    m: ::core::ffi::c_int,
    n: ::core::ffi::c_int,
    k: ::core::ffi::c_int,
    alpha: *const ::core::ffi::c_void,
    a: *const ::core::ffi::c_void,
    a_type: rocblas_datatype,
    lda: ::core::ffi::c_int,
    stride_a: ::core::ffi::c_longlong,
    b: *const ::core::ffi::c_void,
    b_type: rocblas_datatype,
    ldb: ::core::ffi::c_int,
    stride_b: ::core::ffi::c_longlong,
    beta: *const ::core::ffi::c_void,
    c: *mut ::core::ffi::c_void,
    c_type: rocblas_datatype,
    ldc: ::core::ffi::c_int,
    stride_c: ::core::ffi::c_longlong,
    batch_count: ::core::ffi::c_int,
    compute_type: rocblas_datatype,
    algo: rocblas_gemm_algo,
) -> rocblas_status {
    // PyTorch's 3-D matmul/linear (batch=1, e.g. decode token x) lands in the
    // strided-batched entry point; for batch_count == 1 it is exactly the same
    // matvec we intercept in gemm_ex.
    if batch_count == 1 {
        if let Some(status) = try_gemv_m1(
            handle, transa, transb, m, n, k, alpha, a, a_type, lda, b, b_type, ldb, beta, c,
            c_type, ldc, compute_type,
        ) {
            return status;
        }
    }
    #[cfg(windows)]
    if crate::graph_hook::capture_active() {
        crate::graph_hook::record_gemm_strided_batched_ex(
            handle.rocm_handle.0 as usize,
            transa.0 as i32,
            transb.0 as i32,
            m,
            n,
            k,
            alpha,
            a,
            a_type.0 as i32,
            lda,
            stride_a,
            b,
            b_type.0 as i32,
            ldb,
            stride_b,
            beta,
            c,
            c_type.0 as i32,
            ldc,
            stride_c,
            batch_count,
            compute_type.0 as i32,
            algo.0 as i32,
        );
    }    rocblas()?.rocblas_gemm_strided_batched_ex(
        handle.rocm_handle,
        transa,
        transb,
        m,
        n,
        k,
        alpha,
        a,
        a_type,
        lda,
        stride_a,
        b,
        b_type,
        ldb,
        stride_b,
        beta,
        c,
        c_type,
        ldc,
        stride_c,
        c,
        c_type,
        ldc,
        stride_c,
        batch_count,
        compute_type,
        algo,
        -1,
        0,
    )
}

pub(crate) unsafe fn set_vector(
    n: ::core::ffi::c_int,
    elem_size: ::core::ffi::c_int,
    x: *const ::core::ffi::c_void,
    incx: ::core::ffi::c_int,
    device_ptr: *mut ::core::ffi::c_void,
    incy: ::core::ffi::c_int,
) -> rocblas_status {
    rocblas()?.rocblas_set_vector(n, elem_size, x, incx, device_ptr, incy)
}

pub(crate) unsafe fn get_vector(
    n: ::core::ffi::c_int,
    elem_size: ::core::ffi::c_int,
    x: *const ::core::ffi::c_void,
    incx: ::core::ffi::c_int,
    y: *mut ::core::ffi::c_void,
    incy: ::core::ffi::c_int,
) -> rocblas_status {
    rocblas()?.rocblas_get_vector(n, elem_size, x, incx, y, incy)
}

#[cfg(test)]
mod tests {
    use crate::tests::CublasApi;
    use crate::tests::CublasLtApi;
    use cuda_macros::test_cuda;

    #[test_cuda]
    fn create_destroy(api: impl CublasApi) {
        let mut handle = unsafe { std::mem::zeroed() };
        api.cublasCreate_v2(&mut handle);
        api.cublasDestroy_v2(handle);
    }

    #[test_cuda]
    fn can_pass_into_blaslt(api: impl CublasApi) {
        use cuda_types::cublas::cublasComputeType_t;
        use cuda_types::cuda::cudaDataType_t;

        let mut handle = unsafe { std::mem::zeroed() };
        api.cublasCreate_v2(&mut handle);

        let mut pref = unsafe { std::mem::zeroed() };
        api.blaslt().cublasLtMatmulPreferenceCreate(&mut pref);

        let mut matmul_desc = unsafe { std::mem::zeroed() };
        api.blaslt().cublasLtMatmulDescCreate(
            &mut matmul_desc,
            cublasComputeType_t::CUBLAS_COMPUTE_32F,
            cudaDataType_t::CUDA_R_32F,
        );

        let m: u64 = 64;
        let n: u64 = 64;
        let k: u64 = 64;

        let mut a_desc = unsafe { std::mem::zeroed() };
        api.blaslt().cublasLtMatrixLayoutCreate(
            &mut a_desc,
            cudaDataType_t::CUDA_R_32F,
            m,
            k,
            m as i64,
        );

        let mut b_desc = unsafe { std::mem::zeroed() };
        api.blaslt().cublasLtMatrixLayoutCreate(
            &mut b_desc,
            cudaDataType_t::CUDA_R_32F,
            k,
            n,
            k as i64,
        );

        let mut c_desc = unsafe { std::mem::zeroed() };
        api.blaslt().cublasLtMatrixLayoutCreate(
            &mut c_desc,
            cudaDataType_t::CUDA_R_32F,
            m,
            n,
            m as i64,
        );

        let mut d_desc = unsafe { std::mem::zeroed() };
        api.blaslt().cublasLtMatrixLayoutCreate(
            &mut d_desc,
            cudaDataType_t::CUDA_R_32F,
            m,
            n,
            m as i64,
        );

        let mut heuristic_result = unsafe { std::mem::zeroed() };
        let mut return_algo_count: i32 = 0;
        api.blaslt().cublasLtMatmulAlgoGetHeuristic(
            unsafe { std::mem::transmute(handle) },
            matmul_desc,
            a_desc,
            b_desc,
            c_desc,
            d_desc,
            pref,
            1,
            &mut heuristic_result,
            &mut return_algo_count,
        );

        api.blaslt().cublasLtMatrixLayoutDestroy(d_desc);
        api.blaslt().cublasLtMatrixLayoutDestroy(c_desc);
        api.blaslt().cublasLtMatrixLayoutDestroy(b_desc);
        api.blaslt().cublasLtMatrixLayoutDestroy(a_desc);
        api.blaslt().cublasLtMatmulDescDestroy(matmul_desc);
        api.blaslt().cublasLtMatmulPreferenceDestroy(pref);
        api.cublasDestroy_v2(handle);
    }

    #[test_cuda]
    fn lt_destroy_blas_handle(api: impl CublasApi) {
        let mut handle = unsafe { std::mem::zeroed() };
        api.cublasCreate_v2(&mut handle);
        api.blaslt()
            .cublasLtDestroy(unsafe { std::mem::transmute(handle) });
        let mut math_mode = unsafe { std::mem::zeroed() };
        api.cublasGetMathMode(handle, &mut math_mode);
        api.cublasDestroy_v2(handle);
    }
}

// --- GEMV (level-2 BLAS) ---------------------------------------------------
// zluda_blas previously only implemented GEMM, so cublasSgemv/Dgemv fell to the
// unimplemented stub (CUBLAS_STATUS_NOT_SUPPORTED). Map them to rocBLAS.

pub(crate) fn sgemv_v2(
    handle: &Handle,
    trans: rocblas_operation,
    m: ::core::ffi::c_int,
    n: ::core::ffi::c_int,
    alpha: *const f32,
    a: *const f32,
    lda: ::core::ffi::c_int,
    x: *const f32,
    incx: ::core::ffi::c_int,
    beta: *const f32,
    y: *mut f32,
    incy: ::core::ffi::c_int,
) -> cublasStatus_t {
    unsafe {
        rocblas()?.rocblas_sgemv(handle.rocm_handle, trans, m, n, alpha, a, lda, x, incx, beta, y, incy)
    }.map_err(|e| { blas_debug(&format!("strsm/dtrsm rocblas error: {:?}", e)); e })?;
    Ok(())
}

pub(crate) fn sgemv(
    handle: &Handle,
    trans: rocblas_operation,
    m: ::core::ffi::c_int,
    n: ::core::ffi::c_int,
    alpha: *const f32,
    a: *const f32,
    lda: ::core::ffi::c_int,
    x: *const f32,
    incx: ::core::ffi::c_int,
    beta: *const f32,
    y: *mut f32,
    incy: ::core::ffi::c_int,
) -> cublasStatus_t {
    sgemv_v2(handle, trans, m, n, alpha, a, lda, x, incx, beta, y, incy)
}

pub(crate) fn sgemv_v2_64(
    handle: &Handle,
    trans: rocblas_operation,
    m: i64,
    n: i64,
    alpha: *const f32,
    a: *const f32,
    lda: i64,
    x: *const f32,
    incx: i64,
    beta: *const f32,
    y: *mut f32,
    incy: i64,
) -> cublasStatus_t {
    unsafe {
        rocblas()?.rocblas_sgemv_64(handle.rocm_handle, trans, m, n, alpha, a, lda, x, incx, beta, y, incy)
    }.map_err(|e| { blas_debug(&format!("strsm/dtrsm rocblas error: {:?}", e)); e })?;
    Ok(())
}


fn cublas_side_to_rocblas(v: ::core::ffi::c_uint) -> rocblas_sys::rocblas_side {
    if v == 0 {
        rocblas_sys::rocblas_side_::rocblas_side_left
    } else {
        rocblas_sys::rocblas_side_::rocblas_side_right
    }
}

fn cublas_fill_to_rocblas(v: ::core::ffi::c_uint) -> rocblas_sys::rocblas_fill {
    if v == 0 {
        rocblas_sys::rocblas_fill_::rocblas_fill_lower
    } else {
        rocblas_sys::rocblas_fill_::rocblas_fill_upper
    }
}

fn cublas_diag_to_rocblas(v: ::core::ffi::c_uint) -> rocblas_sys::rocblas_diagonal {
    if v == 0 {
        rocblas_sys::rocblas_diagonal_::rocblas_diagonal_non_unit
    } else {
        rocblas_sys::rocblas_diagonal_::rocblas_diagonal_unit
    }
}

fn cublas_op_to_rocblas(v: ::core::ffi::c_uint) -> rocblas_sys::rocblas_operation {
    match v {
        1 => rocblas_sys::rocblas_operation_::rocblas_operation_transpose,
        2 => rocblas_sys::rocblas_operation_::rocblas_operation_conjugate_transpose,
        _ => rocblas_sys::rocblas_operation_::rocblas_operation_none,
    }
}

pub(crate) unsafe fn strsm_raw(
    handle: &Handle,
    side: ::core::ffi::c_uint,
    uplo: ::core::ffi::c_uint,
    trans: ::core::ffi::c_uint,
    diag: ::core::ffi::c_uint,
    m: ::core::ffi::c_int,
    n: ::core::ffi::c_int,
    alpha: *const f32,
    a: *const f32,
    lda: ::core::ffi::c_int,
    b: *mut f32,
    ldb: ::core::ffi::c_int,
) -> cublasStatus_t {
    blas_debug(&format!(
        "strsm_raw ENTER: side={} uplo={} trans={} diag={} m={} n={} alpha={:p} A={:p} lda={} B={:p} ldb={}",
        side, uplo, trans, diag, m, n, alpha, a, lda, b, ldb
    ));
    unsafe {
        rocblas()?.rocblas_strsm(
            handle.rocm_handle,
            cublas_side_to_rocblas(side),
            cublas_fill_to_rocblas(uplo),
            cublas_op_to_rocblas(trans),
            cublas_diag_to_rocblas(diag),
            m,
            n,
            alpha,
            a,
            lda,
            b,
            ldb,
        )
    }.map_err(|e| { blas_debug(&format!("strsm/dtrsm rocblas error: {:?}", e)); e })?;
    Ok(())
}

pub(crate) unsafe fn dtrsm_raw(
    handle: &Handle,
    side: ::core::ffi::c_uint,
    uplo: ::core::ffi::c_uint,
    trans: ::core::ffi::c_uint,
    diag: ::core::ffi::c_uint,
    m: ::core::ffi::c_int,
    n: ::core::ffi::c_int,
    alpha: *const f64,
    a: *const f64,
    lda: ::core::ffi::c_int,
    b: *mut f64,
    ldb: ::core::ffi::c_int,
) -> cublasStatus_t {
    unsafe {
        rocblas()?.rocblas_dtrsm(
            handle.rocm_handle,
            cublas_side_to_rocblas(side),
            cublas_fill_to_rocblas(uplo),
            cublas_op_to_rocblas(trans),
            cublas_diag_to_rocblas(diag),
            m,
            n,
            alpha,
            a,
            lda,
            b,
            ldb,
        )
    }.map_err(|e| { blas_debug(&format!("strsm/dtrsm rocblas error: {:?}", e)); e })?;
    Ok(())
}

unsafe fn solver_stream(handle: &Handle) -> Option<hip_runtime_sys::hipStream_t> {
    let api = rocblas().ok()?;
    let mut stream = hip_runtime_sys::hipStream_t(core::ptr::null_mut());
    unsafe { api.rocblas_get_stream(handle.rocm_handle, &mut stream) }.ok()?;
    Some(stream)
}

pub(crate) unsafe fn sgetrs_batched_raw(
    handle: &Handle,
    trans: ::core::ffi::c_uint,
    n: ::core::ffi::c_int,
    nrhs: ::core::ffi::c_int,
    a_array: *const *const f32,
    lda: ::core::ffi::c_int,
    dev_ipiv: *const ::core::ffi::c_int,
    b_array: *const *mut f32,
    ldb: ::core::ffi::c_int,
    info: *mut ::core::ffi::c_int,
    batch: ::core::ffi::c_int,
) -> cublasStatus_t {
    getrs_batched_impl_f32(handle, trans, n, nrhs, a_array, lda, dev_ipiv,
                           b_array, ldb, info, batch)
}

pub(crate) unsafe fn dgetrs_batched_raw(
    handle: &Handle,
    trans: ::core::ffi::c_uint,
    n: ::core::ffi::c_int,
    nrhs: ::core::ffi::c_int,
    a_array: *const *const f64,
    lda: ::core::ffi::c_int,
    dev_ipiv: *const ::core::ffi::c_int,
    b_array: *const *mut f64,
    ldb: ::core::ffi::c_int,
    info: *mut ::core::ffi::c_int,
    batch: ::core::ffi::c_int,
) -> cublasStatus_t {
    getrs_batched_impl_f64(handle, trans, n, nrhs, a_array, lda, dev_ipiv,
                           b_array, ldb, info, batch)
}

unsafe fn getrs_batched_impl_f32(
    handle: &Handle,
    trans: ::core::ffi::c_uint,
    n: ::core::ffi::c_int,
    nrhs: ::core::ffi::c_int,
    a_array: *const *const f32,
    lda: ::core::ffi::c_int,
    dev_ipiv: *const ::core::ffi::c_int,
    b_array: *const *mut f32,
    ldb: ::core::ffi::c_int,
    info: *mut ::core::ffi::c_int,
    batch: ::core::ffi::c_int,
) -> cublasStatus_t {
    if batch <= 0 {
        return Ok(());
    }
    let stream = match solver_stream(handle) {
        Some(s) => s,
        None => { blas_debug("getrs_batched: stream unavailable"); return Err(cuda_types::cublas::cublasError_t::NOT_SUPPORTED); },
    };
    let mut sh: *mut core::ffi::c_void = core::ptr::null_mut();
    if cusolver64_11::cusolverDnCreate(&mut sh) != 0 {
        return Err(cuda_types::cublas::cublasError_t::NOT_SUPPORTED);
    }
    cusolver64_11::cusolverDnSetStream(sh, stream);
    let count = batch as usize;
    { blas_debug(&format!("getrs_batched_f32: n={} nrhs={} batch={} trans={} lda={} ldb={} ipiv={:p} info={:p}",
                          n, nrhs, batch, trans, lda, ldb, dev_ipiv, info)); }
    let mut a_ptrs: Vec<*const f32> = vec![core::ptr::null(); count];
    let mut b_ptrs: Vec<*mut f32> = vec![core::ptr::null_mut(); count];
    let bytes = count * core::mem::size_of::<usize>();
    let copied = hip_runtime_sys::hipMemcpy(
        a_ptrs.as_mut_ptr().cast(),
        a_array.cast(),
        bytes,
        hip_runtime_sys::hipMemcpyKind::hipMemcpyDeviceToHost,
    )
    .is_ok()
        && hip_runtime_sys::hipMemcpy(
            b_ptrs.as_mut_ptr().cast(),
            b_array.cast(),
            bytes,
            hip_runtime_sys::hipMemcpyKind::hipMemcpyDeviceToHost,
        )
        .is_ok();
    // cublas batched getrs expects a DEVICE info array; torch sometimes passes a
    // host pointer here. Use a temporary device buffer and copy back best-effort.
    let mut temp_info: *mut ::core::ffi::c_int = core::ptr::null_mut();
    let mut temp_ok = true;
    if hip_runtime_sys::hipMalloc(
        (&mut temp_info as *mut *mut ::core::ffi::c_int).cast(),
        count * core::mem::size_of::<::core::ffi::c_int>(),
    )
    .is_err()
    {
        temp_ok = false;
    }
    let mut status = Ok(());
    if copied && temp_ok {
        for i in 0..count {
            { blas_debug(&format!("  batch {} A={:p} B={:p}", i, a_ptrs[i], b_ptrs[i])); }
            let ipiv = if dev_ipiv.is_null() {
                core::ptr::null()
            } else {
                dev_ipiv.add(i * n as usize)
            };
            let rc = cusolver64_11::cusolverDnSgetrs(
                sh, trans as i32, n, nrhs, a_ptrs[i], lda, ipiv, b_ptrs[i], ldb,
                temp_info.add(i),
            );
            if rc != 0 {
                { blas_debug(&format!("getrs_batched: solver getrs rc={}", rc)); }
                status = Err(cuda_types::cublas::cublasError_t::NOT_SUPPORTED);
                break;
            }
        }
    } else {
        { blas_debug("getrs_batched: pointer copy failed"); }
        status = Err(cuda_types::cublas::cublasError_t::NOT_SUPPORTED);
    }
    cusolver64_11::cusolverDnDestroy(sh);
    status
}

unsafe fn getrs_batched_impl_f64(
    handle: &Handle,
    trans: ::core::ffi::c_uint,
    n: ::core::ffi::c_int,
    nrhs: ::core::ffi::c_int,
    a_array: *const *const f64,
    lda: ::core::ffi::c_int,
    dev_ipiv: *const ::core::ffi::c_int,
    b_array: *const *mut f64,
    ldb: ::core::ffi::c_int,
    info: *mut ::core::ffi::c_int,
    batch: ::core::ffi::c_int,
) -> cublasStatus_t {
    if batch <= 0 {
        return Ok(());
    }
    let stream = match solver_stream(handle) {
        Some(s) => s,
        None => { blas_debug("getrs_batched: stream unavailable"); return Err(cuda_types::cublas::cublasError_t::NOT_SUPPORTED); },
    };
    let mut sh: *mut core::ffi::c_void = core::ptr::null_mut();
    if cusolver64_11::cusolverDnCreate(&mut sh) != 0 {
        return Err(cuda_types::cublas::cublasError_t::NOT_SUPPORTED);
    }
    cusolver64_11::cusolverDnSetStream(sh, stream);
    let count = batch as usize;
    let mut a_ptrs: Vec<*const f64> = vec![core::ptr::null(); count];
    let mut b_ptrs: Vec<*mut f64> = vec![core::ptr::null_mut(); count];
    let bytes = count * core::mem::size_of::<usize>();
    let copied = hip_runtime_sys::hipMemcpy(
        a_ptrs.as_mut_ptr().cast(),
        a_array.cast(),
        bytes,
        hip_runtime_sys::hipMemcpyKind::hipMemcpyDeviceToHost,
    )
    .is_ok()
        && hip_runtime_sys::hipMemcpy(
            b_ptrs.as_mut_ptr().cast(),
            b_array.cast(),
            bytes,
            hip_runtime_sys::hipMemcpyKind::hipMemcpyDeviceToHost,
        )
        .is_ok();
    let mut status = Ok(());
    if copied {
        for i in 0..count {
            { blas_debug(&format!("  batch {} A={:p} B={:p}", i, a_ptrs[i], b_ptrs[i])); }
            let ipiv = if dev_ipiv.is_null() {
                core::ptr::null()
            } else {
                dev_ipiv.add(i * n as usize)
            };
            let rc = cusolver64_11::cusolverDnDgetrs(
                sh, trans as i32, n, nrhs, a_ptrs[i], lda, ipiv, b_ptrs[i], ldb,
                if info.is_null() { core::ptr::null_mut() } else { info.add(i) },
            );
            if rc != 0 {
                { blas_debug(&format!("getrs_batched: solver getrs rc={}", rc)); }
                status = Err(cuda_types::cublas::cublasError_t::NOT_SUPPORTED);
                break;
            }
        }
    } else {
        { blas_debug("getrs_batched: pointer copy failed"); }
        status = Err(cuda_types::cublas::cublasError_t::NOT_SUPPORTED);
    }
    cusolver64_11::cusolverDnDestroy(sh);
    status
}


pub(crate) unsafe fn sgetrf_batched_raw(
    handle: &Handle,
    n: ::core::ffi::c_int,
    a_array: *const *mut f32,
    lda: ::core::ffi::c_int,
    p: *mut ::core::ffi::c_int,
    info: *mut ::core::ffi::c_int,
    batch: ::core::ffi::c_int,
) -> cublasStatus_t {
    getrf_batched_impl_f32(handle, n, a_array, lda, p, info, batch)
}

pub(crate) unsafe fn dgetrf_batched_raw(
    handle: &Handle,
    n: ::core::ffi::c_int,
    a_array: *const *mut f64,
    lda: ::core::ffi::c_int,
    p: *mut ::core::ffi::c_int,
    info: *mut ::core::ffi::c_int,
    batch: ::core::ffi::c_int,
) -> cublasStatus_t {
    getrf_batched_impl_f64(handle, n, a_array, lda, p, info, batch)
}

unsafe fn getrf_batched_impl_f32(
    handle: &Handle,
    n: ::core::ffi::c_int,
    a_array: *const *mut f32,
    lda: ::core::ffi::c_int,
    p: *mut ::core::ffi::c_int,
    info: *mut ::core::ffi::c_int,
    batch: ::core::ffi::c_int,
) -> cublasStatus_t {
    if batch <= 0 {
        return Ok(());
    }
    let stream = match solver_stream(handle) {
        Some(s) => s,
        None => return Err(cuda_types::cublas::cublasError_t::NOT_SUPPORTED),
    };
    let mut sh: *mut core::ffi::c_void = core::ptr::null_mut();
    if cusolver64_11::cusolverDnCreate(&mut sh) != 0 {
        return Err(cuda_types::cublas::cublasError_t::NOT_SUPPORTED);
    }
    cusolver64_11::cusolverDnSetStream(sh, stream);
    let count = batch as usize;
    let mut a_ptrs: Vec<*mut f32> = vec![core::ptr::null_mut(); count];
    let bytes = count * core::mem::size_of::<usize>();
    let copied = hip_runtime_sys::hipMemcpy(
        a_ptrs.as_mut_ptr().cast(),
        a_array.cast(),
        bytes,
        hip_runtime_sys::hipMemcpyKind::hipMemcpyDeviceToHost,
    )
    .is_ok();
    // per-matrix workspace, info temp
    let mut workspace: *mut f32 = core::ptr::null_mut();
    let mut temp_info: *mut ::core::ffi::c_int = core::ptr::null_mut();
    let mut status = Ok(());
    if copied {
        let mut lwork = 0i32;
        let probe = cusolver64_11::cusolverDnSgetrf_bufferSize(
            sh, n, n, a_ptrs[0], lda, &mut lwork);
        if probe != 0 {
            status = Err(cuda_types::cublas::cublasError_t::NOT_SUPPORTED);
        } else {
            let ws_bytes = ((lwork.max(1)) as usize) * core::mem::size_of::<f32>();
            if hip_runtime_sys::hipMalloc(
                (&mut workspace as *mut *mut f32).cast(), ws_bytes).is_err() {
                status = Err(cuda_types::cublas::cublasError_t::NOT_SUPPORTED);
            } else if hip_runtime_sys::hipMalloc(
                (&mut temp_info as *mut *mut ::core::ffi::c_int).cast(),
                count * core::mem::size_of::<::core::ffi::c_int>()).is_err() {
                status = Err(cuda_types::cublas::cublasError_t::NOT_SUPPORTED);
            } else {
                for i in 0..count {
                    let ipiv = if p.is_null() {
                        core::ptr::null_mut()
                    } else {
                        p.add(i * n as usize)
                    };
                    let rc = cusolver64_11::cusolverDnSgetrf(
                        sh, n, n, a_ptrs[i], lda, workspace, ipiv, temp_info.add(i));
                    if rc != 0 {
                        status = Err(cuda_types::cublas::cublasError_t::NOT_SUPPORTED);
                        break;
                    }
                }
                if !temp_info.is_null() && !info.is_null() {
                    let mut range_base: hip_runtime_sys::hipDeviceptr_t =
                        core::mem::zeroed();
                    let mut range_size: usize = 0;
                    if hip_runtime_sys::hipMemGetAddressRange(
                        &mut range_base, &mut range_size,
                        hip_runtime_sys::hipDeviceptr_t(info.cast())).is_ok() {
                        let _ = hip_runtime_sys::hipMemcpy(
                            info.cast(), temp_info.cast(),
                            count * core::mem::size_of::<::core::ffi::c_int>(),
                            hip_runtime_sys::hipMemcpyKind::hipMemcpyDeviceToDevice);
                    }
                }
            }
        }
    } else {
        status = Err(cuda_types::cublas::cublasError_t::NOT_SUPPORTED);
    }
    if !workspace.is_null() {
        let _ = hip_runtime_sys::hipFree(workspace.cast());
    }
    if !temp_info.is_null() {
        let _ = hip_runtime_sys::hipFree(temp_info.cast());
    }
    cusolver64_11::cusolverDnDestroy(sh);
    status
}

unsafe fn getrf_batched_impl_f64(
    handle: &Handle,
    n: ::core::ffi::c_int,
    a_array: *const *mut f64,
    lda: ::core::ffi::c_int,
    p: *mut ::core::ffi::c_int,
    info: *mut ::core::ffi::c_int,
    batch: ::core::ffi::c_int,
) -> cublasStatus_t {
    if batch <= 0 {
        return Ok(());
    }
    let stream = match solver_stream(handle) {
        Some(s) => s,
        None => return Err(cuda_types::cublas::cublasError_t::NOT_SUPPORTED),
    };
    let mut sh: *mut core::ffi::c_void = core::ptr::null_mut();
    if cusolver64_11::cusolverDnCreate(&mut sh) != 0 {
        return Err(cuda_types::cublas::cublasError_t::NOT_SUPPORTED);
    }
    cusolver64_11::cusolverDnSetStream(sh, stream);
    let count = batch as usize;
    let mut a_ptrs: Vec<*mut f64> = vec![core::ptr::null_mut(); count];
    let bytes = count * core::mem::size_of::<usize>();
    let copied = hip_runtime_sys::hipMemcpy(
        a_ptrs.as_mut_ptr().cast(), a_array.cast(), bytes,
        hip_runtime_sys::hipMemcpyKind::hipMemcpyDeviceToHost).is_ok();
    let mut workspace: *mut f64 = core::ptr::null_mut();
    let mut temp_info: *mut ::core::ffi::c_int = core::ptr::null_mut();
    let mut status = Ok(());
    if copied {
        let mut lwork = 0i32;
        if cusolver64_11::cusolverDnDgetrf_bufferSize(sh, n, n, a_ptrs[0], lda, &mut lwork) != 0 {
            status = Err(cuda_types::cublas::cublasError_t::NOT_SUPPORTED);
        } else {
            let ws_bytes = ((lwork.max(1)) as usize) * core::mem::size_of::<f64>();
            if hip_runtime_sys::hipMalloc((&mut workspace as *mut *mut f64).cast(), ws_bytes).is_err() {
                status = Err(cuda_types::cublas::cublasError_t::NOT_SUPPORTED);
            } else if hip_runtime_sys::hipMalloc(
                (&mut temp_info as *mut *mut ::core::ffi::c_int).cast(),
                count * core::mem::size_of::<::core::ffi::c_int>()).is_err() {
                status = Err(cuda_types::cublas::cublasError_t::NOT_SUPPORTED);
            } else {
                for i in 0..count {
                    let ipiv = if p.is_null() { core::ptr::null_mut() } else { p.add(i * n as usize) };
                    let rc = cusolver64_11::cusolverDnDgetrf(
                        sh, n, n, a_ptrs[i], lda, workspace, ipiv, temp_info.add(i));
                    if rc != 0 {
                        status = Err(cuda_types::cublas::cublasError_t::NOT_SUPPORTED);
                        break;
                    }
                }
                if !temp_info.is_null() && !info.is_null() {
                    let mut range_base: hip_runtime_sys::hipDeviceptr_t = core::mem::zeroed();
                    let mut range_size: usize = 0;
                    if hip_runtime_sys::hipMemGetAddressRange(
                        &mut range_base, &mut range_size,
                        hip_runtime_sys::hipDeviceptr_t(info.cast())).is_ok() {
                        let _ = hip_runtime_sys::hipMemcpy(
                            info.cast(), temp_info.cast(),
                            count * core::mem::size_of::<::core::ffi::c_int>(),
                            hip_runtime_sys::hipMemcpyKind::hipMemcpyDeviceToDevice);
                    }
                }
            }
        }
    } else {
        status = Err(cuda_types::cublas::cublasError_t::NOT_SUPPORTED);
    }
    if !workspace.is_null() { let _ = hip_runtime_sys::hipFree(workspace.cast()); }
    if !temp_info.is_null() { let _ = hip_runtime_sys::hipFree(temp_info.cast()); }
    cusolver64_11::cusolverDnDestroy(sh);
    status
}




