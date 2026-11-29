use cuda_types::cublas::*;
use hip_runtime_sys::hipStream_t;
use libloading::Library;
use rocblas_sys::*;
use std::ffi::OsStr;
use std::{mem, ptr, sync::OnceLock};
use zluda_common::os;
use zluda_common::{constants, from_cuda_object, ZludaObject};

use crate::gemv;

fn rocblas() -> Result<&'static super::RocblasVtable, rocblas_error> {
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
    todo!()
}

pub(crate) fn get_cudart_version() -> usize {
    todo!()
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
    }?;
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
    }?;
    Ok(())
}

pub(crate) fn destroy_v2(handle: cublasHandle_t) -> cublasStatus_t {
    zluda_common::drop_checked::<Handle>(handle)
}

// RDNA1 B2: cublasSgemv_v2 was previously missing entirely, so any application doing
// matrix-vector work (torch.mv, w @ vec, BLAS level-2 users) got CUBLAS_STATUS_NOT_SUPPORTED.
// Forwarding to rocBLAS gives a working level-2 path; a dedicated kernel can replace this
// later if rocBLAS' generic gemv turns out too slow on skinny shapes.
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
        rocblas()?.rocblas_sgemv(
            handle.rocm_handle,
            trans,
            m,
            n,
            alpha,
            a,
            lda,
            x,
            incx,
            beta,
            y,
            incy,
        )
    }?;
    Ok(())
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

/// Пробует увести matvec (M == 1) в собственное ядро.
///
/// Поддерживаются оба расклада, в которых PyTorch присылает matvec:
/// `C(1 x n) = x(1 x k) * w(k x n)` (`torch.mv`) и `C(m x 1) = w(m x k) * x(k x 1)`
/// (`F.linear`/`addmm` при M == 1).
///
/// `None` — случай не наш (или ядро не запустилось), вызывающая сторона обязана
/// пойти в rocBLAS. `Some(status)` — результат уже получен (сейчас всегда `Ok(())`).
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
    // COMPUTE_16F/64F отсекаем: у них другой тип alpha/beta.
    if compute_type != rocblas_datatype::rocblas_datatype_f32_r || k <= 0 {
        return None;
    }
    let vector_width = dtype.vector_width();
    if k % vector_width != 0 {
        return None;
    }

    // Два фактических расклада, которые PyTorch присылает в cublasGemmEx; оба
    // сводятся к одному ядру y[j] = alpha * dot(w[j, 0..k], x) + beta * y[j]:
    //
    //   mv (torch.mv): C(1 x n) = A(1 x k) * B(k x n), transa = transb = N,
    //      A = x (lda == 1, непрерывный вектор), B = w (строка j = b[j*ldb..]),
    //      y[j] = c[j*ldc]           -> w = b, x = a, ldw = ldb, inc_y = ldc
    //   addmm (F.linear при M == 1): C(m x 1) = A(m x k) * B(k x 1),
    //      transa = T (A = w, строка j = a[j*lda..]), transb = N (B = x),
    //      C — один столбец, элементы c[j] -> w = a, x = b, ldw = lda, inc_y = 1
    //
    // Проверка lda == 1 (а не lda == k): при m == 1 и transa == N элемент
    // A(0, j) лежит по адресу j * lda, т.е. непрерывный x требует ровно lda == 1.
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
    // Строки w непрерывны и начинаются с 16-байтовой границы.
    if ldw % vector_width != 0 {
        return None;
    }
    if (w as usize) % 16 != 0 || (x as usize) % 16 != 0 {
        return None;
    }

    let rocblas = rocblas().ok()?;

    // pointer mode живёт в rocBLAS-хэндле (его выставляет cublasSetPointerMode_v2).
    let mut pointer_mode = rocblas_pointer_mode::rocblas_pointer_mode_host;
    if rocblas
        .rocblas_get_pointer_mode(handle.rocm_handle, &mut pointer_mode)
        .is_err()
        || pointer_mode != rocblas_pointer_mode::rocblas_pointer_mode_host
    {
        return None;
    }

    // Тот же stream, что использовал бы rocBLAS.
    let mut stream = hipStream_t(ptr::null_mut());
    if rocblas
        .rocblas_get_stream(handle.rocm_handle, &mut stream)
        .is_err()
    {
        return None;
    }

    // Для COMPUTE_32F alpha/beta — это float (не зависит от типа A/B).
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
    rocblas()?.rocblas_gemm_batched_ex(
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
    rocblas()?.rocblas_gemm_strided_batched_ex(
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
