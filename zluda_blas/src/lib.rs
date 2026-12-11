mod stubs;

use cuda_types::cublas::cublasError_t;

mod gemv;
#[cfg(windows)]
mod graph_hook;
mod r#impl;

macro_rules! unimplemented {
    ($($abi:literal fn $fn_name:ident( $($arg_id:ident : $arg_type:ty),* ) -> $ret_type:ty;)*) => {
        $(
            #[cfg_attr(not(test), no_mangle)]
            #[allow(improper_ctypes)]
            #[allow(improper_ctypes_definitions)]
            #[allow(unused_variables)]
            pub unsafe extern $abi fn $fn_name ( $( $arg_id : $arg_type),* ) -> $ret_type {
                crate::r#impl::unimplemented()
            }
        )*
    };
}

macro_rules! implemented {
    ($($abi:literal fn $fn_name:ident( $($arg_id:ident : $arg_type:ty),* ) -> $ret_type:ty;)*) => {
        $(
            #[cfg_attr(not(test), no_mangle)]
            #[allow(improper_ctypes)]
            #[allow(improper_ctypes_definitions)]
            pub unsafe extern $abi fn $fn_name ( $( $arg_id : $arg_type),* ) -> $ret_type {
                cuda_macros::cublas_normalize_fn!( crate::r#impl::$fn_name ) ($(zluda_common::FromCuda::<_, cublasError_t>::from_cuda(&$arg_id)?),*)?;
                Ok(())
            }
        )*
    };
}

macro_rules! implemented_and_always_succeeds {
    ($($abi:literal fn $fn_name:ident( $($arg_id:ident : $arg_type:ty),* ) -> $ret_type:ty;)*) => {
        $(
            #[cfg_attr(not(test), no_mangle)]
            #[allow(improper_ctypes)]
            #[allow(improper_ctypes_definitions)]
            pub unsafe extern $abi fn $fn_name ( $( $arg_id : $arg_type),* ) -> $ret_type {
                cuda_macros::cublas_normalize_fn!( crate::r#impl::$fn_name ) ( $( $arg_id ),* )
            }
        )*
    };
}

macro_rules! noop {
    ($($abi:literal fn $fn_name:ident( $($arg_id:ident : $arg_type:ty),* ) -> $ret_type:ty;)*) => {};
}

cuda_macros::cublas_function_declarations!(
    unimplemented,
    implemented
        <= [
            cublasCreate_v2,
            cublasDestroy_v2,
            cublasGemmBatchedEx,
            cublasGemmEx,
            cublasGemmStridedBatchedEx,
            cublasGetMathMode,
            cublasGetVector,
            cublasHgemm,
            cublasSetMathMode,
            cublasSetPointerMode_v2,
            cublasSetStream_v2,
            cublasSetWorkspace_v2,
            cublasSetVector,
            cublasSgemmStridedBatched,
            cublasSgemv,
            cublasSgemv_v2,
            cublasSgemv_v2_64,
            cublasSgemm_v2,
        ],
    noop
        <= [
            cublasStrsm_v2,
            cublasStrsm,
            cublasDtrsm_v2,
            cublasDtrsm,
            cublasSgetrsBatched,
            cublasSgetrfBatched,
            cublasDgetrfBatched,
            cublasDgetrsBatched,
        ],
    implemented_and_always_succeeds
        <= [
            cublasGetStatusName,
            cublasGetStatusString,
            cublasXerbla,
            cublasGetCudartVersion
        ]
);


#[cfg(windows)]
mod os_macro {
    macro_rules! vtable_impl {
        ($($abi:literal fn $fn_name:ident( $($arg_id:ident : $arg_type:ty),* ) -> $ret_type:ty;)*) => {
            use rocblas_sys::*;
            struct RocblasVtable {
                _lib: libloading::os::windows::Library,
                $($fn_name: unsafe extern "C" fn($($arg_id: $arg_type),*) -> $ret_type,)*
            }

            impl RocblasVtable {
                pub unsafe fn new() -> Result<Self, rocblas_error> {
                    let hmodule = zluda_windows::try_load_from_self_or_hip_with_message(&["rocblas.dll"]).ok_or(rocblas_error::internal_error)?;
                    let lib = libloading::os::windows::Library::from_raw(hmodule.0 as _);
                    $(
                        let $fn_name = *lib.get::<unsafe extern "C" fn($($arg_id: $arg_type),*) -> $ret_type>(concat!(stringify!($fn_name), "\0").as_bytes()).map_err(|_| rocblas_error::internal_error)?;
                    )*
                    Ok(Self {
                        _lib: lib,
                        $($fn_name,)*
                    })
                }

                $(
                    pub unsafe fn $fn_name(&self, $($arg_id: $arg_type),*) -> $ret_type {
                        (self.$fn_name)($($arg_id),*)
                    }
                )*
            }
        };
    }
    pub(crate) use vtable_impl;
}

#[cfg(not(windows))]
mod os_macro {
    macro_rules! vtable_impl {
        ($($abi:literal fn $fn_name:ident( $($arg_id:ident : $arg_type:ty),* ) -> $ret_type:ty;)*) => {
            use rocblas_sys::*;

            struct RocblasVtable {}

            impl RocblasVtable {
                pub unsafe fn new() -> Result<Self, rocblas_error> {
                    Ok(Self {})
                }
            }

            impl RocblasVtable {
                $(
                    pub unsafe fn $fn_name(&self, $($arg_id: $arg_type),*) -> $ret_type {
                        (rocblas_sys::$fn_name)($($arg_id),*)
                    }
                )*
            }
        };
    }
    pub(crate) use vtable_impl;
}

cuda_macros::rocblas_function_declarations!(
    noop,
    os_macro::vtable_impl
        <= [
            rocblas_create_handle,
            rocblas_destroy_handle,
            rocblas_gemm_batched_ex,
            rocblas_gemm_ex,
            rocblas_gemm_strided_batched_ex,
            rocblas_get_math_mode,
            rocblas_get_pointer_mode,
            rocblas_get_stream,
            rocblas_get_vector,
            rocblas_hgemm,
            rocblas_set_math_mode,
            rocblas_set_pointer_mode,
            rocblas_set_stream,
            rocblas_set_vector,
            rocblas_set_workspace,
            rocblas_sgemm_strided_batched,
            rocblas_sgemm,
            rocblas_sgemv,
            rocblas_sgemv_64,
            rocblas_get_stream,
            rocblas_strsm,
            rocblas_dtrsm,
        ]
);

#[cfg(test)]
mod tests;

#[no_mangle]
pub unsafe extern "C" fn cublasStrsm(
    handle: cuda_types::cublas::cublasHandle_t,
    side: cuda_types::cublas::cublasSideMode_t,
    uplo: cuda_types::cublas::cublasFillMode_t,
    transa: cuda_types::cublas::cublasOperation_t,
    diag: cuda_types::cublas::cublasDiagType_t,
    m: ::core::ffi::c_int,
    n: ::core::ffi::c_int,
    alpha: *const f32,
    a: *const f32,
    lda: ::core::ffi::c_int,
    b: *mut f32,
    ldb: ::core::ffi::c_int,
) -> cuda_types::cublas::cublasStatus_t {
    let h: &crate::r#impl::Handle = match zluda_common::FromCuda::<
        _,
        cuda_types::cublas::cublasError_t,
    >::from_cuda(&handle)
    {
        Ok(h) => h,
        Err(e) => return Err(e),
    };
    crate::r#impl::strsm_raw(h, side.0, uplo.0, transa.0, diag.0, m, n, alpha, a, lda, b, ldb)
}

#[no_mangle]
pub unsafe extern "C" fn cublasStrsm_v2(
    handle: cuda_types::cublas::cublasHandle_t,
    side: cuda_types::cublas::cublasSideMode_t,
    uplo: cuda_types::cublas::cublasFillMode_t,
    transa: cuda_types::cublas::cublasOperation_t,
    diag: cuda_types::cublas::cublasDiagType_t,
    m: ::core::ffi::c_int,
    n: ::core::ffi::c_int,
    alpha: *const f32,
    a: *const f32,
    lda: ::core::ffi::c_int,
    b: *mut f32,
    ldb: ::core::ffi::c_int,
) -> cuda_types::cublas::cublasStatus_t {
    let h: &crate::r#impl::Handle = match zluda_common::FromCuda::<
        _,
        cuda_types::cublas::cublasError_t,
    >::from_cuda(&handle)
    {
        Ok(h) => h,
        Err(e) => return Err(e),
    };
    crate::r#impl::strsm_raw(h, side.0, uplo.0, transa.0, diag.0, m, n, alpha, a, lda, b, ldb)
}

#[no_mangle]
pub unsafe extern "C" fn cublasDtrsm(
    handle: cuda_types::cublas::cublasHandle_t,
    side: cuda_types::cublas::cublasSideMode_t,
    uplo: cuda_types::cublas::cublasFillMode_t,
    transa: cuda_types::cublas::cublasOperation_t,
    diag: cuda_types::cublas::cublasDiagType_t,
    m: ::core::ffi::c_int,
    n: ::core::ffi::c_int,
    alpha: *const f64,
    a: *const f64,
    lda: ::core::ffi::c_int,
    b: *mut f64,
    ldb: ::core::ffi::c_int,
) -> cuda_types::cublas::cublasStatus_t {
    let h: &crate::r#impl::Handle = match zluda_common::FromCuda::<
        _,
        cuda_types::cublas::cublasError_t,
    >::from_cuda(&handle)
    {
        Ok(h) => h,
        Err(e) => return Err(e),
    };
    crate::r#impl::dtrsm_raw(h, side.0, uplo.0, transa.0, diag.0, m, n, alpha, a, lda, b, ldb)
}

#[no_mangle]
pub unsafe extern "C" fn cublasDtrsm_v2(
    handle: cuda_types::cublas::cublasHandle_t,
    side: cuda_types::cublas::cublasSideMode_t,
    uplo: cuda_types::cublas::cublasFillMode_t,
    transa: cuda_types::cublas::cublasOperation_t,
    diag: cuda_types::cublas::cublasDiagType_t,
    m: ::core::ffi::c_int,
    n: ::core::ffi::c_int,
    alpha: *const f64,
    a: *const f64,
    lda: ::core::ffi::c_int,
    b: *mut f64,
    ldb: ::core::ffi::c_int,
) -> cuda_types::cublas::cublasStatus_t {
    let h: &crate::r#impl::Handle = match zluda_common::FromCuda::<
        _,
        cuda_types::cublas::cublasError_t,
    >::from_cuda(&handle)
    {
        Ok(h) => h,
        Err(e) => return Err(e),
    };
    crate::r#impl::dtrsm_raw(h, side.0, uplo.0, transa.0, diag.0, m, n, alpha, a, lda, b, ldb)
}

#[no_mangle]
pub unsafe extern "C" fn cublasSgetrsBatched(
    handle: cuda_types::cublas::cublasHandle_t,
    trans: cuda_types::cublas::cublasOperation_t,
    n: ::core::ffi::c_int,
    nrhs: ::core::ffi::c_int,
    a_array: *const *const f32,
    lda: ::core::ffi::c_int,
    dev_ipiv: *const ::core::ffi::c_int,
    b_array: *const *mut f32,
    ldb: ::core::ffi::c_int,
    info: *mut ::core::ffi::c_int,
    batch: ::core::ffi::c_int,
) -> cuda_types::cublas::cublasStatus_t {
    let h: &crate::r#impl::Handle = match zluda_common::FromCuda::<
        _,
        cuda_types::cublas::cublasError_t,
    >::from_cuda(&handle)
    {
        Ok(h) => h,
        Err(e) => return Err(e),
    };
    crate::r#impl::sgetrs_batched_raw(h, trans.0, n, nrhs, a_array, lda, dev_ipiv,
                                      b_array, ldb, info, batch)
}

#[no_mangle]
pub unsafe extern "C" fn cublasDgetrsBatched(
    handle: cuda_types::cublas::cublasHandle_t,
    trans: cuda_types::cublas::cublasOperation_t,
    n: ::core::ffi::c_int,
    nrhs: ::core::ffi::c_int,
    a_array: *const *const f64,
    lda: ::core::ffi::c_int,
    dev_ipiv: *const ::core::ffi::c_int,
    b_array: *const *mut f64,
    ldb: ::core::ffi::c_int,
    info: *mut ::core::ffi::c_int,
    batch: ::core::ffi::c_int,
) -> cuda_types::cublas::cublasStatus_t {
    let h: &crate::r#impl::Handle = match zluda_common::FromCuda::<
        _,
        cuda_types::cublas::cublasError_t,
    >::from_cuda(&handle)
    {
        Ok(h) => h,
        Err(e) => return Err(e),
    };
    crate::r#impl::dgetrs_batched_raw(h, trans.0, n, nrhs, a_array, lda, dev_ipiv,
                                      b_array, ldb, info, batch)
}

#[no_mangle]
pub unsafe extern "C" fn cublasSgetrfBatched(
    handle: cuda_types::cublas::cublasHandle_t,
    n: ::core::ffi::c_int,
    a_array: *const *mut f32,
    lda: ::core::ffi::c_int,
    p: *mut ::core::ffi::c_int,
    info: *mut ::core::ffi::c_int,
    batch: ::core::ffi::c_int,
) -> cuda_types::cublas::cublasStatus_t {
    let h: &crate::r#impl::Handle = match zluda_common::FromCuda::<
        _, cuda_types::cublas::cublasError_t,
    >::from_cuda(&handle) {
        Ok(h) => h,
        Err(e) => return Err(e),
    };
    crate::r#impl::sgetrf_batched_raw(h, n, a_array, lda, p, info, batch)
}

#[no_mangle]
pub unsafe extern "C" fn cublasDgetrfBatched(
    handle: cuda_types::cublas::cublasHandle_t,
    n: ::core::ffi::c_int,
    a_array: *const *mut f64,
    lda: ::core::ffi::c_int,
    p: *mut ::core::ffi::c_int,
    info: *mut ::core::ffi::c_int,
    batch: ::core::ffi::c_int,
) -> cuda_types::cublas::cublasStatus_t {
    let h: &crate::r#impl::Handle = match zluda_common::FromCuda::<
        _, cuda_types::cublas::cublasError_t,
    >::from_cuda(&handle) {
        Ok(h) => h,
        Err(e) => return Err(e),
    };
    crate::r#impl::dgetrf_batched_raw(h, n, a_array, lda, p, info, batch)
}
