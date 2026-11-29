//! cuSOLVER -> hipSOLVER translation layer (subset needed by PyTorch).
//!
//! Torch on Windows loads cuSOLVER from torch/lib (vendor NVIDIA DLL) and runs
//! it on top of ZLUDA's nvcuda, which fails with CUSOLVER_STATUS_INTERNAL_ERROR
//! for the LU path. This crate replaces the vendor DLL with a thin mapping onto
//! hipSOLVER (which is hipSOLVER running on rocSOLVER):
//!
//!   cusolverDnCreate/Destroy/SetStream/GetStream/GetVersion
//!   cusolverDn{S,D}getrf_bufferSize, getrf, getrs
//!   cusolverDn{S,D}getri_bufferSize, getri   (getri == getrs with identity RHS)
//!   cusolverDn{S,D}potrf_bufferSize, potrf, potrs
//!
//! Handles are our own allocation holding the hipSOLVER handle and the stream,
//! so the ABI stays exactly the CUDA one.

#![allow(unsafe_op_in_unsafe_fn)]

mod stubs;

use std::ffi::c_void;
use std::ptr;
use std::sync::OnceLock;

use hip_runtime_sys::*;

pub type SolverStatus = i32;

const SUCCESS: SolverStatus = 0;
const INVALID_VALUE: SolverStatus = 1;
const INTERNAL_ERROR: SolverStatus = 4;

const HIPBLAS_OP_N: i32 = 111;

type CreateFn = unsafe extern "C" fn(*mut *mut c_void) -> SolverStatus;
type DestroyFn = unsafe extern "C" fn(*mut c_void) -> SolverStatus;
type SetStreamFn = unsafe extern "C" fn(*mut c_void, hipStream_t) -> SolverStatus;
type GetStreamFn = unsafe extern "C" fn(*mut c_void, *mut hipStream_t) -> SolverStatus;
type GetrfBufferSizeF32 = unsafe extern "C" fn(*mut c_void, i32, i32, *const f32, i32, *mut i32) -> SolverStatus;
type GetrfF32 = unsafe extern "C" fn(*mut c_void, i32, i32, *mut f32, i32, *mut f32, *mut i32, *mut i32) -> SolverStatus;
type GetrsF32 = unsafe extern "C" fn(*mut c_void, i32, i32, i32, *const f32, i32, *const i32, *mut f32, i32, *mut i32) -> SolverStatus;
type GetrfBufferSizeF64 = unsafe extern "C" fn(*mut c_void, i32, i32, *const f64, i32, *mut i32) -> SolverStatus;
type GetrfF64 = unsafe extern "C" fn(*mut c_void, i32, i32, *mut f64, i32, *mut f64, *mut i32, *mut i32) -> SolverStatus;
type GetrsF64 = unsafe extern "C" fn(*mut c_void, i32, i32, i32, *const f64, i32, *const i32, *mut f64, i32, *mut i32) -> SolverStatus;
type PotrfBufferSizeF32 = unsafe extern "C" fn(*mut c_void, i32, i32, *const f32, i32, *mut i32) -> SolverStatus;
type PotrfF32 = unsafe extern "C" fn(*mut c_void, i32, i32, *mut f32, i32, *mut f32, i32, *mut i32) -> SolverStatus;
type PotrsF32 = unsafe extern "C" fn(*mut c_void, i32, i32, i32, *const f32, i32, *mut f32, i32, *mut i32) -> SolverStatus;
type SyevdBufferSize = unsafe extern "C" fn(*mut c_void, i32, i32, i32, *const f32, i32, *mut f32, *mut i32) -> SolverStatus;
type Syevd = unsafe extern "C" fn(*mut c_void, i32, i32, i32, *mut f32, i32, *mut f32, *mut f32, i32, *mut i32) -> SolverStatus;
type SyevdBufferSizeF64 = unsafe extern "C" fn(*mut c_void, i32, i32, i32, *const f64, i32, *mut f64, *mut i32) -> SolverStatus;
type SyevdF64 = unsafe extern "C" fn(*mut c_void, i32, i32, i32, *mut f64, i32, *mut f64, *mut f64, i32, *mut i32) -> SolverStatus;
type GesvdjBufferSize = unsafe extern "C" fn(*mut c_void, i32, i32, i32, i32, *const f32, i32, *const f32, *const f32, i32, *const f32, i32, *mut i32, *mut c_void) -> SolverStatus;
type Gesvdj = unsafe extern "C" fn(*mut c_void, i32, i32, i32, i32, *mut f32, i32, *mut f32, *mut f32, i32, *mut f32, i32, *mut f32, i32, *mut i32, *mut c_void) -> SolverStatus;

struct Api {
    _lib: libloading::Library,
    create: CreateFn,
    destroy: DestroyFn,
    set_stream: SetStreamFn,
    get_stream: GetStreamFn,
    sgetrf_buffer_size: GetrfBufferSizeF32,
    sgetrf: GetrfF32,
    sgetrs: GetrsF32,
    dgetrf_buffer_size: GetrfBufferSizeF64,
    dgetrf: GetrfF64,
    dgetrs: GetrsF64,
    spotrf_buffer_size: PotrfBufferSizeF32,
    spotrf: PotrfF32,
    spotrs: PotrsF32,
    ssyevd_buffer_size: SyevdBufferSize,
    ssyevd: Syevd,
    dsyevd_buffer_size: SyevdBufferSizeF64,
    dsyevd: SyevdF64,
    sgesvdj_buffer_size: GesvdjBufferSize,
    sgesvdj: Gesvdj,
}

fn load_api() -> Result<&'static Api, ()> {
    static LOCK: OnceLock<Result<Api, ()>> = OnceLock::new();
    let cached: &'static Result<Api, ()> = LOCK.get_or_init(|| {
        let candidates = ["hipsolver.dll", "libhipsolver.so"];
        for name in candidates {
            if let Ok(lib) = unsafe { libloading::Library::new(name) } {
                let lib_ref = &lib;
                macro_rules! get {
                    ($name:literal, $ty:ty) => {
                        *unsafe { lib_ref.get::<$ty>(concat!($name, "\0").as_bytes()) }.map_err(|_| ())?
                    };
                }
                let create = get!("hipsolverDnCreate", CreateFn);
                let destroy = get!("hipsolverDnDestroy", DestroyFn);
                let set_stream = get!("hipsolverDnSetStream", SetStreamFn);
                let get_stream = get!("hipsolverDnGetStream", GetStreamFn);
                let sgetrf_buffer_size =
                    get!("hipsolverDnSgetrf_bufferSize", GetrfBufferSizeF32);
                let sgetrf = get!("hipsolverDnSgetrf", GetrfF32);
                let sgetrs = get!("hipsolverDnSgetrs", GetrsF32);
                let dgetrf_buffer_size =
                    get!("hipsolverDnDgetrf_bufferSize", GetrfBufferSizeF64);
                let dgetrf = get!("hipsolverDnDgetrf", GetrfF64);
                let dgetrs = get!("hipsolverDnDgetrs", GetrsF64);
                let spotrf_buffer_size =
                    get!("hipsolverDnSpotrf_bufferSize", PotrfBufferSizeF32);
                let spotrf = get!("hipsolverDnSpotrf", PotrfF32);
                let spotrs = get!("hipsolverDnSpotrs", PotrsF32);
                let ssyevd_buffer_size =
                    get!("hipsolverDnSsyevd_bufferSize", SyevdBufferSize);
                let ssyevd = get!("hipsolverDnSsyevd", Syevd);
                let dsyevd_buffer_size =
                    get!("hipsolverDnDsyevd_bufferSize", SyevdBufferSizeF64);
                let dsyevd = get!("hipsolverDnDsyevd", SyevdF64);
                let sgesvdj_buffer_size =
                    get!("hipsolverDnSgesvdj_bufferSize", GesvdjBufferSize);
                let sgesvdj = get!("hipsolverDnSgesvdj", Gesvdj);
                return Ok(Api {
                    _lib: lib,
                    create,
                    destroy,
                    set_stream,
                    get_stream,
                    sgetrf_buffer_size,
                    sgetrf,
                    sgetrs,
                    dgetrf_buffer_size,
                    dgetrf,
                    dgetrs,
                    spotrf_buffer_size,
                    spotrf,
                    spotrs,
                    ssyevd_buffer_size,
                    ssyevd,
                    dsyevd_buffer_size,
                    dsyevd,
                    sgesvdj_buffer_size,
                    sgesvdj,
                });
            }
        }
        Err(())
    });
    match cached {
        Ok(api) => Ok(api),
        Err(_) => Err(()),
    }
}

struct SolverHandle {
    hip: *mut c_void,
    stream: hipStream_t,
}

fn handle_mut<'a>(handle: *mut c_void) -> Option<&'a mut SolverHandle> {
    if handle.is_null() {
        None
    } else {
        Some(unsafe { &mut *(handle as *mut SolverHandle) })
    }
}

unsafe fn prepare(handle: *mut c_void) -> Option<(&'static Api, *mut c_void)> {
    let api = load_api().ok()?;
    let h = handle_mut(handle)?;
    let _ = (api.set_stream)(h.hip, h.stream);
    Some((api, h.hip))
}

fn cublas_op_to_hip(trans: i32) -> i32 {
    match trans {
        1 => 112, // HIPBLAS_OP_T
        2 => 113, // HIPBLAS_OP_C
        _ => HIPBLAS_OP_N,
    }
}

// ------------------------------------------------------------------ exports
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cusolverDnCreate(handle: *mut *mut c_void) -> SolverStatus {
    let api = match load_api() {
        Ok(api) => api,
        Err(_) => return INTERNAL_ERROR,
    };
    let mut hip: *mut c_void = ptr::null_mut();
    let status = (api.create)(&mut hip);
    if status != SUCCESS {
        return status;
    }
    let boxed = Box::new(SolverHandle { hip, stream: hipStream_t(ptr::null_mut()) });
    *handle = Box::into_raw(boxed) as *mut c_void;
    SUCCESS
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cusolverDnDestroy(handle: *mut c_void) -> SolverStatus {
    let api = match load_api() {
        Ok(api) => api,
        Err(_) => return INTERNAL_ERROR,
    };
    let h = match handle_mut(handle) {
        Some(h) => h,
        None => return INVALID_VALUE,
    };
    let status = (api.destroy)(h.hip);
    drop(Box::from_raw(handle as *mut SolverHandle));
    status
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cusolverDnSetStream(handle: *mut c_void, stream: hipStream_t) -> SolverStatus {
    let h = match handle_mut(handle) {
        Some(h) => h,
        None => return INVALID_VALUE,
    };
    h.stream = stream;
    match load_api() {
        Ok(api) => (api.set_stream)(h.hip, stream),
        Err(_) => INTERNAL_ERROR,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cusolverDnGetStream(handle: *mut c_void, stream: *mut hipStream_t) -> SolverStatus {
    let h = match handle_mut(handle) {
        Some(h) => h,
        None => return INVALID_VALUE,
    };
    if stream.is_null() {
        return INVALID_VALUE;
    }
    *stream = h.stream;
    SUCCESS
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cusolverGetVersion() -> i32 {
    11000
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cusolverDnGetVersion() -> i32 {
    11000
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cusolverDnSgetrf_bufferSize(
    handle: *mut c_void, m: i32, n: i32, a: *const f32, lda: i32, lwork: *mut i32,
) -> SolverStatus {
    match prepare(handle) {
        Some((api, hip)) => (api.sgetrf_buffer_size)(hip, m, n, a, lda, lwork),
        None => INTERNAL_ERROR,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cusolverDnSgetrf(
    handle: *mut c_void, m: i32, n: i32, a: *mut f32, lda: i32,
    workspace: *mut f32, ipiv: *mut i32, info: *mut i32,
) -> SolverStatus {
    match prepare(handle) {
        Some((api, hip)) => (api.sgetrf)(hip, m, n, a, lda, workspace, ipiv, info),
        None => INTERNAL_ERROR,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cusolverDnSgetrs(
    handle: *mut c_void, trans: i32, n: i32, nrhs: i32, a: *const f32, lda: i32,
    ipiv: *const i32, b: *mut f32, ldb: i32, info: *mut i32,
) -> SolverStatus {
    match prepare(handle) {
        Some((api, hip)) => (api.sgetrs)(hip, cublas_op_to_hip(trans), n, nrhs, a, lda, ipiv, b, ldb, info),
        None => INTERNAL_ERROR,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cusolverDnDgetrf_bufferSize(
    handle: *mut c_void, m: i32, n: i32, a: *const f64, lda: i32, lwork: *mut i32,
) -> SolverStatus {
    match prepare(handle) {
        Some((api, hip)) => (api.dgetrf_buffer_size)(hip, m, n, a, lda, lwork),
        None => INTERNAL_ERROR,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cusolverDnDgetrf(
    handle: *mut c_void, m: i32, n: i32, a: *mut f64, lda: i32,
    workspace: *mut f64, ipiv: *mut i32, info: *mut i32,
) -> SolverStatus {
    match prepare(handle) {
        Some((api, hip)) => (api.dgetrf)(hip, m, n, a, lda, workspace, ipiv, info),
        None => INTERNAL_ERROR,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cusolverDnDgetrs(
    handle: *mut c_void, trans: i32, n: i32, nrhs: i32, a: *const f64, lda: i32,
    ipiv: *const i32, b: *mut f64, ldb: i32, info: *mut i32,
) -> SolverStatus {
    match prepare(handle) {
        Some((api, hip)) => (api.dgetrs)(hip, cublas_op_to_hip(trans), n, nrhs, a, lda, ipiv, b, ldb, info),
        None => INTERNAL_ERROR,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cusolverDnSpotrf_bufferSize(
    handle: *mut c_void, uplo: i32, n: i32, a: *const f32, lda: i32, lwork: *mut i32,
) -> SolverStatus {
    let _ = uplo;
    match prepare(handle) {
        Some((api, hip)) => (api.spotrf_buffer_size)(hip, 121, n, a, lda, lwork),
        None => INTERNAL_ERROR,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cusolverDnSpotrf(
    handle: *mut c_void, uplo: i32, n: i32, a: *mut f32, lda: i32,
    workspace: *mut f32, lwork: i32, info: *mut i32,
) -> SolverStatus {
    let _ = uplo;
    match prepare(handle) {
        Some((api, hip)) => (api.spotrf)(hip, 121, n, a, lda, workspace, lwork, info),
        None => INTERNAL_ERROR,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cusolverDnSpotrs(
    handle: *mut c_void, uplo: i32, n: i32, nrhs: i32, a: *const f32, lda: i32,
    b: *mut f32, ldb: i32, info: *mut i32,
) -> SolverStatus {
    let _ = uplo;
    match prepare(handle) {
        Some((api, hip)) => (api.spotrs)(hip, 121, n, nrhs, a, lda, b, ldb, info),
        None => INTERNAL_ERROR,
    }
}

/// cusolverDnSgetri: invert a factored matrix by solving A X = I with getrs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cusolverDnSgetri_bufferSize(
    handle: *mut c_void, n: i32, _a: *const f32, _lda: i32, lwork: *mut i32,
) -> SolverStatus {
    if handle.is_null() || lwork.is_null() {
        return INVALID_VALUE;
    }
    // workspace for identity buffer is managed internally; report 0 extra.
    *lwork = n.max(1);
    SUCCESS
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cusolverDnSgetri(
    handle: *mut c_void, n: i32, a: *mut f32, lda: i32, ipiv: *const i32,
    workspace: *mut f32, lwork: i32, info: *mut i32,
) -> SolverStatus {
    let _ = (workspace, lwork);
    if n <= 0 || a.is_null() || ipiv.is_null() || info.is_null() {
        return INVALID_VALUE;
    }
    let api = match load_api() {
        Ok(api) => api,
        Err(_) => return INTERNAL_ERROR,
    };
    let h = match handle_mut(handle) {
        Some(h) => h,
        None => return INVALID_VALUE,
    };
    (api.set_stream)(h.hip, h.stream);
    let n_us = n as usize;
    let bytes = n_us * n_us * std::mem::size_of::<f32>();
    let mut ident: *mut f32 = ptr::null_mut();
    if hipMalloc((&mut ident as *mut *mut f32).cast(), bytes).is_err() {
        return INTERNAL_ERROR;
    }
    let mut host = vec![0f32; n_us * n_us];
    for i in 0..n_us {
        host[i * n_us + i] = 1.0;
    }
    let copy_ok = hipMemcpy(
        ident.cast(),
        host.as_ptr().cast(),
        bytes,
        hipMemcpyKind::hipMemcpyHostToDevice,
    )
    .is_ok();
    let status = if copy_ok {
        (api.sgetrs)(h.hip, HIPBLAS_OP_N, n, n, a, lda, ipiv, ident, n, info)
    } else {
        INTERNAL_ERROR
    };
    if status == SUCCESS {
        let _ = hipMemcpy(a.cast(), ident.cast(), bytes, hipMemcpyKind::hipMemcpyDeviceToDevice);
    }
    let _ = hipFree(ident.cast());
    status
}


fn cusolver_jobz_to_hipsolver(jobz: i32) -> i32 {
    jobz
}

fn cublas_fill_to_hip(uplo: i32) -> i32 {
    if uplo == 0 { 122 } else { 121 }
}

// ---------------- syevj (mapped onto hipsolver syevd) ----------------
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cusolverDnSsyevj_bufferSize(
    handle: *mut c_void,
    jobz: i32,
    uplo: i32,
    n: i32,
    a: *const f32,
    lda: i32,
    w: *mut f32,
    lwork: *mut i32,
    _params: *mut c_void,
) -> SolverStatus {
    match prepare(handle) {
        Some((api, hip)) => (api.ssyevd_buffer_size)(
            hip, cusolver_jobz_to_hipsolver(jobz), cublas_fill_to_hip(uplo), n, a, lda, w, lwork),
        None => INTERNAL_ERROR,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cusolverDnSsyevj(
    handle: *mut c_void,
    jobz: i32,
    uplo: i32,
    n: i32,
    a: *mut f32,
    lda: i32,
    w: *mut f32,
    work: *mut f32,
    lwork: i32,
    info: *mut i32,
    _params: *mut c_void,
) -> SolverStatus {
    match prepare(handle) {
        Some((api, hip)) => (api.ssyevd)(
            hip, cusolver_jobz_to_hipsolver(jobz), cublas_fill_to_hip(uplo), n, a, lda, w,
            work, lwork, info),
        None => INTERNAL_ERROR,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cusolverDnDsyevj_bufferSize(
    handle: *mut c_void,
    jobz: i32,
    uplo: i32,
    n: i32,
    a: *const f64,
    lda: i32,
    w: *mut f64,
    lwork: *mut i32,
    _params: *mut c_void,
) -> SolverStatus {
    match prepare(handle) {
        Some((api, hip)) => (api.dsyevd_buffer_size)(
            hip, cusolver_jobz_to_hipsolver(jobz), cublas_fill_to_hip(uplo), n, a, lda, w, lwork),
        None => INTERNAL_ERROR,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cusolverDnDsyevj(
    handle: *mut c_void,
    jobz: i32,
    uplo: i32,
    n: i32,
    a: *mut f64,
    lda: i32,
    w: *mut f64,
    work: *mut f64,
    lwork: i32,
    info: *mut i32,
    _params: *mut c_void,
) -> SolverStatus {
    match prepare(handle) {
        Some((api, hip)) => (api.dsyevd)(
            hip, cusolver_jobz_to_hipsolver(jobz), cublas_fill_to_hip(uplo), n, a, lda, w,
            work, lwork, info),
        None => INTERNAL_ERROR,
    }
}

// ---------------- gesvdj ----------------
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cusolverDnSgesvdj_bufferSize(
    handle: *mut c_void,
    jobz: i32,
    econ: i32,
    m: i32,
    n: i32,
    a: *const f32,
    lda: i32,
    s: *const f32,
    u: *const f32,
    ldu: i32,
    v: *const f32,
    ldv: i32,
    lwork: *mut i32,
    params: *mut c_void,
) -> SolverStatus {
    match prepare(handle) {
        Some((api, hip)) => (api.sgesvdj_buffer_size)(
            hip, jobz, econ, m, n, a, lda, s, u, ldu, v, ldv, lwork, params),
        None => INTERNAL_ERROR,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cusolverDnSgesvdj(
    handle: *mut c_void,
    jobz: i32,
    econ: i32,
    m: i32,
    n: i32,
    a: *mut f32,
    lda: i32,
    s: *mut f32,
    u: *mut f32,
    ldu: i32,
    v: *mut f32,
    ldv: i32,
    work: *mut f32,
    lwork: i32,
    info: *mut i32,
    params: *mut c_void,
) -> SolverStatus {
    match prepare(handle) {
        Some((api, hip)) => (api.sgesvdj)(
            hip, jobz, econ, m, n, a, lda, s, u, ldu, v, ldv, work, lwork, info, params),
        None => INTERNAL_ERROR,
    }
}

// ---------------- opaque info/params objects ----------------
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cusolverDnCreateParams(params: *mut *mut c_void) -> SolverStatus {
    if params.is_null() { return INVALID_VALUE; }
    *params = Box::into_raw(Box::new(0u8)) as *mut c_void;
    SUCCESS
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cusolverDnDestroyParams(params: *mut c_void) -> SolverStatus {
    if !params.is_null() { drop(Box::from_raw(params as *mut u8)); }
    SUCCESS
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cusolverDnCreateSyevjInfo(info: *mut *mut c_void) -> SolverStatus {
    if info.is_null() { return INVALID_VALUE; }
    *info = Box::into_raw(Box::new(0u8)) as *mut c_void;
    SUCCESS
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cusolverDnDestroySyevjInfo(info: *mut c_void) -> SolverStatus {
    if !info.is_null() { drop(Box::from_raw(info as *mut u8)); }
    SUCCESS
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cusolverDnCreateGesvdjInfo(info: *mut *mut c_void) -> SolverStatus {
    if info.is_null() { return INVALID_VALUE; }
    *info = Box::into_raw(Box::new(0u8)) as *mut c_void;
    SUCCESS
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cusolverDnDestroyGesvdjInfo(info: *mut c_void) -> SolverStatus {
    if !info.is_null() { drop(Box::from_raw(info as *mut u8)); }
    SUCCESS
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cusolverDnXgesvdjSetTolerance(_i: *mut c_void, _t: f64) -> SolverStatus { SUCCESS }
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cusolverDnXgesvdjSetMaxSweeps(_i: *mut c_void, _m: i32) -> SolverStatus { SUCCESS }
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cusolverDnXgesvdjSetSortEig(_i: *mut c_void, _s: i32) -> SolverStatus { SUCCESS }
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cusolverDnXsyevjSetSortEig(_i: *mut c_void, _s: i32) -> SolverStatus { SUCCESS }
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cusolverDnXsyevjSetTolerance(_i: *mut c_void, _t: f64) -> SolverStatus { SUCCESS }
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cusolverDnXsyevjSetMaxSweeps(_i: *mut c_void, _m: i32) -> SolverStatus { SUCCESS }
