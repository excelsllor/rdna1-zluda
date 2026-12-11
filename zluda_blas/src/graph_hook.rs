//! Capture-time recording of rocBLAS calls for ZLUDA's CUDA graph replay.
//!
//! ZLUDA's `nvcuda.dll` replays captured graphs by re-issuing the recorded
//! operations itself. HIP kernels launched through the CUDA driver API are
//! visible to it, but the kernels rocBLAS launches from this DLL are not, so
//! while a capture is active every rocBLAS operation that can launch work is
//! additionally recorded here as an opaque payload and later replayed by
//! calling back into this DLL on the replay stream.
//!
//! Every entry point that ends up in a rocBLAS kernel must be covered,
//! otherwise `nvcuda.dll` sees fewer work nodes in the recorded plan than in
//! the HIP graph and falls back to the (much slower) vendor `hipGraphLaunch`.
//! That is why this file records the legacy `gemm`/`hgemm` entry points and
//! the batched/strided `*_ex` variants in addition to `rocblas_gemm_ex`.

use std::ffi::c_void;
use std::sync::OnceLock;

type CapturingFn = unsafe extern "C" fn() -> u32;
type RecordFn = unsafe extern "C" fn(u32, u32, *const u8, usize) -> u32;

extern "system" {
    fn GetModuleHandleA(module_name: *const u8) -> *mut c_void;
    fn GetProcAddress(module: *mut c_void, proc_name: *const u8) -> *mut c_void;
}

/// `target` value that selects this DLL in `nvcuda.dll`.
const TARGET_BLAS: u32 = 1;

const KIND_GEMM_EX: u32 = 1;
const KIND_HGEMM: u32 = 2;
const KIND_SGEMM: u32 = 3;
const KIND_SGEMM_STRIDED_BATCHED: u32 = 4;
const KIND_GEMM_BATCHED_EX: u32 = 5;
const KIND_GEMM_STRIDED_BATCHED_EX: u32 = 6;
const KIND_GEMV_M1: u32 = 7;

struct Hooks {
    capturing: CapturingFn,
    record: RecordFn,
}

fn hooks() -> Option<&'static Hooks> {
    static HOOKS: OnceLock<Option<Hooks>> = OnceLock::new();
    HOOKS.get_or_init(|| unsafe { resolve_hooks() }).as_ref()
}

unsafe fn resolve_hooks() -> Option<Hooks> {
    let module = GetModuleHandleA(b"nvcuda.dll\0".as_ptr());
    if module.is_null() {
        return None;
    }
    let capturing = GetProcAddress(module, b"zluda_graph_is_capturing\0".as_ptr());
    let record = GetProcAddress(module, b"zluda_graph_record_library\0".as_ptr());
    if capturing.is_null() || record.is_null() {
        return None;
    }
    Some(Hooks {
        capturing: std::mem::transmute::<*mut c_void, CapturingFn>(capturing),
        record: std::mem::transmute::<*mut c_void, RecordFn>(record),
    })
}

/// One `rocblas_gemm_ex` call with all scalar arguments captured by value.
///
/// The nvcuda side treats this as opaque bytes; the layout is private to this
/// DLL and only has to stay stable within one process.
#[repr(C)]
struct GemmExCall {
    handle: usize,
    transa: i32,
    transb: i32,
    m: i32,
    n: i32,
    k: i32,
    alpha: [u8; 8],
    beta: [u8; 8],
    a: usize,
    a_type: i32,
    lda: i32,
    b: usize,
    b_type: i32,
    ldb: i32,
    c: usize,
    c_type: i32,
    ldc: i32,
    compute_type: i32,
    algo: i32,
}

#[repr(C)]
struct HgemmCall {
    handle: usize,
    transa: i32,
    transb: i32,
    m: i32,
    n: i32,
    k: i32,
    alpha: [u8; 2],
    a: usize,
    lda: i32,
    b: usize,
    ldb: i32,
    beta: [u8; 2],
    c: usize,
    ldc: i32,
}

#[repr(C)]
struct SgemmCall {
    handle: usize,
    transa: i32,
    transb: i32,
    m: i32,
    n: i32,
    k: i32,
    alpha: [u8; 4],
    a: usize,
    lda: i32,
    b: usize,
    ldb: i32,
    beta: [u8; 4],
    c: usize,
    ldc: i32,
}

#[repr(C)]
struct SgemmStridedBatchedCall {
    handle: usize,
    transa: i32,
    transb: i32,
    m: i32,
    n: i32,
    k: i32,
    alpha: [u8; 4],
    a: usize,
    lda: i32,
    stride_a: i64,
    b: usize,
    ldb: i32,
    stride_b: i64,
    beta: [u8; 4],
    c: usize,
    ldc: i32,
    stride_c: i64,
    batch_count: i32,
}

#[repr(C)]
struct GemmBatchedExCall {
    handle: usize,
    transa: i32,
    transb: i32,
    m: i32,
    n: i32,
    k: i32,
    alpha: [u8; 8],
    a_array: usize,
    a_type: i32,
    lda: i32,
    b_array: usize,
    b_type: i32,
    ldb: i32,
    beta: [u8; 8],
    c_array: usize,
    c_type: i32,
    ldc: i32,
    batch_count: i32,
    compute_type: i32,
    algo: i32,
}

#[repr(C)]
struct GemmStridedBatchedExCall {
    handle: usize,
    transa: i32,
    transb: i32,
    m: i32,
    n: i32,
    k: i32,
    alpha: [u8; 8],
    a: usize,
    a_type: i32,
    lda: i32,
    stride_a: i64,
    b: usize,
    b_type: i32,
    ldb: i32,
    stride_b: i64,
    beta: [u8; 8],
    c: usize,
    c_type: i32,
    ldc: i32,
    stride_c: i64,
    batch_count: i32,
    compute_type: i32,
    algo: i32,
}

/// The M == 1 matvec that `try_gemv_m1` runs with ZLUDA's own HIP kernel.
#[repr(C)]
struct GemvM1Call {
    dtype: i32,
    w: usize,
    x: usize,
    y: usize,
    n: i32,
    k: i32,
    ldw: i32,
    inc_y: i32,
    alpha: f32,
    beta: f32,
}

fn datatype_size(dtype: i32) -> usize {
    match dtype {
        // f16 (150), bf16 (168)
        150 | 168 => 2,
        // f64 (152)
        152 => 8,
        // f32 (151) and anything else: treat as a 4-byte scalar
        _ => 4,
    }
}

fn copy_scalar4(ptr: *const c_void) -> [u8; 4] {
    let mut bytes = [0u8; 4];
    if !ptr.is_null() {
        unsafe {
            std::ptr::copy_nonoverlapping(ptr as *const u8, bytes.as_mut_ptr(), 4);
        }
    }
    bytes
}

fn copy_scalar(ptr: *const c_void, dtype: i32) -> [u8; 8] {
    let mut bytes = [0u8; 8];
    if ptr.is_null() {
        return bytes;
    }
    let size = datatype_size(dtype).min(bytes.len());
    unsafe {
        std::ptr::copy_nonoverlapping(ptr as *const u8, bytes.as_mut_ptr(), size);
    }
    bytes
}

fn submit<T>(kind: u32, value: &T) {
    let Some(hooks) = hooks() else {
        return;
    };
    let payload = unsafe {
        std::slice::from_raw_parts(value as *const T as *const u8, std::mem::size_of::<T>())
    };
    unsafe {
        (hooks.record)(
            TARGET_BLAS,
            kind,
            payload.as_ptr(),
            payload.len(),
        );
    }
}

/// True while ZLUDA is capturing a stream whose graph it can replay itself.
pub(crate) fn capture_active() -> bool {
    let Some(hooks) = hooks() else {
        return false;
    };
    unsafe { (hooks.capturing)() != 0 }
}

#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn record_gemm_ex(
    handle: usize,
    transa: i32,
    transb: i32,
    m: i32,
    n: i32,
    k: i32,
    alpha: *const c_void,
    a: *const c_void,
    a_type: i32,
    lda: i32,
    b: *const c_void,
    b_type: i32,
    ldb: i32,
    beta: *const c_void,
    c: *mut c_void,
    c_type: i32,
    ldc: i32,
    compute_type: i32,
    algo: i32,
) {
    submit(
        KIND_GEMM_EX,
        &GemmExCall {
            handle,
            transa,
            transb,
            m,
            n,
            k,
            alpha: copy_scalar(alpha, compute_type),
            beta: copy_scalar(beta, compute_type),
            a: a as usize,
            a_type,
            lda,
            b: b as usize,
            b_type,
            ldb,
            c: c as usize,
            c_type,
            ldc,
            compute_type,
            algo,
        },
    );
}

#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn record_hgemm(
    handle: usize,
    transa: i32,
    transb: i32,
    m: i32,
    n: i32,
    k: i32,
    alpha: *const c_void,
    a: *const c_void,
    lda: i32,
    b: *const c_void,
    ldb: i32,
    beta: *const c_void,
    c: *mut c_void,
    ldc: i32,
) {
    let mut alpha_bytes = [0u8; 2];
    let mut beta_bytes = [0u8; 2];
    if !alpha.is_null() {
        std::ptr::copy_nonoverlapping(alpha as *const u8, alpha_bytes.as_mut_ptr(), 2);
    }
    if !beta.is_null() {
        std::ptr::copy_nonoverlapping(beta as *const u8, beta_bytes.as_mut_ptr(), 2);
    }
    submit(
        KIND_HGEMM,
        &HgemmCall {
            handle,
            transa,
            transb,
            m,
            n,
            k,
            alpha: alpha_bytes,
            a: a as usize,
            lda,
            b: b as usize,
            ldb,
            beta: beta_bytes,
            c: c as usize,
            ldc,
        },
    );
}

#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn record_sgemm(
    handle: usize,
    transa: i32,
    transb: i32,
    m: i32,
    n: i32,
    k: i32,
    alpha: *const c_void,
    a: *const c_void,
    lda: i32,
    b: *const c_void,
    ldb: i32,
    beta: *const c_void,
    c: *mut c_void,
    ldc: i32,
) {
    submit(
        KIND_SGEMM,
        &SgemmCall {
            handle,
            transa,
            transb,
            m,
            n,
            k,
            alpha: copy_scalar4(alpha),
            a: a as usize,
            lda,
            b: b as usize,
            ldb,
            beta: copy_scalar4(beta),
            c: c as usize,
            ldc,
        },
    );
}

#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn record_sgemm_strided_batched(
    handle: usize,
    transa: i32,
    transb: i32,
    m: i32,
    n: i32,
    k: i32,
    alpha: *const c_void,
    a: *const c_void,
    lda: i32,
    stride_a: i64,
    b: *const c_void,
    ldb: i32,
    stride_b: i64,
    beta: *const c_void,
    c: *mut c_void,
    ldc: i32,
    stride_c: i64,
    batch_count: i32,
) {
    submit(
        KIND_SGEMM_STRIDED_BATCHED,
        &SgemmStridedBatchedCall {
            handle,
            transa,
            transb,
            m,
            n,
            k,
            alpha: copy_scalar4(alpha),
            a: a as usize,
            lda,
            stride_a,
            b: b as usize,
            ldb,
            stride_b,
            beta: copy_scalar4(beta),
            c: c as usize,
            ldc,
            stride_c,
            batch_count,
        },
    );
}

#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn record_gemm_batched_ex(
    handle: usize,
    transa: i32,
    transb: i32,
    m: i32,
    n: i32,
    k: i32,
    alpha: *const c_void,
    a_array: *const *const c_void,
    a_type: i32,
    lda: i32,
    b_array: *const *const c_void,
    b_type: i32,
    ldb: i32,
    beta: *const c_void,
    c_array: *const *mut c_void,
    c_type: i32,
    ldc: i32,
    batch_count: i32,
    compute_type: i32,
    algo: i32,
) {
    submit(
        KIND_GEMM_BATCHED_EX,
        &GemmBatchedExCall {
            handle,
            transa,
            transb,
            m,
            n,
            k,
            alpha: copy_scalar(alpha, compute_type),
            a_array: a_array as usize,
            a_type,
            lda,
            b_array: b_array as usize,
            b_type,
            ldb,
            beta: copy_scalar(beta, compute_type),
            c_array: c_array as usize,
            c_type,
            ldc,
            batch_count,
            compute_type,
            algo,
        },
    );
}

#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn record_gemm_strided_batched_ex(
    handle: usize,
    transa: i32,
    transb: i32,
    m: i32,
    n: i32,
    k: i32,
    alpha: *const c_void,
    a: *const c_void,
    a_type: i32,
    lda: i32,
    stride_a: i64,
    b: *const c_void,
    b_type: i32,
    ldb: i32,
    stride_b: i64,
    beta: *const c_void,
    c: *mut c_void,
    c_type: i32,
    ldc: i32,
    stride_c: i64,
    batch_count: i32,
    compute_type: i32,
    algo: i32,
) {
    submit(
        KIND_GEMM_STRIDED_BATCHED_EX,
        &GemmStridedBatchedExCall {
            handle,
            transa,
            transb,
            m,
            n,
            k,
            alpha: copy_scalar(alpha, compute_type),
            a: a as usize,
            a_type,
            lda,
            stride_a,
            b: b as usize,
            b_type,
            ldb,
            stride_b,
            beta: copy_scalar(beta, compute_type),
            c: c as usize,
            c_type,
            ldc,
            stride_c,
            batch_count,
            compute_type,
            algo,
        },
    );
}

pub(crate) unsafe fn record_gemv_m1(
    dtype: i32,
    w: *const c_void,
    x: *const c_void,
    y: *mut c_void,
    n: i32,
    k: i32,
    ldw: i32,
    inc_y: i32,
    alpha: f32,
    beta: f32,
) {
    submit(
        KIND_GEMV_M1,
        &GemvM1Call {
            dtype,
            w: w as usize,
            x: x as usize,
            y: y as usize,
            n,
            k,
            ldw,
            inc_y,
            alpha,
            beta,
        },
    );
}

/// Replay entry point called by `nvcuda.dll`'s graph launcher.
#[no_mangle]
pub unsafe extern "C" fn zluda_blas_graph_replay(
    kind: u32,
    payload: *const u8,
    len: usize,
    stream: *mut c_void,
) -> i32 {
    if payload.is_null() {
        return 1;
    }
    let rocm = match crate::r#impl::rocblas() {
        Ok(rocm) => rocm,
        Err(_) => return 2,
    };
    let hip_stream = hip_runtime_sys::hipStream_t(stream as *mut hip_runtime_sys::ihipStream_t);

    macro_rules! replay {
        ($ty:ty, $f:expr) => {{
            if len < std::mem::size_of::<$ty>() {
                return 1;
            }
            let call = &*(payload as *const $ty);
            let handle =
                rocblas_sys::rocblas_handle(call.handle as *mut rocblas_sys::_rocblas_handle);
            if rocm.rocblas_set_stream(handle, hip_stream).is_err() {
                return 3;
            }
            if ($f)(handle, call).is_err() {
                return 4;
            }
            0
        }};
    }

    if kind == KIND_GEMV_M1 {
        if len < std::mem::size_of::<GemvM1Call>() {
            return 1;
        }
        let call = &*(payload as *const GemvM1Call);
        let dtype = match crate::gemv::dtype_from_rocblas(rocblas_sys::rocblas_datatype(
            call.dtype as u32,
        )) {
            Some(dtype) => dtype,
            None => return 2,
        };
        if crate::gemv::launch(
            hip_stream,
            dtype,
            call.w as *const c_void,
            call.x as *const c_void,
            call.y as *mut c_void,
            call.n,
            call.k,
            call.ldw,
            call.inc_y,
            call.alpha,
            call.beta,
        )
        .is_err()
        {
            return 4;
        }
        return 0;
    }

    match kind {
        KIND_GEMM_EX => replay!(GemmExCall, |handle: rocblas_sys::rocblas_handle, call: &GemmExCall| rocm.rocblas_gemm_ex(
            handle,
            rocblas_sys::rocblas_operation(call.transa as u32),
            rocblas_sys::rocblas_operation(call.transb as u32),
            call.m,
            call.n,
            call.k,
            call.alpha.as_ptr() as *const c_void,
            call.a as *const c_void,
            rocblas_sys::rocblas_datatype(call.a_type as u32),
            call.lda,
            call.b as *const c_void,
            rocblas_sys::rocblas_datatype(call.b_type as u32),
            call.ldb,
            call.beta.as_ptr() as *const c_void,
            call.c as *mut c_void,
            rocblas_sys::rocblas_datatype(call.c_type as u32),
            call.ldc,
            call.c as *mut c_void,
            rocblas_sys::rocblas_datatype(call.c_type as u32),
            call.ldc,
            rocblas_sys::rocblas_datatype(call.compute_type as u32),
            rocblas_sys::rocblas_gemm_algo(call.algo as u32),
            0,
            0,
        )),
        KIND_HGEMM => replay!(HgemmCall, |handle: rocblas_sys::rocblas_handle, call: &HgemmCall| rocm.rocblas_hgemm(
            handle,
            rocblas_sys::rocblas_operation(call.transa as u32),
            rocblas_sys::rocblas_operation(call.transb as u32),
            call.m,
            call.n,
            call.k,
            call.alpha.as_ptr() as *const rocblas_sys::rocblas_half,
            call.a as *const rocblas_sys::rocblas_half,
            call.lda,
            call.b as *const rocblas_sys::rocblas_half,
            call.ldb,
            call.beta.as_ptr() as *const rocblas_sys::rocblas_half,
            call.c as *mut rocblas_sys::rocblas_half,
            call.ldc,
        )),
        KIND_SGEMM => replay!(SgemmCall, |handle: rocblas_sys::rocblas_handle, call: &SgemmCall| rocm.rocblas_sgemm(
            handle,
            rocblas_sys::rocblas_operation(call.transa as u32),
            rocblas_sys::rocblas_operation(call.transb as u32),
            call.m,
            call.n,
            call.k,
            call.alpha.as_ptr() as *const f32,
            call.a as *const f32,
            call.lda,
            call.b as *const f32,
            call.ldb,
            call.beta.as_ptr() as *const f32,
            call.c as *mut f32,
            call.ldc,
        )),
        KIND_SGEMM_STRIDED_BATCHED => replay!(SgemmStridedBatchedCall, |handle: rocblas_sys::rocblas_handle, call: &SgemmStridedBatchedCall| rocm.rocblas_sgemm_strided_batched(
                handle,
                rocblas_sys::rocblas_operation(call.transa as u32),
                rocblas_sys::rocblas_operation(call.transb as u32),
                call.m,
                call.n,
                call.k,
                call.alpha.as_ptr() as *const f32,
                call.a as *const f32,
                call.lda,
                call.stride_a,
                call.b as *const f32,
                call.ldb,
                call.stride_b,
                call.beta.as_ptr() as *const f32,
                call.c as *mut f32,
                call.ldc,
                call.stride_c,
                call.batch_count,
            )
        ),
        KIND_GEMM_BATCHED_EX => replay!(GemmBatchedExCall, |handle: rocblas_sys::rocblas_handle, call: &GemmBatchedExCall| rocm.rocblas_gemm_batched_ex(
            handle,
            rocblas_sys::rocblas_operation(call.transa as u32),
            rocblas_sys::rocblas_operation(call.transb as u32),
            call.m,
            call.n,
            call.k,
            call.alpha.as_ptr() as *const c_void,
            call.a_array as *const c_void,
            rocblas_sys::rocblas_datatype(call.a_type as u32),
            call.lda,
            call.b_array as *const c_void,
            rocblas_sys::rocblas_datatype(call.b_type as u32),
            call.ldb,
            call.beta.as_ptr() as *const c_void,
            call.c_array as *const c_void,
            rocblas_sys::rocblas_datatype(call.c_type as u32),
            call.ldc,
            call.c_array as *mut c_void,
            rocblas_sys::rocblas_datatype(call.c_type as u32),
            call.ldc,
            call.batch_count,
            rocblas_sys::rocblas_datatype(call.compute_type as u32),
            rocblas_sys::rocblas_gemm_algo(call.algo as u32),
            -1,
            0,
        )),
        KIND_GEMM_STRIDED_BATCHED_EX => replay!(GemmStridedBatchedExCall, |handle: rocblas_sys::rocblas_handle, call: &GemmStridedBatchedExCall| rocm.rocblas_gemm_strided_batched_ex(
                handle,
                rocblas_sys::rocblas_operation(call.transa as u32),
                rocblas_sys::rocblas_operation(call.transb as u32),
                call.m,
                call.n,
                call.k,
                call.alpha.as_ptr() as *const c_void,
                call.a as *const c_void,
                rocblas_sys::rocblas_datatype(call.a_type as u32),
                call.lda,
                call.stride_a,
                call.b as *const c_void,
                rocblas_sys::rocblas_datatype(call.b_type as u32),
                call.ldb,
                call.stride_b,
                call.beta.as_ptr() as *const c_void,
                call.c as *const c_void,
                rocblas_sys::rocblas_datatype(call.c_type as u32),
                call.ldc,
                call.stride_c,
                call.c as *mut c_void,
                rocblas_sys::rocblas_datatype(call.c_type as u32),
                call.ldc,
                call.stride_c,
                call.batch_count,
                rocblas_sys::rocblas_datatype(call.compute_type as u32),
                rocblas_sys::rocblas_gemm_algo(call.algo as u32),
                -1,
                0,
            )
        ),
        KIND_GEMV_M1 => {
            // Handled before the replay! arms: this payload has no handle.
            1
        }
        _ => 1,
    }
}






