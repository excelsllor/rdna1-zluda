//! Capture-time recording of rocBLAS GEMMs for ZLUDA's CUDA graph replay.
//!
//! ZLUDA's `nvcuda.dll` replays captured graphs by re-issuing the recorded
//! operations itself. HIP kernels launched through the CUDA driver API are
//! visible to it, but the kernels rocBLAS launches from this DLL are not, so
//! while a capture is active every rocBLAS GEMM is additionally recorded here
//! as an opaque payload and later replayed by calling back into this DLL on
//! the replay stream.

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
pub(crate) struct GemmExCall {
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
    let Some(hooks) = hooks() else {
        return;
    };
    let call = GemmExCall {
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
    };
    let payload = std::slice::from_raw_parts(
        &call as *const GemmExCall as *const u8,
        std::mem::size_of::<GemmExCall>(),
    );
    (hooks.record)(TARGET_BLAS, KIND_GEMM_EX, payload.as_ptr(), payload.len());
}

/// Replay entry point called by `nvcuda.dll`'s graph launcher.
#[no_mangle]
pub unsafe extern "C" fn zluda_blas_graph_replay(
    kind: u32,
    payload: *const u8,
    len: usize,
    stream: *mut c_void,
) -> i32 {
    if kind != KIND_GEMM_EX || payload.is_null() || len < std::mem::size_of::<GemmExCall>() {
        return 1;
    }
    let call = &*(payload as *const GemmExCall);
    let rocm = match crate::r#impl::rocblas() {
        Ok(rocm) => rocm,
        Err(_) => return 2,
    };
    let handle = rocblas_sys::rocblas_handle(call.handle as *mut rocblas_sys::_rocblas_handle);
    let hip_stream = hip_runtime_sys::hipStream_t(stream as *mut hip_runtime_sys::ihipStream_t);
    if rocm.rocblas_set_stream(handle, hip_stream).is_err() {
        return 3;
    }
    let status = rocm.rocblas_gemm_ex(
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
    );
    if status.is_err() {
        return 4;
    }
    0
}
