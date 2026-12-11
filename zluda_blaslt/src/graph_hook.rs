//! Capture-time recording of rocBLAS fallback GEMMs for ZLUDA's CUDA graph
//! replay.
//!
//! cuBLASLt calls land in [`crate::rocblas::gemm`], which launches rocBLAS
//! kernels directly through HIP. ZLUDA's `nvcuda.dll` only sees launches made
//! through the CUDA driver API, so during a capture each GEMM is recorded as
//! an opaque payload and replayed by calling back into this DLL.

use std::ffi::c_void;
use std::sync::OnceLock;

type CapturingFn = unsafe extern "C" fn() -> u32;
type RecordFn = unsafe extern "C" fn(u32, u32, *const u8, usize) -> u32;

extern "system" {
    fn GetModuleHandleA(module_name: *const u8) -> *mut c_void;
    fn GetProcAddress(module: *mut c_void, proc_name: *const u8) -> *mut c_void;
}

/// `target` value that selects this DLL in `nvcuda.dll`.
const TARGET_BLASLT: u32 = 2;
const KIND_GEMM: u32 = 1;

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

/// One [`crate::rocblas::gemm`] call with all scalar arguments by value.
///
/// The nvcuda side treats this as opaque bytes; the layout is private to this
/// DLL.
#[repr(C)]
pub(crate) struct GemmCall {
    trans_a: i32,
    trans_b: i32,
    m: i32,
    n: i32,
    k: i32,
    alpha: [u8; 8],
    a: usize,
    a_type: i32,
    lda: i32,
    b: usize,
    b_type: i32,
    ldb: i32,
    beta: [u8; 8],
    c: usize,
    c_type: i32,
    ldc: i32,
    d: usize,
    d_type: i32,
    ldd: i32,
    compute_type: i32,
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
pub(crate) unsafe fn record_gemm(
    trans_a: i32,
    trans_b: i32,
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
    c: *const c_void,
    c_type: i32,
    ldc: i32,
    d: *mut c_void,
    d_type: i32,
    ldd: i32,
    compute_type: i32,
) {
    let Some(hooks) = hooks() else {
        return;
    };
    let call = GemmCall {
        trans_a,
        trans_b,
        m,
        n,
        k,
        alpha: copy_scalar(alpha, compute_type),
        a: a as usize,
        a_type,
        lda,
        b: b as usize,
        b_type,
        ldb,
        beta: copy_scalar(beta, compute_type),
        c: c as usize,
        c_type,
        ldc,
        d: d as usize,
        d_type,
        ldd,
        compute_type,
    };
    let payload = std::slice::from_raw_parts(
        &call as *const GemmCall as *const u8,
        std::mem::size_of::<GemmCall>(),
    );
    (hooks.record)(TARGET_BLASLT, KIND_GEMM, payload.as_ptr(), payload.len());
}

/// Replay entry point called by `nvcuda.dll`'s graph launcher.
#[no_mangle]
pub unsafe extern "C" fn zluda_blaslt_graph_replay(
    kind: u32,
    payload: *const u8,
    len: usize,
    stream: *mut c_void,
) -> i32 {
    if kind != KIND_GEMM || payload.is_null() || len < std::mem::size_of::<GemmCall>() {
        return 1;
    }
    let call = &*(payload as *const GemmCall);
    crate::rocblas::gemm(
        call.trans_a,
        call.trans_b,
        call.m,
        call.n,
        call.k,
        call.alpha.as_ptr() as *const c_void,
        call.a as *const c_void,
        call.a_type,
        call.lda,
        call.b as *const c_void,
        call.b_type,
        call.ldb,
        call.beta.as_ptr() as *const c_void,
        call.c as *const c_void,
        call.c_type,
        call.ldc,
        call.d as *mut c_void,
        call.d_type,
        call.ldd,
        call.compute_type,
        stream,
    )
    .map(|_| 0)
    .unwrap_or(2)
}
