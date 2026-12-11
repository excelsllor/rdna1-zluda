use hip_runtime_sys::*;
use std::collections::HashSet;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

/// Events that were recorded while a stream capture was active. Waiting on such
/// an event from a non-capturing stream is an implicit-capture violation: HIP
/// reports `hipErrorStreamCaptureImplicit` on the next capture query and the
/// vendor runtime corrupts the capture (access violation inside
/// `hipStreamEndCapture`). PyTorch's autograd engine does exactly this when a
/// backward pass is captured (it synchronizes the caller's default stream with
/// an event recorded on the capturing stream); the wait is meaningless outside
/// the captured graph, so ZLUDA drops it.
fn capture_events() -> &'static Mutex<HashSet<usize>> {
    static CAPTURE_EVENTS: OnceLock<Mutex<HashSet<usize>>> = OnceLock::new();
    CAPTURE_EVENTS.get_or_init(|| Mutex::new(HashSet::new()))
}

pub(crate) fn note_event_recorded(event: hipEvent_t) {
    let key = event as usize;
    let mut events = capture_events()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if capture_in_progress() {
        events.insert(key);
    } else {
        events.remove(&key);
    }
}

pub(crate) fn forget_event(event: hipEvent_t) {
    let key = event as usize;
    let mut events = capture_events()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    events.remove(&key);
}

fn is_capture_event(event: hipEvent_t) -> bool {
    let key = event as usize;
    let events = capture_events()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    events.contains(&key)
}

/// Number of stream captures currently in progress. ZLUDA keeps this counter
/// so that unrelated driver entry points (notably the zero-fill performed by
/// `cuMemAlloc` in `memory.rs`) can avoid issuing stream operations on other
/// streams while a capture is active: HIP's global capture mode treats such
/// calls as implicit-capture violations and the vendor runtime can corrupt the
/// capture (observed as an access violation inside `hipStreamEndCapture` when
/// capturing an autograd backward pass). CUDA itself allows `cudaMalloc`
/// during capture; the allocation content is undefined, so the zero-fill is
/// simply skipped for the duration of the capture.
static ACTIVE_CAPTURES: AtomicUsize = AtomicUsize::new(0);

pub(crate) fn capture_in_progress() -> bool {
    ACTIVE_CAPTURES.load(Ordering::Relaxed) > 0
}

pub(crate) fn synchronize(stream: hipStream_t) -> hipError_t {
    unsafe { hipStreamSynchronize(stream) }
}

pub(crate) fn create(stream: *mut hipStream_t, flags: ::core::ffi::c_uint) -> hipError_t {
    unsafe { hipStreamCreateWithFlags(stream, flags) }
}

pub(crate) fn create_with_priority(
    stream: *mut hipStream_t,
    flags: ::core::ffi::c_uint,
    priority: ::core::ffi::c_int,
) -> hipError_t {
    unsafe { hipStreamCreateWithPriority(stream, flags, priority) }
}

pub(crate) fn destroy_v2(stream: hipStream_t) -> hipError_t {
    unsafe { hipStreamDestroy(stream) }
}

pub(crate) fn begin_capture(stream: hipStream_t) -> hipError_t {
    crate::r#impl::graph::capture_begin(stream);
    // legacy (non-v2) cuStreamBeginCapture has no mode argument; CUDA uses
    // CU_STREAM_CAPTURE_MODE_GLOBAL semantics for it.
    let result = unsafe { hipStreamBeginCapture(stream, hipStreamCaptureMode(0)) };
    if result.is_ok() {
        ACTIVE_CAPTURES.fetch_add(1, Ordering::Relaxed);
    }
    result
}
pub(crate) fn begin_capture_v2(stream: hipStream_t, mode: hipStreamCaptureMode) -> hipError_t {
    crate::r#impl::graph::capture_begin(stream);
    let result = unsafe { hipStreamBeginCapture(stream, mode) };
    if result.is_ok() {
        ACTIVE_CAPTURES.fetch_add(1, Ordering::Relaxed);
    }
    result
}

pub(crate) fn end_capture(stream: hipStream_t, graph: *mut hipGraph_t) -> hipError_t {
    let result = unsafe { hipStreamEndCapture(stream, graph) };
    if result.is_ok() {
        crate::r#impl::graph::capture_end(unsafe { *graph });
    } else {
        crate::r#impl::graph::capture_abort();
    }
    if result.is_ok() {
        ACTIVE_CAPTURES.fetch_sub(1, Ordering::Relaxed);
    }
    result
}

pub(crate) fn is_capturing(
    stream: hipStream_t,
    capture_status: *mut hipStreamCaptureStatus,
) -> hipError_t {
    unsafe { hipStreamIsCapturing(stream, capture_status) }
}

pub(crate) fn get_capture_info(
    stream: hipStream_t,
    capture_status: *mut hipStreamCaptureStatus,
    id: *mut ::core::ffi::c_ulonglong,
) -> hipError_t {
    unsafe { hipStreamGetCaptureInfo(stream, capture_status, id) }
}
pub(crate) fn get_capture_info_v2(
    stream: hipStream_t,
    capture_status: *mut hipStreamCaptureStatus,
    id: *mut ::core::ffi::c_ulonglong,
    graph_out: *mut hipGraph_t,
    dependencies_out: *mut *const hipGraphNode_t,
    num_dependencies_out: *mut usize,
) -> hipError_t {
    unsafe {
        hipStreamGetCaptureInfo_v2(
            stream,
            capture_status,
            id,
            graph_out,
            dependencies_out,
            num_dependencies_out,
        )
    }
}

pub(crate) fn get_capture_info_v3(
    stream: hipStream_t,
    capture_status_out: *mut hipStreamCaptureStatus,
    id_out: *mut ::core::ffi::c_ulonglong,
    graph_out: *mut hipGraph_t,
    dependencies_out: *mut *const hipGraphNode_t,
    edge_data_out: *mut *const cuda_types::cuda::CUgraphEdgeData,
    num_dependencies_out: *mut usize,
) -> hipError_t {
    if !edge_data_out.is_null() {
        return hipError_t::ErrorNotSupported;
    }
    unsafe {
        hipStreamGetCaptureInfo_v2(
            stream,
            capture_status_out,
            id_out,
            graph_out,
            dependencies_out,
            num_dependencies_out,
        )
    }
}

pub(crate) fn wait_event(
    stream: hipStream_t,
    event: hipEvent_t,
    flags: ::core::ffi::c_uint,
) -> hipError_t {
    if is_capture_event(event) {
        // See capture_events(): joining the capture stream from outside the
        // capture is invalid in HIP; the event only orders nodes inside the
        // captured graph, so dropping the wait preserves observable semantics.
        return Ok(());
    }
    if ACTIVE_CAPTURES.load(Ordering::Relaxed) > 0 {
        crate::r#impl::graph::mark_unsupported(stream);
    }
    unsafe { hipStreamWaitEvent(stream, event, flags) }
}

pub(crate) fn query(stream: hipStream_t) -> hipError_t {
    unsafe { hipStreamQuery(stream) }
}


