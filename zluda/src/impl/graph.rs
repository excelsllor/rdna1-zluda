use cuda_types::cuda::{CUerror, CUgraphExecUpdateResult, CUresult, CUresultConsts};
use dark_api::FunctionArgInfo;
use hip_runtime_sys::*;
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{Arc, Mutex, OnceLock};
use zluda_common::FromCuda;

pub(crate) unsafe fn create(graph: &mut hipGraph_t, flags: ::core::ffi::c_uint) -> hipError_t {
    // cuGraphCreate -> hipGraphCreate (driver-side empty graph object)
    hipGraphCreate(graph, flags)
}

pub(crate) unsafe fn destroy(graph: hipGraph_t) -> hipError_t {
    hipGraphDestroy(graph)
}

/// Kernel arguments copied while a stream capture is active.
enum KernelArgs {
    /// One heap buffer per kernel argument (cudart-style `kernelParams` array).
    /// `pointers` is built once when the launch is recorded; the buffers are
    /// owned by this value, so their addresses stay valid for every replay and
    /// no per-replay allocation is needed.
    Array {
        buffers: Vec<Vec<u8>>,
        pointers: Vec<*mut c_void>,
    },
    /// A CUDA packed-argument buffer (`CU_LAUNCH_PARAM_BUFFER_POINTER` protocol).
    Packed { buffer: Vec<u8>, extra: [usize; 5] },
}

/// Library DLL whose work was captured through a different CUDA shim
/// (`cublas64_*.dll` / `cublasLt64_*.dll`).
///
/// Those shims call rocBLAS directly, so their kernels are invisible to
/// [`record_launch`] but present in the vendor graph. They record an opaque
/// payload through [`zluda_graph_record_library`] and replay it by calling
/// back into the shim that produced it.
#[derive(Clone, Copy)]
enum LibraryTarget {
    Blas,
    BlasLt,
}

impl LibraryTarget {
    fn from_u32(value: u32) -> Option<Self> {
        match value {
            1 => Some(Self::Blas),
            2 => Some(Self::BlasLt),
            _ => None,
        }
    }

    fn replay_export(self) -> &'static [u8] {
        match self {
            Self::Blas => b"zluda_blas_graph_replay\0",
            Self::BlasLt => b"zluda_blaslt_graph_replay\0",
        }
    }

    fn modules(self) -> &'static [&'static [u8]] {
        match self {
            Self::Blas => &[
                b"cublas64_11.dll\0",
                b"cublas64_12.dll\0",
                b"cublas64_13.dll\0",
                b"cublas.dll\0",
            ],
            Self::BlasLt => &[
                b"cublasLt64_11.dll\0",
                b"cublasLt64_12.dll\0",
                b"cublasLt64_13.dll\0",
                b"cublaslt.dll\0",
            ],
        }
    }
}

/// One captured operation, replayed by [`launch`].
///
/// ZLUDA records the launches itself instead of reading them back out of the
/// HIP graph: `hipGraphKernelNodeGetParams` is documented as beta API, and on
/// the RDNA1 Windows runtime its `kernelParams` array is not launch-ready
/// (replaying it through `hipModuleLaunchKernel` crashes with 0xC0000005).
///
/// Replaying the captured graph through `hipGraphLaunch` costs tens of
/// microseconds per node on this runtime, which made training-step graphs
/// several times slower than eager execution, so ZLUDA re-executes the
/// recorded operations with ordinary HIP launches instead.
enum Command {
    Kernel {
        name: String,
        func: hipFunction_t,
        grid: [u32; 3],
        block: [u32; 3],
        shared_mem_bytes: u32,
        args: KernelArgs,
    },
    Memcpy {
        dst: *mut c_void,
        src: *const c_void,
        size: usize,
        kind: hipMemcpyKind,
    },
    Memset {
        dst: hipDeviceptr_t,
        element_size: u32,
        value: u32,
        width: usize,
    },
    Library {
        target: LibraryTarget,
        kind: u32,
        payload: Vec<u8>,
    },
}

// Raw pointers are only read during replay. Captured argument bytes are owned
// by the plan; device buffers and host staging buffers stay alive for as long
// as the executable graph does (an H2D memcpy node re-reads its source buffer
// on every replay, as CUDA semantics require).
unsafe impl Send for Command {}
unsafe impl Sync for Command {}

struct Plan(Vec<Command>);

unsafe impl Send for Plan {}
unsafe impl Sync for Plan {}

struct Recorder {
    stream: usize,
    commands: Vec<Command>,
    unsupported: bool,
}

fn recorder() -> &'static Mutex<Option<Recorder>> {
    static RECORDER: OnceLock<Mutex<Option<Recorder>>> = OnceLock::new();
    RECORDER.get_or_init(|| Mutex::new(None))
}

/// Returns 1 while a capture that ZLUDA plans to replay is active.
///
/// The CUDA shim DLLs (`cublas64_*.dll`, `cublasLt64_*.dll`) call this before
/// launching rocBLAS work: such kernels are invisible to [`record_launch`]
/// because they go straight to HIP, so they must be recorded explicitly,
/// otherwise the recorded plan cannot reproduce the vendor graph.
#[no_mangle]
pub extern "C" fn zluda_graph_is_capturing() -> u32 {
    if replay_disabled() {
        return 0;
    }
    match recorder().lock() {
        Ok(slot) => u32::from(slot.is_some()),
        Err(_) => 0,
    }
}

/// Append one opaque library operation to the capture plan.
///
/// `target` is 1 for cublas and 2 for cublasLt; `kind` and `payload` are
/// defined by the shim that calls this. The payload is copied, so the caller
/// may free it immediately. Returns 0 when recorded.
#[no_mangle]
pub unsafe extern "C" fn zluda_graph_record_library(
    target: u32,
    kind: u32,
    payload: *const u8,
    len: usize,
) -> u32 {
    if replay_disabled() || (payload.is_null() && len != 0) {
        return 1;
    }
    let Some(target) = LibraryTarget::from_u32(target) else {
        return 1;
    };
    let bytes = if len == 0 {
        Vec::new()
    } else {
        std::slice::from_raw_parts(payload, len).to_vec()
    };
    let Ok(mut slot) = recorder().lock() else {
        return 1;
    };
    let Some(recorder) = slot.as_mut() else {
        return 1;
    };
    if recorder.unsupported {
        return 1;
    }
    recorder.commands.push(Command::Library {
        target,
        kind,
        payload: bytes,
    });
    0
}

type LibraryReplayFn = unsafe extern "C" fn(u32, *const u8, usize, *mut c_void) -> i32;

/// Resolve the replay entry point of the shim that recorded the operation.
unsafe fn resolve_library_replay(target: LibraryTarget) -> Option<LibraryReplayFn> {
    extern "system" {
        fn GetModuleHandleA(module_name: *const u8) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, proc_name: *const u8) -> *mut c_void;
    }
    for module_name in target.modules() {
        let module = GetModuleHandleA(module_name.as_ptr());
        if module.is_null() {
            continue;
        }
        let proc = GetProcAddress(module, target.replay_export().as_ptr());
        if !proc.is_null() {
            return Some(std::mem::transmute::<*mut c_void, LibraryReplayFn>(proc));
        }
    }
    None
}

/// Resolve the replay entry point once per shim: a `GetProcAddress` per command
/// costs several microseconds and would dominate large plans (thousands of
/// library calls).
fn cached_library_replay(target: LibraryTarget) -> Option<LibraryReplayFn> {
    static BLAS: OnceLock<Option<LibraryReplayFn>> = OnceLock::new();
    static BLASLT: OnceLock<Option<LibraryReplayFn>> = OnceLock::new();
    match target {
        LibraryTarget::Blas => *BLAS.get_or_init(|| unsafe { resolve_library_replay(target) }),
        LibraryTarget::BlasLt => *BLASLT.get_or_init(|| unsafe { resolve_library_replay(target) }),
    }
}
/// Plans captured on a `hipGraph_t`, keyed by the graph handle.
fn graph_plans() -> &'static Mutex<HashMap<usize, Arc<Plan>>> {
    static GRAPH_PLANS: OnceLock<Mutex<HashMap<usize, Arc<Plan>>>> = OnceLock::new();
    GRAPH_PLANS.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Plans attached to an executable graph, keyed by the `hipGraphExec_t` handle.
fn exec_plans() -> &'static Mutex<HashMap<usize, Arc<Plan>>> {
    static EXEC_PLANS: OnceLock<Mutex<HashMap<usize, Arc<Plan>>>> = OnceLock::new();
    EXEC_PLANS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn replay_disabled() -> bool {
    // Escape hatch for A/B measurements and for debugging suspected replay
    // problems: ZLUDA_GRAPH_HIP_REPLAY=1 keeps the vendor hipGraphLaunch path.
    static DISABLED: OnceLock<bool> = OnceLock::new();
    *DISABLED.get_or_init(|| std::env::var_os("ZLUDA_GRAPH_HIP_REPLAY").is_some())
}

fn debug_enabled() -> bool {
    static DEBUG: OnceLock<bool> = OnceLock::new();
    *DEBUG.get_or_init(|| std::env::var_os("ZLUDA_GRAPH_DEBUG").is_some())
}

/// Short one-line-per-launch diagnostics (plan used / vendor fallback),
/// independent of the very verbose `ZLUDA_GRAPH_DEBUG` tracing.
fn stats_enabled() -> bool {
    static STATS: OnceLock<bool> = OnceLock::new();
    *STATS.get_or_init(|| std::env::var_os("ZLUDA_GRAPH_STATS").is_some())
}

pub(crate) fn capture_begin(stream: hipStream_t) {
    if replay_disabled() {
        return;
    }
    if let Ok(mut slot) = recorder().lock() {
        *slot = Some(Recorder {
            stream: stream.0 as usize,
            commands: Vec::new(),
            unsupported: false,
        });
    }
}

pub(crate) fn capture_abort() {
    if let Ok(mut slot) = recorder().lock() {
        *slot = None;
    }
}

pub(crate) fn capture_end(graph: hipGraph_t) {
    if replay_disabled() {
        return;
    }
    let commands = match recorder().lock() {
        Ok(mut slot) => slot.take().and_then(|recorder| {
            if recorder.unsupported {
                if debug_enabled() {
                    eprintln!("[graph] capture contains unsupported operations: vendor replay");
                }
                None
            } else {
                Some(recorder.commands)
            }
        }),
        Err(_) => None,
    };
    if let Some(commands) = commands {
        if !unsafe { capture_matches_graph(graph, &commands) } {
            if debug_enabled() {
                eprintln!("[graph] recorded commands do not match the vendor graph: vendor replay");
            }
            return;
        }
        if debug_enabled() || stats_enabled() {
            let kernels = commands
                .iter()
                .filter(|c| matches!(c, Command::Kernel { .. }))
                .count();
            let library = commands
                .iter()
                .filter(|c| matches!(c, Command::Library { .. }))
                .count();
            let copies = commands.iter().filter(|c| matches!(c, Command::Memcpy { .. })).count();
            let sets = commands.iter().filter(|c| matches!(c, Command::Memset { .. })).count();
            eprintln!(
                "[graph] captured {} commands (kernel {kernels}, library {library}, memcpy {copies}, memset {sets})",
                commands.len()
            );
            if stats_enabled() {
                for (index, command) in commands.iter().enumerate() {
                    match command {
                        Command::Kernel {
                            name, grid, block, ..
                        } => {
                            eprintln!(
                                "[graph] cmd {index}: kernel `{name}` grid={grid:?} block={block:?}"
                            )
                        }
                        Command::Memcpy { size, .. } => {
                            eprintln!("[graph] cmd {index}: memcpy size={size}")
                        }
                        Command::Memset { width, .. } => {
                            eprintln!("[graph] cmd {index}: memset width={width}")
                        }
                        Command::Library { kind, payload, .. } => eprintln!(
                            "[graph] cmd {index}: library kind={kind} payload={}",
                            payload.len()
                        ),
                    }
                }
            }
        }
        if let Ok(mut plans) = graph_plans().lock() {
            plans.insert(graph as usize, Arc::new(Plan(commands)));
        }
    }
}

/// Verify that the graph HIP captured contains exactly the operations we
/// recorded at the CUDA API level.
///
/// Library launches (rocBLAS/hipBLASLt, rocFFT, ...) execute kernels through
/// HIP internally, so a stream capture records them in the vendor graph but
/// [`record_launch`] never sees them. Replaying such a graph from our plan
/// would silently skip those kernels (e.g. every `torch.mm`), so a graph whose
/// work-node counts differ from the recorded command counts must stay on the
/// vendor `hipGraphLaunch` path. Wait nodes also disqualify the graph: they
/// encode cross-stream dependencies that our sequential replay cannot model.
unsafe fn capture_matches_graph(graph: hipGraph_t, commands: &[Command]) -> bool {
    let mut node_count = 0usize;
    if hipGraphGetNodes(graph, std::ptr::null_mut(), &mut node_count).is_err() {
        return false;
    }
    let mut nodes: Vec<hipGraphNode_t> = vec![std::mem::zeroed(); node_count];
    let mut returned = node_count;
    if node_count != 0
        && hipGraphGetNodes(graph, nodes.as_mut_ptr(), &mut returned).is_err()
    {
        return false;
    }
    nodes.truncate(returned);
    let (mut kernels, mut copies, mut sets) = (0usize, 0usize, 0usize);
    for node in nodes {
        let mut node_type = hipGraphNodeType(0);
        if hipGraphNodeGetType(node, &mut node_type).is_err() {
            return false;
        }
        if node_type == hipGraphNodeType::hipGraphNodeTypeKernel {
            kernels += 1;
        } else if node_type == hipGraphNodeType::hipGraphNodeTypeMemcpy {
            copies += 1;
        } else if node_type == hipGraphNodeType::hipGraphNodeTypeMemset {
            sets += 1;
        } else if node_type == hipGraphNodeType::hipGraphNodeTypeEmpty
            || node_type == hipGraphNodeType::hipGraphNodeTypeEventRecord
        {
            // No work, and record-only nodes do not change ordering.
        } else {
            return false;
        }
    }
    let recorded_kernels = commands
        .iter()
        .filter(|c| matches!(c, Command::Kernel { .. } | Command::Library { .. }))
        .count();
    let recorded_copies = commands
        .iter()
        .filter(|c| matches!(c, Command::Memcpy { .. }))
        .count();
    let recorded_sets = commands
        .iter()
        .filter(|c| matches!(c, Command::Memset { .. }))
        .count();
    if debug_enabled() {
        eprintln!(
            "[graph] vendor nodes: kernel {kernels}, memcpy {copies}, memset {sets}; recorded: kernel {recorded_kernels}, memcpy {recorded_copies}, memset {recorded_sets}"
        );
    }
    // Kernels launched inside a library call are replayed by that call, so the
    // vendor graph may legitimately contain more kernel nodes than our plan
    // (split-K GEMMs, epilogue kernels, ...). Everything that goes through the
    // CUDA API is recorded, so the vendor graph can never have fewer kernel
    // nodes than we recorded.
    let extra_kernels = kernels.saturating_sub(recorded_kernels);
    if extra_kernels != 0 && debug_enabled() {
        eprintln!(
            "[graph] {extra_kernels} vendor kernel node(s) belong to library calls and are replayed by them"
        );
    }
    let kernels_ok = if strict_graph_counts() {
        kernels == recorded_kernels
    } else {
        kernels >= recorded_kernels
    };
    kernels_ok && copies == recorded_copies && sets == recorded_sets
}

/// `ZLUDA_GRAPH_STRICT=1` restores the exact node-count check (diagnostics).
fn strict_graph_counts() -> bool {
    static STRICT: OnceLock<bool> = OnceLock::new();
    *STRICT.get_or_init(|| std::env::var_os("ZLUDA_GRAPH_STRICT").is_some())
}
/// `ZLUDA_GRAPH_SYNC=1` waits for the replay stream inside `cuGraphLaunch`
/// and prints the GPU time of the plan. Diagnostics only: it serializes the
/// host with the device, so it must not be used for measurements of real work.
fn sync_enabled() -> bool {
    static SYNC: OnceLock<bool> = OnceLock::new();
    *SYNC.get_or_init(|| std::env::var_os("ZLUDA_GRAPH_SYNC").is_some())
}

/// Mark the capture on `stream` as not replayable; the graph then goes through
/// `hipGraphLaunch`. Used for node kinds this recorder does not understand.
pub(crate) fn mark_unsupported(stream: hipStream_t) {
    if replay_disabled() {
        return;
    }
    if let Ok(mut slot) = recorder().lock() {
        if let Some(recorder) = slot.as_mut() {
            if recorder.stream == stream.0 as usize {
                if debug_enabled() {
                    eprintln!("[graph] external wait during capture: vendor replay");
                }
                recorder.unsupported = true;
            }
        }
    }
}

/// Mark any active capture as not replayable (used by operations whose stream
/// is not passed to the wrapper, such as the synchronous copy helpers).
pub(crate) fn mark_unsupported_any() {
    if replay_disabled() {
        return;
    }
    if let Ok(mut slot) = recorder().lock() {
        if let Some(recorder) = slot.as_mut() {
            recorder.unsupported = true;
        }
    }
}

/// Copy kernel arguments out of a launch that happens while capturing.
unsafe fn capture_args(
    kernel_params: *mut *mut c_void,
    extra: *mut *mut c_void,
    arg_info: Option<&[FunctionArgInfo]>,
) -> Option<KernelArgs> {
    if !extra.is_null() {
        let protocol = &*(extra as *const [usize; 5]);
        if protocol[0] != 1 || protocol[2] != 2 || protocol[4] != 0 {
            // Unknown extra convention: let the vendor graph run this capture.
            return None;
        }
        let src = protocol[1] as *const u8;
        let size = protocol[3];
        if src.is_null() && size != 0 {
            return None;
        }
        let mut buffer = vec![0u8; size];
        if size != 0 {
            std::ptr::copy_nonoverlapping(src, buffer.as_mut_ptr(), size);
        }
        let extra = [1, buffer.as_ptr() as usize, 2, buffer.len(), 3];
        return Some(KernelArgs::Packed { buffer, extra });
    }
    let arg_info = arg_info?;
    if kernel_params.is_null() && !arg_info.is_empty() {
        return None;
    }
    let mut arguments = Vec::with_capacity(arg_info.len());
    for (index, info) in arg_info.iter().enumerate() {
        let src = *kernel_params.add(index) as *const u8;
        if src.is_null() {
            return None;
        }
        let size = info.size as usize;
        let mut buffer = vec![0u8; size];
        if size != 0 {
            std::ptr::copy_nonoverlapping(src, buffer.as_mut_ptr(), size);
        }
        arguments.push(buffer);
    }
    let pointers = arguments
        .iter()
        .map(|argument| argument.as_ptr() as *mut c_void)
        .collect();
    Some(KernelArgs::Array {
        buffers: arguments,
        pointers,
    })
}

pub(crate) fn record_launch(
    name: &str,
    func: hipFunction_t,
    grid: [u32; 3],
    block: [u32; 3],
    shared_mem_bytes: u32,
    stream: hipStream_t,
    kernel_params: *mut *mut c_void,
    extra: *mut *mut c_void,
    arg_info: Option<&[FunctionArgInfo]>,
) {
    // Fast path: ordinary launches outside a capture must not pay for the lock
    // or the environment lookups below.
    if !crate::r#impl::stream::capture_in_progress() || replay_disabled() {
        return;
    }
    let Ok(mut slot) = recorder().lock() else {
        return;
    };
    let Some(recorder) = slot.as_mut() else {
        return;
    };
    if recorder.stream != stream.0 as usize || recorder.unsupported {
        return;
    }
    let args = match unsafe { capture_args(kernel_params, extra, arg_info) } {
        Some(args) => args,
        None => {
            if debug_enabled() {
                eprintln!(
                    "[graph] unrecordable launch: extra={:?} kernel_params_null={} arg_info={}",
                    extra,
                    kernel_params.is_null(),
                    arg_info.map(|info| info.len()).unwrap_or(0)
                );
            }
            recorder.unsupported = true;
            return;
        }
    };
    recorder.commands.push(Command::Kernel {
        name: name.to_owned(),
        func,
        grid,
        block,
        shared_mem_bytes,
        args,
    });
}

pub(crate) fn record_memcpy(
    dst: *mut c_void,
    src: *const c_void,
    size: usize,
    kind: hipMemcpyKind,
    stream: hipStream_t,
) {
    // Fast path: ordinary launches outside a capture must not pay for the lock
    // or the environment lookups below.
    if !crate::r#impl::stream::capture_in_progress() || replay_disabled() {
        return;
    }
    let Ok(mut slot) = recorder().lock() else {
        return;
    };
    let Some(recorder) = slot.as_mut() else {
        return;
    };
    if recorder.stream != stream.0 as usize || recorder.unsupported {
        return;
    }
    recorder.commands.push(Command::Memcpy {
        dst,
        src,
        size,
        kind,
    });
}

pub(crate) fn record_memset(
    dst: hipDeviceptr_t,
    element_size: u32,
    value: u32,
    width: usize,
    stream: hipStream_t,
) {
    // Fast path: ordinary launches outside a capture must not pay for the lock
    // or the environment lookups below.
    if !crate::r#impl::stream::capture_in_progress() || replay_disabled() {
        return;
    }
    let Ok(mut slot) = recorder().lock() else {
        return;
    };
    let Some(recorder) = slot.as_mut() else {
        return;
    };
    if recorder.stream != stream.0 as usize || recorder.unsupported {
        return;
    }
    recorder.commands.push(Command::Memset {
        dst,
        element_size,
        value,
        width,
    });
}

unsafe fn replay(plan: &Plan, stream: hipStream_t) -> hipError_t {
    let debug = debug_enabled();
    let slow_trace = std::env::var_os("ZLUDA_GRAPH_STATS")
        .map(|value| value == "2")
        .unwrap_or(false);
    let replay_start = std::time::Instant::now();
    let gpu_trace = std::env::var_os("ZLUDA_GRAPH_STATS")
        .map(|value| value == "3")
        .unwrap_or(false);
    let mut gpu_events: Vec<(hipEvent_t, hipEvent_t)> = Vec::new();
    for (index, command) in plan.0.iter().enumerate() {
        let command_start = std::time::Instant::now();
        let mut gpu_start: hipEvent_t = std::ptr::null_mut();
        let mut gpu_end: hipEvent_t = std::ptr::null_mut();
        if gpu_trace {
            hipEventCreate(&mut gpu_start);
            hipEventCreate(&mut gpu_end);
            hipEventRecord(gpu_start, stream);
        }
        let result = match command {
            Command::Kernel {
                name: _,
                func,
                grid,
                block,
                shared_mem_bytes,
                args,
            } => {
                if debug {
                    eprintln!("[graph] replay #{} kernel", index);
                }
                match args {
                    KernelArgs::Array { pointers, .. } => hipModuleLaunchKernel(
                        *func,
                        grid[0],
                        grid[1],
                        grid[2],
                        block[0],
                        block[1],
                        block[2],
                        *shared_mem_bytes,
                        stream,
                        pointers.as_ptr() as *mut *mut c_void,
                        std::ptr::null_mut(),
                    ),
                    KernelArgs::Packed { extra, .. } => hipModuleLaunchKernel(
                        *func,
                        grid[0],
                        grid[1],
                        grid[2],
                        block[0],
                        block[1],
                        block[2],
                        *shared_mem_bytes,
                        stream,
                        std::ptr::null_mut(),
                        extra.as_ptr() as *mut *mut c_void,
                    ),
                }
            }
            Command::Memcpy {
                dst,
                src,
                size,
                kind,
            } => {
                if debug {
                    eprintln!(
                        "[graph] replay #{} memcpy kind={:?} size={} src={:?} dst={:?}",
                        index, kind, size, src, dst
                    );
                }
                hipMemcpyAsync(*dst, *src, *size, *kind, stream)
            }
            Command::Memset {
                dst,
                element_size,
                value,
                width,
            } => {
                if debug {
                    eprintln!("[graph] replay #{} memset {}", index, width);
                }
                match *element_size {
                    1 => hipMemsetD8Async(*dst, *value as u8, *width, stream),
                    2 => hipMemsetD16Async(*dst, *value as u16, *width, stream),
                    4 => hipMemsetD32Async(*dst, *value as i32, *width, stream),
                    _ => hipError_t::ErrorInvalidValue,
                }
            }
            Command::Library {
                target,
                kind,
                payload,
            } => {
                if debug {
                    eprintln!(
                        "[graph] replay #{} library kind={} payload={}",
                        index,
                        kind,
                        payload.len()
                    );
                }
                match cached_library_replay(*target) {
                    Some(callback) => {
                        // The payload layout is private to the shim that
                        // recorded it; it re-issues the same rocBLAS call on
                        // the replay stream.
                        let status =
                            callback(*kind, payload.as_ptr(), payload.len(), stream.0 as *mut c_void);
                        if status != 0 {
                            if debug {
                                eprintln!("[graph] library replay failed: status={status}");
                            }
                            return hipError_t::ErrorInvalidValue;
                        }
                        Ok(())
                    }
                    None => {
                        if debug {
                            eprintln!("[graph] library replay entry point not found");
                        }
                        return hipError_t::ErrorInvalidValue;
                    }
                }
            }
        };
        if gpu_trace {
            hipEventRecord(gpu_end, stream);
            gpu_events.push((gpu_start, gpu_end));
        }
        if slow_trace {
            let micros = command_start.elapsed().as_secs_f64() * 1e6;
            if micros > 5.0 {
                eprintln!("[graph] replay #{index} took {micros:.1} us");
            }
        }
        if result.is_err() {
            return result;
        }
    }
    if gpu_trace {
        if let Some((_, last_end)) = gpu_events.last() {
            hipEventSynchronize(*last_end);
        }
        let mut total_ms = 0.0f32;
        for (index, (start, end)) in gpu_events.iter().enumerate() {
            let mut ms = 0.0f32;
            if hipEventElapsedTime(&mut ms, *start, *end).is_ok() {
                total_ms += ms;
                if ms >= 0.01 {
                    eprintln!("[graph] gpu #{index} {ms:.3} ms");
                }
            }
        }
        eprintln!("[graph] replay gpu total {total_ms:.3} ms");
        for (start, end) in gpu_events.drain(..) {
            hipEventDestroy(start);
            hipEventDestroy(end);
        }
    }
    if slow_trace || sync_enabled() {
        let cpu_ms = replay_start.elapsed().as_secs_f64() * 1e3;
        eprintln!("[graph] replay cpu total {cpu_ms:.3} ms");
        if sync_enabled() {
            let sync_start = std::time::Instant::now();
            let _ = hipStreamSynchronize(stream);
            let gpu_ms = sync_start.elapsed().as_secs_f64() * 1e3;
            eprintln!("[graph] replay gpu (synced) {gpu_ms:.3} ms, total {:.3} ms", cpu_ms + gpu_ms);
        }
    }
    Ok(())
}

pub(crate) unsafe fn exec_destroy(graph_exec: hipGraphExec_t) -> hipError_t {
    if let Ok(mut plans) = exec_plans().lock() {
        plans.remove(&(graph_exec as usize));
    }
    hipGraphExecDestroy(graph_exec)
}
pub(crate) fn exec_update_v2(
    h_graph_exec: hipGraphExec_t,
    h_graph: hipGraph_t,
    result_info: &mut cuda_types::cuda::CUgraphExecUpdateResultInfo,
) -> CUresult {
    // The topology may change, so the recorded plan is no longer valid; the
    // updated executable graph falls back to the vendor launcher.
    if let Ok(mut plans) = exec_plans().lock() {
        plans.remove(&(h_graph_exec as usize));
    }
    let mut h_error_node: hipGraphNode_t = unsafe { std::mem::zeroed() };
    let mut update_result: hipGraphExecUpdateResult = hipGraphExecUpdateResult(0);
    unsafe { hipGraphExecUpdate(h_graph_exec, h_graph, &mut h_error_node, &mut update_result) }?;

    // We use FromCuda here instead of transmute in case our hipGraphNode_t representation changes
    // in the future.
    let error_node: *mut hipGraphNode_t =
        FromCuda::<_, CUerror>::from_cuda(&std::ptr::from_mut(&mut result_info.errorNode))?;
    let error_from_node: *mut hipGraphNode_t =
        FromCuda::<_, CUerror>::from_cuda(&std::ptr::from_mut(&mut result_info.errorFromNode))?;
    unsafe { *error_node = h_error_node };
    unsafe { *error_from_node = h_error_node };

    result_info.errorFromNode = result_info.errorNode;
    result_info.result = match update_result {
        hipGraphExecUpdateResult::hipGraphExecUpdateSuccess => {
            CUgraphExecUpdateResult::CU_GRAPH_EXEC_UPDATE_SUCCESS
        }
        hipGraphExecUpdateResult::hipGraphExecUpdateError => {
            CUgraphExecUpdateResult::CU_GRAPH_EXEC_UPDATE_ERROR
        }
        hipGraphExecUpdateResult::hipGraphExecUpdateErrorTopologyChanged => {
            CUgraphExecUpdateResult::CU_GRAPH_EXEC_UPDATE_ERROR_TOPOLOGY_CHANGED
        }
        hipGraphExecUpdateResult::hipGraphExecUpdateErrorNodeTypeChanged => {
            CUgraphExecUpdateResult::CU_GRAPH_EXEC_UPDATE_ERROR_NODE_TYPE_CHANGED
        }
        hipGraphExecUpdateResult::hipGraphExecUpdateErrorFunctionChanged => {
            CUgraphExecUpdateResult::CU_GRAPH_EXEC_UPDATE_ERROR_FUNCTION_CHANGED
        }
        hipGraphExecUpdateResult::hipGraphExecUpdateErrorParametersChanged => {
            CUgraphExecUpdateResult::CU_GRAPH_EXEC_UPDATE_ERROR_PARAMETERS_CHANGED
        }
        hipGraphExecUpdateResult::hipGraphExecUpdateErrorNotSupported => {
            CUgraphExecUpdateResult::CU_GRAPH_EXEC_UPDATE_ERROR_NOT_SUPPORTED
        }
        hipGraphExecUpdateResult::hipGraphExecUpdateErrorUnsupportedFunctionChange => {
            CUgraphExecUpdateResult::CU_GRAPH_EXEC_UPDATE_ERROR_UNSUPPORTED_FUNCTION_CHANGE
        }
        _ => return CUresult::ERROR_NOT_SUPPORTED,
    };

    Ok(())
}

pub(crate) unsafe fn get_nodes(
    graph: hipGraph_t,
    nodes: *mut hipGraphNode_t,
    num_nodes: *mut usize,
) -> hipError_t {
    hipGraphGetNodes(graph, nodes, num_nodes)
}

fn take_graph_plan(graph: hipGraph_t) -> Option<Arc<Plan>> {
    if replay_disabled() {
        return None;
    }
    graph_plans()
        .lock()
        .ok()
        .and_then(|mut plans| plans.remove(&(graph as usize)))
}

pub(crate) unsafe fn instantiate_with_flags(
    graph_exec: *mut hipGraphExec_t,
    graph: hipGraph_t,
    flags: u64,
) -> hipError_t {
    let plan = take_graph_plan(graph);
    let result = hipGraphInstantiateWithFlags(graph_exec, graph, flags);
    if result.is_ok() && !graph_exec.is_null() {
        if let Some(plan) = plan {
            if let Ok(mut plans) = exec_plans().lock() {
                plans.insert(*graph_exec as usize, plan);
            }
        }
    }
    result
}

pub(crate) unsafe fn launch(graph_exec: hipGraphExec_t, stream: hipStream_t) -> hipError_t {
    let plan = exec_plans()
        .lock()
        .ok()
        .and_then(|plans| plans.get(&(graph_exec as usize)).cloned());
    if let Some(plan) = plan {
        if debug_enabled() || stats_enabled() {
            eprintln!("[graph] launch replay commands={}", plan.0.len());
        }
        return replay(&plan, stream);
    }
    if debug_enabled() || stats_enabled() {
        eprintln!("[graph] launch vendor hipGraphLaunch (no plan)");
    }
    hipGraphLaunch(graph_exec, stream)
}

pub(crate) unsafe fn instantiate(
    graph_exec: *mut hipGraphExec_t,
    graph: hipGraph_t,
    error_node: *mut hipGraphNode_t,
    log_buffer: *mut ::core::ffi::c_char,
    buffer_size: usize,
) -> hipError_t {
    let plan = take_graph_plan(graph);
    let result = hipGraphInstantiate(graph_exec, graph, error_node, log_buffer, buffer_size);
    if result.is_ok() && !graph_exec.is_null() {
        if let Some(plan) = plan {
            if let Ok(mut plans) = exec_plans().lock() {
                plans.insert(*graph_exec as usize, plan);
            }
        }
    }
    result
}
