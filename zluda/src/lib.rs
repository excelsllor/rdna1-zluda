use cuda_types::cuda::{CUerror, CUresult};
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};

pub(crate) mod r#impl;
#[cfg_attr(windows, path = "os_win.rs")]
#[cfg_attr(not(windows), path = "os_unix.rs")]
mod os;

static INITIALIZED: AtomicBool = AtomicBool::new(true);
pub(crate) fn initialized() -> bool {
    INITIALIZED.load(Ordering::SeqCst)
}

#[cfg_attr(not(windows), dtor::dtor)]
fn deinitialize() {
    INITIALIZED.store(false, Ordering::SeqCst);
}

// Debug aid: set ZLUDA_ERRLOG=1 to print every cu* entry point that returns an
// error, plus every Graph/Capture-named call (entry and result). Off by default;
// the check is a single relaxed atomic load.
pub(crate) fn errlog() -> bool {
    static FLAG: AtomicU8 = AtomicU8::new(0);
    match FLAG.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let on = std::env::var_os("ZLUDA_ERRLOG").is_some();
            FLAG.store(if on { 2 } else { 1 }, Ordering::Relaxed);
            on
        }
    }
}

fn trace_name(name: &str) -> bool {
    name.contains("Graph") || name.contains("Capture")
}

macro_rules! unimplemented {
    ($($abi:literal fn $fn_name:ident( $($arg_id:ident : $arg_type:ty),* ) -> $ret_type:ty;)*) => {
        $(
            #[cfg_attr(not(test), no_mangle)]
            #[allow(improper_ctypes)]
            #[allow(improper_ctypes_definitions)]
            #[allow(unused_variables)]
            pub unsafe extern $abi fn $fn_name ( $( $arg_id : $arg_type),* ) -> $ret_type {
                if errlog() {
                    eprintln!("[zluda] UNIMPL {} -> 801", stringify!($fn_name));
                }
                Err(r#impl::unimplemented())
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
                if !initialized() {
                    return Err(CUerror::DEINITIALIZED);
                }
                let trace = errlog() && trace_name(stringify!($fn_name));
                if trace {
                    eprintln!("[zluda] -> {}", stringify!($fn_name));
                }
                let result: CUresult = (|| {
                    cuda_macros::cuda_normalize_fn!( crate::r#impl::$fn_name ) ($(zluda_common::FromCuda::<_, CUerror>::from_cuda(&$arg_id)?),*)?;
                    Ok(())
                })();
                if let Err(e) = &result {
                    if errlog() || trace {
                        eprintln!("[zluda] ERR {} -> {}", stringify!($fn_name), e.0.get());
                    }
                }
                result
            }
        )*
    };
}

macro_rules! implemented_in_function {
    ($($abi:literal fn $fn_name:ident( $($arg_id:ident : $arg_type:ty),* ) -> $ret_type:ty;)*) => {
        $(
            #[cfg_attr(not(test), no_mangle)]
            #[allow(improper_ctypes)]
            #[allow(improper_ctypes_definitions)]
            pub unsafe extern $abi fn $fn_name ( $( $arg_id : $arg_type),* ) -> $ret_type {
                if !initialized() {
                    return Err(CUerror::DEINITIALIZED);
                }
                cuda_macros::cuda_normalize_fn!( crate::r#impl::function::$fn_name ) ($(zluda_common::FromCuda::<_, CUerror>::from_cuda(&$arg_id)?),*)?;
                Ok(())
            }
        )*
    };
}

#[cfg(windows)]
macro_rules! implemented_windows {
    ($($abi:literal fn $fn_name:ident( $($arg_id:ident : $arg_type:ty),* ) -> $ret_type:ty;)*) => {
        implemented!($($abi fn $fn_name( $($arg_id : $arg_type),* ) -> $ret_type;)*);
    }
}

#[cfg(not(windows))]
macro_rules! implemented_windows {
    ($($abi:literal fn $fn_name:ident( $($arg_id:ident : $arg_type:ty),* ) -> $ret_type:ty;)*) => {
        unimplemented!($($abi fn $fn_name( $($arg_id : $arg_type),* ) -> $ret_type;)*);
    }
}

cuda_macros::cuda_function_declarations!(
    unimplemented,
    implemented
        <= [
            cuArray3DCreate_v2,
            cuArrayCreate_v2,
            cuArrayDestroy,
            cuCtxCreate_v2,
            cuCtxCreate_v4,
            cuCtxDestroy_v2,
            cuCtxGetApiVersion,
            cuCtxGetCurrent,
            cuCtxGetDevice_v2,
            cuCtxGetDevice,
            cuCtxGetLimit,
            cuCtxGetSharedMemConfig,
            cuCtxGetStreamPriorityRange,
            cuCtxPopCurrent_v2,
            cuCtxPopCurrent,
            cuCtxPushCurrent_v2,
            cuCtxPushCurrent,
            cuCtxSetCacheConfig,
            cuCtxSetCurrent,
            cuCtxSetFlags,
            cuCtxSetLimit,
            cuCtxSetSharedMemConfig,
            cuCtxSynchronize_v2,
            cuCtxSynchronize,
            cuDeviceCanAccessPeer,
            cuDeviceComputeCapability,
            cuDeviceGet,
            cuDeviceGetAttribute,
            cuDeviceGetCount,
            cuDeviceGetLuid,
            cuDeviceGetName,
            cuDeviceGetPCIBusId,
            cuDeviceGetProperties,
            cuDeviceGetUuid_v2,
            cuDeviceGetUuid,
            cuDevicePrimaryCtxGetState,
            cuDevicePrimaryCtxRelease_v2,
            cuDevicePrimaryCtxRelease,
            cuDevicePrimaryCtxReset,
            cuDevicePrimaryCtxRetain,
            cuDevicePrimaryCtxSetFlags_v2,
            cuDevicePrimaryCtxSetFlags,
            cuDeviceTotalMem_v2,
            cuDeviceTotalMem,
            cuDriverGetVersion,
            cuEventCreate,
            cuEventDestroy_v2,
            cuEventElapsedTime_v2,
            cuEventElapsedTime,
            cuEventQuery,
            cuEventRecord,
            cuEventRecordWithFlags,
            cuEventSynchronize,
            cuFuncGetAttribute,
            cuFuncSetAttribute,
            cuFuncSetCacheConfig,
            cuGetErrorString,
            cuGetExportTable,
            cuGetProcAddress_v2,
            cuGetProcAddress,
            cuGraphCreate,
            cuGraphDestroy,
            cuGraphExecDestroy,
            cuGraphExecGetFlags,
            cuGraphExecUpdate_v2,
            cuGraphGetNodes,
            cuGraphInstantiate,
            cuGraphInstantiate_v2,
            cuGraphInstantiateWithFlags,
            cuGraphLaunch,
            cuGraphUpload,
            cuInit,
            cuKernelGetAttribute,
            cuKernelGetFunction,
            cuKernelSetAttribute,
            cuLaunchKernel,
            cuLaunchKernelEx,
            cuLibraryGetGlobal,
            cuLibraryGetKernel,
            cuLibraryGetModule,
            cuLibraryLoadData,
            cuLibraryUnload,
            cuMemAlloc_v2,
            cuMemAllocHost_v2,
            cuMemAllocPitch_v2,
            cuMemcpy2D_v2,
            cuMemcpy2DUnaligned_v2,
            cuMemcpy3D_v2,
            cuMemcpyAsync,
            cuMemcpyAtoH_v2,
            cuMemcpyDtoD_v2,
            cuMemcpyDtoDAsync_v2,
            cuMemcpyDtoH_v2_ptds,
            cuMemcpyDtoH_v2,
            cuMemcpyDtoHAsync_v2,
            cuMemcpyHtoA_v2,
            cuMemcpyHtoD_v2_ptds,
            cuMemcpyHtoD_v2,
            cuMemcpyHtoDAsync_v2,
            cuMemFree_v2,
            cuMemFreeHost,
            cuMemGetAddressRange_v2,
            cuMemGetAllocationGranularity,
            cuMemGetInfo_v2,
            cuMemHostAlloc,
            cuMemHostGetDevicePointer_v2,
            cuMemRetainAllocationHandle,
            cuMemsetD16_v2,
            cuMemsetD16Async,
            cuMemsetD2D32_v2,
            cuMemsetD2D32Async,
            cuMemsetD32_v2,
            cuMemsetD32Async,
            cuMemsetD8_v2,
            cuMemsetD8Async,
            cuModuleGetFunction,
            cuModuleGetGlobal_v2,
            cuModuleGetLoadingMode,
            cuModuleGetSurfRef,
            cuModuleGetSurfRef,
            cuModuleGetTexRef,
            cuModuleLoad,
            cuModuleLoadData,
            cuModuleLoadDataEx,
            cuModuleLoadFatBinary,
            cuModuleUnload,
            cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags,
            cuOccupancyMaxPotentialBlockSize,
            cuPointerGetAttribute,
            cuPointerGetAttributes,
            cuProfilerStart,
            cuProfilerStop,
            cuStreamBeginCapture_v2,
            cuStreamCreate,
            cuStreamCreateWithPriority,
            cuStreamDestroy_v2,
            cuStreamEndCapture,
            cuStreamGetCaptureInfo,
            cuStreamGetCaptureInfo_v2,
            cuStreamGetCaptureInfo_v3,
            cuStreamIsCapturing,
            cuStreamQuery,
            cuStreamSynchronize,
            cuStreamUpdateCaptureDependencies,
            cuStreamWaitEvent,
            cuSurfObjectCreate,
            cuSurfObjectDestroy,
            cuSurfRefSetArray,
            cuTexObjectCreate,
            cuTexObjectDestroy,
            cuTexRefSetAddress_v2,
            cuTexRefSetAddressMode,
            cuTexRefSetArray,
            cuTexRefSetFilterMode,
            cuTexRefSetFlags,
            cuTexRefSetFormat,
            cuThreadExchangeStreamCaptureMode,
        ],
    implemented_in_function <= [cuLaunchKernel,],
    implemented_windows
        <= [
            cuD3D11GetDevice,
            cuGraphicsD3D11RegisterResource,
            cuGraphicsMapResources,
            cuGraphicsResourceSetMapFlags_v2,
            cuGraphicsSubResourceGetMappedArray,
            cuGraphicsUnmapResources,
            cuGraphicsUnregisterResource,
        ],
);

#[cfg(test)]
mod tests;
