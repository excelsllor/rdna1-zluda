use crate::r#impl::{
    context,
    driver::{self},
};
use cuda_types::cuda::{CUerror, CUresult, CUresultConsts};
use hip_runtime_sys::*;
use std::{mem, ptr};
use zluda_common::FromCuda;

struct DropGuard<F: FnMut()>(F);

impl<F: FnMut()> Drop for DropGuard<F> {
    fn drop(&mut self) {
        (self.0)();
    }
}

pub(crate) unsafe fn alloc_v2(dptr: &mut hipDeviceptr_t, bytesize: usize) -> CUresult {
    let cu_context = context::get_current_context()?;
    let context: &context::Context = FromCuda::<_, CUerror>::from_cuda(&cu_context)?;
    hipMalloc(ptr::from_mut(dptr).cast(), bytesize)?;
    fill_with_zero_and_register(cu_context, context, dptr, bytesize)?;
    Ok(())
}

unsafe fn fill_with_zero_and_register(
    cu_context: cuda_types::cuda::CUcontext,
    context: &context::Context,
    dptr: &mut hipDeviceptr_t,
    bytesize: usize,
) -> Result<(), CUerror> {
    let drop_guard = DropGuard(|| {
        unsafe { hipFree(dptr.0) }.ok();
    });
    let mut capturing_status = mem::zeroed();
    hipStreamIsCapturing(hipStream_t(ptr::null_mut()), &mut capturing_status)?;
    if capturing_status == hipStreamCaptureStatus::hipStreamCaptureStatusNone {
        hipMemsetD8Async(*dptr, 0, bytesize, context.alloc_stream)?;
        hipStreamSynchronize(context.alloc_stream)?;
    }
    add_allocation(dptr.0, bytesize, cu_context)?;
    mem::forget(drop_guard);
    Ok(())
}

pub(crate) unsafe fn free_v2(dptr: hipDeviceptr_t) -> CUresult {
    let hip_result = hipFree(dptr.0);
    remove_allocation(dptr.0)?;
    Ok(hip_result?)
}

pub(crate) fn copy_dto_h_v2(
    dst_host: *mut ::core::ffi::c_void,
    src_device: hipDeviceptr_t,
    byte_count: usize,
) -> hipError_t {
    unsafe { hipMemcpyDtoH(dst_host, src_device, byte_count) }
}

pub(crate) fn copy_hto_d_v2(
    dst_device: hipDeviceptr_t,
    src_host: *const ::core::ffi::c_void,
    byte_count: usize,
) -> hipError_t {
    unsafe { hipMemcpyHtoD(dst_device, src_host.cast_mut(), byte_count) }
}

pub(crate) fn copy_hto_d_v2_ptds(
    dst_device: hipDeviceptr_t,
    src_host: *const ::core::ffi::c_void,
    byte_count: usize,
) -> hipError_t {
    unsafe {
        hipMemcpy_spt(
            dst_device.0.cast(),
            src_host.cast_mut(),
            byte_count,
            hipMemcpyKind::hipMemcpyHostToDevice,
        )
    }
}

pub(crate) fn copy_dto_h_v2_ptds(
    dst_host: *mut ::core::ffi::c_void,
    src_device: hipDeviceptr_t,
    byte_count: usize,
) -> hipError_t {
    unsafe {
        hipMemcpy_spt(
            dst_host.cast(),
            src_device.0.cast(),
            byte_count,
            hipMemcpyKind::hipMemcpyDeviceToHost,
        )
    }
}

pub(crate) fn get_address_range_v2(
    pbase: *mut hipDeviceptr_t,
    psize: *mut usize,
    dptr: hipDeviceptr_t,
) -> hipError_t {
    unsafe { hipMemGetAddressRange(pbase, psize, dptr) }
}

pub(crate) fn set_d8_v2(dst: hipDeviceptr_t, value: ::core::ffi::c_uchar, n: usize) -> hipError_t {
    unsafe { hipMemsetD8(dst, value, n) }
}

pub(crate) fn set_d8_async(
    dst: hipDeviceptr_t,
    value: ::core::ffi::c_uchar,
    n: usize,
    stream: hipStream_t,
) -> hipError_t {
    unsafe { hipMemsetD8Async(dst, value, n, stream) }
}

pub(crate) fn set_d16_v2(
    dst: hipDeviceptr_t,
    value: ::core::ffi::c_ushort,
    n: usize,
) -> hipError_t {
    unsafe { hipMemsetD16(dst, value, n) }
}

pub(crate) fn set_d16_async(
    dst: hipDeviceptr_t,
    value: ::core::ffi::c_ushort,
    n: usize,
    stream: hipStream_t,
) -> hipError_t {
    unsafe { hipMemsetD16Async(dst, value, n, stream) }
}

pub(crate) fn set_d32_v2(dst: hipDeviceptr_t, value: ::core::ffi::c_uint, n: usize) -> hipError_t {
    unsafe { hipMemsetD32(dst, value as _, n) }
}

pub(crate) fn set_d32_async(
    dst: hipDeviceptr_t,
    value: ::core::ffi::c_uint,
    n: usize,
    stream: hipStream_t,
) -> hipError_t {
    unsafe { hipMemsetD32Async(dst, value as _, n, stream) }
}

pub(crate) fn get_info_v2(free: *mut usize, total: *mut usize) -> hipError_t {
    unsafe { hipMemGetInfo(free, total) }
}

pub(crate) unsafe fn free_host(ptr: *mut ::core::ffi::c_void) -> CUresult {
    let hip_result = hipFreeHost(ptr);
    remove_allocation(ptr)?;
    Ok(hip_result?)
}

pub(crate) unsafe fn host_alloc(
    pp: &mut *mut ::core::ffi::c_void,
    bytesize: usize,
    flags: ::std::os::raw::c_uint,
) -> CUresult {
    let context = context::get_current_context()?;
    hipHostMalloc(pp, bytesize, flags)?;
    add_allocation(*pp, bytesize, context)?;
    Ok(())
}

pub(crate) unsafe fn host_get_device_pointer_v2(
    pdptr: &mut hipDeviceptr_t,
    p: *mut ::core::ffi::c_void,
    flags: ::std::os::raw::c_uint,
) -> CUresult {
    if p.is_null() {
        return CUresult::ERROR_INVALID_VALUE;
    }

    // HIP equivalent of cuMemHostGetDevicePointer_v2
    hipHostGetDevicePointer(std::ptr::from_mut(pdptr).cast(), p, flags)?;
    Ok(())
}

fn add_allocation(
    dptr: *mut ::core::ffi::c_void,
    bytesize: usize,
    context: cuda_types::cuda::CUcontext,
) -> Result<(), CUerror> {
    let global_state = driver::global_state()?;
    let mut allocations = global_state
        .allocations
        .lock()
        .map_err(|_| CUerror::UNKNOWN)?;
    allocations.insert(dptr as usize, bytesize, context);
    Ok(())
}

fn remove_allocation(ptr: *mut std::ffi::c_void) -> Result<(), CUerror> {
    let global_state = driver::global_state()?;
    let mut allocations = global_state
        .allocations
        .lock()
        .map_err(|_| CUerror::UNKNOWN)?;
    allocations.remove(ptr as usize);
    Ok(())
}

pub(crate) unsafe fn retain_allocation_handle(
    _handle: *mut cuda_types::cuda::CUmemGenericAllocationHandle,
    _addr: *mut ::core::ffi::c_void,
) -> CUresult {
    CUresult::ERROR_NOT_SUPPORTED
}

pub(crate) unsafe fn copy_hto_d_async_v2(
    dst_device: hipDeviceptr_t,
    src_host: *const ::core::ffi::c_void,
    byte_count: usize,
    stream: hipStream_t,
) -> hipError_t {
    hipMemcpyHtoDAsync(dst_device, src_host.cast_mut(), byte_count, stream)
}

pub(crate) unsafe fn copy_dto_h_async_v2(
    dst_host: *mut ::core::ffi::c_void,
    src_device: hipDeviceptr_t,
    byte_count: usize,
    stream: hipStream_t,
) -> hipError_t {
    hipMemcpyDtoHAsync(dst_host, src_device, byte_count, stream)
}

pub(crate) unsafe fn copy_dto_d_async_v2(
    dst_device: hipDeviceptr_t,
    src_device: hipDeviceptr_t,
    byte_count: usize,
    stream: hipStream_t,
) -> hipError_t {
    hipMemcpyDtoDAsync(dst_device, src_device, byte_count, stream)
}

pub(crate) unsafe fn copy_async(
    dst: hipDeviceptr_t,
    src: hipDeviceptr_t,
    byte_count: usize,
    stream: hipStream_t,
) -> hipError_t {
    hipMemcpyAsync(
        dst.0,
        src.0,
        byte_count,
        hipMemcpyKind::hipMemcpyDefault,
        stream,
    )
}

pub(crate) fn get_allocation_granularity(
    _granularity: &mut usize,
    _property: &cuda_types::cuda::CUmemAllocationProp,
    _option: cuda_types::cuda::CUmemAllocationGranularity_flags,
) -> CUresult {
    CUresult::ERROR_NOT_SUPPORTED
}

pub(crate) unsafe fn alloc_pitch_v2(
    dptr: *mut hipDeviceptr_t,
    p_pitch: *mut usize,
    width_in_bytes: usize,
    height: usize,
    element_size_bytes: ::core::ffi::c_uint,
) -> CUresult {
    hipMemAllocPitch(
        dptr.cast(),
        p_pitch,
        width_in_bytes,
        height,
        element_size_bytes,
    )?;
    Ok(())
}

pub(crate) unsafe fn copy_2d_v2(memcpy: hip_Memcpy2D) -> CUresult {
    match hipMemcpyParam2D(&memcpy) {
        Ok(()) => Ok(()),
        // ROCm answers hipErrorNotSupported for a pitched device-to-device 2D
        // copy on this platform (CUDA has no such restriction), and llama.cpp's
        // ggml_cuda_cpy takes exactly that path for a same-type strided copy.
        Err(error) if error == hipErrorCode_t::r#NotSupported => {
            copy_2d_rows(&memcpy, hipStream_t(ptr::null_mut()))?;
            hipStreamSynchronize(hipStream_t(ptr::null_mut()))?;
            Ok(())
        }
        Err(error) => Err(error.into()),
    }
}

/// `cuMemcpy2DAsync_v2` — CUDA's async pitched 2D copy. HIP's
/// `hipMemcpyParam2DAsync` is the direct equivalent, but it reports
/// `hipErrorNotSupported` for the pitched device-to-device case on this platform
/// (the one ggml's `ggml_cuda_cpy` uses), so fall back to one `hipMemcpyAsync`
/// per row on the caller's stream. No synchronisation here: the caller asked for
/// async semantics and owns the stream.
pub(crate) unsafe fn copy_2d_async_v2(memcpy: hip_Memcpy2D, stream: hipStream_t) -> CUresult {
    match hipMemcpyParam2DAsync(&memcpy, stream) {
        Ok(()) => Ok(()),
        Err(error) if error == hipErrorCode_t::r#NotSupported => copy_2d_rows(&memcpy, stream),
        Err(error) => Err(error.into()),
    }
}

/// Row-by-row fallback for the 2D copies above: `height` calls of
/// `hipMemcpyAsync` of `width` bytes each, stepping `srcPitch` / `dstPitch`.
/// Handles the host/device pointer combinations CUDA allows; arrays and any
/// other memory type stay unsupported.
unsafe fn copy_2d_rows(memcpy: &hip_Memcpy2D, stream: hipStream_t) -> CUresult {
    let src_type = memcpy.srcMemoryType;
    let dst_type = memcpy.dstMemoryType;
    let is_device = |t: hipMemoryType| t == hipMemoryType::hipMemoryTypeDevice;
    let is_host_like = |t: hipMemoryType| {
        t == hipMemoryType::hipMemoryTypeHost
            || t == hipMemoryType::hipMemoryTypeUnregistered
            || t == hipMemoryType::hipMemoryTypeManaged
    };
    if !((is_device(src_type) || is_host_like(src_type))
        && (is_device(dst_type) || is_host_like(dst_type)))
    {
        return CUresult::ERROR_NOT_SUPPORTED;
    }
    let kind = match (is_host_like(src_type), is_host_like(dst_type)) {
        (true, true) => hipMemcpyKind::hipMemcpyHostToHost,
        (true, false) => hipMemcpyKind::hipMemcpyHostToDevice,
        (false, true) => hipMemcpyKind::hipMemcpyDeviceToHost,
        (false, false) => hipMemcpyKind::hipMemcpyDeviceToDevice,
    };
    let width = memcpy.WidthInBytes;
    let height = memcpy.Height;
    if width == 0 || height == 0 {
        return Ok(());
    }
    let src_base = if is_device(src_type) {
        memcpy.srcDevice.0 as *const u8
    } else {
        memcpy.srcHost as *const u8
    };
    let dst_base = if is_device(dst_type) {
        memcpy.dstDevice.0 as *mut u8
    } else {
        memcpy.dstHost as *mut u8
    };
    if src_base.is_null() || dst_base.is_null() {
        return CUresult::ERROR_INVALID_VALUE;
    }
    for row in 0..height {
        let src = src_base.add(
            memcpy.srcY * memcpy.srcPitch + memcpy.srcXInBytes + row * memcpy.srcPitch,
        );
        let dst = dst_base.add(
            memcpy.dstY * memcpy.dstPitch + memcpy.dstXInBytes + row * memcpy.dstPitch,
        );
        hipMemcpyAsync(dst as *mut _, src as *const _, width, kind, stream)?;
    }
    Ok(())
}

pub(crate) unsafe fn copy_2d_unaligned_v2(memcpy: hip_Memcpy2D) -> CUresult {
    hipDrvMemcpy2DUnaligned(&memcpy)?;
    Ok(())
}

pub(crate) unsafe fn set_d2d32_v2(
    dst_device: hipDeviceptr_t,
    dst_pitch: usize,
    value: ::core::ffi::c_uint,
    width: usize,
    height: usize,
) -> hipError_t {
    hipMemset2D(dst_device.0, dst_pitch, value as _, width, height)
}

pub(crate) unsafe fn set_d2d32_async(
    dst_device: hipDeviceptr_t,
    dst_pitch: usize,
    value: ::core::ffi::c_uint,
    width: usize,
    height: usize,
    stream: hipStream_t,
) -> hipError_t {
    hipMemset2DAsync(dst_device.0, dst_pitch, value as _, width, height, stream)
}


pub(crate) unsafe fn alloc_managed(
    dptr: &mut hipDeviceptr_t,
    bytesize: usize,
    flags: ::core::ffi::c_uint,
) -> CUresult {
    // cuMemAllocManaged -> hipMallocManaged (unified/managed memory)
    hipMallocManaged(ptr::from_mut(dptr).cast(), bytesize, flags)?;
    if let Ok(cu_context) = context::get_current_context() {
        let _ = add_allocation(dptr.0, bytesize, cu_context);
    }
    Ok(())
}

pub(crate) unsafe fn host_register_v2(
    p: *mut ::core::ffi::c_void,
    bytesize: usize,
    flags: ::core::ffi::c_uint,
) -> CUresult {
    // cuMemHostRegister_v2 -> hipHostRegister
    hipHostRegister(p, bytesize, flags)?;
    Ok(())
}

pub(crate) unsafe fn host_register(
    p: *mut ::core::ffi::c_void,
    bytesize: usize,
    flags: ::core::ffi::c_uint,
) -> CUresult {
    // cuMemHostRegister / cuMemHostRegister_v2 -> hipHostRegister
    hipHostRegister(p, bytesize, flags)?;
    Ok(())
}

pub(crate) unsafe fn host_unregister(p: *mut ::core::ffi::c_void) -> CUresult {
    hipHostUnregister(p)?;
    Ok(())
}

pub(crate) unsafe fn alloc_async(
    dptr: &mut hipDeviceptr_t,
    bytesize: usize,
    stream: hipStream_t,
) -> CUresult {
    // cuMemAllocAsync -> hipMallocAsync (stream-ordered pool allocator)
    hipMallocAsync(ptr::from_mut(dptr).cast(), bytesize, stream)?;
    Ok(())
}

pub(crate) unsafe fn free_async(dptr: hipDeviceptr_t, stream: hipStream_t) -> CUresult {
    hipFreeAsync(dptr.0, stream)?;
    let _ = remove_allocation(dptr.0);
    Ok(())
}

pub(crate) unsafe fn set_d2d8_v2(
    dst_device: hipDeviceptr_t,
    dst_pitch: usize,
    value: ::core::ffi::c_uchar,
    width: usize,
    height: usize,
) -> hipError_t {
    hipMemset2D(dst_device.0, dst_pitch, value as _, width, height)
}

pub(crate) unsafe fn set_d2d8_async(
    dst_device: hipDeviceptr_t,
    dst_pitch: usize,
    value: ::core::ffi::c_uchar,
    width: usize,
    height: usize,
    stream: hipStream_t,
) -> hipError_t {
    hipMemset2DAsync(dst_device.0, dst_pitch, value as _, width, height, stream)
}

pub(crate) unsafe fn copy_hto_a_v2(
    dst_array: hipArray_t,
    dst_offset: usize,
    src_host: *const ::core::ffi::c_void,
    byte_count: usize,
) -> hipError_t {
    hipMemcpyHtoA(dst_array, dst_offset, src_host, byte_count)
}

pub(crate) unsafe fn copy_ato_h_v2(
    dst_host: *mut ::core::ffi::c_void,
    src_array: hipArray_t,
    src_offset: usize,
    byte_count: usize,
) -> hipError_t {
    hipMemcpyAtoH(dst_host, src_array, src_offset, byte_count)
}

pub(crate) unsafe fn copy_dto_d_v2(
    dst_device: hipDeviceptr_t,
    src_device: hipDeviceptr_t,
    byte_count: usize,
) -> hipError_t {
    hipMemcpyDtoD(dst_device, src_device, byte_count)
}

pub(crate) unsafe fn copy_3d_v2(memcpy: HIP_MEMCPY3D) -> hipError_t {
    hipDrvMemcpy3D(&memcpy)
}

pub(crate) unsafe fn alloc_host_v2(
    pp: *mut *mut ::core::ffi::c_void,
    bytesize: usize,
) -> hipError_t {
    hipHostMalloc(pp, bytesize, 0)
}
