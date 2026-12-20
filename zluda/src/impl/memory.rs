use crate::r#impl::{
    context,
    driver::{self},
    graph,
    stream,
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
    if stream::capture_in_progress() {
        // CUDA allows cudaMalloc during stream capture, but the allocation
        // content is undefined; issuing hipMemsetD8Async/hipStreamSynchronize
        // on the allocation stream while another stream is being captured is an
        // implicit-capture violation and the vendor runtime corrupts the capture
        // (access violation inside hipStreamEndCapture for autograd backward
        // captures). Skip the zero-fill for the duration of the capture.
        add_allocation(dptr.0, bytesize, cu_context)?;
        mem::forget(drop_guard);
        return Ok(());
    }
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
    graph::record_memset(dst, 1, value as u32, n, stream);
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
    graph::record_memset(dst, 2, value as u32, n, stream);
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
    graph::record_memset(dst, 4, value, n, stream);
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

fn cu_mem_location_to_hip(location: &cuda_types::cuda::CUmemLocation) -> hipMemLocation {
    hipMemLocation {
        type_: hipMemLocationType(location.type_.0),
        id: location.id,
    }
}

fn hip_mem_location_to_cu(location: &hipMemLocation) -> cuda_types::cuda::CUmemLocation {
    cuda_types::cuda::CUmemLocation {
        type_: cuda_types::cuda::CUmemLocationType(location.type_.0),
        id: location.id,
    }
}

fn cu_mem_allocation_prop_to_hip(
    prop: &cuda_types::cuda::CUmemAllocationProp,
) -> hipMemAllocationProp {
    hipMemAllocationProp {
        type_: hipMemAllocationType(prop.type_.0),
        requestedHandleType: hipMemAllocationHandleType(prop.requestedHandleTypes.0),
        location: cu_mem_location_to_hip(&prop.location),
        win32HandleMetaData: prop.win32HandleMetaData,
        allocFlags: hipMemAllocationProp__bindgen_ty_1 {
            compressionType: prop.allocFlags.compressionType,
            gpuDirectRDMACapable: prop.allocFlags.gpuDirectRDMACapable,
            usage: prop.allocFlags.usage,
        },
    }
}

fn hip_mem_allocation_prop_to_cu(
    prop: &hipMemAllocationProp,
) -> cuda_types::cuda::CUmemAllocationProp {
    cuda_types::cuda::CUmemAllocationProp {
        type_: cuda_types::cuda::CUmemAllocationType(prop.type_.0),
        requestedHandleTypes: cuda_types::cuda::CUmemAllocationHandleType(
            prop.requestedHandleType.0,
        ),
        location: hip_mem_location_to_cu(&prop.location),
        win32HandleMetaData: prop.win32HandleMetaData,
        allocFlags: cuda_types::cuda::CUmemAllocationProp_st__bindgen_ty_1 {
            compressionType: prop.allocFlags.compressionType,
            gpuDirectRDMACapable: prop.allocFlags.gpuDirectRDMACapable,
            usage: prop.allocFlags.usage,
            reserved: [0; 4],
        },
    }
}

/// cuMemAddressReserve - reserves a virtual address range with HIP VMM.
pub(crate) unsafe fn address_reserve(
    ptr: &mut cuda_types::cuda::CUdeviceptr,
    size: usize,
    alignment: usize,
    addr: cuda_types::cuda::CUdeviceptr,
    flags: ::core::ffi::c_ulonglong,
) -> CUresult {
    let mut hip_ptr: *mut ::core::ffi::c_void = ptr::null_mut();
    hipMemAddressReserve(
        &mut hip_ptr,
        size,
        alignment,
        addr.0,
        flags,
    )?;
    *ptr = cuda_types::cuda::CUdeviceptr_v2(hip_ptr);
    Ok(())
}

/// cuMemAddressFree - releases an address reservation made by cuMemAddressReserve.
pub(crate) unsafe fn address_free(
    ptr: cuda_types::cuda::CUdeviceptr,
    size: usize,
) -> CUresult {
    hipMemAddressFree(ptr.0, size)?;
    Ok(())
}

/// cuMemCreate - creates a physical memory allocation handle with HIP VMM.
pub(crate) unsafe fn create(
    handle: &mut cuda_types::cuda::CUmemGenericAllocationHandle,
    size: usize,
    prop: &cuda_types::cuda::CUmemAllocationProp,
    flags: ::core::ffi::c_ulonglong,
) -> CUresult {
    let hip_prop = cu_mem_allocation_prop_to_hip(prop);
    let mut hip_handle: hipMemGenericAllocationHandle_t = ptr::null_mut();
    hipMemCreate(&mut hip_handle, size, &hip_prop, flags)?;
    *handle = hip_handle as usize as cuda_types::cuda::CUmemGenericAllocationHandle;
    Ok(())
}

/// cuMemRelease - releases a physical memory allocation handle.
pub(crate) unsafe fn release(
    handle: cuda_types::cuda::CUmemGenericAllocationHandle,
) -> CUresult {
    hipMemRelease(handle as usize as hipMemGenericAllocationHandle_t)?;
    Ok(())
}

/// cuMemMap - maps a physical allocation into a reserved virtual address range.
pub(crate) unsafe fn map(
    ptr: cuda_types::cuda::CUdeviceptr,
    size: usize,
    offset: usize,
    handle: cuda_types::cuda::CUmemGenericAllocationHandle,
    flags: ::core::ffi::c_ulonglong,
) -> CUresult {
    hipMemMap(
        ptr.0,
        size,
        offset,
        handle as usize as hipMemGenericAllocationHandle_t,
        flags,
    )?;
    Ok(())
}

/// cuMemUnmap - unmaps a mapping created by cuMemMap.
pub(crate) unsafe fn unmap(ptr: cuda_types::cuda::CUdeviceptr, size: usize) -> CUresult {
    hipMemUnmap(ptr.0, size)?;
    Ok(())
}

/// cuMemSetAccess - sets the access flags of a mapped virtual address range.
pub(crate) unsafe fn set_access(
    ptr: cuda_types::cuda::CUdeviceptr,
    size: usize,
    desc: &cuda_types::cuda::CUmemAccessDesc,
    count: usize,
) -> CUresult {
    let mut hip_descs: Vec<hipMemAccessDesc> = Vec::with_capacity(count);
    for index in 0..count {
        let desc = &*(desc as *const cuda_types::cuda::CUmemAccessDesc).add(index);
        hip_descs.push(hipMemAccessDesc {
            location: cu_mem_location_to_hip(&desc.location),
            flags: hipMemAccessFlags(desc.flags.0),
        });
    }
    hipMemSetAccess(
        ptr.0,
        size,
        hip_descs.as_ptr(),
        count,
    )?;
    Ok(())
}

/// cuMemGetAllocationPropertiesFromHandle - queries the properties of an allocation.
pub(crate) unsafe fn get_allocation_properties_from_handle(
    prop: &mut cuda_types::cuda::CUmemAllocationProp,
    handle: cuda_types::cuda::CUmemGenericAllocationHandle,
) -> CUresult {
    let mut hip_prop: hipMemAllocationProp = mem::zeroed();
    hipMemGetAllocationPropertiesFromHandle(
        &mut hip_prop,
        handle as usize as hipMemGenericAllocationHandle_t,
    )?;
    *prop = hip_mem_allocation_prop_to_cu(&hip_prop);
    Ok(())
}

/// cuMemRetainAllocationHandle - returns the handle backing the given address.
pub(crate) unsafe fn retain_allocation_handle(
    handle: *mut cuda_types::cuda::CUmemGenericAllocationHandle,
    addr: *mut ::core::ffi::c_void,
) -> CUresult {
    if handle.is_null() {
        return CUresult::ERROR_INVALID_VALUE;
    }
    let mut hip_handle: hipMemGenericAllocationHandle_t = ptr::null_mut();
    hipMemRetainAllocationHandle(&mut hip_handle, addr)?;
    *handle = hip_handle as usize as cuda_types::cuda::CUmemGenericAllocationHandle;
    Ok(())
}

pub(crate) unsafe fn copy_hto_d_async_v2(
    dst_device: hipDeviceptr_t,
    src_host: *const ::core::ffi::c_void,
    byte_count: usize,
    stream: hipStream_t,
) -> hipError_t {
    graph::record_memcpy(
        dst_device.0,
        src_host,
        byte_count,
        hipMemcpyKind::hipMemcpyHostToDevice,
        stream,
    );
    hipMemcpyHtoDAsync(dst_device, src_host.cast_mut(), byte_count, stream)
}

pub(crate) unsafe fn copy_dto_h_async_v2(
    dst_host: *mut ::core::ffi::c_void,
    src_device: hipDeviceptr_t,
    byte_count: usize,
    stream: hipStream_t,
) -> hipError_t {
    graph::record_memcpy(
        dst_host,
        src_device.0,
        byte_count,
        hipMemcpyKind::hipMemcpyDeviceToHost,
        stream,
    );
    hipMemcpyDtoHAsync(dst_host, src_device, byte_count, stream)
}

pub(crate) unsafe fn copy_dto_d_async_v2(
    dst_device: hipDeviceptr_t,
    src_device: hipDeviceptr_t,
    byte_count: usize,
    stream: hipStream_t,
) -> hipError_t {
    graph::record_memcpy(
        dst_device.0,
        src_device.0,
        byte_count,
        hipMemcpyKind::hipMemcpyDeviceToDevice,
        stream,
    );
    hipMemcpyDtoDAsync(dst_device, src_device, byte_count, stream)
}

pub(crate) unsafe fn copy_async(
    dst: hipDeviceptr_t,
    src: hipDeviceptr_t,
    byte_count: usize,
    stream: hipStream_t,
) -> hipError_t {
    graph::record_memcpy(
        dst.0,
        src.0,
        byte_count,
        hipMemcpyKind::hipMemcpyDefault,
        stream,
    );
    hipMemcpyAsync(
        dst.0,
        src.0,
        byte_count,
        hipMemcpyKind::hipMemcpyDefault,
        stream,
    )
}

pub(crate) fn get_allocation_granularity(
    granularity: &mut usize,
    property: &cuda_types::cuda::CUmemAllocationProp,
    option: cuda_types::cuda::CUmemAllocationGranularity_flags,
) -> CUresult {
    let hip_prop = cu_mem_allocation_prop_to_hip(property);
    let hip_option = hipMemAllocationGranularity_flags(option.0);
    unsafe { hipMemGetAllocationGranularity(granularity, &hip_prop, hip_option)? };
    Ok(())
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
    hipMemcpyParam2D(&memcpy)?;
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

// cuMemPoolTrimTo -> hipMemPoolTrimTo
pub(crate) unsafe fn pool_trim_to(pool: hipMemPool_t, min_bytes_to_keep: usize) -> hipError_t {
    hipMemPoolTrimTo(pool, min_bytes_to_keep)
}

// cuMemPoolSetAttribute -> hipMemPoolSetAttribute.
// CUmemPool_attribute and hipMemPoolAttr share the same numeric values.
pub(crate) unsafe fn pool_set_attribute(
    pool: hipMemPool_t,
    attr: hipMemPoolAttr,
    value: *mut ::core::ffi::c_void,
) -> hipError_t {
    hipMemPoolSetAttribute(pool, attr, value)
}

// cuMemPoolGetAttribute -> hipMemPoolGetAttribute.
pub(crate) unsafe fn pool_get_attribute(
    pool: hipMemPool_t,
    attr: hipMemPoolAttr,
    value: *mut ::core::ffi::c_void,
) -> hipError_t {
    hipMemPoolGetAttribute(pool, attr, value)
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
