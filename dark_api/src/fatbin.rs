// This file contains a higher-level interface for parsing fatbins

use cuda_types::dark_api::*;
use flate2::read::ZlibDecoder;
use std::io::{self, Read};
use std::{borrow::Cow, ptr};

pub enum ParseError {
    NullPointer(&'static str),
    UnexpectedBinaryField {
        field_name: &'static str,
        observed: u32,
        expected: Vec<u32>,
    },
}

impl ParseError {
    pub(crate) fn check_fields<const N: usize, T: Into<u32> + Eq + Copy>(
        name: &'static str,
        observed: T,
        expected: [T; N],
    ) -> Result<(), Self> {
        if expected.contains(&observed) {
            Ok(())
        } else {
            let observed = observed.into();
            let expected = expected.into_iter().map(Into::into).collect();
            Err(ParseError::UnexpectedBinaryField {
                field_name: name,
                expected,
                observed,
            })
        }
    }
}

pub enum FatbinError {
    ParseFailure(ParseError),
    Lz4DecompressionFailure,
    ZstdDecompressionFailure(usize),
    DeflateDecompressionFailure(io::Error),
}

pub fn parse_fatbinc_wrapper<T: Sized>(ptr: &*const T) -> Result<&FatbincWrapper, ParseError> {
    unsafe { ptr.cast::<FatbincWrapper>().as_ref() }
        .ok_or(ParseError::NullPointer("FatbincWrapper"))
        .and_then(|ptr| {
            ParseError::check_fields(
                "FATBINC_MAGIC",
                ptr.magic,
                [u32::from_ne_bytes(FatbincWrapper::MAGIC)],
            )?;
            ParseError::check_fields(
                "FATBINC_VERSION",
                ptr.version,
                [FatbincWrapper::VERSION_V1, FatbincWrapper::VERSION_V2],
            )?;
            Ok(ptr)
        })
}

fn parse_fatbin_header<T: Sized>(ptr: &*const T) -> Result<&FatbinHeader, ParseError> {
    unsafe { ptr.cast::<FatbinHeader>().as_ref() }
        .ok_or(ParseError::NullPointer("FatbinHeader"))
        .and_then(|ptr| {
            ParseError::check_fields(
                "FATBIN_MAGIC",
                ptr.magic,
                [u32::from_ne_bytes(FatbinHeader::MAGIC)],
            )?;
            ParseError::check_fields("FATBIN_VERSION", ptr.version, [FatbinHeader::VERSION])?;
            Ok(ptr)
        })
}

#[derive(Clone, Copy)]
pub struct Fatbin<'a> {
    pub wrapper: &'a FatbincWrapper,
}

impl<'a> Fatbin<'a> {
    pub fn new<T>(ptr: &'a *const T) -> Result<Self, FatbinError> {
        let wrapper: &FatbincWrapper =
            parse_fatbinc_wrapper(ptr).map_err(|e| FatbinError::ParseFailure(e))?;

        Ok(Fatbin { wrapper })
    }

    pub fn get_submodules(self) -> Result<FatbinIter<'a>, FatbinError> {
        match self.wrapper.version {
            FatbincWrapper::VERSION_V2 => Ok(FatbinIter::V2(FatbinSubmoduleIterator {
                fatbins: self.wrapper.filename_or_fatbins as *const *const std::ffi::c_void,
                _phantom: std::marker::PhantomData,
            })),
            FatbincWrapper::VERSION_V1 => {
                let header =
                    parse_fatbin_header(&self.wrapper.data).map_err(FatbinError::ParseFailure)?;
                Ok(FatbinIter::V1(Some(FatbinSubmodule::new(header))))
            }
            version => Err(FatbinError::ParseFailure(
                ParseError::UnexpectedBinaryField {
                    field_name: "FATBINC_VERSION",
                    observed: version,
                    expected: [FatbincWrapper::VERSION_V1, FatbincWrapper::VERSION_V2].into(),
                },
            )),
        }
    }
}

unsafe impl Send for Fatbin<'static> {}
unsafe impl Sync for Fatbin<'static> {}

#[derive(Clone, Copy)]
pub struct FatbinSubmodule<'a> {
    pub header: &'a FatbinHeader, // TODO: maybe make private
}

impl<'a> FatbinSubmodule<'a> {
    pub fn new(header: &'a FatbinHeader) -> Self {
        FatbinSubmodule { header }
    }

    pub fn get_files(&self) -> FatbinFileIterator<'a> {
        unsafe { FatbinFileIterator::new(self.header) }
    }
}

pub enum FatbinIter<'a> {
    V1(Option<FatbinSubmodule<'a>>),
    V2(FatbinSubmoduleIterator<'a>),
}

impl<'a> FatbinIter<'a> {
    pub fn multi_module(&self) -> bool {
        matches!(self, FatbinIter::V2(_))
    }

    pub fn next(&mut self) -> Option<Result<FatbinSubmodule<'a>, ParseError>> {
        match self {
            FatbinIter::V1(opt) => Ok(opt.take()).transpose(),
            FatbinIter::V2(iter) => unsafe { iter.next() },
        }
    }
}

pub struct FatbinSubmoduleIterator<'a> {
    fatbins: *const *const std::ffi::c_void,
    _phantom: std::marker::PhantomData<&'a FatbinHeader>,
}

impl<'a> FatbinSubmoduleIterator<'a> {
    pub unsafe fn next(&mut self) -> Option<Result<FatbinSubmodule<'a>, ParseError>> {
        if *self.fatbins != ptr::null() {
            let header = *self.fatbins as *const FatbinHeader;
            self.fatbins = self.fatbins.add(1);
            Some(
                header
                    .as_ref()
                    .ok_or(ParseError::NullPointer("FatbinSubmoduleIterator"))
                    .map(FatbinSubmodule::new),
            )
        } else {
            None
        }
    }
}

#[derive(Clone, Copy)]
pub struct FatbinFile<'a> {
    pub header: &'a FatbinFileHeader,
}

impl<'a> FatbinFile<'a> {
    pub fn new(header: &'a FatbinFileHeader) -> Self {
        Self { header }
    }

    pub fn kind(&self) -> &'static str {
        match self.header.kind {
            FatbinFileHeader::HEADER_KIND_PTX => "ptx",
            FatbinFileHeader::HEADER_KIND_ELF => "elf",
            _ => "bin",
        }
    }

    pub unsafe fn get_non_compressed_payload(self) -> &'a [u8] {
        let start = std::ptr::from_ref(self.header)
            .cast::<u8>()
            .add(self.header.header_size as usize);
        std::slice::from_raw_parts(start, self.header.payload_size as usize)
    }

    pub unsafe fn get_compressed_payload(self) -> &'a [u8] {
        let start = std::ptr::from_ref(self.header)
            .cast::<u8>()
            .add(self.header.header_size as usize);
        std::slice::from_raw_parts(start, self.header.compressed_size as usize)
    }

    pub unsafe fn get_or_decompress_content(
        self,
        strip_trailing_zero: bool,
    ) -> Result<Cow<'a, [u8]>, FatbinError> {
        let mut payload = if self
            .header
            .flags
            .contains(FatbinFileHeaderFlags::CompressedLz4)
        {
            Cow::Owned(unsafe { decompress_lz4(self) }?)
        } else if self
            .header
            .flags
            .contains(FatbinFileHeaderFlags::CompressedZstd)
        {
            Cow::Owned(unsafe { decompress_zstd(self) }?)
        } else if self
            .header
            .flags
            .contains(FatbinFileHeaderFlags::CompressedDeflate)
        {
            Cow::Owned(unsafe { decompress_deflate(self) }?)
        } else {
            Cow::Borrowed(unsafe { self.get_non_compressed_payload() })
        };
        // A compressed payload that lives in a mapped module image can be
        // patched in place before it reaches the driver, which corrupts the
        // compressed stream: the decompressed text then stops being valid
        // UTF-8. Fall back to the pristine bytes from the file on disk.
        #[cfg(windows)]
        if self
            .header
            .flags
            .contains(FatbinFileHeaderFlags::CompressedLz4)
        {
            if let Cow::Owned(ref bytes) = payload {
                if std::str::from_utf8(bytes).is_err() {
                    if let Some(disk_payload) =
                        unsafe { reload_compressed_payload_from_image(self) }
                    {
                        if let Ok(decoded) = unsafe {
                            decompress_lz4_bytes(
                                &disk_payload,
                                self.header.uncompressed_payload as usize,
                            )
                        } {
                            if std::str::from_utf8(&decoded).is_ok() {
                                payload = Cow::Owned(decoded);
                            }
                        }
                    }
                }
            }
        }
        // Remove trailing zeros
        if strip_trailing_zero && self.header.kind == FatbinFileHeader::HEADER_KIND_PTX {
            match payload {
                Cow::Borrowed(ref mut slice) => {
                    while slice.last() == Some(&0) {
                        *slice = &slice[..slice.len() - 1];
                    }
                }
                Cow::Owned(ref mut vec) => {
                    while vec.last() == Some(&0) {
                        vec.pop();
                    }
                }
            }
        }
        Ok(payload)
    }
}

pub struct FatbinFileIterator<'a> {
    file_buffer: &'a [u8],
}

impl<'a> FatbinFileIterator<'a> {
    pub unsafe fn new(header: &'a FatbinHeader) -> Self {
        let start = std::ptr::from_ref(header)
            .cast::<u8>()
            .add(header.header_size as usize);
        let file_buffer = std::slice::from_raw_parts(start, header.files_size as usize);

        Self { file_buffer }
    }

    pub unsafe fn next(&mut self) -> Option<Result<FatbinFile<'a>, ParseError>> {
        if self.file_buffer.len() < std::mem::size_of::<FatbinFileHeader>() {
            return None;
        }
        let this = &*self.file_buffer.as_ptr().cast::<FatbinFileHeader>();
        let next_element = self
            .file_buffer
            .split_at_checked(
                this.header_size as usize
                    + u32::max(this.payload_size, this.compressed_size) as usize,
            )
            .map(|(_, next)| next);
        self.file_buffer = next_element.unwrap_or(&[]);
        Some(
            ParseError::check_fields(
                "FATBIN_FILE_HEADER_VERSION_CURRENT",
                this.version,
                [FatbinFileHeader::HEADER_VERSION_CURRENT],
            )
            .map(|_| FatbinFile::new(this)),
        )
    }
}

const MAX_MODULE_DECOMPRESSION_BOUND: usize = 64 * 1024 * 1024;

pub unsafe fn decompress_lz4(file: FatbinFile) -> Result<Vec<u8>, FatbinError> {
    decompress_lz4_bytes(
        file.get_compressed_payload(),
        file.header.uncompressed_payload as usize,
    )
}

pub unsafe fn decompress_lz4_bytes(
    payload: &[u8],
    uncompressed_payload: usize,
) -> Result<Vec<u8>, FatbinError> {
    let decompressed_size = usize::max(1024, uncompressed_payload);
    let mut decompressed_vec = vec![0u8; decompressed_size];
    loop {
        match lz4_sys::LZ4_decompress_safe(
            payload.as_ptr() as *const _,
            decompressed_vec.as_mut_ptr() as *mut _,
            payload.len() as _,
            decompressed_vec.len() as _,
        ) {
            error if error < 0 => {
                let new_size = decompressed_vec.len() * 2;
                if new_size > MAX_MODULE_DECOMPRESSION_BOUND {
                    return Err(FatbinError::Lz4DecompressionFailure);
                }
                decompressed_vec.resize(decompressed_vec.len() * 2, 0);
            }
            real_decompressed_size => {
                decompressed_vec.truncate(real_decompressed_size as usize);
                return Ok(decompressed_vec);
            }
        }
    }
}

/// Some software patches compressed fatbin payloads that live in a mapped
/// module image before ZLUDA ever sees them (the CUDA runtime marks chunks it
/// already decompressed), which silently corrupts the LZ4 stream. The file on
/// disk still contains the original bytes, so locate the payload's file offset
/// through the PE section table and read it from disk instead.
#[cfg(windows)]
unsafe fn reload_compressed_payload_from_image(file: FatbinFile) -> Option<Vec<u8>> {
    use std::ffi::c_void;

    #[repr(C)]
    struct MemoryBasicInformation {
        base_address: *mut c_void,
        allocation_base: *mut c_void,
        allocation_protect: u32,
        partition_id: u16,
        _padding: u16,
        region_size: usize,
        state: u32,
        protect: u32,
        region_type: u32,
        _padding2: u32,
    }

    extern "system" {
        fn VirtualQuery(
            address: *const c_void,
            buffer: *mut MemoryBasicInformation,
            length: usize,
        ) -> usize;
        fn GetModuleFileNameW(module: *mut c_void, filename: *mut u16, size: u32) -> u32;
        fn CreateFileW(
            name: *const u16,
            desired_access: u32,
            share_mode: u32,
            security: *mut c_void,
            creation_disposition: u32,
            flags: u32,
            template: *mut c_void,
        ) -> *mut c_void;
        fn SetFilePointerEx(
            file: *mut c_void,
            distance: i64,
            new_position: *mut i64,
            method: u32,
        ) -> i32;
        fn ReadFile(
            file: *mut c_void,
            buffer: *mut c_void,
            size: u32,
            read: *mut u32,
            overlapped: *mut c_void,
        ) -> i32;
        fn CloseHandle(object: *mut c_void) -> i32;
    }

    const MEM_IMAGE: u32 = 0x0100_0000;
    const GENERIC_READ: u32 = 0x8000_0000;
    const FILE_SHARE_ALL: u32 = 0x7;
    const OPEN_EXISTING: u32 = 3;
    const FILE_ATTRIBUTE_NORMAL: u32 = 0x80;
    const FILE_BEGIN: u32 = 0;
    const INVALID_HANDLE_VALUE: *mut c_void = -1isize as *mut c_void;

    let payload = file.get_compressed_payload();
    let payload_ptr = payload.as_ptr().cast::<c_void>();

    let mut info = std::mem::zeroed::<MemoryBasicInformation>();
    if VirtualQuery(
        payload_ptr,
        &mut info,
        std::mem::size_of::<MemoryBasicInformation>(),
    ) == 0
        || info.region_type != MEM_IMAGE
        || info.allocation_base.is_null()
    {
        return None;
    }
    let mut path = [0u16; 32768];
    let path_len = GetModuleFileNameW(info.allocation_base, path.as_mut_ptr(), path.len() as u32);
    if path_len == 0 || path_len as usize >= path.len() {
        return None;
    }
    path[path_len as usize] = 0;
    let rva = (payload_ptr as usize).checked_sub(info.allocation_base as usize)? as u64;

    let file_handle = CreateFileW(
        path.as_ptr(),
        GENERIC_READ,
        FILE_SHARE_ALL,
        std::ptr::null_mut(),
        OPEN_EXISTING,
        FILE_ATTRIBUTE_NORMAL,
        std::ptr::null_mut(),
    );
    if file_handle == INVALID_HANDLE_VALUE {
        return None;
    }

    let mut header = vec![0u8; 4096];
    let mut read = 0u32;
    let read_ok = SetFilePointerEx(file_handle, 0, std::ptr::null_mut(), FILE_BEGIN) != 0
        && ReadFile(
            file_handle,
            header.as_mut_ptr().cast(),
            header.len() as u32,
            &mut read,
            std::ptr::null_mut(),
        ) != 0
        && read as usize >= 64;
    if !read_ok {
        CloseHandle(file_handle);
        return None;
    }
    let read_u16 = |offset: usize| {
        u16::from_le_bytes([header[offset], header[offset + 1]]) as usize
    };
    let read_u32 = |offset: usize| {
        u32::from_le_bytes([
            header[offset],
            header[offset + 1],
            header[offset + 2],
            header[offset + 3],
        ]) as u64
    };
    let e_lfanew = read_u32(0x3c) as usize;
    if e_lfanew + 24 > header.len() {
        CloseHandle(file_handle);
        return None;
    }
    let number_of_sections = read_u16(e_lfanew + 6);
    let size_of_optional_header = read_u16(e_lfanew + 20);
    let section_table = e_lfanew + 24 + size_of_optional_header;
    let mut file_offset = None;
    for index in 0..number_of_sections {
        let entry = section_table + index * 40;
        if entry + 40 > header.len() {
            break;
        }
        let virtual_size = read_u32(entry + 8);
        let virtual_address = read_u32(entry + 12);
        let size_of_raw_data = read_u32(entry + 16);
        let pointer_to_raw_data = read_u32(entry + 20);
        let section_size = std::cmp::max(virtual_size, size_of_raw_data);
        if rva >= virtual_address && rva < virtual_address + section_size {
            file_offset = Some(pointer_to_raw_data + (rva - virtual_address));
            break;
        }
    }
    let Some(file_offset) = file_offset else {
        CloseHandle(file_handle);
        return None;
    };
    let mut disk_payload = vec![0u8; payload.len()];
    let mut read = 0u32;
    let read_ok = SetFilePointerEx(
        file_handle,
        file_offset as i64,
        std::ptr::null_mut(),
        FILE_BEGIN,
    ) != 0
        && ReadFile(
            file_handle,
            disk_payload.as_mut_ptr().cast(),
            disk_payload.len() as u32,
            &mut read,
            std::ptr::null_mut(),
        ) != 0
        && read as usize == disk_payload.len();
    CloseHandle(file_handle);
    read_ok.then_some(disk_payload)
}

pub unsafe fn decompress_zstd(file: FatbinFile) -> Result<Vec<u8>, FatbinError> {
    let mut result = Vec::with_capacity(file.header.uncompressed_payload as usize);
    let payload = file.get_compressed_payload();
    match zstd_safe::decompress(&mut result, payload) {
        Ok(actual_size) => {
            result.truncate(actual_size);
            Ok(result)
        }
        Err(err) => Err(FatbinError::ZstdDecompressionFailure(err)),
    }
}

pub unsafe fn decompress_deflate(file: FatbinFile) -> Result<Vec<u8>, FatbinError> {
    let mut result = Vec::with_capacity(file.header.uncompressed_payload as usize);
    let mut decoder = ZlibDecoder::new(file.get_non_compressed_payload());
    match decoder.read_to_end(&mut result) {
        Ok(actual_size) => {
            result.truncate(actual_size);
            Ok(result)
        }
        Err(err) => Err(FatbinError::DeflateDecompressionFailure(err)),
    }
}
