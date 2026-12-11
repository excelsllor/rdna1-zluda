use super::driver;
use crate::r#impl::{driver::GlobalState, function::Function};
use crate::r#impl::{function, surf};
use cuda_types::{cuda::*, dark_api::FatbinFileHeader};
use dark_api::FunctionArgInfo;
use hip_runtime_sys::*;
use rustc_hash::FxHashMap;
use std::collections::hash_map;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::{
    borrow::Cow,
    ffi::{CStr, CString},
    fs, mem,
    ops::ControlFlow,
};
use zluda_common::{CodeLibraryRef, CodeModuleRef, ZludaObject};

pub(crate) struct Module {
    pub(crate) base: hipModule_t,
    pub(crate) sm_version: u32,
    pub(crate) bit32: Option<Metadata32Bit>,
    // Per-kernel argument sizes recovered from the PTX AST. 32-bit kernels get
    // them from `Metadata32Bit::explicit_args_size_align`; 64-bit kernels have
    // no metadata for it, so recompute here (needed by the graph recorder to
    // snapshot array-style launch arguments, see impl::graph::record_launch).
    pub(crate) arg_info: FxHashMap<String, Vec<FunctionArgInfo>>,
    mutable: Mutex<ModuleMutable>,
}

struct ModuleMutable {
    functions: FxHashMap<CString, Box<Function>>,
    surfrefs: FxHashMap<CString, Box<surf::SurfRefData>>,
}

impl ModuleMutable {
    pub(crate) fn get_function(
        &mut self,
        module: hipModule_t,
        sm_version: u32,
        name: CString,
        explicit_args_size_align: Option<Vec<FunctionArgInfo>>,
    ) -> Result<&Function, CUerror> {
        Ok(match self.functions.entry(name) {
            hash_map::Entry::Occupied(entry) => &*entry.into_mut(),
            hash_map::Entry::Vacant(entry) => {
                let mut func_handle = unsafe { std::mem::zeroed() };
                unsafe { hipModuleGetFunction(&mut func_handle, module, entry.key().as_ptr()) }?;
                let func = Box::new(Function {
                    name: entry.key().to_string_lossy().into_owned(),
                    base: func_handle,
                    sm_version,
                    explicit_args_size_align,
                });
                &*entry.insert(func)
            }
        })
    }
}

impl ZludaObject for Module {
    const COOKIE: usize = 0xe9138bd040487d4a;

    type Error = CUerror;
    type CudaHandle = CUmodule;

    fn drop_checked(&mut self) -> CUresult {
        unsafe { hipModuleUnload(self.base) }?;
        Ok(())
    }
}

pub(crate) struct Metadata32Bit {
    pub globals: Vec<Global32Bit>,
    pub explicit_args_size_align: FxHashMap<String, Vec<FunctionArgInfo>>,
}

impl Metadata32Bit {
    fn new(meta: &kernel_metadata::ModuleMetadata32Bit) -> Self {
        let globals = meta
            .globals
            .iter()
            .map(|g| Global32Bit {
                name: CString::new(&*g.name).unwrap(),
                initializer: g.initializer.to_vec(),
                align: g.align,
            })
            .collect();
        let explicit_args_size_align = meta
            .explicit_args_size_align
            .iter()
            .map(|(key, value)| {
                let key = key.to_string();
                let value = value
                    .iter()
                    .map(|(size, align)| FunctionArgInfo {
                        size: *size,
                        align: *align,
                    })
                    .collect();
                (key, value)
            })
            .collect();
        Self {
            globals,
            explicit_args_size_align,
        }
    }

    fn from_archived(archived: &kernel_metadata::ArchivedModuleMetadata32Bit) -> Self {
        let globals = archived
            .globals
            .iter()
            .map(|g| Global32Bit {
                name: CString::new(g.name.as_str()).unwrap(),
                initializer: g.initializer.to_vec(),
                align: g.align.to_native(),
            })
            .collect();
        let explicit_args_size_align = archived
            .explicit_args_size_align
            .iter()
            .map(|kv| {
                (
                    kv.0.to_string(),
                    kv.1.iter()
                        .map(|x| FunctionArgInfo {
                            size: x.0.to_native(),
                            align: x.1.to_native(),
                        })
                        .collect(),
                )
            })
            .collect();
        Self {
            globals,
            explicit_args_size_align,
        }
    }
}

pub(crate) struct Global32Bit {
    pub name: CString,
    pub initializer: Vec<u8>,
    pub align: u32,
}

impl Module {
    pub(crate) fn new(
        base: hipModule_t,
        sm_version: u32,
        bit32: Option<Metadata32Bit>,
        arg_info: FxHashMap<String, Vec<FunctionArgInfo>>,
    ) -> Self {
        Self {
            base,
            sm_version,
            arg_info,
            mutable: Mutex::new(ModuleMutable {
                functions: FxHashMap::default(),
                surfrefs: FxHashMap::default(),
            }),
            bit32,
        }
    }

    pub(crate) fn get_function<'a>(&'a self, name: &CStr) -> Result<&'static Function, CUerror> {
        let mut mutable = self.mutable.lock().map_err(|_| CUerror::UNKNOWN)?;
        let explicit_args = self
            .bit32
            .as_ref()
            .and_then(|meta| {
                meta.explicit_args_size_align
                    .get(name.to_str().ok()?)
                    .map(Vec::clone)
            })
            .or_else(|| self.arg_info.get(name.to_str().ok()?).cloned());
        mutable
            .get_function(self.base, self.sm_version, name.to_owned(), explicit_args)
            .map(|f| unsafe { (f as *const Function).as_ref().unwrap() })
    }
}

fn kernel_arg_info(
    module: &ptx_parser::Module,
) -> FxHashMap<String, Vec<FunctionArgInfo>> {
    // Recover per-kernel parameter sizes from the PTX declarations. The
    // recorder in impl::graph needs them to deep-copy array-style launch
    // arguments (`cuLaunchKernel` passes one pointer per argument, the pointed
    // values are caller-owned and die before a captured graph is replayed).
    let mut result = FxHashMap::default();
    for directive in &module.directives {
        let ptx_parser::Directive::Method(_, function) = directive else {
            continue;
        };
        let declaration = &function.func_directive;
        if !declaration.name.is_kernel() {
            continue;
        }
        let arguments = declaration
            .input_arguments
            .iter()
            .map(|variable| match variable.info.v_type.layout() {
                Some(layout) => FunctionArgInfo {
                    size: layout.size() as u32,
                    align: layout.align().min(u8::MAX as usize) as u32,
                },
                // texref/surfref are handles, i.e. pointers
                None => FunctionArgInfo { size: 8, align: 8 },
            })
            .collect();
        result.insert(declaration.name().to_string(), arguments);
    }
    result
}

fn get_best_ptx_and_compile(
    global_state: &GlobalState,
    image: CodeLibraryRef<'_>,
) -> Result<
    (
        hipModule_t,
        u32,
        Option<Metadata32Bit>,
        FxHashMap<String, Vec<FunctionArgInfo>>,
    ),
    CUerror,
> {
    let mut ptx_modules = Vec::new();
    unsafe {
        CodeLibraryRef::iterate_modules(image, |_, module| match module {
            Ok(CodeModuleRef::Text(ptx)) => {
                ptx_modules.push(Cow::Borrowed(ptx));
            }
            Ok(CodeModuleRef::File(file)) => {
                if file.header.kind != FatbinFileHeader::HEADER_KIND_PTX {
                    return;
                }
                if let Ok(text) = file.get_or_decompress_content(true) {
                    if let Some(text) = cow_bytes_to_str(text) {
                        ptx_modules.push(text);
                    }
                }
            }
            _ => {}
        })
    };
    let maybe_module = ptx_modules
        .iter()
        .rev() // TODO: actually sort by SM
        .try_fold(
            None,
            |acc: Option<(&Cow<'_, str>, ptx_parser::Module<'_>)>, src| {
                let maybe_ast = if cfg!(debug_assertions) {
                    ptx_parser::parse_module_checked(src)
                } else {
                    Ok(ptx_parser::parse_module_unchecked(src))
                };
                match maybe_ast {
                    Err(_) => ControlFlow::Continue(acc),
                    Ok(ast) => {
                        if ast.invalid_directives == 0 {
                            return ControlFlow::Break((src, ast));
                        } else {
                            ControlFlow::Continue(Some(match acc {
                                Some(best_known) => {
                                    if ast.invalid_directives < best_known.1.invalid_directives {
                                        (src, ast)
                                    } else {
                                        best_known
                                    }
                                }
                                None => (src, ast),
                            }))
                        }
                    }
                }
            },
        );
    let (text, module) = match maybe_module {
        ControlFlow::Break((ast, module)) | ControlFlow::Continue(Some((ast, module))) => {
            (Some(ast), module)
        }
        ControlFlow::Continue(None) => {
            if cfg!(debug_assertions) {
                return Err(CUerror::NO_BINARY_FOR_GPU);
            }
            (
                None,
                ptx_parser::Module {
                    ptx_version: (1, 0),
                    sm_version: 0,
                    directives: Vec::new(),
                    invalid_directives: usize::MAX,
                    address_size: 64,
                },
            )
        }
    };
    // TODO: get this information on initialization
    let arg_info = kernel_arg_info(&module);
    let hip_properties = get_hip_properties()?;
    let gcn_arch = get_gcn_arch(&hip_properties)?;
    // gcn_arch may carry target features, e.g. "gfx1010:xnack-"
    let isa_version = gcn_arch
        .split(':')
        .next()
        .unwrap_or(gcn_arch)
        .trim_start_matches("gfx")
        .chars()
        .take_while(|c| c.is_ascii_digit())
        .collect::<String>()
        .parse()
        .unwrap_or(0);
    let attributes = ExtraCacheAttributes {
        clock_rate: hip_properties.clockRate as u32,
        isa_version,
        is_debug: cfg!(debug_assertions),
        compiler_inputs: compiler_inputs_version(),
        wave64: std::env::var("ZLUDA_WAVE64").as_deref() == Ok("1"),
    };
    let mut cache_with_key = match (text, global_state.cache_path.as_ref()) {
        (Some(text), Some(p)) => (|| {
            let cache = zluda_cache::ModuleCache::open(p)?;
            let key = get_cache_key(gcn_arch, &text, &attributes)?;
            Some((cache, key))
        })(),
        _ => None,
    };
    let cached_binary = load_cached_binary(&mut cache_with_key);
    let (elf_module, sm_version, zluda32) = cached_binary
        .ok_or(CUerror::UNKNOWN)
        .or_else(|_| {
            compile_and_cache(gcn_arch, attributes, module, &mut cache_with_key).map_err(|e| {
                eprintln!("zluda: failed to compile module for {gcn_arch}: {e:?}");
                e
            })
        })?;
    let mut hip_module = unsafe { mem::zeroed() };
    let load_status = unsafe { hipModuleLoadData(&mut hip_module, elf_module.as_ptr().cast()) };
    if load_status.is_err() {
        eprintln!(
            "zluda: hipModuleLoadData failed for {gcn_arch} ({} bytes): {load_status:?}",
            elf_module.len()
        );
        load_status?;
    }
    Ok((hip_module, sm_version, zluda32, arg_info))
}

fn cow_bytes_to_str<'a>(data: Cow<'a, [u8]>) -> Option<Cow<'a, str>> {
    match data {
        Cow::Borrowed(bytes) => std::str::from_utf8(bytes).map(Cow::Borrowed).ok(),
        Cow::Owned(bytes) => String::from_utf8(bytes).map(Cow::Owned).ok(),
    }
}

pub(crate) fn load_hip_module(
    library: CodeLibraryRef,
) -> Result<
    (
        hipModule_t,
        u32,
        Option<Metadata32Bit>,
        FxHashMap<String, Vec<FunctionArgInfo>>,
    ),
    CUerror,
> {
    let global_state = driver::global_state()?;
    get_best_ptx_and_compile(global_state, library)
}

#[derive(serde::Serialize)]
struct ExtraCacheAttributes {
    is_debug: bool,
    clock_rate: u32,
    isa_version: u32,
    // Hash of every compiler-side blob baked into compiled modules
    // (IR shims, device libs, PTX impl bitcode). Any change to those inputs
    // changes the cache key, so stale binaries can never be reused (RDNA1 A1).
    compiler_inputs: String,
    // RDNA1 A3: wavefront mode changes codegen, so it must be in the key вЂ”
    // otherwise CU and WGP binaries would collide in the cache.
    wave64: bool,
}

fn get_hip_properties<'a>() -> Result<hipDeviceProp_tR0600, CUerror> {
    let hip_dev = super::context::get_current_device()?;
    let mut props = unsafe { mem::zeroed() };
    unsafe { hipGetDevicePropertiesR0600(&mut props, hip_dev) }?;
    Ok(props)
}

fn get_gcn_arch<'a>(props: &'a hipDeviceProp_tR0600) -> Result<&'a str, CUerror> {
    let gcn_arch = unsafe { CStr::from_ptr(props.gcnArchName.as_ptr()) };
    gcn_arch.to_str().map_err(|_| CUerror::UNKNOWN)
}

/// Hash of every compiler-side blob baked into compiled modules
/// (IR shims + device libs from llvm_zluda, PTX impl bitcode from ptx).
/// Any change to those inputs changes the module cache key (RDNA1 A1).
fn compiler_inputs_version() -> String {
    let mut hasher = blake3::Hasher::new();
    for blob in llvm_zluda::compile::baked_inputs() {
        hasher.update(blob);
    }
    for blob in ptx::baked_bitcode() {
        hasher.update(blob);
    }
    hasher.finalize().to_hex().to_string()
}

fn get_cache_key<'a, 'b>(
    isa: &'a str,
    text: &str,
    attributes: &impl serde::Serialize,
) -> Option<zluda_cache::ModuleKey<'a>> {
    // Serialization here is deterministic. When marking a type with
    // #[derive(serde::Serialize)] the derived implementation will just write
    // fields in the order of their declaration. It's not explictly guaranteed
    // by serde, but it is the only sensible thing to do, so I feel safe
    // to rely on it
    let serialized_attributes = serde_json::to_string(attributes).ok()?;
    Some(zluda_cache::ModuleKey {
        hash: blake3::hash(text.as_bytes()).to_hex(),
        compiler_version: "builtin",
        zluda_version: env!("VERGEN_GIT_SHA"),
        device: isa,
        backend_key: serialized_attributes,
        last_access: zluda_cache::ModuleCache::time_now(),
    })
}

fn load_cached_binary(
    cache_with_key: &mut Option<(zluda_cache::ModuleCache, zluda_cache::ModuleKey)>,
) -> Option<(Vec<u8>, u32, Option<Metadata32Bit>)> {
    let binary = cache_with_key
        .as_mut()
        .and_then(|(c, key)| c.get_module_binary(key))?;
    let sm_version = kernel_metadata::ModuleMetadataV1::read_object(&binary)?
        .sm_version
        .to_native();
    let zluda32 = kernel_metadata::ModuleMetadata32Bit::read_object(&binary)
        .map(Metadata32Bit::from_archived);
    Some((binary, sm_version, zluda32))
}

fn compile_and_cache(
    gcn_arch: &str,
    attributes: ExtraCacheAttributes,
    ast: ptx_parser::Module,
    cache_with_key: &mut Option<(zluda_cache::ModuleCache, zluda_cache::ModuleKey)>,
) -> Result<(Vec<u8>, u32, Option<Metadata32Bit>), CUerror> {
    // Optional IR/asm dump for debugging new kernels (RDNA1 A2):
    // set ZLUDA_DUMP_DIR to a directory, each compiled module then leaves
    // zluda_<id>_linked.ll / _opt.ll / _asm / _o next to each other.
    // Note: cached modules don't recompile, so dumps appear only on a cache
    // miss вЂ” point at a fresh kernel (or clear the cache) when debugging.
    static DUMP_COUNTER: AtomicU64 = AtomicU64::new(0);
    let dump_hook: Option<Box<dyn Fn(&Vec<u8>, String)>> =
        std::env::var("ZLUDA_DUMP_DIR").ok().map(|dir| {
            let id = DUMP_COUNTER.fetch_add(1, Ordering::Relaxed);
            let dir = std::path::PathBuf::from(dir);
            Box::new(move |data: &Vec<u8>, name: String| {
                let _ = fs::create_dir_all(&dir);
                let _ = fs::write(dir.join(format!("zluda_{id:04}_{name}")), data);
            }) as Box<dyn Fn(&Vec<u8>, String)>
        });
    let llvm_module = ptx::to_llvm_module(
        ast,
        ptx::Attributes {
            clock_rate: attributes.clock_rate,
            isa_version: attributes.isa_version,
        },
        |_| {},
    )
    .map_err(|e| {
        eprintln!("zluda: ptx -> llvm translation failed: {e}");
        CUerror::UNKNOWN
    })?;
    let ptx_impl = llvm_module.linked_bitcode();
    let sm_version = llvm_module.metadata.sm_version;
    let metadata32 = llvm_module.metadata32.as_ref().map(Metadata32Bit::new);
    let elf_module = llvm_zluda::compile(
        &llvm_module.context,
        gcn_arch,
        llvm_module.llvm_ir,
        ptx_impl,
        llvm_module.attributes_ir,
        llvm_module.metadata,
        llvm_module.metadata32,
        dump_hook.as_deref(),
    )
    .map_err(|e| {
        eprintln!("zluda: llvm_zluda::compile failed for {gcn_arch}: {e}");
        CUerror::UNKNOWN
    })?;
    if let Some((cache, key)) = cache_with_key {
        key.last_access = zluda_cache::ModuleCache::time_now();
        cache.insert_module(key, &elf_module);
    }
    Ok((elf_module, sm_version, metadata32))
}

pub(crate) fn load(module: &mut CUmodule, fname: &CStr) -> CUresult {
    let mut image = fs::read(fname.to_str().map_err(|_| CUerror::INVALID_VALUE)?)
        .map_err(|_| CUerror::INVALID_VALUE)?;
    // Null-terminate the image, in case it's text
    image.push(0);
    let library = unsafe { CodeLibraryRef::try_load(image.as_ptr() as *const std::ffi::c_void) }
        .map_err(|_| CUerror::NO_BINARY_FOR_GPU)?;
    let (hip_module, sm_version, meta32, arg_info) = load_hip_module(library)?;
    *module = Module::new(hip_module, sm_version, meta32, arg_info).wrap();
    Ok(())
}

pub(crate) fn load_data(module: &mut CUmodule, image: &std::ffi::c_void) -> CUresult {
    let library =
        unsafe { CodeLibraryRef::try_load(image) }.map_err(|_| CUerror::NO_BINARY_FOR_GPU)?;
    let (hip_module, sm_version, meta32, arg_info) = load_hip_module(library)?;
    *module = Module::new(hip_module, sm_version, meta32, arg_info).wrap();
    Ok(())
}

pub(crate) fn load_data_ex(
    module: &mut CUmodule,
    image: &std::ffi::c_void,
    _num_options: ::std::os::raw::c_uint,
    _options: Option<&mut CUjit_option_enum>,
    _option_values: Option<&mut *mut ::core::ffi::c_void>,
) -> CUresult {
    load_data(module, image)
}

pub(crate) fn unload(hmod: CUmodule) -> CUresult {
    zluda_common::drop_checked::<Module>(hmod)
}

pub(crate) fn get_function(
    hfunc: &mut &function::Function,
    module: &Module,
    name: &CStr,
) -> CUresult {
    *hfunc = module.get_function(name)?;
    Ok(())
}

pub(crate) fn get_global_v2(
    dptr: *mut hipDeviceptr_t,
    bytes: *mut usize,
    hmod: &Module,
    name: *const ::core::ffi::c_char,
) -> hipError_t {
    unsafe { hipModuleGetGlobal(dptr, bytes, hmod.base, name) }
}

pub(crate) fn get_loading_mode(mode: &mut cuda_types::cuda::CUmoduleLoadingMode) -> CUresult {
    *mode = cuda_types::cuda::CUmoduleLoadingMode::CU_MODULE_LAZY_LOADING;
    Ok(())
}

pub(crate) fn load_fat_binary(module: &mut CUmodule, image: &std::ffi::c_void) -> CUresult {
    load_data(module, image)
}

pub(crate) unsafe fn get_tex_ref(
    texref: *mut *mut textureReference,
    hmod: &Module,
    name: *const ::core::ffi::c_char,
) -> hipError_t {
    hipModuleGetTexRef(texref, hmod.base, name)
}

pub(crate) unsafe fn get_surf_ref(
    surfref: &mut &surf::SurfRefData,
    hmod: &Module,
    name: *const ::core::ffi::c_char,
) -> hipError_t {
    if name.is_null() {
        return Err(hipErrorCode_t::InvalidValue);
    }
    let name = CStr::from_ptr(name).to_owned();
    let result: *const surf::SurfRefData = {
        let mut module_mutable = hmod.mutable.lock().map_err(|_| hipErrorCode_t::Unknown)?;
        match module_mutable.surfrefs.entry(name) {
            hash_map::Entry::Occupied(entry) => std::ptr::from_ref(entry.get().as_ref()),
            hash_map::Entry::Vacant(entry) => {
                let mut texref = std::ptr::null_mut();
                hipModuleGetTexRef(&mut texref, hmod.base, entry.key().as_ptr())?;
                let mut devptr = mem::zeroed();
                let mut bytes = mem::zeroed();
                hipModuleGetGlobal(&mut devptr, &mut bytes, hmod.base, entry.key().as_ptr())?;
                std::ptr::from_ref(entry.insert(Box::new(surf::SurfRefData {
                    base: texref,
                    devptr,
                })))
            }
        }
    };
    *surfref = &*result;
    Ok(())
}





