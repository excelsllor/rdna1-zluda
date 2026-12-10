//! Fast path for CUDA GEMV with M == 1 (and level-2 gemv): our own HIP kernel
//! instead of rocBLAS' generic path.
//!
//! The kernel artifact is built out-of-band (see tools/build-gemv-hsaco.cmd) and
//! embedded into cublas.dll, exactly like ptx/lib/zluda_ptx_impl.bc is embedded
//! in the ptx crate (ptx/src/pass/mod.rs:37).
//!
//! All "does this call qualify" checks live in impl.rs; this module only owns the
//! module/function cache and the launch.

use hip_runtime_sys::{
    hipFunction_t, hipModuleGetFunction, hipModuleLaunchKernel, hipModuleLoadData, hipModule_t,
    hipStream_t,
};
use rocblas_sys::rocblas_datatype;
use std::ffi::{c_void, CStr};
use std::ptr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;

/// `zluda_blas/hsaco/gemv_m1_gfx1010.hsaco` (gfx1010 = RDNA1, RX 5700/5700 XT).
const HSACO: &[u8] = include_bytes!("../hsaco/gemv_m1_gfx1010.hsaco");

// Three rows-per-block variants per dtype; see gemv_m1.hip for why.
const KERNEL_F16_R8: &CStr = c"gemv_m1_f16_r8";
const KERNEL_F16_R4: &CStr = c"gemv_m1_f16_r4";
const KERNEL_F16_R2: &CStr = c"gemv_m1_f16_r2";
const KERNEL_BF16_R8: &CStr = c"gemv_m1_bf16_r8";
const KERNEL_BF16_R4: &CStr = c"gemv_m1_bf16_r4";
const KERNEL_BF16_R2: &CStr = c"gemv_m1_bf16_r2";
const KERNEL_F32_R8: &CStr = c"gemv_m1_f32_r8";
const KERNEL_F32_R4: &CStr = c"gemv_m1_f32_r4";
const KERNEL_F32_R2: &CStr = c"gemv_m1_f32_r2";

/// Ровно столько потоков в workgroup зашито в ядро (`#define BLOCK 256`).
const BLOCK: u32 = 256;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Dtype {
    F16,
    Bf16,
    F32,
}

impl Dtype {
    /// Сколько элементов помещается в 16-байтовый вектор (требование ядра).
    pub(crate) fn vector_width(self) -> i32 {
        match self {
            Dtype::F32 => 4,
            Dtype::F16 | Dtype::Bf16 => 8,
        }
    }

    /// Rows per block for this reduction length. Small K needs one warp per row
    /// (8 rows/block); large K gives each row more threads.
    fn rows_for(k: i32) -> i32 {
        if k <= 1024 {
            8
        } else if k <= 3072 {
            4
        } else {
            2
        }
    }
}

/// `rocblas_datatype` -> наш dtype. `None` = не наш случай (fallback в rocBLAS).
pub(crate) fn dtype_from_rocblas(dtype: rocblas_datatype) -> Option<Dtype> {
    match dtype {
        rocblas_datatype::rocblas_datatype_f16_r => Some(Dtype::F16),
        rocblas_datatype::rocblas_datatype_bf16_r => Some(Dtype::Bf16),
        rocblas_datatype::rocblas_datatype_f32_r => Some(Dtype::F32),
        _ => None,
    }
}

/// `ZLUDA_GEMV_M1=0` (или `false`) — полностью выключить fast path без пересборки.
pub(crate) fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| match std::env::var("ZLUDA_GEMV_M1") {
        Ok(v) => v != "0" && !v.eq_ignore_ascii_case("false"),
        Err(_) => true,
    })
}

/// `ZLUDA_GEMV_TRACE=1` — печатать по строке на каждый перехваченный вызов.
pub(crate) fn trace() -> bool {
    static TRACE: OnceLock<bool> = OnceLock::new();
    *TRACE.get_or_init(|| match std::env::var("ZLUDA_GEMV_TRACE") {
        Ok(v) => v != "0" && !v.eq_ignore_ascii_case("false"),
        Err(_) => false,
    })
}

struct GemvModule {
    // Держим модуль живым: hipModuleUnload освободил бы и функции.
    _module: hipModule_t,
    f16_r8: hipFunction_t,
    f16_r4: hipFunction_t,
    f16_r2: hipFunction_t,
    bf16_r8: hipFunction_t,
    bf16_r4: hipFunction_t,
    bf16_r2: hipFunction_t,
    f32_r8: hipFunction_t,
    f32_r4: hipFunction_t,
    f32_r2: hipFunction_t,
}

// Отдельных `unsafe impl Send/Sync` не нужно: hipModule_t/hipFunction_t уже
// Send+Sync (ext/hip_runtime-sys/src/lib.rs:14121-14124), поэтому `OnceLock`
// с этим типом компилируется как есть.

impl GemvModule {
    unsafe fn load() -> Option<GemvModule> {
        // Итерация по ядру без пересборки DLL: ZLUDA_GEMV_HSACO=<путь к .hsaco>.
        let image: &'static [u8] = match std::env::var("ZLUDA_GEMV_HSACO") {
            Ok(path) => match std::fs::read(&path) {
                Ok(bytes) => &*Box::leak(bytes.into_boxed_slice()),
                Err(err) => {
                    eprintln!("zluda: gemv: cannot read ZLUDA_GEMV_HSACO={path}: {err}");
                    return None;
                }
            },
            Err(_) => HSACO,
        };

        // Поднимаем HIP runtime на этом потоке (иначе hipModuleLoadData может
        // вернуть hipErrorNotInitialized на «свежем» рабочем потоке).
        let mut device: i32 = 0;
        if let Err(err) = hip_runtime_sys::hipGetDevice(&mut device) {
            eprintln!("zluda: gemv: hipGetDevice failed ({err:?}); fast path disabled");
            return None;
        }

        let mut module = hipModule_t(ptr::null_mut());
        if let Err(err) = hipModuleLoadData(&mut module, image.as_ptr().cast()) {
            // Не тот gfx, битый/устаревший hsaco, нет контекста.
            eprintln!(
                "zluda: gemv: hipModuleLoadData failed on device {device} ({err:?}, {} bytes); \
                 falling back to rocBLAS",
                image.len()
            );
            return None;
        }

        let mut f16_r8 = hipFunction_t(ptr::null_mut());
        let mut f16_r4 = hipFunction_t(ptr::null_mut());
        let mut f16_r2 = hipFunction_t(ptr::null_mut());
        let mut bf16_r8 = hipFunction_t(ptr::null_mut());
        let mut bf16_r4 = hipFunction_t(ptr::null_mut());
        let mut bf16_r2 = hipFunction_t(ptr::null_mut());
        let mut f32_r8 = hipFunction_t(ptr::null_mut());
        let mut f32_r4 = hipFunction_t(ptr::null_mut());
        let mut f32_r2 = hipFunction_t(ptr::null_mut());
        for (name, slot) in [
            (KERNEL_F16_R8, &mut f16_r8),
            (KERNEL_F16_R4, &mut f16_r4),
            (KERNEL_F16_R2, &mut f16_r2),
            (KERNEL_BF16_R8, &mut bf16_r8),
            (KERNEL_BF16_R4, &mut bf16_r4),
            (KERNEL_BF16_R2, &mut bf16_r2),
            (KERNEL_F32_R8, &mut f32_r8),
            (KERNEL_F32_R4, &mut f32_r4),
            (KERNEL_F32_R2, &mut f32_r2),
        ] {
            if let Err(err) = hipModuleGetFunction(slot, module, name.as_ptr()) {
                eprintln!(
                    "zluda: gemv: kernel {} missing in hsaco ({err:?}); falling back to rocBLAS",
                    name.to_string_lossy()
                );
                return None;
            }
        }

        Some(GemvModule {
            _module: module,
            f16_r8,
            f16_r4,
            f16_r2,
            bf16_r8,
            bf16_r4,
            bf16_r2,
            f32_r8,
            f32_r4,
            f32_r2,
        })
    }

    fn function(&self, dtype: Dtype, rows: i32) -> hipFunction_t {
        match (dtype, rows) {
            (Dtype::F16, 8) => self.f16_r8,
            (Dtype::F16, 4) => self.f16_r4,
            (Dtype::F16, _) => self.f16_r2,
            (Dtype::Bf16, 8) => self.bf16_r8,
            (Dtype::Bf16, 4) => self.bf16_r4,
            (Dtype::Bf16, _) => self.bf16_r2,
            (Dtype::F32, 8) => self.f32_r8,
            (Dtype::F32, 4) => self.f32_r4,
            (Dtype::F32, _) => self.f32_r2,
        }
    }
}

fn gemv_module() -> Option<&'static GemvModule> {
    static LOCK: OnceLock<Option<GemvModule>> = OnceLock::new();
    // SAFETY: load() трогает только HIP runtime и вызывается один раз.
    LOCK.get_or_init(|| unsafe { GemvModule::load() }).as_ref()
}

/// Запуск ядра: `y[row * inc_y] = alpha * sum_i w[row * ldw + i] * x[i] + beta * y[...]`.
///
/// `Err(())` — ядро не запустилось (модуль не загрузился / ошибка запуска);
/// вызывающая сторона обязана сделать fallback в rocBLAS.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn launch(
    stream: hipStream_t,
    dtype: Dtype,
    w: *const c_void,
    x: *const c_void,
    y: *mut c_void,
    n: i32,
    k: i32,
    ldw: i32,
    inc_y: i32,
    alpha: f32,
    beta: f32,
) -> Result<(), ()> {
    let Some(module) = gemv_module() else {
        return Err(());
    };
    let rows = Dtype::rows_for(k);
    let function = module.function(dtype, rows);

    // hipModuleLaunchKernel принимает МАССИВ УКАЗАТЕЛЕЙ на значения аргументов,
    // а не сами значения. Порядок обязан совпадать с сигнатурой ядра:
    //   (w, x, y, n, k, ldw, inc_y, alpha, beta, has_beta).
    let mut p_w = w as *mut c_void;
    let mut p_x = x as *mut c_void;
    let mut p_y = y;
    let mut p_n = n;
    let mut p_k = k;
    let mut p_ldw = ldw;
    let mut p_inc_y = inc_y;
    let mut p_alpha = alpha;
    let mut p_beta = beta;
    let mut p_has_beta: i32 = if beta != 0.0 { 1 } else { 0 };

    let mut args: [*mut c_void; 10] = [
        (&mut p_w as *mut *mut c_void).cast(),
        (&mut p_x as *mut *mut c_void).cast(),
        (&mut p_y as *mut *mut c_void).cast(),
        (&mut p_n as *mut i32).cast(),
        (&mut p_k as *mut i32).cast(),
        (&mut p_ldw as *mut i32).cast(),
        (&mut p_inc_y as *mut i32).cast(),
        (&mut p_alpha as *mut f32).cast(),
        (&mut p_beta as *mut f32).cast(),
        (&mut p_has_beta as *mut i32).cast(),
    ];

    let grid_x = ((n as u32) + rows as u32 - 1) / rows as u32;
    let status = hipModuleLaunchKernel(
        function,
        grid_x,
        1,
        1,
        BLOCK,
        1,
        1,
        0,
        stream,
        args.as_mut_ptr(),
        ptr::null_mut(),
    );

    if status.is_err() {
        static WARNED: AtomicBool = AtomicBool::new(false);
        if !WARNED.swap(true, Ordering::Relaxed) {
            eprintln!("zluda: gemv: hipModuleLaunchKernel failed ({status:?}); using rocBLAS");
        }
        return Err(());
    }
    Ok(())
}
