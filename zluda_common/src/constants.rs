pub const PROJECT_SUFFIX: &[u8] = b" [ZLUDA]\0";
const COMPUTE_CAPABILITY_MAJOR: i32 = 8;
const COMPUTE_CAPABILITY_MINOR: i32 = 6;

/// Compute capability values that no real NVIDIA part uses but that ZLUDA used
/// to report (8.5) must be mapped onto the closest supported one.
///
/// Triton asks the driver for the device capability and builds an NVPTX target
/// machine from it. LLVM's NVPTX backend has no `sm_85` processor: it prints
/// `'sm_85' is not a recognized processor for this target (ignoring processor)`
/// and falls back to a subtarget without `shfl.sync` support, so every Triton
/// kernel that contains a warp reduction aborts with
/// `LLVM ERROR: Cannot select: intrinsic %llvm.nvvm.shfl.sync.bfly.i32`
/// (exit 0x80000003). 8.5 → 8.6 (Ampere consumer) keeps the "Ampere-class"
/// feature set while giving Triton a processor LLVM actually knows.
fn normalize_compute_capability(major: i32, minor: i32) -> (i32, i32) {
    match (major, minor) {
        (8, 5) => (8, 6),
        other => other,
    }
}

#[cfg(target_pointer_width = "64")]
pub const BLAS_HANDLE_COOKIE: usize = 0x57c3fdb0fd72b08e;

pub fn compute_capability() -> (i32, i32) {
    let (major, minor) = std::env::var("ZLUDA_CC")
        .or_else(|_| std::env::var("ZLUDA_SM"))
        .ok()
        .and_then(|s| {
            let mut parts = s.split('.');
            let major = parts.next()?.parse::<i32>().ok()?;
            let minor = parts.next().unwrap_or("0").parse::<i32>().ok()?;
            Some((major, minor))
        })
        .unwrap_or((COMPUTE_CAPABILITY_MAJOR, COMPUTE_CAPABILITY_MINOR));
    normalize_compute_capability(major, minor)
}
