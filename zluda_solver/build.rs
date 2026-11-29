#[cfg(windows)]
fn main() {
    println!("cargo:rustc-link-arg=delayimp.lib");
    println!("cargo:rustc-link-arg=/DELAYLOAD:amdhip64_7.dll");
}

#[cfg(not(windows))]
fn main() {}