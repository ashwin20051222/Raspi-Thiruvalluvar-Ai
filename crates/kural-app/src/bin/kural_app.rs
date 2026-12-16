//! Backwards-compatible `kural-app` alias binary delegating to `raspi-thiruvalluvar`.
#![forbid(unsafe_code)]

#[cfg(target_os = "linux")]
#[global_allocator]
static GLOBAL: tikv_jemallocator::Jemalloc = tikv_jemallocator::Jemalloc;

fn main() {
    kural_app::run_app();
}
