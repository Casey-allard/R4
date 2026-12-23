fn main() {
    if std::env::var("CARGO_FEATURE_CUDA").is_ok() {
        let dir = std::env::var("UOR_Q40_CUDA_LIBDIR")
            .unwrap_or_else(|_| "/mnt/nvme2tb/claude/uor-native/tools".to_string());
        println!("cargo:rustc-link-search=native={}", dir);
        println!("cargo:rustc-link-lib=dylib=uor_q40_cuda");
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", dir);
        println!("cargo:rerun-if-env-changed=UOR_Q40_CUDA_LIBDIR");
    }
}
