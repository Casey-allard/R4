use std::env;
use std::path::PathBuf;
use std::process::Command;

fn compile_ptx(src: &str, out_name: &str, arch: &str, out_dir: &PathBuf) {
    println!("cargo:rerun-if-changed={src}");
    let ptx_path = out_dir.join(out_name);
    let status = Command::new("nvcc")
        .args([
            "-ptx",
            "-O3",
            "--use_fast_math",
            &format!("-arch={arch}"),
            "-o",
            ptx_path.to_str().unwrap(),
            src,
        ])
        .status();

    match status {
        Ok(s) if s.success() => {}
        Ok(s) => panic!("nvcc failed compiling {src} with exit code {:?}", s.code()),
        Err(e) => panic!(
            "Failed to invoke nvcc for {src} (run this crate on wick with CUDA Toolkit installed): {e}"
        ),
    }
}

fn main() {
    if cfg!(target_os = "linux") {
        println!("cargo:rustc-link-lib=dl");
    }
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let arch = env::var("UOR_CUDA_ARCH").unwrap_or_else(|_| "sm_89".to_string());

    compile_ptx("cuda/uor_r4_native.cu", "uor_r4_native.ptx", &arch, &out_dir);
    println!("cargo:rerun-if-changed=cuda/weight_codes_ste.cuh");
    compile_ptx("cuda/uor_r4_gate1.cu", "uor_r4_gate1.ptx", &arch, &out_dir);
}
