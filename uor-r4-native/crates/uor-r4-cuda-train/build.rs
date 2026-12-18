use std::env;
use std::path::PathBuf;
use std::process::Command;

fn compile_ptx(src: &str, out_name: &str, arch: &str, out_dir: &PathBuf, verify_cubin: Option<&str>) {
    println!("cargo:rerun-if-changed={src}");
    let ptx_path = out_dir.join(out_name);
    let status = Command::new("nvcc")
        .args([
            "-ptx",
            "-O3",
            "--use_fast_math",
            "--ptxas-options=-v",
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

    if let Some(cubin_name) = verify_cubin {
        let cubin_path = out_dir.join(cubin_name);
        let out = Command::new("nvcc")
            .args([
                "-cubin",
                "-O3",
                "--use_fast_math",
                "--ptxas-options=-v",
                &format!("-arch={arch}"),
                "-o",
                cubin_path.to_str().unwrap(),
                src,
            ])
            .output()
            .expect("Failed to invoke nvcc -cubin");
        if !out.status.success() {
            panic!(
                "nvcc -cubin failed for {src}: {}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
        let log = format!(
            "{}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        for line in log.lines() {
            if line.contains("bytes stack frame") || line.contains("spill stores") || line.contains("spill loads") {
                let bad_stack = line.contains("bytes stack frame") && !line.contains("0 bytes stack frame");
                let bad_store = line.contains("spill stores") && !line.contains("0 bytes spill stores");
                let bad_load = line.contains("spill loads") && !line.contains("0 bytes spill loads");
                if bad_stack || bad_store || bad_load {
                    panic!("Register spill or stack frame detected in {src}: {line}");
                }
            }
        }
    }
}

fn main() {
    if cfg!(target_os = "linux") {
        println!("cargo:rustc-link-lib=dl");
    }
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let arch = env::var("UOR_CUDA_ARCH").unwrap_or_else(|_| "sm_89".to_string());

    compile_ptx("cuda/uor_r4_native.cu", "uor_r4_native.ptx", &arch, &out_dir, None);
    println!("cargo:rerun-if-changed=cuda/weight_codes_ste.cuh");
    compile_ptx("cuda/uor_r4_gate1.cu", "uor_r4_gate1.ptx", &arch, &out_dir, None);
    compile_ptx(
        "cuda/uor_r4_p13_native.cu",
        "uor_r4_p13_native.ptx",
        &arch,
        &out_dir,
        Some("uor_r4_p13_native.cubin"),
    );
}
