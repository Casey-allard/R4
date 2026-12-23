//! Stage P7-L1A: Native Pure-Integer 40-Layer UOR-R4 (`UORQ40`) Engine
//!
//! Zero floating-point matmul, zero softmax, zero `expf`/`sqrtf` in serving.
//! Bit-identical specification shared across:
//! - Rust CPU (`uor-r4-core::q40`, `uor-r4-q40-serve`)
//! - CUDA SM 8.9 (`uor-r4-q40-serve/cuda/q40_serve.cu`)
//! - Browser WASM SIMD128 (`src/engine/uorQ40Wasm.ts`)

pub mod format;
pub mod forward;
pub mod int_ops;
pub mod tokenizer;

pub const UORQ40_FWHT_SEED: u64 = 0x5157_454E_3451_2048u64;
pub const Q16_ONE: i32 = 1 << 16; // 65536
pub const Q18_ONE: i32 = 1 << 18; // 262144
pub const Q15_ONE_Q40: i32 = 1 << 15; // 32768
pub const QSA_CUBIC_BIAS_Q16: i32 = 32768; // 0.5 in Q16 (P7-L0 L0-3S optimum)
