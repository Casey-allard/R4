#!/usr/bin/env bash
set -euo pipefail

echo "============================================================"
echo " UOR-R4 Native Gate 0 Verification Suite (Pure Rust + CUDA)"
echo " Zero Python · Zero PyTorch · Zero MatMul · Zero Softmax"
echo "============================================================"

echo ""
echo "[0/5] Environment & Hardware Check"
uname -a
lscpu | grep -E "Model name|CPU\(s\):|L1d|L2|L3|Flags" | head -n 8 || true
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
else
  echo "WARNING: nvidia-smi not found (CPU-only mode)"
fi
rustc --version
cargo --version
if command -v nvcc >/dev/null 2>&1; then
  nvcc --version | grep -E "release|Build" || nvcc --version
else
  echo "WARNING: nvcc not found — skipping CUDA SM_89 tests"
fi

echo ""
echo "[1/5] Native CPU Gate 0 — Tier 1 (uor-hopf-256k, 233.4 KB active/tok, full 120-expert bank)"
RUSTFLAGS="-C target-cpu=native" cargo run --release -p uor-r4-cpu-serve -- --tier 256k --tokens 8192

echo ""
echo "[2/5] Native CPU Gate 0 — Tier 2 (uor-hopf-1.5m, 1,612.5 KB active/tok, full 120-expert bank)"
RUSTFLAGS="-C target-cpu=native" cargo run --release -p uor-r4-cpu-serve -- --tier 1.5m --tokens 4096

echo ""
echo "[3/5] WASM SIMD128 Zero-WebGPU Build Check (laptop & phone browser target)"
if rustup target list --installed 2>/dev/null | grep -q "wasm32-unknown-unknown"; then
  RUSTFLAGS="-C target-feature=+simd128" cargo build --release --lib --target wasm32-unknown-unknown -p uor-r4-cpu-serve
  ls -lh target/wasm32-unknown-unknown/release/uor_r4_cpu_serve.wasm
else
  echo "SKIP: wasm32-unknown-unknown target not installed (install with: rustup target add wasm32-unknown-unknown)"
fi

if command -v nvcc >/dev/null 2>&1 && command -v nvidia-smi >/dev/null 2>&1; then
  echo ""
  echo "[4/5] CUDA SM_89 Gate 0 — Tier 1 (uor-hopf-256k) Bit-Exact Parity + RTX 4090 Throughput"
  cargo run --release -p uor-r4-cuda-train -- --tier 256k --batch 256 --steps 200
  cargo run --release -p uor-r4-cuda-train -- --tier 256k --batch 1024 --steps 100

  echo ""
  echo "[5/5] CUDA SM_89 Gate 0 — Tier 2 (uor-hopf-1.5m) Bit-Exact Parity + RTX 4090 Throughput"
  cargo run --release -p uor-r4-cuda-train -- --tier 1.5m --batch 256 --steps 200
  cargo run --release -p uor-r4-cuda-train -- --tier 1.5m --batch 1024 --steps 100

  echo ""
  echo "UORL v1 Header Proofs:"
  ls -lh *.gate0.uor-lut
  sha256sum *.gate0.uor-lut
else
  echo ""
  echo "[4/5 & 5/5] SKIPPED CUDA tests (nvcc or nvidia-smi unavailable on this host)"
fi

echo ""
echo "============================================================"
echo " GATE 0 COMPLETE — Paste this full output back to Studio."
echo "============================================================"
