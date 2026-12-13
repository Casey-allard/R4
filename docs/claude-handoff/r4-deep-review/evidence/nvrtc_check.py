# Compile a .cu file to PTX with NVRTC (no nvcc driver available here), then ptxas for sm_89.
import ctypes, sys, subprocess
lib = ctypes.CDLL("/tmp/nvrtc/nvidia/cuda_nvrtc/lib/libnvrtc.so.12")
src = open(sys.argv[1], "rb").read()
out = sys.argv[2]
stdint = b"""#pragma once
typedef signed char int8_t; typedef unsigned char uint8_t;
typedef short int16_t; typedef unsigned short uint16_t;
typedef int int32_t; typedef unsigned int uint32_t;
typedef long long int64_t; typedef unsigned long long uint64_t;
typedef unsigned long long size_t_unused;
#define INT32_MAX 2147483647
#define INT64_MAX 9223372036854775807LL
"""
hdrs = (ctypes.c_char_p * 2)(stdint, b"#pragma once\n")
names = (ctypes.c_char_p * 2)(b"stdint.h", b"math.h")
prog = ctypes.c_void_p()
r = lib.nvrtcCreateProgram(ctypes.byref(prog), src, sys.argv[1].encode(), 2, hdrs, names)
assert r == 0, r
opts = [b"--gpu-architecture=compute_89", b"-default-device", b"--use_fast_math", b"-std=c++17"]
copts = (ctypes.c_char_p * len(opts))(*opts)
r = lib.nvrtcCompileProgram(prog, len(opts), copts)
n = ctypes.c_size_t()
lib.nvrtcGetProgramLogSize(prog, ctypes.byref(n))
log = ctypes.create_string_buffer(n.value)
lib.nvrtcGetProgramLog(prog, log)
txt = log.value.decode(errors="replace").strip()
if txt:
    print(txt)
if r != 0:
    print("NVRTC FAILED", r); sys.exit(1)
lib.nvrtcGetPTXSize(prog, ctypes.byref(n))
ptx = ctypes.create_string_buffer(n.value)
lib.nvrtcGetPTX(prog, ptx)
open(out, "wb").write(ptx.raw.rstrip(b"\0"))
p = subprocess.run(["/tmp/nvcc/nvidia/cuda_nvcc/bin/ptxas", "-arch=sm_89", "-O3", "-v", out, "-o", out + ".cubin"], capture_output=True, text=True)
print("ptxas rc", p.returncode)
print(p.stderr[-4000:] if p.returncode else "\n".join(l for l in p.stderr.splitlines() if "Compiling entry" in l or "Used" in l))
sys.exit(p.returncode)
