//! Minimal, version-independent CUDA Driver API (`libcuda.so.1`) loader via POSIX `dlopen`/`dlsym`.
//!
//! - Works on CUDA 12.x, CUDA 13.1 (V13.1.115 / Driver 595+), and future drivers with ZERO version locks.
//! - Loads strictly `nvcc`-compiled PTX via `cuModuleLoadData` (ZERO NVRTC).
//! - Zero external crates.

use std::ffi::{c_char, c_int, c_uint, c_void, CString};
use std::marker::PhantomData;
use std::mem::{size_of, transmute_copy};
use std::ptr::{null, null_mut};

pub type CUresult = c_int;
pub type CUdevice = c_int;
pub type CUcontext = *mut c_void;
pub type CUmodule = *mut c_void;
pub type CUfunction = *mut c_void;
pub type CUstream = *mut c_void;
pub type CUevent = *mut c_void;
pub type CUdeviceptr = u64;

const RTLD_LAZY: c_int = 1;

extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

type FnCuInit = unsafe extern "C" fn(c_uint) -> CUresult;
type FnCuDeviceGet = unsafe extern "C" fn(*mut CUdevice, c_int) -> CUresult;
type FnCuDevicePrimaryCtxRetain = unsafe extern "C" fn(*mut CUcontext, CUdevice) -> CUresult;
type FnCuCtxSetCurrent = unsafe extern "C" fn(CUcontext) -> CUresult;
type FnCuCtxSynchronize = unsafe extern "C" fn() -> CUresult;
type FnCuModuleLoadData = unsafe extern "C" fn(*mut CUmodule, *const c_void) -> CUresult;
type FnCuModuleGetFunction = unsafe extern "C" fn(*mut CUfunction, CUmodule, *const c_char) -> CUresult;
type FnCuMemAlloc = unsafe extern "C" fn(*mut CUdeviceptr, usize) -> CUresult;
type FnCuMemFree = unsafe extern "C" fn(CUdeviceptr) -> CUresult;
type FnCuMemsetD8 = unsafe extern "C" fn(CUdeviceptr, u8, usize) -> CUresult;
type FnCuMemcpyHtoD = unsafe extern "C" fn(CUdeviceptr, *const c_void, usize) -> CUresult;
type FnCuMemcpyDtoH = unsafe extern "C" fn(*mut c_void, CUdeviceptr, usize) -> CUresult;
type FnCuLaunchKernel = unsafe extern "C" fn(
    CUfunction,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    CUstream,
    *mut *mut c_void,
    *mut *mut c_void,
) -> CUresult;
type FnCuStreamCreate = unsafe extern "C" fn(*mut CUstream, c_uint) -> CUresult;
type FnCuStreamDestroy = unsafe extern "C" fn(CUstream) -> CUresult;
type FnCuEventCreate = unsafe extern "C" fn(*mut CUevent, c_uint) -> CUresult;
type FnCuEventDestroy = unsafe extern "C" fn(CUevent) -> CUresult;
type FnCuEventRecord = unsafe extern "C" fn(CUevent, CUstream) -> CUresult;
type FnCuStreamWaitEvent = unsafe extern "C" fn(CUstream, CUevent, c_uint) -> CUresult;
type FnCuGetErrorName = unsafe extern "C" fn(CUresult, *mut *const c_char) -> CUresult;

pub struct CudaDriver {
    cu_init: FnCuInit,
    cu_device_get: FnCuDeviceGet,
    cu_primary_ctx_retain: FnCuDevicePrimaryCtxRetain,
    cu_ctx_set_current: FnCuCtxSetCurrent,
    cu_ctx_synchronize: FnCuCtxSynchronize,
    cu_module_load_data: FnCuModuleLoadData,
    cu_module_get_function: FnCuModuleGetFunction,
    cu_mem_alloc: FnCuMemAlloc,
    cu_mem_free: FnCuMemFree,
    cu_memset_d8: FnCuMemsetD8,
    cu_memcpy_htod: FnCuMemcpyHtoD,
    cu_memcpy_dtoh: FnCuMemcpyDtoH,
    cu_launch_kernel: FnCuLaunchKernel,
    cu_stream_create: FnCuStreamCreate,
    cu_stream_destroy: FnCuStreamDestroy,
    cu_event_create: FnCuEventCreate,
    cu_event_destroy: FnCuEventDestroy,
    cu_event_record: FnCuEventRecord,
    cu_stream_wait_event: FnCuStreamWaitEvent,
    cu_get_error_name: Option<FnCuGetErrorName>,
    _ctx: CUcontext,
}

unsafe fn load_sym<T: Copy>(lib: *mut c_void, name: &str) -> Result<T, String> {
    assert_eq!(size_of::<T>(), size_of::<*mut c_void>());
    let cname = CString::new(name).map_err(|_| format!("Invalid symbol name: {name}"))?;
    let ptr = dlsym(lib, cname.as_ptr());
    if ptr.is_null() {
        return Err(format!("Failed to resolve CUDA driver symbol `{name}` from libcuda.so.1"));
    }
    Ok(transmute_copy(&ptr))
}

impl CudaDriver {
    pub fn new(device_ordinal: i32) -> Result<Self, String> {
        unsafe {
            let candidates = ["libcuda.so.1", "libcuda.so"];
            let mut lib: *mut c_void = null_mut();
            for name in candidates {
                let cname = CString::new(name).unwrap();
                lib = dlopen(cname.as_ptr(), RTLD_LAZY);
                if !lib.is_null() {
                    break;
                }
            }
            if lib.is_null() {
                return Err("Could not dlopen libcuda.so.1 (NVIDIA driver not present on this host)".into());
            }

            let cu_init: FnCuInit = load_sym(lib, "cuInit")?;
            let cu_device_get: FnCuDeviceGet = load_sym(lib, "cuDeviceGet")?;
            let cu_primary_ctx_retain: FnCuDevicePrimaryCtxRetain = load_sym(lib, "cuDevicePrimaryCtxRetain")?;
            let cu_ctx_set_current: FnCuCtxSetCurrent = load_sym(lib, "cuCtxSetCurrent")?;
            let cu_ctx_synchronize: FnCuCtxSynchronize = load_sym(lib, "cuCtxSynchronize")?;
            let cu_module_load_data: FnCuModuleLoadData = load_sym(lib, "cuModuleLoadData")?;
            let cu_module_get_function: FnCuModuleGetFunction = load_sym(lib, "cuModuleGetFunction")?;
            let cu_mem_alloc: FnCuMemAlloc = load_sym(lib, "cuMemAlloc_v2")?;
            let cu_mem_free: FnCuMemFree = load_sym(lib, "cuMemFree_v2")?;
            let cu_memset_d8: FnCuMemsetD8 = load_sym(lib, "cuMemsetD8_v2")?;
            let cu_memcpy_htod: FnCuMemcpyHtoD = load_sym(lib, "cuMemcpyHtoD_v2")?;
            let cu_memcpy_dtoh: FnCuMemcpyDtoH = load_sym(lib, "cuMemcpyDtoH_v2")?;
            let cu_launch_kernel: FnCuLaunchKernel = load_sym(lib, "cuLaunchKernel")?;
            let cu_stream_create: FnCuStreamCreate = load_sym(lib, "cuStreamCreate")?;
            let cu_stream_destroy: FnCuStreamDestroy = load_sym(lib, "cuStreamDestroy_v2")?;
            let cu_event_create: FnCuEventCreate = load_sym(lib, "cuEventCreate")?;
            let cu_event_destroy: FnCuEventDestroy = load_sym(lib, "cuEventDestroy_v2")?;
            let cu_event_record: FnCuEventRecord = load_sym(lib, "cuEventRecord")?;
            let cu_stream_wait_event: FnCuStreamWaitEvent = load_sym(lib, "cuStreamWaitEvent")?;
            let cu_get_error_name: Option<FnCuGetErrorName> = load_sym(lib, "cuGetErrorName").ok();

            let mut drv = Self {
                cu_init,
                cu_device_get,
                cu_primary_ctx_retain,
                cu_ctx_set_current,
                cu_ctx_synchronize,
                cu_module_load_data,
                cu_module_get_function,
                cu_mem_alloc,
                cu_mem_free,
                cu_memset_d8,
                cu_memcpy_htod,
                cu_memcpy_dtoh,
                cu_launch_kernel,
                cu_stream_create,
                cu_stream_destroy,
                cu_event_create,
                cu_event_destroy,
                cu_event_record,
                cu_stream_wait_event,
                cu_get_error_name,
                _ctx: null_mut(),
            };

            drv.check((drv.cu_init)(0), "cuInit")?;
            let mut dev: CUdevice = 0;
            drv.check((drv.cu_device_get)(&mut dev, device_ordinal), "cuDeviceGet")?;
            let mut ctx: CUcontext = null_mut();
            drv.check((drv.cu_primary_ctx_retain)(&mut ctx, dev), "cuDevicePrimaryCtxRetain")?;
            drv.check((drv.cu_ctx_set_current)(ctx), "cuCtxSetCurrent")?;
            drv._ctx = ctx;
            Ok(drv)
        }
    }

    pub fn check(&self, code: CUresult, op: &str) -> Result<(), String> {
        if code == 0 {
            return Ok(());
        }
        let name = if let Some(f) = self.cu_get_error_name {
            unsafe {
                let mut p: *const c_char = null();
                if f(code, &mut p) == 0 && !p.is_null() {
                    std::ffi::CStr::from_ptr(p).to_string_lossy().into_owned()
                } else {
                    format!("CUDA_ERROR_{code}")
                }
            }
        } else {
            format!("CUDA_ERROR_{code}")
        };
        Err(format!("{op} failed: {name} (code={code})"))
    }

    pub fn load_ptx(&self, ptx_src: &str) -> Result<CUmodule, String> {
        let c_ptx = CString::new(ptx_src).map_err(|_| "PTX contained interior NUL byte".to_string())?;
        let mut module: CUmodule = null_mut();
        unsafe {
            self.check(
                (self.cu_module_load_data)(&mut module, c_ptx.as_ptr() as *const c_void),
                "cuModuleLoadData",
            )?;
        }
        Ok(module)
    }

    pub fn get_function(&self, module: CUmodule, name: &str) -> Result<CUfunction, String> {
        let cname = CString::new(name).map_err(|_| format!("Invalid kernel name: {name}"))?;
        let mut func: CUfunction = null_mut();
        unsafe {
            self.check(
                (self.cu_module_get_function)(&mut func, module, cname.as_ptr()),
                &format!("cuModuleGetFunction({name})"),
            )?;
        }
        Ok(func)
    }

    pub fn alloc_zeros<'a, T: Copy>(&'a self, len: usize) -> Result<DeviceBuf<'a, T>, String> {
        let bytes = len.checked_mul(size_of::<T>()).ok_or("Buffer size overflow")?;
        let mut ptr: CUdeviceptr = 0;
        unsafe {
            self.check((self.cu_mem_alloc)(&mut ptr, bytes.max(1)), "cuMemAlloc_v2")?;
            if bytes > 0 {
                self.check((self.cu_memset_d8)(ptr, 0, bytes), "cuMemsetD8_v2")?;
            }
        }
        Ok(DeviceBuf {
            drv: self,
            ptr,
            len,
            _marker: PhantomData,
        })
    }

    pub fn htod_copy<'a, T: Copy>(&'a self, src: &[T]) -> Result<DeviceBuf<'a, T>, String> {
        let bytes = src.len().checked_mul(size_of::<T>()).ok_or("Buffer size overflow")?;
        let mut ptr: CUdeviceptr = 0;
        unsafe {
            self.check((self.cu_mem_alloc)(&mut ptr, bytes.max(1)), "cuMemAlloc_v2")?;
            if bytes > 0 {
                self.check(
                    (self.cu_memcpy_htod)(ptr, src.as_ptr() as *const c_void, bytes),
                    "cuMemcpyHtoD_v2",
                )?;
            }
        }
        Ok(DeviceBuf {
            drv: self,
            ptr,
            len: src.len(),
            _marker: PhantomData,
        })
    }

    pub fn dtoh_copy<T: Copy + Default>(&self, buf: &DeviceBuf<'_, T>) -> Result<Vec<T>, String> {
        let mut out = vec![T::default(); buf.len];
        let bytes = buf.len * size_of::<T>();
        if bytes > 0 {
            unsafe {
                self.check(
                    (self.cu_memcpy_dtoh)(out.as_mut_ptr() as *mut c_void, buf.ptr, bytes),
                    "cuMemcpyDtoH_v2",
                )?;
            }
        }
        Ok(out)
    }

    pub fn dtoh_copy_prefix<T: Copy + Default>(&self, buf: &DeviceBuf<'_, T>, count: usize) -> Result<Vec<T>, String> {
        let n = count.min(buf.len);
        let mut out = vec![T::default(); n];
        let bytes = n * size_of::<T>();
        if bytes > 0 {
            unsafe {
                self.check(
                    (self.cu_memcpy_dtoh)(out.as_mut_ptr() as *mut c_void, buf.ptr, bytes),
                    "cuMemcpyDtoH_v2",
                )?;
            }
        }
        Ok(out)
    }

    pub fn zero_buf<T: Copy>(&self, buf: &mut DeviceBuf<'_, T>) -> Result<(), String> {
        let bytes = buf.len * size_of::<T>();
        if bytes > 0 {
            unsafe {
                self.check((self.cu_memset_d8)(buf.ptr, 0, bytes), "cuMemsetD8_v2")?;
            }
        }
        Ok(())
    }

    pub fn htod_copy_into<T: Copy>(&self, src: &[T], dst: &mut DeviceBuf<'_, T>) -> Result<(), String> {
        if src.len() > dst.len {
            return Err(format!(
                "htod_copy_into overflow: src len {} > dst len {}",
                src.len(),
                dst.len
            ));
        }
        let bytes = src.len() * size_of::<T>();
        if bytes > 0 {
            unsafe {
                self.check(
                    (self.cu_memcpy_htod)(dst.ptr, src.as_ptr() as *const c_void, bytes),
                    "cuMemcpyHtoD_v2",
                )?;
            }
        }
        Ok(())
    }

    pub unsafe fn launch(
        &self,
        func: CUfunction,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared_mem_bytes: u32,
        params: &mut [*mut c_void],
    ) -> Result<(), String> {
        self.launch_on_stream(func, grid, block, shared_mem_bytes, null_mut(), params)
    }

    pub unsafe fn launch_on_stream(
        &self,
        func: CUfunction,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared_mem_bytes: u32,
        stream: CUstream,
        params: &mut [*mut c_void],
    ) -> Result<(), String> {
        self.check(
            (self.cu_launch_kernel)(
                func,
                grid.0,
                grid.1,
                grid.2,
                block.0,
                block.1,
                block.2,
                shared_mem_bytes,
                stream,
                params.as_mut_ptr(),
                null_mut(),
            ),
            "cuLaunchKernel",
        )
    }

    pub fn create_stream(&self) -> Result<CudaStream<'_>, String> {
        let mut s: CUstream = null_mut();
        // CU_STREAM_NON_BLOCKING = 1
        unsafe { self.check((self.cu_stream_create)(&mut s, 1), "cuStreamCreate")? };
        Ok(CudaStream { drv: self, raw: s })
    }

    pub fn create_event(&self) -> Result<CudaEvent<'_>, String> {
        let mut e: CUevent = null_mut();
        // CU_EVENT_DISABLE_TIMING = 2
        unsafe { self.check((self.cu_event_create)(&mut e, 2), "cuEventCreate")? };
        Ok(CudaEvent { drv: self, raw: e })
    }

    pub fn record_event(&self, ev: &CudaEvent<'_>, stream: CUstream) -> Result<(), String> {
        unsafe { self.check((self.cu_event_record)(ev.raw, stream), "cuEventRecord") }
    }

    pub fn stream_wait_event(&self, stream: CUstream, ev: &CudaEvent<'_>) -> Result<(), String> {
        unsafe { self.check((self.cu_stream_wait_event)(stream, ev.raw, 0), "cuStreamWaitEvent") }
    }

    pub fn synchronize(&self) -> Result<(), String> {
        unsafe { self.check((self.cu_ctx_synchronize)(), "cuCtxSynchronize") }
    }
}

pub struct CudaStream<'a> {
    drv: &'a CudaDriver,
    pub raw: CUstream,
}

impl<'a> Drop for CudaStream<'a> {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                let _ = (self.drv.cu_stream_destroy)(self.raw);
            }
            self.raw = null_mut();
        }
    }
}

pub struct CudaEvent<'a> {
    drv: &'a CudaDriver,
    pub raw: CUevent,
}

impl<'a> Drop for CudaEvent<'a> {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                let _ = (self.drv.cu_event_destroy)(self.raw);
            }
            self.raw = null_mut();
        }
    }
}

pub struct DeviceBuf<'a, T: Copy> {
    drv: &'a CudaDriver,
    pub ptr: CUdeviceptr,
    pub len: usize,
    _marker: PhantomData<T>,
}

impl<'a, T: Copy> DeviceBuf<'a, T> {
    #[inline]
    pub fn as_param(&mut self) -> *mut c_void {
        (&mut self.ptr as *mut CUdeviceptr) as *mut c_void
    }
}

impl<'a, T: Copy> Drop for DeviceBuf<'a, T> {
    fn drop(&mut self) {
        if self.ptr != 0 {
            unsafe {
                let _ = (self.drv.cu_mem_free)(self.ptr);
            }
            self.ptr = 0;
        }
    }
}
