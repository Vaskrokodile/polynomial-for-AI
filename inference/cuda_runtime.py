"""Zero-dependency NVRTC 12.4 + CUDA Driver API runtime for sm_86 (RTX 3060, Windows).

Loads `nvrtc64_120_0.dll` directly from PyTorch's bundled `lib/` directory and
`nvcuda.dll` from Windows System32, compiles raw CUDA C++ (no external headers
required) to PTX with disk caching under `E:\\polynomial-for-AI\\inference\\.ptx_cache`,
and launches kernels via `cuLaunchKernel` on `torch.cuda.current_stream().cuda_stream`
(100% `torch.cuda.CUDAGraph`-safe).
"""

from __future__ import annotations

import ctypes
import hashlib
import os
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import torch

PTX_CACHE_DIR = r"E:\polynomial-for-AI\inference\.ptx_cache"

DEFAULT_NVRTC_OPTIONS: Tuple[str, ...] = (
    "--gpu-architecture=compute_86",
    "--use_fast_math",
)

# Shared header-free CUDA C++ preamble for NVRTC on Windows (no <cuda_bf16.h> needed).
BF16_PREAMBLE = r"""
__device__ __forceinline__ float bf16_to_f32(unsigned short h) {
    return __uint_as_float(((unsigned int)h) << 16);
}

__device__ __forceinline__ unsigned short f32_to_bf16(float f) {
    unsigned int u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return (unsigned short)((u >> 16) | 0x0040u);
    }
    unsigned int lsb = (u >> 16) & 1u;
    unsigned int rounding_bias = 0x7FFFu + lsb;
    return (unsigned short)((u + rounding_bias) >> 16);
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    val += __shfl_down_sync(0xffffffffu, val, 16);
    val += __shfl_down_sync(0xffffffffu, val, 8);
    val += __shfl_down_sync(0xffffffffu, val, 4);
    val += __shfl_down_sync(0xffffffffu, val, 2);
    val += __shfl_down_sync(0xffffffffu, val, 1);
    return val;
}

__device__ __forceinline__ float warp_reduce_sum_all(float val) {
    val += __shfl_xor_sync(0xffffffffu, val, 16);
    val += __shfl_xor_sync(0xffffffffu, val, 8);
    val += __shfl_xor_sync(0xffffffffu, val, 4);
    val += __shfl_xor_sync(0xffffffffu, val, 2);
    val += __shfl_xor_sync(0xffffffffu, val, 1);
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
    val = fmaxf(val, __shfl_down_sync(0xffffffffu, val, 16));
    val = fmaxf(val, __shfl_down_sync(0xffffffffu, val, 8));
    val = fmaxf(val, __shfl_down_sync(0xffffffffu, val, 4));
    val = fmaxf(val, __shfl_down_sync(0xffffffffu, val, 2));
    val = fmaxf(val, __shfl_down_sync(0xffffffffu, val, 1));
    return val;
}

__device__ __forceinline__ float fast_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}
"""


class _NvrtcApi:
    """Thin ctypes binding to PyTorch's bundled nvrtc64_120_0.dll."""

    def __init__(self) -> None:
        torch_lib_dir = os.path.join(os.path.dirname(torch.__file__), "lib")
        if hasattr(os, "add_dll_directory") and os.path.isdir(torch_lib_dir):
            self._dll_dir_handle = os.add_dll_directory(torch_lib_dir)
        nvrtc_path = os.path.join(torch_lib_dir, "nvrtc64_120_0.dll")
        if not os.path.isfile(nvrtc_path):
            raise FileNotFoundError(f"nvrtc64_120_0.dll not found at {nvrtc_path}")
        dll = ctypes.WinDLL(nvrtc_path)
        self.dll = dll

        dll.nvrtcGetErrorString.argtypes = [ctypes.c_int]
        dll.nvrtcGetErrorString.restype = ctypes.c_char_p

        dll.nvrtcCreateProgram.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_char_p),
            ctypes.POINTER(ctypes.c_char_p),
        ]
        dll.nvrtcCreateProgram.restype = ctypes.c_int

        dll.nvrtcDestroyProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        dll.nvrtcDestroyProgram.restype = ctypes.c_int

        dll.nvrtcCompileProgram.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_char_p),
        ]
        dll.nvrtcCompileProgram.restype = ctypes.c_int

        dll.nvrtcGetProgramLogSize.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        dll.nvrtcGetProgramLogSize.restype = ctypes.c_int

        dll.nvrtcGetProgramLog.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        dll.nvrtcGetProgramLog.restype = ctypes.c_int

        dll.nvrtcGetPTXSize.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        dll.nvrtcGetPTXSize.restype = ctypes.c_int

        dll.nvrtcGetPTX.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        dll.nvrtcGetPTX.restype = ctypes.c_int

    def _check(self, status: int, context: str = "") -> None:
        if status != 0:
            err_msg = self.dll.nvrtcGetErrorString(status).decode("utf-8", errors="replace")
            raise RuntimeError(f"NVRTC error ({status}: {err_msg}) during {context}")

    def compile_to_ptx(
        self,
        source: str,
        name: str = "kernel.cu",
        options: Sequence[str] = DEFAULT_NVRTC_OPTIONS,
    ) -> bytes:
        prog = ctypes.c_void_p()
        src_bytes = source.encode("utf-8")
        name_bytes = name.encode("utf-8")
        self._check(
            self.dll.nvrtcCreateProgram(
                ctypes.byref(prog), src_bytes, name_bytes, 0, None, None
            ),
            "nvrtcCreateProgram",
        )
        try:
            opt_bytes = [o.encode("utf-8") for o in options]
            opt_arr = (ctypes.c_char_p * len(opt_bytes))(*opt_bytes)
            status = self.dll.nvrtcCompileProgram(prog, len(opt_bytes), opt_arr)
            if status != 0:
                log_size = ctypes.c_size_t(0)
                self.dll.nvrtcGetProgramLogSize(prog, ctypes.byref(log_size))
                log_buf = ctypes.create_string_buffer(max(1, log_size.value))
                self.dll.nvrtcGetProgramLog(prog, log_buf)
                log_text = log_buf.value.decode("utf-8", errors="replace")
                err_msg = self.dll.nvrtcGetErrorString(status).decode("utf-8", errors="replace")
                raise RuntimeError(
                    f"NVRTC compile failed ({status}: {err_msg}) for {name}:\n{log_text}"
                )

            ptx_size = ctypes.c_size_t(0)
            self._check(
                self.dll.nvrtcGetPTXSize(prog, ctypes.byref(ptx_size)),
                "nvrtcGetPTXSize",
            )
            ptx_buf = ctypes.create_string_buffer(ptx_size.value)
            self._check(self.dll.nvrtcGetPTX(prog, ptx_buf), "nvrtcGetPTX")
            return ptx_buf.raw
        finally:
            self.dll.nvrtcDestroyProgram(ctypes.byref(prog))


class _CudaDriverApi:
    """Thin ctypes binding to Windows nvcuda.dll (CUDA Driver API)."""

    def __init__(self) -> None:
        dll = ctypes.WinDLL("nvcuda.dll")
        self.dll = dll

        dll.cuGetErrorName.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
        dll.cuGetErrorName.restype = ctypes.c_int

        dll.cuGetErrorString.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
        dll.cuGetErrorString.restype = ctypes.c_int

        dll.cuModuleLoadData.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
        ]
        dll.cuModuleLoadData.restype = ctypes.c_int

        dll.cuModuleUnload.argtypes = [ctypes.c_void_p]
        dll.cuModuleUnload.restype = ctypes.c_int

        dll.cuModuleGetFunction.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.c_char_p,
        ]
        dll.cuModuleGetFunction.restype = ctypes.c_int

        dll.cuLaunchKernel.argtypes = [
            ctypes.c_void_p,  # CUfunction f
            ctypes.c_uint,    # gridDimX
            ctypes.c_uint,    # gridDimY
            ctypes.c_uint,    # gridDimZ
            ctypes.c_uint,    # blockDimX
            ctypes.c_uint,    # blockDimY
            ctypes.c_uint,    # blockDimZ
            ctypes.c_uint,    # sharedMemBytes
            ctypes.c_void_p,  # hStream
            ctypes.POINTER(ctypes.c_void_p),  # kernelParams
            ctypes.POINTER(ctypes.c_void_p),  # extra
        ]
        dll.cuLaunchKernel.restype = ctypes.c_int

        # Optional L2 cache persistence APIs (Ampere sm_80+)
        self._has_stream_attr = hasattr(dll, "cuStreamSetAttribute")
        if self._has_stream_attr:
            dll.cuStreamSetAttribute.argtypes = [
                ctypes.c_void_p,  # CUstream hStream
                ctypes.c_int,     # CUstreamAttrID attr
                ctypes.c_void_p,  # const CUstreamAttrValue *value
            ]
            dll.cuStreamSetAttribute.restype = ctypes.c_int

        self._has_ctx_limit = hasattr(dll, "cuCtxSetLimit")
        if self._has_ctx_limit:
            dll.cuCtxSetLimit.argtypes = [ctypes.c_int, ctypes.c_size_t]
            dll.cuCtxSetLimit.restype = ctypes.c_int

        self._has_func_attr = hasattr(dll, "cuFuncSetAttribute")
        if self._has_func_attr:
            dll.cuFuncSetAttribute.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
            dll.cuFuncSetAttribute.restype = ctypes.c_int

    def check(self, status: int, context: str = "") -> None:
        if status != 0:
            name_p = ctypes.c_char_p()
            str_p = ctypes.c_char_p()
            self.dll.cuGetErrorName(status, ctypes.byref(name_p))
            self.dll.cuGetErrorString(status, ctypes.byref(str_p))
            name = name_p.value.decode("utf-8", errors="replace") if name_p.value else "UNKNOWN"
            desc = str_p.value.decode("utf-8", errors="replace") if str_p.value else ""
            raise RuntimeError(f"CUDA Driver error ({status} {name}: {desc}) during {context}")


_NVRTC_API: Optional[_NvrtcApi] = None
_CUDA_API: Optional[_CudaDriverApi] = None
_MODULE_CACHE: Dict[str, "CudaModule"] = {}
_CONTEXT_INITIALIZED = False


def _ensure_cuda_context() -> None:
    global _CONTEXT_INITIALIZED
    if not _CONTEXT_INITIALIZED:
        torch.cuda.init()
        _ = torch.cuda.current_device()
        # Ensure primary context is active on this thread
        _ = torch.empty(1, device="cuda", dtype=torch.uint8)
        _CONTEXT_INITIALIZED = True


def get_nvrtc() -> _NvrtcApi:
    global _NVRTC_API
    if _NVRTC_API is None:
        _NVRTC_API = _NvrtcApi()
    return _NVRTC_API


def get_cuda_driver() -> _CudaDriverApi:
    global _CUDA_API
    if _CUDA_API is None:
        _CUDA_API = _CudaDriverApi()
    return _CUDA_API


def _pack_arg(arg: Union[torch.Tensor, ctypes._SimpleCData, int, float]) -> ctypes._SimpleCData:
    if isinstance(arg, torch.Tensor):
        return ctypes.c_uint64(arg.data_ptr())
    if isinstance(arg, ctypes._SimpleCData):
        return arg
    if isinstance(arg, bool):
        return ctypes.c_int32(int(arg))
    if isinstance(arg, int):
        return ctypes.c_int32(arg)
    if isinstance(arg, float):
        return ctypes.c_float(arg)
    raise TypeError(f"Unsupported CUDA kernel argument type: {type(arg)!r}")


def _normalize_dim3(dim: Union[int, Tuple[int, ...], List[int]]) -> Tuple[int, int, int]:
    if isinstance(dim, int):
        return (dim, 1, 1)
    if len(dim) == 1:
        return (int(dim[0]), 1, 1)
    if len(dim) == 2:
        return (int(dim[0]), int(dim[1]), 1)
    if len(dim) == 3:
        return (int(dim[0]), int(dim[1]), int(dim[2]))
    raise ValueError(f"Expected 1..3-tuple or int for grid/block dim, got {dim!r}")


class CudaKernel:
    """Wrapper around a CUfunction that launches on PyTorch's current CUDA stream."""

    def __init__(self, module: "CudaModule", name: str, func_handle: ctypes.c_void_p) -> None:
        self._module = module  # keep module alive
        self.name = name
        self._func = func_handle
        self._driver = get_cuda_driver()
        self._cuLaunchKernel = self._driver.dll.cuLaunchKernel
        self._max_dyn_smem = 49152

    def ensure_dynamic_smem(self, smem_bytes: int) -> None:
        if smem_bytes > self._max_dyn_smem and self._driver._has_func_attr:
            CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8
            status = self._driver.dll.cuFuncSetAttribute(
                self._func, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, int(smem_bytes)
            )
            if status == 0:
                self._max_dyn_smem = int(smem_bytes)

    def launch(
        self,
        grid: Union[int, Tuple[int, ...]],
        block: Union[int, Tuple[int, ...]],
        args: Sequence[Union[torch.Tensor, ctypes._SimpleCData, int, float]],
        smem: int = 0,
        stream: Optional[int] = None,
    ) -> None:
        if smem > self._max_dyn_smem:
            self.ensure_dynamic_smem(smem)
        gx, gy, gz = _normalize_dim3(grid)
        bx, by, bz = _normalize_dim3(block)
        c_args = [_pack_arg(a) for a in args]
        n = len(c_args)
        param_ptrs = (ctypes.c_void_p * n)(*(ctypes.addressof(a) for a in c_args))
        stream_ptr = (
            ctypes.c_void_p(stream)
            if stream is not None
            else ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        )
        status = self._cuLaunchKernel(
            self._func,
            gx,
            gy,
            gz,
            bx,
            by,
            bz,
            int(smem),
            stream_ptr,
            param_ptrs,
            None,
        )
        if status != 0:
            self._driver.check(status, f"cuLaunchKernel({self.name})")


class CudaModule:
    """Compiled & loaded PTX module with kernel lookup cache."""

    def __init__(self, ptx_bytes: bytes, name: str = "module") -> None:
        _ensure_cuda_context()
        self.name = name
        self._driver = get_cuda_driver()
        self._handle = ctypes.c_void_p()
        # Ensure null-terminated buffer for cuModuleLoadData
        buf = ptx_bytes if ptx_bytes.endswith(b"\x00") else (ptx_bytes + b"\x00")
        c_buf = ctypes.create_string_buffer(buf)
        self._driver.check(
            self._driver.dll.cuModuleLoadData(ctypes.byref(self._handle), ctypes.cast(c_buf, ctypes.c_void_p)),
            f"cuModuleLoadData({name})",
        )
        self._kernels: Dict[str, CudaKernel] = {}

    def get_kernel(self, kernel_name: str) -> CudaKernel:
        k = self._kernels.get(kernel_name)
        if k is None:
            func = ctypes.c_void_p()
            self._driver.check(
                self._driver.dll.cuModuleGetFunction(
                    ctypes.byref(func), self._handle, kernel_name.encode("utf-8")
                ),
                f"cuModuleGetFunction({kernel_name})",
            )
            k = CudaKernel(self, kernel_name, func)
            self._kernels[kernel_name] = k
        return k


def compile_and_load(
    source: str,
    name: str = "lfm3_kernels",
    options: Sequence[str] = DEFAULT_NVRTC_OPTIONS,
    include_bf16_preamble: bool = True,
    cache_dir: str = PTX_CACHE_DIR,
) -> CudaModule:
    """Compile CUDA C++ source via NVRTC with on-disk PTX caching and load into CUDA."""
    full_source = (BF16_PREAMBLE + "\n" + source) if include_bf16_preamble else source
    key_material = f"{name}|{'|'.join(options)}|{full_source}".encode("utf-8")
    digest = hashlib.sha256(key_material).hexdigest()

    cached_mod = _MODULE_CACHE.get(digest)
    if cached_mod is not None:
        return cached_mod

    os.makedirs(cache_dir, exist_ok=True)
    ptx_path = os.path.join(cache_dir, f"{name}_{digest[:16]}.ptx")
    if os.path.isfile(ptx_path):
        with open(ptx_path, "rb") as f:
            ptx_bytes = f.read()
    else:
        ptx_bytes = get_nvrtc().compile_to_ptx(full_source, name=f"{name}.cu", options=options)
        tmp_path = ptx_path + f".tmp.{os.getpid()}"
        with open(tmp_path, "wb") as f:
            f.write(ptx_bytes)
        os.replace(tmp_path, ptx_path)

    mod = CudaModule(ptx_bytes, name=name)
    _MODULE_CACHE[digest] = mod
    return mod


class _CUaccessPolicyWindow(ctypes.Structure):
    """64-byte padded CUstreamAttrValue carrying CUaccessPolicyWindow."""

    _fields_ = [
        ("base_ptr", ctypes.c_void_p),
        ("num_bytes", ctypes.c_size_t),
        ("hitRatio", ctypes.c_float),
        ("hitProp", ctypes.c_int),
        ("missProp", ctypes.c_int),
        ("_pad", ctypes.c_ubyte * 32),
    ]


def pin_l2_window(
    ptr: int,
    num_bytes: int,
    hit_ratio: float = 1.0,
    stream: Optional[int] = None,
) -> bool:
    """Pin a device memory window (e.g. <= 3 MB conv-state) in Ampere L2 cache.

    Uses `cuCtxSetLimit(CU_LIMIT_PERSISTING_L2_CACHE_SIZE)` +
    `cuStreamSetAttribute(CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW)` with
    graceful no-op fallback if unsupported on Windows WDDM.
    Returns True if the access policy window was accepted by the CUDA driver.
    """
    try:
        _ensure_cuda_context()
        driver = get_cuda_driver()
        if not driver._has_stream_attr or num_bytes <= 0 or ptr == 0:
            return False

        # Reserve persisting L2 budget (RTX 3060 has 3 MB total L2; cap at 3 MB)
        if driver._has_ctx_limit:
            CU_LIMIT_PERSISTING_L2_CACHE_SIZE = 0x06
            limit_bytes = min(int(num_bytes), 3 * 1024 * 1024)
            driver.dll.cuCtxSetLimit(CU_LIMIT_PERSISTING_L2_CACHE_SIZE, limit_bytes)

        CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW = 1
        CU_ACCESS_PROPERTY_STREAMING = 1
        CU_ACCESS_PROPERTY_PERSISTING = 2

        val = _CUaccessPolicyWindow()
        val.base_ptr = ctypes.c_void_p(int(ptr))
        val.num_bytes = ctypes.c_size_t(int(num_bytes))
        val.hitRatio = ctypes.c_float(float(hit_ratio))
        val.hitProp = CU_ACCESS_PROPERTY_PERSISTING
        val.missProp = CU_ACCESS_PROPERTY_STREAMING

        stream_ptr = (
            ctypes.c_void_p(int(stream))
            if stream is not None
            else ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        )
        status = driver.dll.cuStreamSetAttribute(
            stream_ptr,
            CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW,
            ctypes.byref(val),
        )
        return status == 0
    except Exception:
        return False

