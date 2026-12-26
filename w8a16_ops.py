from __future__ import annotations

import ctypes
import os
from pathlib import Path

import torch

_LIB_NAME = "w8a16_sm75.dll" if os.name == "nt" else "libw8a16_sm75.so"
_lib = ctypes.CDLL(str(Path(__file__).with_name(_LIB_NAME)))
_ptr = ctypes.c_void_p

_lib.w8a16_rotate_h256_fp16.argtypes = [_ptr, _ptr, ctypes.c_int, ctypes.c_int, _ptr]
_lib.w8a16_rotate_h256_fp16.restype = ctypes.c_int

_lib.w8a16_wmma_gemm.argtypes = [_ptr, _ptr, _ptr, _ptr, _ptr, ctypes.c_int, ctypes.c_int, ctypes.c_int, _ptr]
_lib.w8a16_wmma_gemm.restype = ctypes.c_int

_lib.w8a16_dequant_int8_fp16.argtypes = [_ptr, _ptr, _ptr, ctypes.c_int, ctypes.c_int, _ptr]
_lib.w8a16_dequant_int8_fp16.restype = ctypes.c_int


def eligible(x: torch.Tensor) -> bool:
    return (
        type(x) is torch.Tensor
        and x.is_cuda
        and x.dtype == torch.float16
        and x.is_contiguous()
        and not x.requires_grad
        and x.data_ptr() % 16 == 0
        and torch.cuda.get_device_capability(x.device) == (7, 5)
    )


def _stream(x: torch.Tensor) -> int:
    return torch.cuda.current_stream(x.device).cuda_stream


def _check(code: int) -> None:
    if code:
        raise RuntimeError(f"INT8-CLIP-SM75 CUDA launch returned {code}")


def rotate_h256_fp16(x: torch.Tensor) -> torch.Tensor:
    m, k = x.shape
    with torch.cuda.device(x.device):
        out = torch.empty_like(x)
        _check(_lib.w8a16_rotate_h256_fp16(x.data_ptr(), out.data_ptr(), m, k, _stream(x)))
    return out


def wmma_gemm(
    x_rot: torch.Tensor,
    qweight: torch.Tensor,
    w_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    m, k = x_rot.shape
    n = qweight.shape[0]
    with torch.cuda.device(x_rot.device):
        out = torch.empty((m, n), device=x_rot.device, dtype=torch.float16)
        b_ptr = bias.data_ptr() if bias is not None else None
        _check(
            _lib.w8a16_wmma_gemm(
                x_rot.data_ptr(),
                qweight.data_ptr(),
                w_scale.data_ptr(),
                b_ptr,
                out.data_ptr(),
                m,
                n,
                k,
                _stream(x_rot),
            )
        )
    return out


def dequant_int8_fp16(
    qweight: torch.Tensor,
    w_scale: torch.Tensor,
    scratch: torch.Tensor,
) -> torch.Tensor:
    n, k = qweight.shape
    needed = n * k
    if scratch.numel() < needed or scratch.device != qweight.device:
        scratch = torch.empty(needed, device=qweight.device, dtype=torch.float16)
    out = scratch[:needed].view(n, k)
    with torch.cuda.device(qweight.device):
        _check(
            _lib.w8a16_dequant_int8_fp16(
                qweight.data_ptr(),
                w_scale.data_ptr(),
                out.data_ptr(),
                n,
                k,
                _stream(qweight),
            )
        )
    return out
