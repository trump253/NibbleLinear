"""可选现代 PyTorch 接口；显式导入本模块注册算子，不改变原 pybind 接口。"""
from __future__ import annotations

import torch

from .ops import DECODE_MAX_M, extension


def _check_inputs(x, qweight, scales, group_size):
    if group_size not in (64, 128):
        raise ValueError("group_size must be 64 or 128")
    if any(t.ndim != 2 for t in (x, qweight, scales)):
        raise ValueError("expected 2-D inputs")
    if x.dtype != torch.float16 or scales.dtype != torch.float16 or qweight.dtype != torch.int32:
        raise ValueError("expected fp16 activations/scales and int32 packed weights")
    if x.device.type != "cuda" or x.device != qweight.device or x.device != scales.device:
        raise ValueError("inputs must be on the same CUDA device")
    if not all(t.is_contiguous() for t in (x, qweight, scales)):
        raise ValueError("inputs must be contiguous")
    # torch._check 接受 SymBool，Fake 实现不会把符号 M 转成 Python int。
    M, K = x.shape
    N = qweight.shape[1]
    torch._check(M > 0, lambda: "M must be positive")
    torch._check(K > 0, lambda: "K must be positive")
    torch._check(N > 0, lambda: "N must be positive")
    torch._check(K % group_size == 0, lambda: "K must be divisible by group_size")
    torch._check(N % 4 == 0, lambda: "N must be a multiple of 4")
    torch._check(qweight.shape[0] * 8 == K, lambda: "packed rows disagree with K")
    torch._check(scales.shape[0] * group_size == K, lambda: "scale rows disagree with K")
    torch._check(scales.shape[1] == N, lambda: "scale columns disagree with N")
    torch._check(M * N < 2**31, lambda: "output exceeds 32-bit indexing")
    torch._check(M * K < 2**31, lambda: "activation exceeds 32-bit indexing")
    torch._check(K * N < 2**31, lambda: "weight exceeds 32-bit indexing")


@torch.library.custom_op("nibblelinear::w4a16_matmul", mutates_args=(), device_types="cuda")
def w4a16_matmul(x: torch.Tensor, qweight: torch.Tensor, scales: torch.Tensor,
                  group_size: int) -> torch.Tensor:
    """二维推理接口，返回新 FP16 Tensor；没有注册 Autograd backward。"""
    _check_inputs(x, qweight, scales, group_size)
    ext = extension()
    if x.shape[0] <= DECODE_MAX_M:
        return ext.gemv_w4a16(x, qweight, scales, group_size, 4, 0, 0)
    return ext.gemm_w4a16(x, qweight, scales, group_size, 6)


@w4a16_matmul.register_fake
def _fake_w4a16_matmul(x, qweight, scales, group_size):
    _check_inputs(x, qweight, scales, group_size)
    return x.new_empty((x.shape[0], qweight.shape[1]))
