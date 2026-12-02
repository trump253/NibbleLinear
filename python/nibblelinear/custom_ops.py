"""可选现代 PyTorch 接口；显式导入本模块注册算子，不改变原 pybind 接口。"""
from __future__ import annotations

import torch

from .ops import DECODE_MAX_M, extension


def _check_packed_weight(qweight, scales, group_size):
    if qweight.ndim != 2 or scales.ndim != 2:
        raise ValueError("expected 2-D packed weights and scales")
    if qweight.dtype != torch.int32 or scales.dtype != torch.float16:
        raise ValueError("expected int32 packed weights and fp16 scales")
    if qweight.device.type != "cuda" or qweight.device != scales.device:
        raise ValueError("packed weights and scales must be on the same CUDA device")
    if not qweight.is_contiguous() or not scales.is_contiguous():
        raise ValueError("packed weights and scales must be contiguous")
    rows, n = qweight.shape
    k = rows * 8
    # dequant_fast_kernel 用 grid.y 覆盖 packed 行，每组包含整数个 packed word。
    torch._check(group_size > 0)
    torch._check(group_size % 8 == 0)
    torch._check(0 < rows)
    torch._check(rows <= 65535)
    torch._check(n > 0)
    torch._check(k * n < 2**31)
    torch._check(scales.shape[0] * group_size == k)
    torch._check(scales.shape[1] == n)


@torch.library.custom_op("nibblelinear::dequant_w4", mutates_args=(), device_types="cuda")
def dequant_w4(qweight: torch.Tensor, scales: torch.Tensor, group_size: int) -> torch.Tensor:
    """可入图的快速反量化，输出 FP16[K,N]，底层复用原 CUDA Kernel。"""
    _check_packed_weight(qweight, scales, group_size)
    return extension().dequant_w4(qweight, scales, group_size, True)


@dequant_w4.register_fake
def _fake_dequant_w4(qweight, scales, group_size):
    _check_packed_weight(qweight, scales, group_size)
    return scales.new_empty((qweight.shape[0] * 8, qweight.shape[1]))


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
        # Contiguous views can still start between 16-byte vector boundaries.
        if qweight.data_ptr() % 16:
            qweight = qweight.clone()
        return ext.gemv_w4a16(x, qweight, scales, group_size, 4, 0, 0)
    if x.data_ptr() % 16:  # v6 uses cp.async on x; check each real invocation.
        x = x.clone()
    return ext.gemm_w4a16(x, qweight, scales, group_size, 6)


@w4a16_matmul.register_fake
def _fake_w4a16_matmul(x, qweight, scales, group_size):
    _check_inputs(x, qweight, scales, group_size)
    return x.new_empty((x.shape[0], qweight.shape[1]))


def gemm_rows_supported(m, k, n):
    return DECODE_MAX_M < m <= 128 * 65535 and max(m * k, m * n) < 2**31


@torch.library.custom_op("nibblelinear::dynamic_w4_mm", mutates_args=(), device_types="cuda")
def dynamic_w4_mm(x: torch.Tensor, packed: torch.Tensor, scales: torch.Tensor,
                  group_size: int) -> torch.Tensor:
    """One compiled graph can cross the GEMV/GEMM boundary at runtime."""
    compatible = x.is_contiguous() and group_size in (64, 128) and packed.size(1) % 4 == 0
    if compatible and gemm_rows_supported(x.size(0), x.size(1), packed.size(1)):
        return w4a16_matmul(x, packed, scales, group_size)
    return torch.mm(x, dequant_w4(packed, scales, group_size))


@dynamic_w4_mm.register_fake
def _fake_dynamic_w4_mm(x, packed, scales, group_size):
    weight = _fake_dequant_w4(packed, scales, group_size)
    return torch.mm(x, weight)
