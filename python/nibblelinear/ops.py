"""NibbleLinear CUDA扩展、版本选择与量化Linear模块。"""
from __future__ import annotations

import os
import threading
from typing import Optional

import torch

from .quant import QuantizedWeight, quantize  # noqa: F401  (re-exported)

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_CSRC = os.path.join(_ROOT, "csrc")
_SOURCES = ["bindings.cpp", "gemv_w4a16.cu", "gemm_w4a16.cu", "dequant_kernel.cu"]

_ext = None
_lock = threading.Lock()

#: batch size 不超过该值时，使用受带宽限制的 decode Kernel。
DECODE_MAX_M = 8


def extension():
    """构建并返回已编译的 CUDA 扩展（只构建一次）。"""
    global _ext
    if _ext is not None:
        return _ext
    with _lock:
        if _ext is None:
            from torch.utils.cpp_extension import load

            os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.6")
            os.environ.setdefault("MAX_JOBS", "2")
            arch_key = os.environ["TORCH_CUDA_ARCH_LIST"].replace(";", "_").replace(" ", "_")
            build_directory = os.path.join(_ROOT, "artifacts", "torch_extensions", arch_key,
                                           "nibblelinear_cuda")
            os.environ["TMPDIR"] = os.path.join(build_directory, "tmp")
            os.makedirs(os.environ["TMPDIR"], exist_ok=True)
            _ext = load(
                name="nibblelinear_cuda",
                build_directory=build_directory,
                sources=[os.path.join(_CSRC, s) for s in _SOURCES],
                extra_cflags=["-O3", "-std=c++17"],
                extra_cuda_cflags=[
                    "-O3",
                    "-std=c++17",
                    "--expt-relaxed-constexpr",
                    "-lineinfo",  # 保留源码行号，便于 ncu 关联性能数据
                ],
                extra_include_paths=[_CSRC],
                verbose=os.environ.get("NIBBLELINEAR_VERBOSE", "0") == "1",
            )
    return _ext


def dequant(qw: QuantizedWeight, fast: bool = True) -> torch.Tensor:
    """在设备端将打包的 INT4 还原为稠密 ``[K, N]`` fp16 矩阵。"""
    if fast and torch.compiler.is_compiling():
        from .custom_ops import dequant_w4

        return dequant_w4(qw.qweight, qw.scales, qw.group_size)
    return extension().dequant_w4(qw.qweight, qw.scales, qw.group_size, fast)


def gemv(X: torch.Tensor, qw: QuantizedWeight, version: int = 4, splits: int = 0,
         block_threads: int = 0) -> torch.Tensor:
    """执行 decode 场景的 matmul。``version`` 选择优化阶梯中的一个版本。

    ``splits`` 和 ``block_threads`` 用于覆盖 Kernel 启动配置；0 表示采用内置启发式。保留
    这两个参数用于配置对照。
    """
    return extension().gemv_w4a16(
        X, qw.qweight, qw.scales, qw.group_size, version, splits, block_threads
    )


def gemm(X: torch.Tensor, qw: QuantizedWeight, version: int = 6) -> torch.Tensor:
    """Tensor Core GEMM；version6为WMMA，version7为原生MMA。"""
    return extension().gemm_w4a16(X, qw.qweight, qw.scales, qw.group_size, version)


def matmul(X: torch.Tensor, qw: QuantizedWeight, splits: int = 0,
           block_threads: int = 0) -> torch.Tensor:
    """按M选择GEMV/GEMM；阈值是默认策略，不保证所有形状最优。"""
    if X.dim() != 2:
        raise ValueError(f"expected a 2-D activation matrix, got {tuple(X.shape)}")
    if X.size(1) != qw.K:
        raise ValueError(f"K mismatch: activations have {X.size(1)}, weights have {qw.K}")
    if X.size(0) <= DECODE_MAX_M:
        return gemv(X, qw, version=4, splits=splits, block_threads=block_threads)
    return gemm(X, qw)


class QuantLinear(torch.nn.Module):
    """使用INT4权重的推理Linear；支持前导batch维度与可选bias。"""

    def __init__(self, qw: QuantizedWeight, bias: Optional[torch.Tensor] = None):
        super().__init__()
        self.register_buffer("qweight", qw.qweight)
        self.register_buffer("scales", qw.scales)
        self.register_buffer("bias", bias if bias is not None else None)
        self.group_size, self.K, self.N = qw.group_size, qw.K, qw.N

    @classmethod
    def from_linear(cls, linear: torch.nn.Linear, group_size: int = 128) -> "QuantLinear":
        # nn.Linear 按 [out, in] 存储权重；Kernel 使用 [in, out]。
        qw = quantize(linear.weight.data.t().contiguous(), group_size)
        bias = linear.bias.data.clone() if linear.bias is not None else None
        return cls(qw.to(linear.weight.device), bias)

    def _qw(self) -> QuantizedWeight:
        return QuantizedWeight(self.qweight, self.scales, self.group_size, self.K, self.N)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        y = matmul(x.reshape(-1, shape[-1]).contiguous(), self._qw())
        y = y.reshape(*shape[:-1], self.N)
        return y + self.bias if self.bias is not None else y
