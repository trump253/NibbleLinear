"""按 group 分组的 INT4 权重量化、打包与反量化参考实现。

本模块定义磁盘和设备端共用的数据格式，`csrc/` 中的所有 Kernel 都遵循该格式。实现刻意
使用直观的 NumPy/PyTorch 代码，优先保证正确性而非速度；CUDA Kernel 的结果会与这里比较。

数据格式
--------
权重 ``W`` 的形状为 ``[K, N]``，参与计算 ``Y = X @ W``，因此 ``K`` 是归约维度。

* **分组。** 沿 ``K`` 方向按 ``G`` 分组（默认值为 128）。每个列 ``n`` 的每个 group
  ``g`` 对应一个 fp16 scale。
* **数值方案。** 对称 INT4：``q = clamp(round(w / scale), -8, 7)``，加上偏置 ``8``
  后存入 ``[0, 15]``，反量化公式为 ``(q_u - 8) * scale``。没有逐 group 的 zero-point，
  Kernel可以把偏移-8合并到解码常量。
* **Scale选择。** 使用max-abs：``scale = max|w| / 7``，以FP16保存。

Nibble 交错布局
----------------
8 个 nibble **并非按 ``k`` 顺序存储**。Kernel 使用 4 条 ``lop3.b32`` 指令解码，每条
指令提取相隔 16 bit 的两个 nibble（mask 为 ``0x000f000f`` / ``0x00f000f0``，分别作用于
``q`` 和 ``q >> 8``）。指令输出的 slot 顺序为 ``0,4,1,5,2,6,3,7``。打包时按相同的
置换顺序保存 ``k``，解码后的 register 就能按递增 ``k`` 排列，无需 shuffle。置换开销只在
离线打包时付出一次，不必在每次加载时重复。

    slot s < 4  保存 k = 2s          （偶数 k）
    slot s >= 4 保存 k = 2(s - 4)+1  （奇数 k）
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

#: ``SLOT_FOR_K[k]`` 是存放逻辑偏移 ``k``（0..7）的 nibble slot。
SLOT_FOR_K = np.array([0, 4, 1, 5, 2, 6, 3, 7], dtype=np.int64)
#: 逆置换：``K_FOR_SLOT[s]`` 表示 slot ``s`` 中保存的逻辑偏移。
K_FOR_SLOT = np.argsort(SLOT_FOR_K)

NIBBLE_SHIFTS = tuple(4 * int(slot) for slot in SLOT_FOR_K)

QMIN, QMAX = -8, 7
ZERO_POINT = 8
PACK_FACTOR = 8


@dataclass(frozen=True)
class QuantizedWeight:
    """打包后的 INT4 权重及其 fp16 group scale。"""

    qweight: torch.Tensor  # int32 [K // 8, N]，nibble 交错布局
    scales: torch.Tensor  # fp16 [K // G, N]
    group_size: int
    K: int
    N: int

    def to(self, device) -> "QuantizedWeight":
        return QuantizedWeight(
            self.qweight.to(device), self.scales.to(device), self.group_size, self.K, self.N
        )

    @property
    def weight_bytes(self) -> int:
        """理想 Kernel 必须读取的权重数据量（packed 权重和 scales）。"""
        return self.qweight.numel() * 4 + self.scales.numel() * 2


def quantize(W: torch.Tensor, group_size: int = 128) -> QuantizedWeight:
    """沿K按组使用max-abs scale量化，返回CPU上的packed权重和FP16 scale。"""
    if W.ndim != 2:
        raise ValueError(f"expected a 2-D weight, got shape {tuple(W.shape)}")
    K, N = W.shape
    if K % group_size:
        raise ValueError(f"K={K} must be divisible by group_size={group_size}")
    if group_size % PACK_FACTOR:
        raise ValueError(f"group_size={group_size} must be divisible by {PACK_FACTOR}")

    w = W.detach().float()
    groups = w.reshape(K // group_size, group_size, N)

    scale = (groups.abs().amax(dim=1) / QMAX).clamp(min=1e-8)

    q = torch.round(groups / scale.unsqueeze(1)).clamp(QMIN, QMAX)
    qu = (q + ZERO_POINT).reshape(K, N).to(torch.uint8).cpu().numpy()  # 数值范围为 [0, 15]

    return QuantizedWeight(
        qweight=torch.from_numpy(pack_nibbles(qu)),
        scales=scale.to(torch.float16).cpu().contiguous(),
        group_size=group_size,
        K=K,
        N=N,
    )


def pack_nibbles(qu: np.ndarray) -> np.ndarray:
    """将 ``[0, 15]`` 范围内的 ``[K, N]`` 数值打包为 ``int32[K // 8, N]``。

    使用模块说明中的交错 slot 顺序。先以 ``uint32`` 打包，避免最高 nibble（bits 28..31）
    触发有符号溢出；随后重新解释为 ``int32``，因为 torch 向 CUDA 传递的是该类型。
    """
    K, N = qu.shape
    if K % PACK_FACTOR:
        raise ValueError(f"K={K} must be divisible by {PACK_FACTOR}")
    if qu.max(initial=0) > 15:
        raise ValueError("quantised values must fit in 4 bits")

    blocks = qu.reshape(K // PACK_FACTOR, PACK_FACTOR, N).astype(np.uint32)
    packed = np.zeros((K // PACK_FACTOR, N), dtype=np.uint32)
    for k_off in range(PACK_FACTOR):
        slot = int(SLOT_FOR_K[k_off])
        packed |= (blocks[:, k_off, :] & 0xF) << np.uint32(4 * slot)
    return packed.view(np.int32)


def unpack_nibbles(packed: np.ndarray, K: int) -> np.ndarray:
    """执行 :func:`pack_nibbles` 的逆操作，返回取值在 ``[0, 15]`` 的 ``uint8[K, N]``。"""
    p = np.ascontiguousarray(packed).view(np.uint32)
    rows, N = p.shape
    if rows * PACK_FACTOR != K:
        raise ValueError(f"packed rows={rows} inconsistent with K={K}")

    out = np.empty((rows, PACK_FACTOR, N), dtype=np.uint8)
    for k_off in range(PACK_FACTOR):
        slot = int(SLOT_FOR_K[k_off])
        out[:, k_off, :] = ((p >> np.uint32(4 * slot)) & 0xF).astype(np.uint8)
    return out.reshape(K, N)


def dequantize(qw: QuantizedWeight) -> torch.Tensor:
    """重建 Kernel 应表示的 ``[K, N]`` fp16 权重。"""
    qu = unpack_nibbles(qw.qweight.cpu().numpy(), qw.K)
    q = torch.from_numpy(qu.astype(np.int16)).float() - ZERO_POINT
    scale = qw.scales.float().cpu().repeat_interleave(qw.group_size, dim=0)
    return (q * scale).to(torch.float16)


def reference_matmul(X: torch.Tensor, qw: QuantizedWeight) -> torch.Tensor:
    """计算 ``X @ dequant(qw)`` 的 fp32 累加参考结果。

    使用 fp32 累加可避免参考结果受到 Kernel 中 fp16 舍入的影响，使测试能够将误差归因于
    Kernel，而不是 reference 本身。
    """
    W = dequantize(qw).to(X.device).float()
    return (X.float() @ W).to(torch.float16)


def unpack_weight(packed: torch.Tensor, scales: torch.Tensor, group_size: int) -> torch.Tensor:
    """Graph-visible CUDA/PyTorch reference for the interleaved INT4 format."""
    rows, n = packed.shape
    # Each right shift is arithmetic. Masking with 15 extracts the unsigned nibble.
    lanes = [torch.bitwise_right_shift(packed, shift) & 15
             for shift in NIBBLE_SHIFTS]
    signed = torch.stack(lanes, dim=1).reshape(-1, group_size, n).to(torch.float16) - 8
    return (signed * scales.unsqueeze(1)).reshape(rows * 8, n)
