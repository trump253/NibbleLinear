"""NibbleLinear：面向Ampere的W4A16 CUDA线性算子。"""
from ._config import configure as _configure
_configure()

from .ops import DECODE_MAX_M, QuantLinear, dequant, extension, gemm, gemv, matmul
from .quant import QuantizedWeight, dequantize, pack_nibbles, quantize, reference_matmul, unpack_nibbles

__all__ = ["DECODE_MAX_M", "QuantLinear", "QuantizedWeight", "dequant", "dequantize",
           "extension", "gemm", "gemv", "matmul", "pack_nibbles", "quantize",
           "reference_matmul", "unpack_nibbles"]
__version__ = "0.1.0"
