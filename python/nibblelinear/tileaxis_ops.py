"""Optional TileAxis W4 backend. Importing this module registers its custom op."""
import torch
from tileaxis import kernel
from tileaxis.language import dot, unpack_w4

from .custom_ops import _check_inputs, _fake_w4a16_matmul


@kernel
def packed_dot(x, packed, scales):
    return dot(x, unpack_w4(packed, scales))


@torch.library.custom_op("nibblelinear::tileaxis_mm", mutates_args=(), device_types="cuda")
def tileaxis_mm(x: torch.Tensor, packed: torch.Tensor, scales: torch.Tensor,
                group_size: int) -> torch.Tensor:
    _check_inputs(x, packed, scales, group_size)
    return packed_dot(x, packed, scales).half()


@tileaxis_mm.register_fake
def _fake(x, packed, scales, group_size):
    return _fake_w4a16_matmul(x, packed, scales, group_size)
