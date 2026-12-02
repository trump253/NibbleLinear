"""可选的 TorchInductor post-grad Pass。接口按 PyTorch 2.11 验证。"""
import torch
from torch._inductor.custom_graph_pass import CustomGraphPass, get_hash_for_files
from torch._inductor.pattern_matcher import (
    CallFunction, KeywordArg, Match, PatternMatcherPass, register_graph_pattern,
)

from . import custom_ops
from .ops import DECODE_MAX_M


_ops = torch.ops.nibblelinear
_patterns = PatternMatcherPass("nibblelinear_w4a16")


def _can_fuse(match: Match) -> bool:
    group_size = match.kwargs["group_size"]
    if type(group_size) is not int or group_size not in (64, 128):
        return False
    x, packed, scales = (match.kwargs[name].meta.get("val") for name in ("x", "packed", "scales"))
    for t in (x, packed, scales):
        if not isinstance(t, torch.Tensor) or t.ndim != 2 or t.layout != torch.strided:
            return False
        if not t.is_contiguous():
            return False
    if x.device.type != "cuda" or x.device != packed.device or x.device != scales.device:
        return False
    if (x.dtype, packed.dtype, scales.dtype) != (torch.float16, torch.int32, torch.float16):
        return False
    m, k = x.shape
    rows, n = packed.shape
    if any(type(d) is not int for d in (k, rows, n, *scales.shape)):
        return False
    # For symbolic M the CUDA dispatcher checks these bounds on each call.
    if type(m) is int and not custom_ops.gemm_rows_supported(m, k, n):
        return False
    return (
        0 < rows <= 65535 and k == rows * 8
        and n > 0 and n % 4 == 0
        and k % group_size == 0 and scales.shape == (k // group_size, n)
        and k * n < 2**31
    )


@register_graph_pattern(
    CallFunction(
        torch.ops.aten.mm.default, KeywordArg("x"),
        CallFunction(_ops.dequant_w4.default, KeywordArg("packed"), KeywordArg("scales"),
                     KeywordArg("group_size"), _users=1),
    ),
    extra_check=_can_fuse, pass_dict=_patterns,
)
def _fuse(match: Match, x, packed, scales, group_size):
    op = _ops.w4a16_matmul.default
    if isinstance(x.meta["val"].shape[0], torch.SymInt):
        op = _ops.dynamic_w4_mm.default
    match.replace_by_example(
        lambda a, q, s: op(a, q, s, group_size),
        [x, packed, scales],
    )


class W4A16FusionPass(CustomGraphPass):
    """传给 torch.compile 的 post_grad_custom_pre_pass 选项，仅在编译时计数。"""

    def __init__(self, dump_ir: bool = False):
        self.dump_ir = dump_ir
        self.matches = 0

    def __call__(self, graph: torch.fx.Graph) -> None:
        if self.dump_ir:
            print("post-grad before", graph, sep="\n")
        count = _patterns.apply(graph)
        self.matches += count
        if self.dump_ir:
            graph.lint()
            print(f"post-grad after (matches={count})", graph, sep="\n")

    def uuid(self) -> bytes:
        return get_hash_for_files((__file__, custom_ops.__file__), extra=str(DECODE_MAX_M))
