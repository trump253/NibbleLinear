"""可选的 TorchInductor post-grad Pass。接口按 PyTorch 2.11 验证。"""
from functools import lru_cache

import torch
from torch._inductor.custom_graph_pass import CustomGraphPass, get_hash_for_files
from torch._inductor.pattern_matcher import (
    CallFunction, KeywordArg, Match, PatternMatcherPass, register_graph_pattern,
)

from . import custom_ops
from .ops import DECODE_MAX_M
from .quant import NIBBLE_SHIFTS


_ops = torch.ops.nibblelinear
aten = torch.ops.aten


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


def _explicit_weight():
    packed, n = KeywordArg("packed"), KeywordArg("n")
    lanes = [CallFunction(aten.bitwise_and.Scalar,
                          CallFunction(aten.bitwise_right_shift.Tensor_Scalar, packed, shift), 15)
             for shift in NIBBLE_SHIFTS]
    cat = CallFunction(aten.cat.default, lanes, 1)
    view = CallFunction(aten.reshape.default, cat, [KeywordArg("rows"), 8, n])
    groups = CallFunction(aten.reshape.default, view, [-1, KeywordArg("group_size"), n])
    half = CallFunction(torch.ops.prims.convert_element_type.default, groups, torch.float16)
    signed = CallFunction(aten.sub.Tensor, half, 8)
    scales = CallFunction(aten.unsqueeze.default, KeywordArg("scales"), 1)
    weight = CallFunction(aten.mul.Tensor, signed, scales)
    return CallFunction(aten.reshape.default, weight, [KeywordArg("k"), n])


def _fuse(match: Match, x, packed, scales, group_size, backend, **shape):
    op = _ops.w4a16_matmul.default
    if isinstance(x.meta["val"].shape[0], torch.SymInt):
        op = _ops.dynamic_w4_mm.default
    elif backend == "tileaxis":
        op = _ops.tileaxis_mm.default
    match.replace_by_example(
        lambda a, q, s: op(a, q, s, group_size),
        [x, packed, scales],
    )


@lru_cache
def _rules(objective, backend):
    rules = PatternMatcherPass("nibblelinear_w4a16")
    marker = CallFunction(_ops.dequant_w4.default, KeywordArg("packed"), KeywordArg("scales"),
                          KeywordArg("group_size"))
    def legal(match):
        if not _can_fuse(match):
            return False
        args = match.kwargs
        m, k = args["x"].meta["val"].shape
        rows, n = args["packed"].meta["val"].shape
        if backend == "tileaxis" and type(m) is not int:
            return False
        if "rows" in args:
            return (args["rows"], args["k"], args["n"]) == (rows, k, n)
        # The A1 four-way benchmark measured this exact materialized-dequant path.
        if objective == "latency" and type(m) is int:
            return (m, k, n, args["group_size"]) != (16, 4096, 4096, 128)
        return True

    def rewrite(match, **bindings):
        _fuse(match, backend=backend, **bindings)

    for weight in (marker, _explicit_weight()):
        pattern = CallFunction(aten.mm.default, KeywordArg("x"), weight)
        register_graph_pattern(pattern, extra_check=legal, pass_dict=rules)(rewrite)
    return rules


class W4A16FusionPass(CustomGraphPass):
    """传给 torch.compile 的 post_grad_custom_pre_pass 选项，仅在编译时计数。"""

    def __init__(self, dump_ir: bool = False, objective: str = "memory", backend: str = "cuda"):
        if objective not in ("memory", "latency"):
            raise ValueError("objective must be memory or latency")
        if backend not in ("cuda", "tileaxis"):
            raise ValueError("backend must be cuda or tileaxis")
        if backend == "tileaxis":
            from . import tileaxis_ops  # register the optional CUDA custom op
        self.backend = backend
        self.objective = objective
        self.dump_ir = dump_ir
        self.matches = 0

    def __call__(self, graph: torch.fx.Graph) -> None:
        if self.dump_ir:
            print("post-grad before", graph, sep="\n")
        count = _rules(self.objective, self.backend).apply(graph)
        self.matches += count
        if self.dump_ir:
            graph.lint()
            print(f"post-grad after (matches={count})", graph, sep="\n")

    def uuid(self) -> bytes:
        return get_hash_for_files((__file__, custom_ops.__file__), extra=repr((DECODE_MAX_M, NIBBLE_SHIFTS, self.objective, self.backend)))
