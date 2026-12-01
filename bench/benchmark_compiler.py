"""每个进程测一条量化线性路径，首次同步调用与稳态 CUDA Event 分开计时。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from _common import configure
configure()
import torch
from torch._inductor.utils import fresh_cache
import nibblelinear as nl
from nibblelinear.compiler import W4A16FusionPass
from nibblelinear.custom_ops import w4a16_matmul
from harness import measure


def linear(x, qw):
    return torch.mm(x, nl.dequant(qw))


def direct(x, qw):
    return w4a16_matmul(x, qw.qweight, qw.scales, qw.group_size)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['eager', 'inductor', 'fusion', 'direct'])
    parser.add_argument('--shape', nargs=3, type=int, metavar=('M', 'K', 'N'),
                        default=(16, 4096, 4096))
    parser.add_argument('--group-size', type=int, choices=(64, 128), default=128)
    args = parser.parse_args()
    m, k, n = args.shape
    torch.manual_seed(0)
    qw = nl.quantize(torch.randn(k, n) * .02, args.group_size).to('cuda')
    x = torch.randn(m, k, dtype=torch.float16, device='cuda')
    # 所有路径先加载扩展并用小矩阵初始化 cuBLAS，再对目标形状首次计时。
    nl.extension()
    tiny = x[:1, :8]
    torch.mm(tiny, tiny.T)
    torch.cuda.synchronize()

    fusion = W4A16FusionPass()
    start = perf_counter()
    fn = linear
    if args.mode == 'direct':
        fn = direct
    elif args.mode in ('inductor', 'fusion'):
        options = {'triton.cudagraphs': False}
        if args.mode == 'fusion':
            options['post_grad_custom_pre_pass'] = fusion
        fn = torch.compile(fn, fullgraph=True, dynamic=False, options=options)

    result = fn(x, qw)
    torch.cuda.synchronize()
    first_ms = (perf_counter() - start) * 1000
    reference = linear(x, qw)
    torch.testing.assert_close(result, reference, rtol=.01, atol=.005)
    error = (result.float() - reference.float()).abs().max().item()
    del result, reference

    warmup, reps, trials = 1024, 256, 9
    timing = measure(lambda _: fn(x, qw), warmup=warmup, reps=reps, trials=trials)
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    result = fn(x, qw)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base
    print(json.dumps({
        'mode': args.mode, 'shape': args.shape, 'group_size': args.group_size,
        'torch': torch.__version__, 'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(),
        'seed': 0, 'warmup': warmup, 'reps': reps, 'trials': trials,
        'first_call_ms': first_ms, 'matches': fusion.matches,
        'peak_extra_bytes': peak, 'max_abs_vs_eager': error, **timing,
    }, indent=2))


if __name__ == '__main__':
    with fresh_cache():  # 每次运行使用空的 Inductor/Triton 缓存，扩展复用本机构建。
        main()
