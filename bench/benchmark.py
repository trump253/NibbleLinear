"""统一版本阶梯与cuBLAS对照；输出CSV、JSON原始样本和Markdown表。"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from _common import ROOT, configure, metadata
configure()
import torch
import nibblelinear as nl
from harness import Rotation, measure


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--shape', nargs=2, type=int, action='append', metavar=('K', 'N'))
    ap.add_argument('--batch', nargs='+', type=int, default=[1, 8, 16, 32])
    ap.add_argument('--versions', nargs='+', type=int, choices=[0, 1, 2, 3, 4, 6, 7], default=[0, 1, 2, 3, 4, 6, 7])
    ap.add_argument('--group-size', type=int, choices=[64, 128], default=128)
    ap.add_argument('--splits', type=int, default=0)
    ap.add_argument('--threads', type=int, choices=[32, 64, 128], default=128)
    ap.add_argument('--warmup', type=int, default=10)
    ap.add_argument('--reps', type=int, default=16)
    ap.add_argument('--trials', type=int, default=9)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out-dir', type=Path, default=ROOT / 'results/benchmark')
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    ext = nl.extension()
    info = metadata(ext)
    info.update({'args': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                 'cache_policy': '轮转packed/FP16权重超过L2；X/scales复用，不保证完全冷缓存',
                 'allow_tf32': False, 'rows': []})
    rows = info['rows']
    with torch.no_grad():
        for K, N in args.shape or [(4096, 14336)]:
            W = torch.randn(K, N) * .02
            qw = nl.quantize(W, args.group_size).to('cuda')
            packed = Rotation(qw.qweight)
            weights = [nl.QuantizedWeight(buf, qw.scales, args.group_size, K, N) for buf in packed.buffers]
            original = Rotation(W.half().cuda())
            w_hat = nl.dequantize(qw).cuda()
            dequantized = Rotation(w_hat)
            cache = {'packed_copies': len(packed.buffers), 'packed_bytes': packed.total_bytes,
                     'fp16_copies': len(original.buffers), 'fp16_bytes': original.total_bytes}
            for M in args.batch:
                x = torch.randn(M, K, device='cuda', dtype=torch.float16)
                ref = (x.float() @ w_hat.float()).half()
                configs = [('cuBLAS_FP16', lambda i: x @ original[i], None),
                           ('cuBLAS_same_weight', lambda i: x @ dequantized[i], None),
                           ('dequant_cuBLAS', lambda i: x @ nl.dequant(weights[i % len(weights)]), None)]
                for v in args.versions:
                    if v <= 4 and M > 8:
                        continue
                    def run(i, v=v):
                        w = weights[i % len(weights)]
                        return (nl.gemv(x, w, v, splits=args.splits, block_threads=args.threads)
                                if v <= 4 else nl.gemm(x, w, v))
                    configs.append((f'v{v}', run, .05 if v <= 4 else .03))
                for name, fn, tolerance in configs:
                    error = None
                    if tolerance is not None:
                        y = fn(0)
                        error = ((y.float() - ref.float()).abs().max() / ref.float().abs().mean()).item()
                        assert error < tolerance, (K, N, M, name, error)
                    timing = measure(fn, args.warmup, args.reps, args.trials)
                    row = {'K': K, 'N': N, 'M': M, 'impl': name, 'error': error, **timing, **cache}
                    rows.append(row)
                    print(f'{K}x{N} M{M:3} {name:20} {timing["us"]:9.3f} us '
                          f'spread={timing["spread_pct"]:5.1f}% clocks={timing["clock_before"]}->{timing["clock_after"]}', flush=True)
                (args.out_dir / 'summary.json').write_text(json.dumps(info, ensure_ascii=False, indent=2) + '\n')
    fields = ['K', 'N', 'M', 'impl', 'us', 'spread_pct', 'error', 'clock_before', 'clock_after']
    with (args.out_dir / 'timings.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fields, extrasaction='ignore')
        writer.writeheader(); writer.writerows(rows)
    lines = ['# NibbleLinear版本性能（µs）', '', '| K×N | M | cuBLAS FP16 | same weight | dequant+cuBLAS | v0 | v1 | v2 | v3 | v4 | v6 | v7 |',
             '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for K, N, M in dict.fromkeys((r['K'], r['N'], r['M']) for r in rows):
        values = {r['impl']: r['us'] for r in rows if (r['K'], r['N'], r['M']) == (K, N, M)}
        cells = [f'{K}×{N}', str(M)]
        for name in ['cuBLAS_FP16', 'cuBLAS_same_weight', 'dequant_cuBLAS', 'v0', 'v1', 'v2', 'v3', 'v4', 'v6', 'v7']:
            cells.append(f'{values[name]:.2f}' if name in values else '—')
        lines.append('| ' + ' | '.join(cells) + ' |')
    (args.out_dir / 'comparison.md').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
