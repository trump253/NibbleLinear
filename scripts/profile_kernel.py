"""固定形状profiling驱动；先warmup，再运行指定次数。"""
import argparse
import json
from pathlib import Path
from _common import ROOT, configure, metadata
configure()
import torch
import nibblelinear as nl


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('-M', type=int, default=8)
    ap.add_argument('-K', type=int, default=4096)
    ap.add_argument('-N', type=int, default=14336)
    ap.add_argument('--group-size', type=int, choices=[64, 128], default=128)
    ap.add_argument('--version', type=int, choices=[0, 1, 2, 3, 4, 6, 7], default=4)
    ap.add_argument('--splits', type=int, default=0)
    ap.add_argument('--threads', type=int, choices=[32, 64, 128], default=128)
    ap.add_argument('--warmup', type=int, default=3)
    ap.add_argument('--iters', type=int, default=1)
    ap.add_argument('--out-dir', type=Path, default=ROOT / 'results/profile')
    args = ap.parse_args()
    torch.manual_seed(0)
    ext = nl.extension()
    qw = nl.quantize(torch.randn(args.K, args.N) * .02, args.group_size).to('cuda')
    x = torch.randn(args.M, args.K, device='cuda', dtype=torch.float16)
    def run():
        return (nl.gemv(x, qw, args.version, args.splits, args.threads) if args.version <= 4
                else nl.gemm(x, qw, args.version))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    info = metadata(ext)
    info['args'] = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    (args.out_dir / 'target.json').write_text(json.dumps(info, ensure_ascii=False, indent=2) + '\n')
    for _ in range(args.warmup): run()
    torch.cuda.synchronize()
    for _ in range(args.iters): run()
    torch.cuda.synchronize()


if __name__ == '__main__':
    main()
