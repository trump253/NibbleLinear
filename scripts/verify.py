"""构建并检查格式、所有Kernel版本、QuantLinear和编译集成。"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from _common import ROOT, configure
configure()
import numpy as np
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
import nibblelinear as nl
from nibblelinear.custom_ops import w4a16_matmul


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out-dir', type=Path, default=ROOT / 'results/build')
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    ext = nl.extension()
    props = torch.cuda.get_device_properties(0)
    print(f'{props.name}, SM{props.major}{props.minor}; extension={ext.__file__}', flush=True)
    values = np.random.default_rng(0).integers(0, 16, (256, 132), dtype=np.uint8)
    assert np.array_equal(values, nl.unpack_nibbles(nl.pack_nibbles(values), 256))
    checks = []
    with torch.no_grad():
        for G in (64, 128):
            qw = nl.quantize(torch.randn(256, 132) * .02, G).to('cuda')
            cpu_ref = nl.dequantize(qw).cuda()
            assert torch.equal(nl.dequant(qw), cpu_ref)
            assert torch.equal(nl.dequant(qw, fast=False), cpu_ref)
            for M in (1, 8, 17):
                x = torch.randn(M, 256, device='cuda', dtype=torch.float16)
                ref = (x.float() @ cpu_ref.float()).half()
                for v in ([0, 1, 2, 3, 4, 6, 7] if M <= 8 else [6, 7]):
                    y = nl.gemv(x, qw, v) if v <= 4 else nl.gemm(x, qw, v)
                    err = ((y.float() - ref.float()).abs().max() / ref.float().abs().mean()).item()
                    assert err < (.05 if v <= 4 else .03), (G, M, v, err)
                    checks.append({'G': G, 'M': M, 'version': v, 'error': err})
                print(f'G{G} M{M}: kernel checks PASS', flush=True)
        layer = nl.QuantLinear.from_linear(torch.nn.Linear(256, 132, dtype=torch.float16), 128).cuda()
        x = torch.randn(2, 4, 256, device='cuda', dtype=torch.float16)
        qw = nl.QuantizedWeight(layer.qweight, layer.scales, 128, 256, 132)
        assert torch.equal(layer(x), nl.matmul(x.reshape(8, 256), qw).reshape(2, 4, 132) + layer.bias)
        x = x.reshape(8, 256)
        assert torch.equal(w4a16_matmul(x, qw.qweight, qw.scales, 128), nl.matmul(x, qw))
        opcheck = torch.library.opcheck(w4a16_matmul, (x, qw.qweight, qw.scales, 128))
        with FakeTensorMode() as mode:
            fx, fq, fs = [mode.from_tensor(t) for t in (x, qw.qweight, qw.scales)]
            fy = w4a16_matmul(fx, fq, fs, 128)
            assert fy.shape == (8, 132) and fy.dtype == torch.float16 and fy.device == x.device
        def linear_relu(a, packed, scales, bias):
            return torch.relu(w4a16_matmul(a, packed, scales, 128) + bias)
        compiled = torch.compile(linear_relu, fullgraph=True, dynamic=True,
                                 options={'triton.cudagraphs': False})
        for M in (2, 16):
            x = torch.randn(M, 256, device='cuda', dtype=torch.float16)
            torch.testing.assert_close(compiled(x, qw.qweight, qw.scales, layer.bias),
                                       linear_relu(x, qw.qweight, qw.scales, layer.bias), rtol=.001, atol=.001)
            print(f'Inductor fullgraph M{M}: PASS', flush=True)
    elf = subprocess.check_output(['cuobjdump', '--list-elf', ext.__file__], text=True)
    assert f'sm_{props.major}{props.minor}' in elf, elf
    source_paths = [*sorted((ROOT / 'csrc').glob('*')), *sorted((ROOT / 'python/nibblelinear').glob('*.py'))]
    summary = {'gpu': props.name, 'capability': [props.major, props.minor],
               'torch': torch.__version__, 'cuda': torch.version.cuda, 'loaded_so': ext.__file__,
               'so_sha256': hashlib.sha256(Path(ext.__file__).read_bytes()).hexdigest(),
               'source_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths},
               'kernel_checks': checks, 'pack_dequant_module_fake': 'PASS', 'opcheck': opcheck,
               'compile_batches': [2, 16], 'cuobjdump': elf}
    (args.out_dir / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    print(f'PASS: {len(checks)} kernel/reference checks, module, fake, opcheck, compile, SM target', flush=True)


if __name__ == '__main__':
    main()
