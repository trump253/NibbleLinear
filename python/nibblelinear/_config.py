"""将扩展和编译器缓存限制在源码项目目录内。"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def configure():
    os.environ.setdefault('TORCH_CUDA_ARCH_LIST', '8.6')
    os.environ.setdefault('MAX_JOBS', '2')
    os.environ.setdefault('TORCHINDUCTOR_COMPILE_THREADS', '2')
    for key, folder in [('TMPDIR', 'tmp'), ('CUDA_CACHE_PATH', 'cuda_cache'),
                        ('TORCHINDUCTOR_CACHE_DIR', 'inductor_cache'), ('TRITON_CACHE_DIR', 'triton_cache')]:
        os.environ.setdefault(key, str(ROOT / 'artifacts' / folder))
        Path(os.environ[key]).mkdir(parents=True, exist_ok=True)
