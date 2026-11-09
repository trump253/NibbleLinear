"""项目内缓存配置；脚本在导入torch前调用。"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def configure():
    sys.path.insert(0, str(ROOT / 'python'))
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')
    import nibblelinear  # 初始化项目内缓存，再导入torch。


def metadata(ext):
    import hashlib
    import torch
    props = torch.cuda.get_device_properties(0)
    sources = [*sorted((ROOT / 'csrc').glob('*')), *sorted((ROOT / 'python/nibblelinear').glob('*.py'))]
    return {'gpu': props.name, 'sm_count': props.multi_processor_count,
            'torch': torch.__version__, 'cuda': torch.version.cuda,
            'arch': os.environ['TORCH_CUDA_ARCH_LIST'], 'loaded_so': ext.__file__,
            'so_sha256': hashlib.sha256(Path(ext.__file__).read_bytes()).hexdigest(),
            'source_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}}
