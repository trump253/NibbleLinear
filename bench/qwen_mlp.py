"""Load only layer zero of the local Qwen3 checkpoint for the compiler benchmark."""
from pathlib import Path

import torch
import nibblelinear as nl
from nibblelinear.custom_ops import w4a16_matmul


class PackedProjection(nl.QuantLinear):
    direct = False

    def forward(self, x):
        a = x.reshape(-1, self.K)
        if self.direct:
            y = w4a16_matmul(a, self.qweight, self.scales, self.group_size)
        else:
            y = torch.mm(a, nl.dequant(self._qw()))
        return y.reshape(*x.shape[:-1], self.N)


def load_layer(path: Path, group_size: int):
    from safetensors import safe_open
    from transformers import Qwen3Config
    from transformers.models.qwen3.modeling_qwen3 import Qwen3MLP

    config = Qwen3Config.from_pretrained(path, local_files_only=True)
    with torch.device('meta'):
        layer = Qwen3MLP(config)
    with safe_open(str(path / 'model.safetensors'), framework='pt') as weights:
        for name in ('gate_proj', 'up_proj', 'down_proj'):
            w = weights.get_tensor(f'model.layers.0.mlp.{name}.weight')
            packed = nl.quantize(w.T.contiguous(), group_size).to('cuda')
            setattr(layer, name, PackedProjection(packed))
    return layer.eval()
