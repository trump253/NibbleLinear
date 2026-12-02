# NibbleLinear

面向 NVIDIA Ampere 的 **W4A16 量化线性算子**：INT4 权重、FP16 激活、融合反量化，覆盖 Decode GEMV 与 Tensor Core GEMM。提供版本阶梯、RTX 3090 性能数据、Split-K 调度及 PyTorch 自定义算子集成。

- **量化格式**：Group-wise scale、交错 INT4 packing；运行时融合解码。
- **CUDA 优化**：lop3 / half2、uint4 向量化、寄存器复用、Split-K、Shared Memory 双缓冲、cp.async、WMMA / MMA。
- **工程接口**：PyTorch Extension、QuantLinear、custom_op / FakeTensor、torch.compile(fullgraph=True)。

## 版本设计与性能

以下为 RTX 3090 / CUDA 12.8 / PyTorch 2.11.0+cu128 的实测中位数，单位µs。

### GEMV 阶梯

固定 `M=1、K=4096、N=14336、G=128`，2026-11-09重编译复测，采样时钟均1695 MHz：

| 版本 | 优化思路 | 耗时 | 相对v0 |
|---|---|---:|---:|
| v0 | 标量解码、每线程一个输出，FP32累加 | 362.37 | 1.00× |
| v1 | 连续访问packed权重，复用一个word的8个值 | 224.64 | 1.61× |
| v2 | lop3快速解码、half2、Shared Memory输入复用 | 53.25 | 6.81× |
| v3 | uint4加载、每线程多输出、短FP16累加窗口 | 132.80 | 2.73× |
| v4 | 沿K拆分并增加block并行，FP32 partial归约 | **43.33** | **8.36×** |

同形状 FP16 cuBLAS 为 **166.40 µs**，v4约 **3.84×**。v3的寄存器复用没有自动转化为性能提升；v4通过Split-K缓解输出block不足的问题。版本差异包含多项实现变化，不把完整加速归因于单个指令。

### Tensor Core GEMM

固定 `M=16、K=4096、N=14336、G=128`，v6/v7采样时钟均1950 MHz：

| 版本 | 优化思路 | 耗时 |
|---|---|---:|
| v6 | WMMA、Shared Memory分块、异步加载与双缓冲 | 334.91 |
| v7 | ldmatrix / mma.sync、显式寄存器布局、直接输出 | 323.71 |

v7相对v6约 **1.035×**；同条件FP16 cuBLAS为214.78 µs，当前量化GEMM仍更慢。M16仅利用BM128的12.5%行，补零仍参与计算。v6/v7用于较大M的计算路径，不能和不同批次的v0～v4耗时直接拼成加速比。未单独保留v5。

### Split-K 定向调度

在 `M=8、K=4096、N=14336、G=128、threads=128` 上，将实际splits16调整为8：

- FP32 partial：7→3.5 MiB；归约每线程16→8项。
- 完整Eager调用：**65.408→60.575 µs，约1.080×，延迟降低7.39%**。
- A/B/B/A配对、同构建与时钟条件；策略仅匹配验证过的SM86/82 SM目标配置，显式splits仍优先。

这组配对与上面的版本阶梯是独立实验，不跨时钟或构建混算。完整四形状GEMV、两形状GEMM与原始样本见 [性能记录](docs/PERFORMANCE.md)。

## 快速开始

当前验证平台：RTX3090（SM86）、CUDA Toolkit12.8、PyTorch2.11.0+cu128、Python3.12。需要NVCC与可用的C++编译器。

```bash
cd ~/nibblelinear
# 复用当前PyTorch环境，脚本也会自动定位源码包。
export PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}"
python3 scripts/verify.py
```

当前系统Python受PEP668管理，源码模式无需向系统安装包；若使用自己的虚拟环境，可选`python3 -m pip install -e . --no-build-isolation --no-deps`。

首次运行编译`nibblelinear_cuda.so`；默认目标SM86，可通过`TORCH_CUDA_ARCH_LIST`覆盖。Extension、Inductor、Triton、Driver缓存与临时文件默认写入项目内`artifacts/`。

```python
import torch
import nibblelinear as nl

qw = nl.quantize(torch.randn(4096, 4096) * 0.02, group_size=128).to("cuda")
x = torch.randn(8, 4096, device="cuda", dtype=torch.float16)
y = nl.matmul(x, qw)                 # 默认M≤8走v4，其他M走v6
# y = nl.gemv(x, qw, version=4, splits=8)
```

支持`QuantLinear.from_linear()`封装；权重应在初始化阶段量化并上传，不在每次forward重复处理。

## 复现

```bash
# 一个入口覆盖版本阶梯；M>8自动跳过GEMV版本。
python3 bench/benchmark.py --shape 4096 14336 --batch 1 8 16 32

# 完整GEMV基线：四形状 × M1/2/4/8。
python3 bench/benchmark.py --versions 0 1 2 3 4 --batch 1 2 4 8 \
  --shape 4096 4096 --shape 4096 14336 --shape 14336 4096 --shape 8192 8192 \
  --out-dir results/decode

# GEMM批次扫描。
python3 bench/benchmark.py --versions 6 7 --batch 16 32 64 128 512 2048 4096 \
  --shape 4096 4096 --shape 4096 14336 --out-dir results/gemm

# 定点profiling：跳过3次主Kernel warmup，只采一次。
mkdir -p results/profile
ncu --kernel-name regex:gemv_v4_splitk --launch-skip 3 --launch-count 1 \
  --section LaunchStats --section Occupancy --csv --log-file results/profile/ncu.csv \
  python3 scripts/profile_kernel.py -M 8 -K 4096 -N 14336 --splits 0
```

计时使用CUDA Event、warmup、权重轮转及多轮中位数。CSV/JSON保存误差、原始samples、时钟、源码/.so哈希；量化、上传和编译不计入Kernel benchmark。存在明显波动的行不作为稳定加速结论。

## PyTorch 编译集成

```python
from nibblelinear.custom_ops import w4a16_matmul

def linear_relu(x, packed, scales, bias):
    return torch.relu(w4a16_matmul(x, packed, scales, 128) + bias)

compiled = torch.compile(linear_relu, fullgraph=True, dynamic=True)
```

custom_op作为黑盒节点入图，Fake实现推断输出元信息；真实执行复用原CUDA路径，Inductor不会自动重写内部Kernel。已在当前版本验证Eager、Fake、opcheck与跨GEMV/GEMM批次编译；仅推理，无backward，dynamic=True不保证零重编译。`QuantLinear`默认仍走直接Extension入口。

对于已有 packed 权重，`torch.mm(x, nl.dequant(qw))` 可通过可选的 Inductor post-grad Pass 自动选择融合算子。PyTorch 2.11 上已验证静态 GEMM 路径、数值回退和同权重四路计时。运行 `python scripts/verify.py --dump-ir --out-dir artifacts/compiler_verify` 可查看真实改写。[A0/A1 源码导读与计时](docs/DESIGN.md#a1-自动融合已量化的-dequant--mm)

## 目录

```text
python/nibblelinear/   量化格式、算子接口、QuantLinear、custom_op
csrc/                 C++绑定、CUDA GEMV/GEMM、解码与MMA辅助
bench/                统一benchmark与计时工具
scripts/              构建验证、profiling驱动
results/              当前构建/复测、历史完整性能数据
artifacts/            本机编译产物与缓存
```

[设计说明](docs/DESIGN.md) · [性能与适用范围](docs/PERFORMANCE.md) · [MIT License](LICENSE)

## 图编译阶段导读

|阶段|从哪里开始跟读|本机验收|
|---|---|---|
|A0/A1|从最小 FX Pass 到首条 dequant + mm 改写。[源码与基线](docs/DESIGN.md#a1-自动融合已量化的-dequant--mm)|32 项 kernel 检查，四路计时，发现小 M 溢出反例|
|A2|从 17 行切换到 2 行时跨越分派边界。[符号 M 与回退](docs/A2.md)|同一权重、一次图改写，三个批次均精确得到 896|
|A3|跟踪 Qwen3 gate/up/down 权重及最后一个 mm 的输入。[真实 MLP](docs/A3.md)|三次改写，16 tokens 的峰值少 6 MiB|
|P1|从八个移位一路读到 scale 广播，检查显式图的合法性。[匹配与选择](docs/P1.md)|单投影命中，延迟与显存取舍均有对照|
|P2|在同一张 FX 图替换第二种算子后端。[与 TileAxis 联动](docs/P2.md)|两种后端均通过 Qwen 单层校验|

算子基线版本为 `v0.1-kernels`，A3 验收版本为 `v0.2-compiler`。同权重四路对照和可选后端的原始计时保存在[实验采样](results/compiler-samples.jsonl)。独立的 DSL、MLIR Pass 与 SM86 代码生成见 [TileAxis](https://github.com/trump253/TileAxis)。
