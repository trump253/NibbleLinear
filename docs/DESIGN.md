# 算子设计

## 数据格式与数学定义

输入X为FP16 `[M,K]`，权重逻辑形状为`[K,N]`。沿K按G=64/128分组，每列每组独立FP16 scale：

```text
s = max(abs(W_group)) / 7
q = clamp(round(W_group / s), -8, 7)
u = q + 8
W_hat = (u - 8) * s
Y = X @ W_hat
```

八个u装入一个int32，packed形状为`[K/8,N]`，scales为`[K/G,N]`。逻辑k0～7对应slot `[0,4,1,5,2,6,3,7]`，与lop3/half2解码顺序匹配，避免运行时重排。packing本身无损；量化、FP16 scale和计算舍入分别影响误差。

CUDA计算时融合解码，不先物化整个FP16权重。`dequant`接口只用于独立验证或反量化+cuBLAS基线。

## GEMV：v0～v4

| 版本 | 线程/数据流 | 关键取舍 |
|---|---|---|
| v0 | 每线程一个输出，标量解码，FP32累加 | 正确性与基础性能对照 |
| v1 | 连续访问packed权重，一次复用8个值 | 减少解码/读取重复工作 |
| v2 | lop3快速解码、half2、shared X | 增加成对计算与输入复用；FP16累加窗口较长 |
| v3 | uint4加载4列、每线程多行输出、短FP16窗口汇入FP32 | 增加寄存器复用；少量输出block时仍可能并行不足 |
| v4 | 沿K拆分v3，FP32 partial，再独立归约 | 并行度与额外流量/归约成本之间取舍 |

`FLUSH_WORDS=4`对应32个K位置的FP16累加窗口；与量化G及block间Split-K不同。一个packed word也仍有FP16累加舍入，缩短窗口不是消除误差。

v4默认threads128，每线程4列，列方向block数`ceil(N/512)`。原启发式以`SM_count×4`估计目标block数，请求拆分后按groups_per_split向下取整，因此请求splits不一定等于实际splits。

3090目标点M8/K4096/N14336/G128：原请求12→实际16，每split2个group；调整为8后每split4个group。partial从7降至3.5 MiB，归约每线程16→8项。仅该SM86/82 SM、threads128配置触发分支，显式splits优先。

## GEMM：v6/v7

两者采用BM128/BN128/BK32、Shared Memory双缓冲和FP16输入/FP32 accumulator。v6使用WMMA fragment；v7使用`ldmatrix`与`mma.sync.m16n8k16`，显式控制寄存器映射，直接转换并写出FP16，减少部分输出暂存。

A使用cp.async进行global→shared异步拷贝；B先读取packed/scales，再解码写入shared。copy wait与block barrier分别处理线程异步组完成和block间可见性。Tensor Core加载/计算发生在warp协作下。

M16/32只使用BM128的12.5%/25%行，补零仍参与dense MMA；大M才能更充分摊薄权重加载。版本编号中未单独保留v5。

## Python接口与调用链

```text
quantize / QuantLinear.from_linear
  → CPU打包权重和scale → to(cuda)
  → matmul：M≤8 GEMV v4，否则GEMM v6
  → pybind → Tensor检查 / CUDAGuard / 当前CUDA Stream
  → CUDA Kernel → 必要的Split-K归约 → GPU输出
```

`QuantLinear`用register_buffer保存qweight/scales/bias，支持前导batch维度。Tensor传递的是句柄与GPU指针，不额外把输入输出搬到CPU。

独立现代接口为`nibblelinear.custom_ops.w4a16_matmul(x, qweight, scales, G)`。它注册到Dispatcher，声明不修改输入，返回新输出；Fake实现只提供`[M,N]`、dtype和device元信息，真实执行复用上述计算链。

custom_op是FX图中的黑盒节点，可以与bias/ReLU一起进入`torch.compile(fullgraph=True)`，但Inductor不会自动改写或把后处理融合进内部CUDA Kernel。`opcheck`检查注册契约，独立FP32 reference检查数值，二者用途不同。当前只支持推理，没有backward；dynamic=True也不承诺所有批次零重编译。

## 构建与测量

源码开发采用editable安装或`PYTHONPATH=python`。首次调用通过NVCC编译目标SM86、链接`nibblelinear_cuda.so`。Extension、Inductor/Triton/Driver缓存及临时文件默认位于项目内artifacts；不启用use_fast_math，避免改变数值条件。

运行`python3 scripts/verify.py`即可构建并检查核心功能；`bench/benchmark.py`统一测版本阶梯，`scripts/profile_kernel.py`供NCU/NSYS采样。完整数据与解释见[PERFORMANCE.md](PERFORMANCE.md)。

## A0 从 Dynamo 捕获到 Inductor 改图

2026-12-01 在 `qwen38` 验证了 NibbleLinear 基线 `5777e93` 与 PyTorch `2.11.0+cu128`。以下源码链接固定到本机 `torch.version.git_version` 的 `70d99e998b4955e0049d13a98d77ae1b14db1f45`。示例使用已安装的 PyTorch 接口，项目采用 MIT 许可，PyTorch 核心代码采用 BSD 3-Clause 许可。[NibbleLinear 许可证](../LICENSE) · [PyTorch 许可证](https://github.com/pytorch/pytorch/blob/70d99e998b4955e0049d13a98d77ae1b14db1f45/LICENSE)

### 最小 CPU Pass

输入 `relu(neg(neg(x)))` 包含一个可消去的双重取负。从 Dynamo 捕获的图追踪 `relu` 的输入，可以比较规范化后的 ATen 节点、两条 use-def 边以及改写结果。以下命令在独立缓存中运行两次。

```bash
a0_dir=$(mktemp -d)
cat > "$a0_dir/demo.py" <<'PY'
import torch
from torch._dynamo.utils import counters
from torch._inductor import config
from torch._inductor.custom_graph_pass import CustomGraphPass, get_hash_for_files
from torch._inductor.pattern_matcher import (
    CallFunction, KeywordArg, PatternMatcherPass, register_graph_pattern,
)

neg = torch.ops.aten.neg.default
rules = PatternMatcherPass("double_neg")

@register_graph_pattern(CallFunction(neg, CallFunction(neg, KeywordArg("x"))), pass_dict=rules)
def remove_double_neg(match, x):
    match.output_node().replace_all_uses_with(x)
    match.erase_nodes()

class DemoPass(CustomGraphPass):
    def __call__(self, graph):
        print("post-grad before", graph, sep="\n")
        print("matches", rules.apply(graph))
        graph.lint()
        print("post-grad after", graph, sep="\n")

    def uuid(self):
        return get_hash_for_files((__file__,))

def f(x):
    return torch.neg(torch.neg(x)).relu()

x = torch.tensor([-2., 0., 3.])
print("Dynamo", torch._dynamo.explain(f)(x).graphs[0].graph, sep="\n")
with config.patch(post_grad_custom_pre_pass=DemoPass()):
    y = torch.compile(f, fullgraph=True, dynamic=False)(x)
torch.testing.assert_close(y, f(x), rtol=0, atol=0)
print(y, {k: v for k, v in counters["inductor"].items() if "cache" in k})
PY
for run in 1 2; do
  CUDA_VISIBLE_DEVICES='' TORCHINDUCTOR_COMPILE_THREADS=1 \
    TORCHINDUCTOR_CACHE_DIR="$a0_dir/cache" python "$a0_dir/demo.py"
done
```

实测三处 IR 的调用顺序如下。第一次命中一条规则，输入 `[-2., 0., 3.]` 输出 `[0., 0., 3.]`。第二个进程复用了已编译图，输出相同，出现 `fxgraph_cache_hit=1`，跳过了 post-grad 回调。排查匹配次数时，可以换一个空的缓存目录再跑。

```text
Dynamo          x → torch.neg → torch.neg → call_method(relu)
post-grad 入图  x → aten.neg.default → aten.neg.default → aten.relu.default
post-grad 出图  x → aten.relu.default
```

1. `compile_fx._recursive_post_grad_passes` 将 AOTAutograd 的规范化 FX 图交给 `post_grad_passes`。后者在内置 pattern passes 之前调用配置的 `post_grad_custom_pre_pass(graph)`，之后执行拓扑排序与 FakeTensor 元数据更新。[compile_fx.py](https://github.com/pytorch/pytorch/blob/70d99e998b4955e0049d13a98d77ae1b14db1f45/torch/_inductor/compile_fx.py#L571) · [post_grad.py](https://github.com/pytorch/pytorch/blob/70d99e998b4955e0049d13a98d77ae1b14db1f45/torch/_inductor/fx_passes/post_grad.py#L139)
2. `register_graph_pattern` 将规则注册到项目自己的 `PatternMatcherPass`。`apply` 从外层调用的 target 查候选，沿输入匹配，检查中间值的其他使用者、mutation region 及 `extra_check`，成功后执行回调并累计命中数。内层 `CallFunction` 默认要求只有一个使用者。[匹配与改写](https://github.com/pytorch/pytorch/blob/70d99e998b4955e0049d13a98d77ae1b14db1f45/torch/_inductor/pattern_matcher.py#L2003) · [真实注册用例](https://github.com/pytorch/pytorch/blob/70d99e998b4955e0049d13a98d77ae1b14db1f45/torch/_inductor/fx_passes/post_grad.py#L1233)
3. `CustomGraphPass.uuid()` 表示规则版本。`get_hash_for_files` 从列出的源码文件计算摘要，Inductor 把它纳入缓存键。可在开发机 `/opt/pytorch/test/inductor/test_custom_post_grad_passes.py` 找到上游对自定义 pre/post hook 的编译测试。[缓存接口](https://github.com/pytorch/pytorch/blob/70d99e998b4955e0049d13a98d77ae1b14db1f45/torch/_inductor/custom_graph_pass.py#L14) · [上游测试](https://github.com/pytorch/pytorch/blob/70d99e998b4955e0049d13a98d77ae1b14db1f45/test/inductor/test_custom_post_grad_passes.py#L127)

### 基线的量化图为何断开

原 `ops.dequant` 直接调用 pybind 方法 `dequant_w4`。在 NibbleLinear 仓库根目录运行下面的基线等价表达，可以让 Dynamo 报出遇到的第一个不透明调用。第二个表达显式调用已经注册 Fake 的融合算子，用同一份权重检查可捕获的 ATen 图与 CUDA 输出。

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=python python - <<'PY'
import torch
import nibblelinear as nl
from nibblelinear.custom_ops import w4a16_matmul
from torch.fx.experimental.proxy_tensor import make_fx

ext = nl.extension()
def original(x, packed, scales):
    return torch.mm(x, ext.dequant_w4(packed, scales, 128, True)).relu()

def direct(x, packed, scales):
    return w4a16_matmul(x, packed, scales, 128).relu()

torch.manual_seed(7)
qw = nl.quantize(torch.randn(128, 64), 128).to("cuda")
x = torch.randn(4, 128, device="cuda", dtype=torch.float16)
args = (x, qw.qweight, qw.scales)
with torch.no_grad():
    try:
        torch.compile(original, backend="eager", fullgraph=True)(*args)
    except torch._dynamo.exc.Unsupported as exc:
        print(str(exc).splitlines()[0])
    gm = make_fx(direct, tracing_mode="fake")(*args)
    print(gm.graph)
    ref, out = original(*args), gm(*args)
    print("max_abs", (out.float() - ref.float()).abs().max().item())
    torch.testing.assert_close(out, ref, atol=.01, rtol=.01)
PY
```

RTX 3090 上，原调用报 `Unsupported: Attempted to call function marked as skipped`，Dynamo 的告警指向 `dequant_w4`。直调捕获的 ATen 图为 `nibblelinear.w4a16_matmul.default(x, packed, scales, 128) → aten.relu.default`，对照原图的最大绝对误差为 0.03125。A1 需要让编译器先看到“反量化结果作为 mm 的右输入”这条边，再由 Pass 选择融合。
