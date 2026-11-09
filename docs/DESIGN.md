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
