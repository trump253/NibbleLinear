// W4A16 GEMV优化阶梯：标量、连续解码、half2、寄存器复用、Split-K与归约。
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <torch/extension.h>

#include "dequant.cuh"

namespace nibblelinear {

// ---------------------------------------------------------------------------
// v0：直接、朴素的基线实现。
//
// 每个输出元素分配一个线程，每个权重单独进行标量反量化；一个 packed word 中的 8 个
// nibble 各自重新加载该 packed word。这不是刻意设置的弱基线，而是通常首先写出的实现，
// 后续各级都以此作为比较对象。
// ---------------------------------------------------------------------------
__global__ void gemv_v0_naive(const half* __restrict__ X, const uint32_t* __restrict__ Wq,
                              const half* __restrict__ S, half* __restrict__ Y, int M, int K,
                              int N, int group_size) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    const int m = blockIdx.y;
    if (n >= N || m >= M)
        return;

    float acc = 0.f;
    for (int k = 0; k < K; ++k) {
        const uint32_t q = Wq[(k / 8) * N + n];  // 每个 nibble 都重新加载，共 8 次
        const float s = __half2float(S[(k / group_size) * N + n]);
        acc += __half2float(X[m * K + k]) * dequant_scalar(q, k % 8, s);
    }
    Y[m * N + n] = __float2half(acc);
}

// ---------------------------------------------------------------------------
// v1：摊销 packed word 的加载开销。
//
// 线程映射不变，但每次 32-bit 加载现在会复用于其中全部 8 个 nibble，不再针对每个 k
// 重复读取。反量化仍使用较慢的移位、掩码和转换路径，因此可以单独观察减少内存读取带来的
// 收益，而不混入解码优化的影响。
// ---------------------------------------------------------------------------
__global__ void gemv_v1_coalesced(const half* __restrict__ X, const uint32_t* __restrict__ Wq,
                                  const half* __restrict__ S, half* __restrict__ Y, int M, int K,
                                  int N, int group_size) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    const int m = blockIdx.y;
    if (n >= N || m >= M)
        return;

    float acc = 0.f;
    for (int k8 = 0; k8 < K / 8; ++k8) {
        const uint32_t q = Wq[k8 * N + n];
        const int k0 = k8 * 8;
        const float s = __half2float(S[(k0 / group_size) * N + n]);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc += __half2float(X[m * K + k0 + j]) * dequant_scalar(q, j, s);
        }
    }
    Y[m * N + n] = __float2half(acc);
}

// ---------------------------------------------------------------------------
// v2：快速 lop3 解码、half2 运算，并将 activation 暂存到 shared memory。
//
// 将 8 组移位/掩码/I2F/乘法替换为 4 条 lop3、2 条 hsub2 和 2 条 hfma2，并将内积改为
// packed half2 FMA。Activation 从 shared memory 广播，避免权重流量占用 L1。
// ---------------------------------------------------------------------------
template <int GROUP, int THREADS>
__global__ void gemv_v2_fastdq(const half* __restrict__ X, const uint32_t* __restrict__ Wq,
                               const half* __restrict__ S, half* __restrict__ Y, int M, int K,
                               int N) {
    const int n = blockIdx.x * THREADS + threadIdx.x;
    const int m = blockIdx.y;
    __shared__ half xs[GROUP];

    float acc = 0.f;
    for (int g = 0; g < K / GROUP; ++g) {
        for (int i = threadIdx.x; i < GROUP; i += THREADS) xs[i] = X[m * K + g * GROUP + i];
        __syncthreads();

        if (n < N) {
            const half sc = S[g * N + n];
            half2 psum = __float2half2_rn(0.f);
#pragma unroll
            for (int j = 0; j < GROUP / 8; ++j) {
                const uint32_t q = Wq[(g * GROUP / 8 + j) * N + n];
                half2 w[4];
                dequant_8(q, w);
                const half2* xv = reinterpret_cast<const half2*>(&xs[j * 8]);
#pragma unroll
                for (int t = 0; t < 4; ++t) psum = __hfma2(w[t], xv[t], psum);
            }
            acc += (__low2float(psum) + __high2float(psum)) * __half2float(sc);
        }
        __syncthreads();
    }
    if (n < N)
        Y[m * N + n] = __float2half(acc);
}

// ---------------------------------------------------------------------------
// v3 / v4：向量化加载、沿 N 维进行 register blocking，以及 Split-K。
//
// 本文件中影响最大的两项改动：
//
// * **128-bit loads。** 每个线程处理 4 个相邻输出列，并用一次 `uint4` 加载；一个 warp
//   每条指令可读取连续的 512 bytes，每个线程每次加载覆盖 32 个权重。沿 N 而不是 K
//   方向向量化，才能保持访存连续。
//
// * **Split-K。** 它决定了 Kernel 能否充分利用 GPU。4096x4096 layer 每个 block 处理
//   512 列时，grid只有8个block；3090有82个SM，需要沿K拆分以增加可调度工作。各 split 的 partial result 写入 `[splits, M, N]` fp32
//   workspace，再由第二遍求和。与 atomic 不同，这种做法具有确定性，workspace大小取决于splits×M×N。
//
// `partial == nullptr` 表示只有一个 split，结果直接写入 fp16 输出，从而跳过归约 Kernel。
//
// 在较短的窗口内使用 half2 累加，然后写入 fp32。窗口大小为 `FLUSH_WORDS` × 8 个值，
// 以少量精度为代价换取 packed-FMA 吞吐；group scale 在写入时合并，因此可以从寄存器预算
// 中省去一整组 accumulator。scripts/verify.py 检查其参考计算误差。
// ---------------------------------------------------------------------------
template <int MT, int GROUP, int THREADS, int FLUSH_WORDS>
__global__ void gemv_v4_splitk(const half* __restrict__ X, const uint32_t* __restrict__ Wq,
                               const half* __restrict__ S, half* __restrict__ Y,
                               float* __restrict__ partial, int M, int K, int N,
                               int groups_per_split) {
    constexpr int TN = 4;             // 每个线程负责的输出列数（一个 uint4）
    constexpr int WORDS = GROUP / 8;  // 每个 group 中的 packed word 数
    const int n0 = (blockIdx.x * THREADS + threadIdx.x) * TN;
    const int split = blockIdx.y;

    const int total_groups = K / GROUP;
    const int g_begin = split * groups_per_split;
    const int g_end = min(g_begin + groups_per_split, total_groups);

    __shared__ half xs[MT][GROUP];

    float acc[MT][TN];
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int c = 0; c < TN; ++c) acc[m][c] = 0.f;

    for (int g = g_begin; g < g_end; ++g) {
        for (int idx = threadIdx.x; idx < MT * GROUP; idx += THREADS) {
            const int m = idx / GROUP, kk = idx % GROUP;
            xs[m][kk] = (m < M) ? X[m * K + g * GROUP + kk] : __float2half(0.f);
        }
        __syncthreads();

        if (n0 < N) {
            half sc[TN];
#pragma unroll
            for (int c = 0; c < TN; ++c) sc[c] = S[g * N + n0 + c];

#pragma unroll
            for (int jw = 0; jw < WORDS / FLUSH_WORDS; ++jw) {
                half2 psum[MT][TN];
#pragma unroll
                for (int m = 0; m < MT; ++m)
#pragma unroll
                    for (int c = 0; c < TN; ++c) psum[m][c] = __float2half2_rn(0.f);

#pragma unroll
                for (int jj = 0; jj < FLUSH_WORDS; ++jj) {
                    const int j = jw * FLUSH_WORDS + jj;
                    // 一次 128-bit 加载：4 个输出列 × 8 个归约步。
                    const uint4 pk =
                        *reinterpret_cast<const uint4*>(&Wq[(g * WORDS + j) * N + n0]);
                    const uint32_t qs[TN] = {pk.x, pk.y, pk.z, pk.w};

                    half2 xv[MT][4];
#pragma unroll
                    for (int m = 0; m < MT; ++m) {
                        const uint4 raw = *reinterpret_cast<const uint4*>(&xs[m][j * 8]);
                        *reinterpret_cast<uint4*>(&xv[m][0]) = raw;
                    }

#pragma unroll
                    for (int c = 0; c < TN; ++c) {
                        half2 w[4];
                        dequant_8(qs[c], w);
#pragma unroll
                        for (int m = 0; m < MT; ++m)
#pragma unroll
                            for (int t = 0; t < 4; ++t) psum[m][c] = __hfma2(w[t], xv[m][t], psum[m][c]);
                    }
                }

#pragma unroll
                for (int m = 0; m < MT; ++m)
#pragma unroll
                    for (int c = 0; c < TN; ++c)
                        acc[m][c] +=
                            (__low2float(psum[m][c]) + __high2float(psum[m][c])) * __half2float(sc[c]);
            }
        }
        __syncthreads();
    }

    if (n0 >= N)
        return;
    if (partial != nullptr) {
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m >= M)
                break;
#pragma unroll
            for (int c = 0; c < TN; ++c)
                partial[(static_cast<size_t>(split) * M + m) * N + n0 + c] = acc[m][c];
        }
    } else {
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m >= M)
                break;
#pragma unroll
            for (int c = 0; c < TN; ++c) Y[m * N + n0 + c] = __float2half(acc[m][c]);
        }
    }
}

__global__ void reduce_splits(const float* __restrict__ partial, half* __restrict__ Y, int splits,
                              int MN) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= MN)
        return;
    float s = 0.f;
    for (int t = 0; t < splits; ++t) s += partial[static_cast<size_t>(t) * MN + i];
    Y[i] = __float2half(s);
}

// ---------------------------------------------------------------------------
// Host 端
// ---------------------------------------------------------------------------
namespace {

void check_inputs(const torch::Tensor& X, const torch::Tensor& Wq, const torch::Tensor& S,
                  int64_t group_size) {
    TORCH_CHECK(X.is_cuda() && Wq.is_cuda() && S.is_cuda(), "all tensors must live on CUDA");
    TORCH_CHECK(X.scalar_type() == torch::kHalf, "activations must be fp16");
    TORCH_CHECK(S.scalar_type() == torch::kHalf, "scales must be fp16");
    TORCH_CHECK(Wq.scalar_type() == torch::kInt32, "packed weights must be int32");
    TORCH_CHECK(X.is_contiguous() && Wq.is_contiguous() && S.is_contiguous(), "inputs must be contiguous");
    TORCH_CHECK(X.dim() == 2 && Wq.dim() == 2 && S.dim() == 2, "expected 2-D inputs");
    const int64_t K = X.size(1), N = Wq.size(1);
    TORCH_CHECK(Wq.size(0) * 8 == K, "packed weight rows disagree with K");
    TORCH_CHECK(S.size(0) * group_size == K, "scale rows disagree with K/group_size");
    TORCH_CHECK(S.size(1) == N, "scale columns disagree with N");
    TORCH_CHECK(N % 4 == 0, "N must be a multiple of 4 for 128-bit weight loads");
    TORCH_CHECK(group_size == 64 || group_size == 128, "group_size must be 64 or 128");
}

// 选择归约轴的拆分数。
//
// 需要注意取整方式。如果先用 ceil() 将 split 数换算为每个 split 的 group 数，再换算回去，
// 会悄悄损失并行度：32 个 group 拆成 27 份时，每份分到 2 个 group，最终只有 16 份，
// grid 大小只有预期的一半。使用向下取整可保留请求的拆分宽度，只让最后一个 split 较短。
int pick_splits(int64_t N, int64_t K, int64_t group_size, int cols_per_block, int waves) {
    const auto* props = at::cuda::getCurrentDeviceProperties();
    const int col_blocks = static_cast<int>((N + cols_per_block - 1) / cols_per_block);
    const int target = props->multiProcessorCount * waves;
    const int max_useful = static_cast<int>(K / group_size);
    int splits = (target + col_blocks - 1) / col_blocks;
    splits = std::max(1, std::min(splits, max_useful));
    return splits;
}

// 默认128线程；保留显式override供配置对照。
int pick_block_threads(int64_t, int64_t, int64_t) { return 128; }

template <int MT, int GROUP, int THREADS>
void launch_v4(const half* x, const uint32_t* w, const half* s, half* y, float* partial, int M,
               int K, int N, int splits, int groups_per_split, cudaStream_t stream) {
    constexpr int cols_per_block = THREADS * 4;
    dim3 grid((N + cols_per_block - 1) / cols_per_block, splits);
    gemv_v4_splitk<MT, GROUP, THREADS, 4>
        <<<grid, THREADS, 0, stream>>>(x, w, s, y, partial, M, K, N, groups_per_split);
}

template <int GROUP, int THREADS>
void dispatch_batch(int M, const half* x, const uint32_t* w, const half* s, half* y,
                    float* partial, int K, int N, int splits, int groups_per_split,
                    cudaStream_t stream) {
#define NIBBLE_CALL(MT) \
    launch_v4<MT, GROUP, THREADS>(x, w, s, y, partial, M, K, N, splits, groups_per_split, stream)
    if (M <= 1)
        NIBBLE_CALL(1);
    else if (M <= 2)
        NIBBLE_CALL(2);
    else if (M <= 4)
        NIBBLE_CALL(4);
    else if (M <= 8)
        NIBBLE_CALL(8);
    else
        TORCH_CHECK(false, "gemv path supports M <= 8; use gemm_w4a16 for larger M");
#undef NIBBLE_CALL
}

template <int GROUP>
void dispatch_width(int threads, int M, const half* x, const uint32_t* w, const half* s, half* y,
                    float* partial, int K, int N, int splits, int groups_per_split,
                    cudaStream_t stream) {
    if (threads <= 32)
        dispatch_batch<GROUP, 32>(M, x, w, s, y, partial, K, N, splits, groups_per_split, stream);
    else if (threads <= 64)
        dispatch_batch<GROUP, 64>(M, x, w, s, y, partial, K, N, splits, groups_per_split, stream);
    else
        dispatch_batch<GROUP, 128>(M, x, w, s, y, partial, K, N, splits, groups_per_split, stream);
}

}  // namespace

torch::Tensor gemv_w4a16(torch::Tensor X, torch::Tensor Wq, torch::Tensor S, int64_t group_size,
                         int64_t version, int64_t splits_override, int64_t threads_override) {
    check_inputs(X, Wq, S, group_size);
    const at::cuda::CUDAGuard guard(X.device());
    auto stream = at::cuda::getCurrentCUDAStream();

    const int M = static_cast<int>(X.size(0));
    const int K = static_cast<int>(X.size(1));
    const int N = static_cast<int>(Wq.size(1));
    auto Y = torch::empty({M, N}, X.options());

    const auto* x = reinterpret_cast<const half*>(X.data_ptr<at::Half>());
    const auto* w = reinterpret_cast<const uint32_t*>(Wq.data_ptr<int32_t>());
    const auto* s = reinterpret_cast<const half*>(S.data_ptr<at::Half>());
    auto* y = reinterpret_cast<half*>(Y.data_ptr<at::Half>());

    if (version == 0 || version == 1) {
        dim3 block(256), grid((N + 255) / 256, M);
        if (version == 0)
            gemv_v0_naive<<<grid, block, 0, stream>>>(x, w, s, y, M, K, N, (int)group_size);
        else
            gemv_v1_coalesced<<<grid, block, 0, stream>>>(x, w, s, y, M, K, N, (int)group_size);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return Y;
    }

    if (version == 2) {
        dim3 grid((N + 128 - 1) / 128, M);
        if (group_size == 128)
            gemv_v2_fastdq<128, 128><<<grid, 128, 0, stream>>>(x, w, s, y, M, K, N);
        else
            gemv_v2_fastdq<64, 128><<<grid, 128, 0, stream>>>(x, w, s, y, M, K, N);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return Y;
    }

    // v3 是将 v4 固定为单 split 的版本，正好作为引入 Split-K 之前的对照，而且无需维护
    // 重复代码。它也固定使用最宽的 block，因此 v3 到 v4 的差值只反映 Split-K 的影响，
    // 不会混入 block 宽度启发式的变化。
    int threads;
    if (threads_override > 0)
        threads = static_cast<int>(threads_override);
    else if (version == 4)
        threads = pick_block_threads(N, K, group_size);
    else
        threads = 128;
    TORCH_CHECK(threads == 32 || threads == 64 || threads == 128,
                "block_threads must be 32, 64 or 128");
    const int cols_per_block = threads * 4;

    int splits = 1;
    if (version == 4) {
        splits = splits_override > 0 ? static_cast<int>(splits_override)
                                     : pick_splits(N, K, group_size, cols_per_block, 4);
        // RTX3090/SM86 配对 + NCU：该点减少 partial/归约成本，主计算时间接近。
        // 仅覆盖已验证形状；显式 splits 和其他线程宽度仍使用原有路径。
        if (splits_override == 0 && threads == 128 && M == 8 && K == 4096 &&
            N == 14336 && group_size == 128) {
            const auto* props = at::cuda::getCurrentDeviceProperties();
            if (props->major == 8 && props->minor == 6 && props->multiProcessorCount == 82)
                splits = 8;
        }
    }

    const int total_groups = K / static_cast<int>(group_size);
    // 使用向下取整而非 ceil：原因见 pick_splits。
    const int groups_per_split = std::max(1, total_groups / splits);
    splits = (total_groups + groups_per_split - 1) / groups_per_split;  // 去掉空 split

    torch::Tensor partial;
    float* partial_ptr = nullptr;
    if (splits > 1) {
        partial = torch::empty({splits, M, N}, X.options().dtype(torch::kFloat32));
        partial_ptr = partial.data_ptr<float>();
    }

    if (group_size == 128)
        dispatch_width<128>(threads, M, x, w, s, y, partial_ptr, K, N, splits, groups_per_split,
                            stream);
    else
        dispatch_width<64>(threads, M, x, w, s, y, partial_ptr, K, N, splits, groups_per_split,
                           stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    if (splits > 1) {
        const int MN = M * N;
        const int threads = 256;
        reduce_splits<<<(MN + threads - 1) / threads, threads, 0, stream>>>(partial_ptr, y, splits, MN);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return Y;
}

}  // namespace nibblelinear
