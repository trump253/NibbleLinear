// W4A16 GEMM：v6使用WMMA，v7使用mma.sync/ldmatrix；共享分块、异步加载与双缓冲。
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <torch/extension.h>

#include "common.cuh"
#include "dequant.cuh"
#include "mma.cuh"

namespace nibblelinear {

namespace {
constexpr int BM = 128, BN = 128, BK = 32;
constexpr int PAD = 8;         // 详见 csrc/mma.cuh：让 ldmatrix 避免 bank conflict
constexpr int LDA = BK + PAD;  // A 为 [BM][LDA]，row-major，K 连续
constexpr int LDB = BK + PAD;  // B 为 [BN][LDB]，即转置存储，K 连续
constexpr int A_ELEMS = BM * LDA;
constexpr int B_ELEMS = BN * LDB;
constexpr int THREADS = 256;
constexpr int WARP_M = 32, WARP_N = 64;  // 在 128x128 tile 上组成 4x2 的 warp 网格
}  // namespace

// ---------------------------------------------------------------------------
// 两个 Kernel 共用的 tile staging 代码
// ---------------------------------------------------------------------------

// 超出 M 范围的行以零填充：使用 cp.async 时，传输大小为零会由硬件补零，因此 steady
// state 不需要为边界情况增加分支。
//
// 索引计算先使用 32-bit，只在计算最终偏移时扩展位宽。若过早扩展，每个地址计算都会变成
// 64-bit IMAD，并占用 FMA pipe；ncu 指令分布显示，这部分指令比 Tensor Core 指令还多。
// `gemm_w4a16` 会检查形状是否适合 32-bit 索引。
template <bool USE_CP_ASYNC>
__device__ __forceinline__ void load_A_tile(half* dst, const half* __restrict__ X, int m0, int k0,
                                            int M, int K, int tid) {
#pragma unroll
    for (int c = tid; c < BM * (BK / 8); c += THREADS) {
        const int row = c / (BK / 8);
        const int col = (c % (BK / 8)) * 8;
        const bool ok = (m0 + row) < M;
        const int safe_row = ok ? (m0 + row) : (M - 1);
        const half* src = X + static_cast<size_t>(safe_row * K + k0 + col);
        half* d = dst + row * LDA + col;
        if (USE_CP_ASYNC) {
            cp_async_16_guarded(d, src, ok);
        } else {
            *reinterpret_cast<uint4*>(d) =
                ok ? *reinterpret_cast<const uint4*>(src) : make_uint4(0, 0, 0, 0);
        }
    }
}

// 每个线程迭代处理一个 packed word，在 register 中完成解码和缩放，再以转置布局一次写出
// 16 bytes。使用 [BN][BK] 而非 [BK][BN] 存储，可将 8 次不连续的 2-byte store 合并为
// 一次 vector store；这也是 ldmatrix 所需的布局。
//
// staging 分成 *prefetch*（global -> register）和 *commit*（register -> 反量化 -> shared）
// 两步，让它们在 pipeline 中相隔一个完整 tile。Activation 已经通过 `cp.async` 异步流入；
// 权重则必须经过 register，因为写入前需要先解码。若不拆分，每个线程每处理一个 tile 都会
// 暴露并等待完整的内存延迟，这与 ncu occupancy 数据所揭示的问题一致。提前一个 tile 发出
// 加载，可用约 128 条 mma 指令覆盖这段延迟。
//
// GROUP 设为 template parameter 而不是普通参数，原因只有一个：scale 查询需要计算
// `(k0 + r8*8) / GROUP`。若除数是 *runtime* 值，整数除法会编译成多条 FMA pipe 指令，
// 每个线程每次迭代都要执行；若 GROUP 是编译期已知的 2 的幂，则可以转换为移位。ncu
// pipe 分布显示，该 Kernel 有 64% 的指令落在 ALU 和 FMA pipe 上，执行的是整数地址计算，
// 而不是数学运算，这一结果促使我们检查了这里。
//
// 索引计算先使用 32-bit，只在最终偏移处扩展位宽；过早扩展会让每个地址计算都成为
// 64-bit IMAD。`gemm_w4a16` 会检查形状是否适合。
constexpr int B_ITERS = (BK / 8) * BN / THREADS;  // 每个线程暂存的 packed word 数

struct BTile {
    uint32_t q[B_ITERS];
    half scale[B_ITERS];
};

template <int GROUP>
__device__ __forceinline__ void prefetch_B_tile(BTile& p, const uint32_t* __restrict__ Wq,
                                                const half* __restrict__ S, int n0, int k0, int N,
                                                int tid) {
#pragma unroll
    for (int it = 0; it < B_ITERS; ++it) {
        const int e = tid + it * THREADS;
        const int r8 = e / BN, c = e % BN;
        const int n = n0 + c;
        // 越界列不执行加载，并通过下方的零 scale 解码为零，因此 commit 路径无需分支。
        p.q[it] = (n < N) ? Wq[static_cast<size_t>((k0 / 8 + r8) * N + n)] : 0u;
        p.scale[it] =
            (n < N) ? S[static_cast<size_t>(((k0 + r8 * 8) / GROUP) * N + n)] : __float2half(0.0f);
    }
}

// 这里无需边界检查：被 mask 的列对应零 scale，且 (q - 8) * 0 为零，因此 padding 可由
// 运算自然得到，无需额外处理。
__device__ __forceinline__ void commit_B_tile(half* dst, const BTile& p, int tid) {
#pragma unroll
    for (int it = 0; it < B_ITERS; ++it) {
        const int e = tid + it * THREADS;
        const int r8 = e / BN, c = e % BN;
        half2 w[4];
        dequant_8_scaled(p.q[it], p.scale[it], w);
        *reinterpret_cast<uint4*>(dst + c * LDB + r8 * 8) = *reinterpret_cast<uint4*>(w);
    }
}

// ---------------------------------------------------------------------------
// v6：WMMA
// ---------------------------------------------------------------------------
template <int GROUP>
__global__ void gemm_v6_wmma(const half* __restrict__ X, const uint32_t* __restrict__ Wq,
                             const half* __restrict__ S, half* __restrict__ Y, int M, int K,
                             int N) {
    constexpr int FRAG_M = WARP_M / 16;  // 2
    constexpr int FRAG_N = WARP_N / 16;  // 4
    extern __shared__ char smem_raw[];
    half* As = reinterpret_cast<half*>(smem_raw);
    half* Bs = As + 2 * A_ELEMS;

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const int warp_m = (warp / 2) * WARP_M, warp_n = (warp % 2) * WARP_N;

    using namespace nvcuda::wmma;
    fragment<accumulator, 16, 16, 16, float> c_frag[FRAG_M][FRAG_N];
#pragma unroll
    for (int i = 0; i < FRAG_M; ++i)
#pragma unroll
        for (int j = 0; j < FRAG_N; ++j) fill_fragment(c_frag[i][j], 0.0f);

    const int ntiles = K / BK;
    BTile bp;
    prefetch_B_tile<GROUP>(bp, Wq, S, n0, 0, N, tid);
    commit_B_tile(Bs, bp, tid);
    load_A_tile<true>(As, X, m0, 0, M, K, tid);
    cp_async_commit();
    if (ntiles > 1)
        prefetch_B_tile<GROUP>(bp, Wq, S, n0, BK, N, tid);

    for (int t = 0; t < ntiles; ++t) {
        const int buf = t & 1;
        if (t + 1 < ntiles) {
            load_A_tile<true>(As + (buf ^ 1) * A_ELEMS, X, m0, (t + 1) * BK, M, K, tid);
            cp_async_commit();
            cp_async_wait_group<1>();
        } else {
            cp_async_wait_group<0>();
        }
        __syncthreads();

        if (t + 1 < ntiles) {
            // 可以安全写入另一个 buffer：所有线程都已在上一次迭代末尾的 barrier 处完成读取。
            commit_B_tile(Bs + (buf ^ 1) * B_ELEMS, bp, tid);
            // 将索引限制在有效范围，让尾部执行无害的有效地址加载，而无需分支。
            prefetch_B_tile<GROUP>(bp, Wq, S, n0, min(t + 2, ntiles - 1) * BK, N, tid);
        }

        const half* Ab = As + buf * A_ELEMS;
        const half* Bb = Bs + buf * B_ELEMS;
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            fragment<matrix_a, 16, 16, 16, half, row_major> a_frag[FRAG_M];
            fragment<matrix_b, 16, 16, 16, half, col_major> b_frag[FRAG_N];
#pragma unroll
            for (int i = 0; i < FRAG_M; ++i)
                load_matrix_sync(a_frag[i], Ab + (warp_m + i * 16) * LDA + kk, LDA);
#pragma unroll
            for (int j = 0; j < FRAG_N; ++j)
                load_matrix_sync(b_frag[j], Bb + (warp_n + j * 16) * LDB + kk, LDB);
#pragma unroll
            for (int i = 0; i < FRAG_M; ++i)
#pragma unroll
                for (int j = 0; j < FRAG_N; ++j) mma_sync(c_frag[i][j], a_frag[i], b_frag[j], c_frag[i][j]);
        }
        __syncthreads();  // 下次 prefetch 使用该 buffer 前，先确保它已释放
    }

    // 完整 fp32 [BM][BN] staging tile 需要 64 KB，超过该 Kernel 可用的 shared memory。
    // 因此每次通过从已不再使用的 A buffer 中划出的每 warp 1 KB scratch，逐个写出 16x16
    // tile 的 fragment。
    __syncthreads();
    float* stage = reinterpret_cast<float*>(smem_raw) + warp * 256;
#pragma unroll
    for (int i = 0; i < FRAG_M; ++i) {
#pragma unroll
        for (int j = 0; j < FRAG_N; ++j) {
            store_matrix_sync(stage, c_frag[i][j], 16, mem_row_major);
            __syncwarp();
            const int gm = m0 + warp_m + i * 16, gn = n0 + warp_n + j * 16;
            for (int e = lane; e < 256; e += 32) {
                const int r = e >> 4, c = e & 15;
                if (gm + r < M && gn + c < N)
                    Y[static_cast<size_t>((gm + r) * N + gn + c)] = __float2half(stage[e]);
            }
            __syncwarp();
        }
    }
}

// ---------------------------------------------------------------------------
// v7：mma.sync + ldmatrix
//
// 与 v6 有三处差异，目标都是减少指令数；tile 大小已经解决了内存系统方面的问题：
//
// 1. 在 k-loop 前只计算一次 fragment 地址。此后每次 ldmatrix 只需在预先计算的基址上加
//    一个偏移，不必每次重新计算地址。
// 2. 一次 `ldmatrix.x4` 为两个 n-tile 提供数据，因此一次宽度为 16 的 B 加载可供两次
//    `mma.sync` 使用；对应 mma.cuh 中说明的 {r0,r2} / {r1,r3} 拆分。
// 3. epilogue **直接写入 global memory**。Accumulator 布局中 d0/d1 位于相邻列，因此
//    每对数据可合并为一次 4-byte `half2` store；无需 shared staging 或额外 barrier，
//    整块 shared buffer 在循环结束后即可释放。
// ---------------------------------------------------------------------------
template <int GROUP>
__global__ void gemm_v7_mma(const half* __restrict__ X, const uint32_t* __restrict__ Wq,
                            const half* __restrict__ S, half* __restrict__ Y, int M, int K,
                            int N) {
    constexpr int FRAG_M = WARP_M / 16;    // 2 个 M 方向的 16 元素 tile
    constexpr int FRAG_N = WARP_N / 8;     // 8 个 N 方向的 8 元素 tile
    constexpr int B_GROUPS = WARP_N / 16;  // 4 次 ldmatrix 加载，每次覆盖 16 个 N

    extern __shared__ char smem_raw[];
    half* As = reinterpret_cast<half*>(smem_raw);
    half* Bs = As + 2 * A_ELEMS;

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const int warp_m = (warp / 2) * WARP_M, warp_n = (warp % 2) * WARP_N;

    float acc[FRAG_M][FRAG_N][4];
#pragma unroll
    for (int i = 0; i < FRAG_M; ++i)
#pragma unroll
        for (int j = 0; j < FRAG_N; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;

    // 提前计算地址：所有依赖 lane 和 warp 的部分都在这里合并计算，因此内层循环只需加上
    // buffer 和 k 的偏移。
    const int lrow = ldmatrix_row_off(lane), lcol = ldmatrix_col_off(lane);
    uint32_t a_base[FRAG_M], b_base[B_GROUPS];
#pragma unroll
    for (int i = 0; i < FRAG_M; ++i)
        a_base[i] = smem_u32(As + (warp_m + i * 16 + lrow) * LDA + lcol);
#pragma unroll
    for (int g = 0; g < B_GROUPS; ++g)
        b_base[g] = smem_u32(Bs + (warp_n + g * 16 + lrow) * LDB + lcol);

    const int ntiles = K / BK;
    BTile bp;
    prefetch_B_tile<GROUP>(bp, Wq, S, n0, 0, N, tid);
    commit_B_tile(Bs, bp, tid);
    load_A_tile<true>(As, X, m0, 0, M, K, tid);
    cp_async_commit();
    if (ntiles > 1)
        prefetch_B_tile<GROUP>(bp, Wq, S, n0, BK, N, tid);

    for (int t = 0; t < ntiles; ++t) {
        const int buf = t & 1;
        if (t + 1 < ntiles) {
            load_A_tile<true>(As + (buf ^ 1) * A_ELEMS, X, m0, (t + 1) * BK, M, K, tid);
            cp_async_commit();
            cp_async_wait_group<1>();
        } else {
            cp_async_wait_group<0>();
        }
        __syncthreads();

        if (t + 1 < ntiles) {
            commit_B_tile(Bs + (buf ^ 1) * B_ELEMS, bp, tid);
            prefetch_B_tile<GROUP>(bp, Wq, S, n0, min(t + 2, ntiles - 1) * BK, N, tid);
        }

        const uint32_t a_off = buf * A_ELEMS * sizeof(half);
        const uint32_t b_off = buf * B_ELEMS * sizeof(half);
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            const uint32_t k_off = kk * sizeof(half);

            uint32_t a_frag[FRAG_M][4];
#pragma unroll
            for (int i = 0; i < FRAG_M; ++i) ldmatrix_x4(a_frag[i], a_base[i] + a_off + k_off);

            uint32_t b_raw[B_GROUPS][4];
#pragma unroll
            for (int g = 0; g < B_GROUPS; ++g) ldmatrix_x4(b_raw[g], b_base[g] + b_off + k_off);

#pragma unroll
            for (int i = 0; i < FRAG_M; ++i) {
#pragma unroll
                for (int g = 0; g < B_GROUPS; ++g) {
                    // tile {0,2} 是本组第一个 n-tile 在 K 方向上的低/高半区；{1,3} 对应
                    // 第二个 n-tile。
                    const uint32_t b0[2] = {b_raw[g][0], b_raw[g][2]};
                    const uint32_t b1[2] = {b_raw[g][1], b_raw[g][3]};
                    mma_m16n8k16(acc[i][2 * g], a_frag[i], b0);
                    mma_m16n8k16(acc[i][2 * g + 1], a_frag[i], b1);
                }
            }
        }
        __syncthreads();
    }

    // 直接写入 global memory 的 epilogue。d0/d1 是相邻列，d2/d3 是向下 8 行后的同一列对，
    // 因此每组 accumulator 可通过两次 half2 store 写出。
    const int group = lane >> 2, tig = lane & 3;
#pragma unroll
    for (int i = 0; i < FRAG_M; ++i) {
#pragma unroll
        for (int j = 0; j < FRAG_N; ++j) {
            const int col = n0 + warp_n + j * 8 + tig * 2;
            if (col >= N)
                continue;
            const bool pair = (col + 1) < N;
            const int r0 = m0 + warp_m + i * 16 + group;
            const int r1 = r0 + 8;

            if (r0 < M) {
                half* p = Y + static_cast<size_t>(r0 * N + col);
                if (pair)
                    *reinterpret_cast<half2*>(p) = __floats2half2_rn(acc[i][j][0], acc[i][j][1]);
                else
                    *p = __float2half(acc[i][j][0]);
            }
            if (r1 < M) {
                half* p = Y + static_cast<size_t>(r1 * N + col);
                if (pair)
                    *reinterpret_cast<half2*>(p) = __floats2half2_rn(acc[i][j][2], acc[i][j][3]);
                else
                    *p = __float2half(acc[i][j][2]);
            }
        }
    }
}

torch::Tensor gemm_w4a16(torch::Tensor X, torch::Tensor Wq, torch::Tensor S, int64_t group_size,
                         int64_t version) {
    TORCH_CHECK(X.is_cuda() && Wq.is_cuda() && S.is_cuda(), "all tensors must live on CUDA");
    TORCH_CHECK(X.scalar_type() == torch::kHalf && S.scalar_type() == torch::kHalf,
                "activations and scales must be fp16");
    TORCH_CHECK(Wq.scalar_type() == torch::kInt32, "packed weights must be int32");
    TORCH_CHECK(X.is_contiguous() && Wq.is_contiguous() && S.is_contiguous(),
                "inputs must be contiguous");

    const int M = static_cast<int>(X.size(0));
    const int K = static_cast<int>(X.size(1));
    const int N = static_cast<int>(Wq.size(1));
    TORCH_CHECK(Wq.size(0) * 8 == K, "packed weight rows disagree with K");
    TORCH_CHECK(K % BK == 0, "K must be a multiple of ", BK);
    TORCH_CHECK(N % 2 == 0, "N must be even");
    TORCH_CHECK(group_size == 64 || group_size == 128, "group_size must be 64 or 128");
    // Kernel 使用 32-bit 索引，避免地址 IMAD 走 64-bit 路径。
    constexpr int64_t kIndexLimit = 1LL << 31;
    TORCH_CHECK(static_cast<int64_t>(M) * N < kIndexLimit &&
                    static_cast<int64_t>(M) * K < kIndexLimit &&
                    static_cast<int64_t>(K) * N < kIndexLimit,
                "shape too large for 32-bit indexing in the prefill kernel");

    const at::cuda::CUDAGuard guard(X.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    auto Y = torch::empty({M, N}, X.options());

    const auto* x = reinterpret_cast<const half*>(X.data_ptr<at::Half>());
    const auto* w = reinterpret_cast<const uint32_t*>(Wq.data_ptr<int32_t>());
    const auto* s = reinterpret_cast<const half*>(S.data_ptr<at::Half>());
    auto* y = reinterpret_cast<half*>(Y.data_ptr<at::Half>());

    const size_t smem = static_cast<size_t>(2 * A_ELEMS + 2 * B_ELEMS) * sizeof(half);
    dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);

#define NIBBLE_GEMM_LAUNCH(G)                                                      \
    do {                                                                           \
        if (version == 6)                                                          \
            gemm_v6_wmma<G><<<grid, THREADS, smem, stream>>>(x, w, s, y, M, K, N); \
        else                                                                       \
            gemm_v7_mma<G><<<grid, THREADS, smem, stream>>>(x, w, s, y, M, K, N);  \
    } while (0)

    if (group_size == 128)
        NIBBLE_GEMM_LAUNCH(128);
    else
        NIBBLE_GEMM_LAUNCH(64);
#undef NIBBLE_GEMM_LAUNCH
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return Y;
}

}  // namespace nibblelinear
