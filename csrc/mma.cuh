// Ampere mma.sync/ldmatrix封装及每lane的寄存器映射。
//
// 下方布局很容易写错，也很难调试，因此将细节直接列出，不依赖读者记住 PTX ISA
// 文档。以下定义中：`lane` 为 0..31，`group = lane / 4`，`tig = lane % 4`
//（“thread in group”）。
//
// ---------------------------------------------------------------------------
// mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
// ---------------------------------------------------------------------------
// A 是 row-major 的 16×16（M×K），每线程用 4 个 register 保存 8 个 half：
//     a0 -> (row = group,     col = 2*tig    )  and col+1
//     a1 -> (row = group + 8, col = 2*tig    )  and col+1
//     a2 -> (row = group,     col = 2*tig + 8)  and col+1
//     a3 -> (row = group + 8, col = 2*tig + 8)  and col+1
//
// B 是 column-major 的 16×8（K×N），每线程用 2 个 register 保存 4 个 half：
//     b0 -> (col = group, row = 2*tig    )  and row+1
//     b1 -> (col = group, row = 2*tig + 8)  and row+1
//
// C/D 是 fp32 的 16×8 矩阵，每线程保存 4 个 float：
//     d0,d1 -> (row = group,     col = 2*tig) and col+1
//     d2,d3 -> (row = group + 8, col = 2*tig) and col+1
//
// d0/d1 位于相邻的*列*，因此 epilogue 可以直接用一次 4-byte `half2` 写入 global
// memory，完全省去 shared-memory staging pass。
//
// ---------------------------------------------------------------------------
// ldmatrix.sync.aligned.m8n8.x4.shared.b16
// ---------------------------------------------------------------------------
// 加载 4 个 8×8 的 16-bit tile。每个 lane 提供一行的地址：lane 0–7 对应 tile 0，
// 8–15 对应 tile 1，16–23 对应 tile 2，24–31 对应 tile 3。加载后，每个 lane 持有
// 每个 tile 的两个元素，位置为 row = group、col = 2*tig 和 2*tig + 1。
//
// 按以下方式排列地址：
//
//     row_offset = (lane % 8) + 8 * ((lane / 8) % 2)
//     col_offset = 8 * (lane / 16)
//
// 四个 tile 会依次产生：(rows 0–7, cols 0–7)、(rows 8–15, cols 0–7)、
// (rows 0–7, cols 8–15)、(rows 8–15, cols 8–15)。这正好依序对应 row-major A
// fragment 的 a0..a3，无需 shuffle。同一地址模式用于 K 连续的（转置）B tile 时，
// 会为两个相邻的 n-tile 产生 b0/b1：第一个使用 {r0, r2}，第二个使用 {r1, r3}。
//
// ---------------------------------------------------------------------------
// Bank conflicts
// ---------------------------------------------------------------------------
// ldmatrix 每次以 8 个 lane 为一组发出，每个 lane 读取 16 bytes。若行跨度为 40 个
// half（80 bytes，即 20 个 bank），一组中的 8 行会落在 bank 偏移
// `20*r mod 32 = {0, 20, 8, 28, 16, 4, 24, 12}`。每个 lane 覆盖连续 4 个 bank，
// 8 段恰好覆盖全部 32 个 bank，不产生 bank conflict，也不需要 XOR swizzle。
// 因此 tile 填充到 BK + 8，而不是其他数值。
#pragma once

#include <cuda_fp16.h>

#include <cstdint>

namespace nibblelinear {

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

// 每个 lane 需要使用的行、列偏移，使 ldmatrix.x4 按以下顺序得到四个 tile：
// (0–7, 0–7)、(8–15, 0–7)、(0–7, 8–15)、(8–15, 8–15)。
__device__ __forceinline__ int ldmatrix_row_off(int lane) {
    return (lane & 7) + 8 * ((lane >> 3) & 1);
}
__device__ __forceinline__ int ldmatrix_col_off(int lane) { return 8 * (lane >> 4); }

__device__ __forceinline__ void mma_m16n8k16(float (&d)[4], const uint32_t (&a)[4],
                                             const uint32_t (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

}  // namespace nibblelinear
