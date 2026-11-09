// Kernel 共用的 Ampere辅助函数。
#pragma once

#include <cuda_fp16.h>

#include <cstdint>

namespace nibblelinear {

// 异步地从 global memory 复制到 shared memory（Ampere `cp.async`）。
//
// Ampere 之前，填充 shared tile 通常要经过 global -> register -> shared，
// 既占用 register，也会让线程等 load 完成后才能发出 store。`cp.async` 将复制交给
// memory pipeline，线程可以继续执行计算，让下一个 tile 在当前 tile 被消费时到达。
// 这种重叠正是 double buffering 的目的。
//
// `.cg` 绕过 L1，只在 L2 缓存；适合只读取一次、不再访问的 streaming tile。
__device__ __forceinline__ void cp_async_16(void* smem_dst, const void* gmem_src) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(addr), "l"(gmem_src));
}

// 功能相同；source size 小于 16 bytes 时，硬件会将剩余字节填零。
// 这样可以不使用分支，直接补齐越界行。
__device__ __forceinline__ void cp_async_16_guarded(void* smem_dst, const void* gmem_src,
                                                    bool pred) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    const int bytes = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(addr), "l"(gmem_src),
                 "r"(bytes));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void cp_async_wait_group() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

__device__ __forceinline__ void cp_async_wait_all() {
    asm volatile("cp.async.wait_all;\n" ::);
}

}  // namespace nibblelinear
