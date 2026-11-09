// INT4 到 fp16 的快速解码。
//
// 将 4-bit 整数转换为 fp16 的常规方法是移位、掩码、I2F 转换和乘法。昂贵的是 I2F：
// 在 Ampere 上，它与其他转换共用同一条 pipe；每个权重都转换一次时，conversion
// pipe 会先于显存带宽 成为瓶颈。这样 W4A16 Kernel 会受算术吞吐限制，而 4-bit 权重的
// 目标本应是让 Kernel 受带宽限制。
//
// 常见技巧（FasterTransformer、AWQ、Marlin）利用 fp16 位布局，完全移除转换操作。
// 指数位表示 2^10 且尾数为零的 fp16 数值为 1024.0：
//
//     0x6400 = 0 11001 0000000000 = 1024.0
//
// 在这个指数下，低位尾数可以精确表示整数。因此将 nibble n 与 0x6400 做 OR，得到
// 精确的浮点数 1024+n。恢复 n 只需一次减法；两个 fp16 位于一个 32-bit register，
// 所以使用 packed `hsub2` 一次处理两个权重。
//
// 提取使用单条 `lop3.b32` 指令执行 `(a & b) | c`。两个 mask 分别选取相隔 16 位的
// nibble 对，因此结果直接组成 `half2`。四条 lop3 指令即可解出全部 8 个 nibble。
//
// 从 bits 4..7 取值会让结果放大 16 倍；无需移位，一条 `hfma2` 就能将 1/16 缩放和
// bias 合并修正。量化器隐含的 zero-point 8 也合入同一个 bias，因此无需额外减去。
//
// 成本：8 个权重只需 4 条 lop3、2 条 hsub2 和 2 条 hfma2，共 8 条指令；常规实现约需
// 8 次移位、8 次掩码、8 次 I2F 和 8 次乘法。中间值最大为 1264，且均为 fp16 可精确
// 表示范围内的整数，因此结果完全精确，只有速度收益，没有数值代价。
#pragma once

#include <cuda_fp16.h>

#include <cstdint>

namespace nibblelinear {

// `(a & b) | c` 对应的 lop3 immLut。按标准方法使用 canonical operand
// ta=0xF0、tb=0xCC、tc=0xAA 计算该表达式得到。
static constexpr uint32_t kLutAndOr = (0xF0 & 0xCC) | 0xAA;  // 结果为 0xEA

static constexpr uint32_t kMaskLo = 0x000f000f;  // 选取 nibble 槽 {0, 4}
static constexpr uint32_t kMaskHi = 0x00f000f0;  // 选取 nibble 槽 {1, 5}
static constexpr uint32_t kMagic = 0x64006400;   // 两份 fp16 的 1024.0

__device__ __forceinline__ uint32_t lop3_and_or(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm volatile("lop3.b32 %0, %1, %2, %3, %4;\n"
                 : "=r"(d)
                 : "r"(a), "r"(b), "r"(c), "n"(kLutAndOr));
    return d;
}

// 将一个 packed uint32（8 个 nibble）解码为 4 个 half2，依序保存逻辑偏移 k=0..7。
// 结果已经校正 zero-point，但尚未乘 scale。打包时使用的 nibble interleave 会直接
// 产生此顺序，见 python/nibblelinear/quant.py；这里无需 shuffle。
__device__ __forceinline__ void dequant_8(uint32_t q, half2 (&out)[4]) {
    const uint32_t q_hi = q >> 8;

    // 每条 lop3 产生两个 fp16：lo mask 对应 1024+n，hi mask 对应 1024+16n，
    // 并直接打包成 half2。
    uint32_t r0 = lop3_and_or(q, kMaskLo, kMagic);     // 槽 0、4 -> k 0、1
    uint32_t r1 = lop3_and_or(q, kMaskHi, kMagic);     // 槽 1、5 -> k 2、3
    uint32_t r2 = lop3_and_or(q_hi, kMaskLo, kMagic);  // 槽 2、6 -> k 4、5
    uint32_t r3 = lop3_and_or(q_hi, kMaskHi, kMagic);  // 槽 3、7 -> k 6、7

    // 1024 + n            -> n - 8
    const half2 bias_lo = __float2half2_rn(1024.0f + 8.0f);
    // (1024 + 16n)/16 - 72 -> n - 8
    const half2 mul_hi = __float2half2_rn(1.0f / 16.0f);
    const half2 bias_hi = __float2half2_rn(-(64.0f + 8.0f));

    out[0] = __hsub2(*reinterpret_cast<half2*>(&r0), bias_lo);
    out[1] = __hfma2(*reinterpret_cast<half2*>(&r1), mul_hi, bias_hi);
    out[2] = __hsub2(*reinterpret_cast<half2*>(&r2), bias_lo);
    out[3] = __hfma2(*reinterpret_cast<half2*>(&r3), mul_hi, bias_hi);
}

// 使用相同方式解码，然后乘以 broadcast 的 group scale。单独提供此函数，便于将
// scale 乘法移入 accumulator 的调用方跳过这一步。
__device__ __forceinline__ void dequant_8_scaled(uint32_t q, half scale, half2 (&out)[4]) {
    dequant_8(q, out);
    const half2 s = __half2half2(scale);
#pragma unroll
    for (int i = 0; i < 4; ++i) out[i] = __hmul2(out[i], s);
}

// 直接使用移位、掩码和转换的解码方式。快速路径就是要替代它；保留该实现，既可作为
// v0 Kernel 的真实基线，也可让测试逐位比较两条路径。
__device__ __forceinline__ float dequant_scalar(uint32_t q, int k_off, float scale) {
    // 还原打包时的交错：偶数 k 位于槽 0..3，奇数 k 位于槽 4..7。
    const int slot = (k_off & 1) ? (4 + (k_off >> 1)) : (k_off >> 1);
    const int nib = static_cast<int>((q >> (4 * slot)) & 0xF);
    return static_cast<float>(nib - 8) * scale;
}

}  // namespace nibblelinear
