#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "qtensor_format.hpp"

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif

namespace qtensor::kernels {

struct alignas(32) Q8Block {
    float scale;     // offset 0..3
    int8_t qs[QK];   // offset 4..35
    float sum_x;     // offset 36..39 (precomputed sum(qs) * scale for zero-overhead Q4_K/asymmetric GEMV)
};

static_assert(sizeof(Q8Block) == 64, "Q8Block must be 64 bytes for AArch64 asm");
static_assert(offsetof(Q8Block, scale) == 0 && offsetof(Q8Block, qs) == 4 && offsetof(Q8Block, sum_x) == 36, "Q8Block offsets must match AArch64 asm");

struct alignas(16) Q8Block64 {
    int8_t qs[64];   // offset 0..63
    float scale;     // offset 64
    float sum_x;     // offset 68 (exact sum of the 64 float inputs)
    uint8_t pad[8];  // offset 72..79
};

static_assert(sizeof(Q8Block64) == 80, "Q8Block64 must be 80 bytes for AArch64 asm");
static_assert(offsetof(Q8Block64, qs) == 0 && offsetof(Q8Block64, scale) == 64 && offsetof(Q8Block64, sum_x) == 68, "Q8Block64 offsets must match AArch64 asm");

// Pre-computed 2-bit pair LUT for T-MAC VTBL 16-row ASM kernel (32 pairs per 64 inputs x 16 entries).
struct alignas(64) Q2LutBlock64 {
    int8_t lut[32][16];  // offset 0..511 (32 pairs x 16 entries)
    float scale;         // offset 512
    float sum_x;         // offset 516
    uint8_t pad[56];     // offset 520..575
};

static_assert(sizeof(Q2LutBlock64) == 576, "Q2LutBlock64 must be 576 bytes");
static_assert(offsetof(Q2LutBlock64, lut) == 0 && offsetof(Q2LutBlock64, scale) == 512 && offsetof(Q2LutBlock64, sum_x) == 516, "Q2LutBlock64 offsets");

inline float read_f32_unaligned(const uint8_t* ptr) {
    float v = 0.0f;
    std::memcpy(&v, ptr, sizeof(float));
    return v;
}

// Quantize a 32-element float block into int8 [-127..127] + scale (+ optional precomputed sum_x) for integer DOTPROD.
inline void quantize_block_q8_0(const float* x, int valid, int8_t* qx, float& scale_x, float* out_sum_x = nullptr) {
    float amax = 0.0f;
#if defined(__aarch64__)
    if (valid == QK) {
        float32x4_t vmax = vdupq_n_f32(0.0f);
        for (int i = 0; i < QK; i += 4) {
            vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(x + i)));
        }
        amax = vmaxvq_f32(vmax);
    } else
#endif
    {
        for (int i = 0; i < valid; ++i) {
            const float a = std::fabs(x[i]);
            if (a > amax) amax = a;
        }
    }

    if (amax == 0.0f) {
        scale_x = 0.0f;
        std::memset(qx, 0, QK);
        if (out_sum_x) *out_sum_x = 0.0f;
        return;
    }
    scale_x = amax / 127.0f;
    const float inv = 127.0f / amax;
#if defined(__aarch64__)
    if (valid == QK) {
        const float32x4_t vinv = vdupq_n_f32(inv);
        const int8x16_t vmin8 = vdupq_n_s8(-127);
        int32x4_t q0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + 0), vinv));
        int32x4_t q1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + 4), vinv));
        int32x4_t q2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + 8), vinv));
        int32x4_t q3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + 12), vinv));
        int16x8_t p01 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
        int16x8_t p23 = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
        const int8x16_t vq_lo = vmaxq_s8(vcombine_s8(vqmovn_s16(p01), vqmovn_s16(p23)), vmin8);
        vst1q_s8(qx + 0, vq_lo);

        int32x4_t q4 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + 16), vinv));
        int32x4_t q5 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + 20), vinv));
        int32x4_t q6 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + 24), vinv));
        int32x4_t q7 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + 28), vinv));
        int16x8_t p45 = vcombine_s16(vqmovn_s32(q4), vqmovn_s32(q5));
        int16x8_t p67 = vcombine_s16(vqmovn_s32(q6), vqmovn_s32(q7));
        const int8x16_t vq_hi = vmaxq_s8(vcombine_s8(vqmovn_s16(p45), vqmovn_s16(p67)), vmin8);
        vst1q_s8(qx + 16, vq_hi);
        if (out_sum_x) {
            const int32_t s = static_cast<int32_t>(vaddlvq_s8(vq_lo)) + static_cast<int32_t>(vaddlvq_s8(vq_hi));
            *out_sum_x = static_cast<float>(s) * scale_x;
        }
        return;
    }
#endif
    int32_t qsum = 0;
    for (int i = 0; i < valid; ++i) {
        const int v = static_cast<int>(std::lrint(x[i] * inv));
        const int8_t qv = static_cast<int8_t>(std::clamp(v, -127, 127));
        qx[i] = qv;
        qsum += static_cast<int32_t>(qv);
    }
    for (int i = valid; i < QK; ++i) {
        qx[i] = 0;
    }
    if (out_sum_x) *out_sum_x = static_cast<float>(qsum) * scale_x;
}

inline void prequantize_rows_to_q8(
    const float* src,
    int num_rows,
    int cols,
    std::vector<Q8Block>& dst) {
    const int blocks_per_row = (cols + QK - 1) / QK;
    dst.resize(static_cast<size_t>(num_rows) * blocks_per_row);
    for (int r = 0; r < num_rows; ++r) {
        const float* row = src + static_cast<size_t>(r) * cols;
        Q8Block* out_row = dst.data() + static_cast<size_t>(r) * blocks_per_row;
        for (int b = 0; b < blocks_per_row; ++b) {
            const int valid = std::min(QK, cols - b * QK);
            quantize_block_q8_0(row + b * QK, valid, out_row[b].qs, out_row[b].scale, &out_row[b].sum_x);
        }
    }
}

// Quantize a 64-element float block into int8 [-127..127] + scale + exact float sum_x for Q2_64_4x.
inline void quantize_block_q8_64(const float* x, int valid, Q8Block64& dst) {
    float amax = 0.0f;
    float sum_x = 0.0f;
#if defined(__aarch64__)
    if (valid == 64) {
        float32x4_t vmax0 = vdupq_n_f32(0.0f);
        float32x4_t vmax1 = vdupq_n_f32(0.0f);
        float32x4_t vsum0 = vdupq_n_f32(0.0f);
        float32x4_t vsum1 = vdupq_n_f32(0.0f);
        for (int i = 0; i < 64; i += 8) {
            const float32x4_t x0 = vld1q_f32(x + i);
            const float32x4_t x1 = vld1q_f32(x + i + 4);
            vmax0 = vmaxq_f32(vmax0, vabsq_f32(x0));
            vmax1 = vmaxq_f32(vmax1, vabsq_f32(x1));
            vsum0 = vaddq_f32(vsum0, x0);
            vsum1 = vaddq_f32(vsum1, x1);
        }
        amax = vmaxvq_f32(vmaxq_f32(vmax0, vmax1));
        sum_x = vaddvq_f32(vaddq_f32(vsum0, vsum1));
    } else
#endif
    {
        for (int i = 0; i < valid; ++i) {
            const float xi = x[i];
            sum_x += xi;
            const float a = std::fabs(xi);
            if (a > amax) amax = a;
        }
    }

    dst.sum_x = sum_x;
    if (amax == 0.0f) {
        dst.scale = 0.0f;
        std::memset(dst.qs, 0, 64);
        return;
    }
    dst.scale = amax / 127.0f;
    const float inv = 127.0f / amax;
#if defined(__aarch64__)
    if (valid == 64) {
        const float32x4_t vinv = vdupq_n_f32(inv);
        const int8x16_t vmin8 = vdupq_n_s8(-127);
        for (int off = 0; off < 64; off += 16) {
            int32x4_t q0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + off + 0), vinv));
            int32x4_t q1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + off + 4), vinv));
            int32x4_t q2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + off + 8), vinv));
            int32x4_t q3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + off + 12), vinv));
            int16x8_t p01 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
            int16x8_t p23 = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
            vst1q_s8(dst.qs + off, vmaxq_s8(vcombine_s8(vqmovn_s16(p01), vqmovn_s16(p23)), vmin8));
        }
        return;
    }
#endif
    for (int i = 0; i < valid; ++i) {
        const int v = static_cast<int>(std::lrint(x[i] * inv));
        dst.qs[i] = static_cast<int8_t>(std::clamp(v, -127, 127));
    }
    for (int i = valid; i < 64; ++i) {
        dst.qs[i] = 0;
    }
}

inline void prequantize_rows_to_q8_64(
    const float* src,
    int num_rows,
    int cols,
    std::vector<Q8Block64>& dst) {
    const int blocks_per_row = (cols + 63) / 64;
    dst.resize(static_cast<size_t>(num_rows) * blocks_per_row);
    for (int r = 0; r < num_rows; ++r) {
        const float* row = src + static_cast<size_t>(r) * cols;
        Q8Block64* out_row = dst.data() + static_cast<size_t>(r) * blocks_per_row;
        for (int b = 0; b < blocks_per_row; ++b) {
            const int valid = std::min(64, cols - b * 64);
            quantize_block_q8_64(row + b * 64, valid, out_row[b]);
        }
    }
}

// Build T-MAC 2-bit pair LUT for a 64-element float block.
inline void build_q2_lut_block_64(const float* x, int valid, Q2LutBlock64& dst) {
#if defined(__aarch64__)
    if (valid == 64) {
        float sum_x = 0.0f;
        float max_abs = 0.0f;
        float32x4_t vsum0 = vdupq_n_f32(0.0f);
        float32x4_t vsum1 = vdupq_n_f32(0.0f);
        for (int i = 0; i < 64; i += 8) {
            vsum0 = vaddq_f32(vsum0, vld1q_f32(x + i));
            vsum1 = vaddq_f32(vsum1, vld1q_f32(x + i + 4));
        }
        sum_x = vaddvq_f32(vaddq_f32(vsum0, vsum1));
        for (int p = 0; p < 32; ++p) {
            const float x0 = x[2 * p];
            const float x1 = x[2 * p + 1];
            const float m = std::max({std::fabs(x0), std::fabs(x1), std::fabs(x0 + x1)});
            if (m > max_abs) max_abs = m;
        }
        max_abs *= 3.0f;
        dst.sum_x = sum_x;
        if (max_abs <= 0.0f) {
            dst.scale = 0.0f;
            std::memset(dst.lut, 0, sizeof(dst.lut));
            return;
        }
        dst.scale = max_abs / 127.0f;
        const float inv = 127.0f / max_abs;
        const float k0123[4] = {0.0f, 1.0f, 2.0f, 3.0f};
        const float32x4_t v0123 = vld1q_f32(k0123);
        const int8x16_t vmin_s8 = vdupq_n_s8(-127);
        const int8x16_t vmax_s8 = vdupq_n_s8(127);
        for (int p = 0; p < 32; ++p) {
            const float s0 = x[2 * p] * inv;
            const float s1 = x[2 * p + 1] * inv;
            const float32x4_t vs1 = vdupq_n_f32(s1);
            const float32x4_t r0 = vmulq_n_f32(v0123, s0);
            const float32x4_t r1 = vaddq_f32(r0, vs1);
            const float32x4_t r2 = vaddq_f32(r1, vs1);
            const float32x4_t r3 = vaddq_f32(r2, vs1);
            const int16x8_t h01 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(r0)), vqmovn_s32(vcvtnq_s32_f32(r1)));
            const int16x8_t h23 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(r2)), vqmovn_s32(vcvtnq_s32_f32(r3)));
            const int8x16_t q8 = vcombine_s8(vqmovn_s16(h01), vqmovn_s16(h23));
            vst1q_s8(dst.lut[p], vmaxq_s8(vminq_s8(q8, vmax_s8), vmin_s8));
        }
        return;
    }
#endif
    float xv[64];
    float sum_x = 0.0f;
    float max_abs = 0.0f;
    for (int i = 0; i < valid; ++i) {
        const float v = x[i];
        xv[i] = v;
        sum_x += v;
    }
    for (int i = valid; i < 64; ++i) {
        xv[i] = 0.0f;
    }
    for (int p = 0; p < 32; ++p) {
        const float x0 = xv[2 * p];
        const float x1 = xv[2 * p + 1];
        const float m = 3.0f * std::max({std::fabs(x0), std::fabs(x1), std::fabs(x0 + x1)});
        if (m > max_abs) max_abs = m;
    }
    dst.sum_x = sum_x;
    if (max_abs <= 0.0f) {
        dst.scale = 0.0f;
        std::memset(dst.lut, 0, sizeof(dst.lut));
        return;
    }
    dst.scale = max_abs / 127.0f;
    const float inv = 127.0f / max_abs;
    for (int p = 0; p < 32; ++p) {
        const float x0 = xv[2 * p];
        const float x1 = xv[2 * p + 1];
        for (int q1 = 0; q1 < 4; ++q1) {
            for (int q0 = 0; q0 < 4; ++q0) {
                const float val = (static_cast<float>(q0) * x0 + static_cast<float>(q1) * x1) * inv;
                const int qv = static_cast<int>(std::lrint(val));
                dst.lut[p][q0 | (q1 << 2)] = static_cast<int8_t>(std::clamp(qv, -127, 127));
            }
        }
    }
}

inline void build_q2_lut_rows_64(
    const float* src,
    int num_rows,
    int cols,
    std::vector<Q2LutBlock64>& dst) {
    const int blocks_per_row = (cols + 63) / 64;
    dst.resize(static_cast<size_t>(num_rows) * blocks_per_row);
    for (int r = 0; r < num_rows; ++r) {
        const float* row = src + static_cast<size_t>(r) * cols;
        Q2LutBlock64* out_row = dst.data() + static_cast<size_t>(r) * blocks_per_row;
        for (int b = 0; b < blocks_per_row; ++b) {
            const int valid = std::min(64, cols - b * 64);
            build_q2_lut_block_64(row + b * 64, valid, out_row[b]);
        }
    }
}

// Orthonormal Block-64 Fast Walsh-Hadamard Transform (H * H = I, H = H^T, zero extra weights).
// Smooths heavy-tailed weight & activation outliers across 64 dimensions in O(N log N) L1 registers!
inline void fwht_block64_inplace(float* x) {
    // Stage h = 1 & h = 2 combined on scalars in L1 cache
    for (int i = 0; i < 64; i += 4) {
        const float x0 = x[i + 0];
        const float x1 = x[i + 1];
        const float x2 = x[i + 2];
        const float x3 = x[i + 3];
        const float a0 = x0 + x1;
        const float a1 = x0 - x1;
        const float a2 = x2 + x3;
        const float a3 = x2 - x3;
        x[i + 0] = a0 + a2;
        x[i + 1] = a1 + a3;
        x[i + 2] = a0 - a2;
        x[i + 3] = a1 - a3;
    }
#if defined(__aarch64__)
    for (int h = 4; h < 64; h <<= 1) {
        for (int i = 0; i < 64; i += (h << 1)) {
            for (int j = 0; j < h; j += 4) {
                const float32x4_t u = vld1q_f32(x + i + j);
                const float32x4_t v = vld1q_f32(x + i + j + h);
                vst1q_f32(x + i + j, vaddq_f32(u, v));
                vst1q_f32(x + i + j + h, vsubq_f32(u, v));
            }
        }
    }
    const float32x4_t inv8 = vdupq_n_f32(0.125f);
    for (int i = 0; i < 64; i += 4) {
        vst1q_f32(x + i, vmulq_f32(vld1q_f32(x + i), inv8));
    }
#else
    for (int h = 4; h < 64; h <<= 1) {
        for (int i = 0; i < 64; i += (h << 1)) {
            for (int j = 0; j < h; ++j) {
                const float u = x[i + j];
                const float v = x[i + j + h];
                x[i + j] = u + v;
                x[i + j + h] = u - v;
            }
        }
    }
    for (int i = 0; i < 64; ++i) x[i] *= 0.125f;
#endif
}



inline void fwht_vec_inplace(float* x, int n) {
    const int blocks = n / 64;
    for (int b = 0; b < blocks; ++b) {
        fwht_block64_inplace(x + static_cast<size_t>(b) * 64);
    }
}

inline void build_q2_lut_rows_64_hadamard(
    const float* src,
    int num_rows,
    int cols,
    std::vector<Q2LutBlock64>& dst) {
    const int blocks_per_row = (cols + 63) / 64;
    dst.resize(static_cast<size_t>(num_rows) * blocks_per_row);
    for (int r = 0; r < num_rows; ++r) {
        const float* row = src + static_cast<size_t>(r) * cols;
        Q2LutBlock64* out_row = dst.data() + static_cast<size_t>(r) * blocks_per_row;
        for (int b = 0; b < blocks_per_row; ++b) {
            const int valid = std::min(64, cols - b * 64);
            alignas(64) float rot[64]{};
            for (int i = 0; i < valid; ++i) rot[i] = row[b * 64 + i];
            fwht_block64_inplace(rot);
            build_q2_lut_block_64(rot, 64, out_row[b]);
        }
    }
}

inline void repack_f32_to_q2_lut_16x64(
    const float* w_f32,
    int rows,
    int cols,
    std::vector<uint8_t>& packed_out,
    bool apply_hadamard = true) {
    const int g16 = rows / 16;
    const int n_blk = cols / 64;
    packed_out.assign(static_cast<size_t>(g16) * n_blk * Q2_LUT_16X64_BLOCK_BYTES, 0u);
    for (int g = 0; g < g16; ++g) {
        for (int b = 0; b < n_blk; ++b) {
            uint8_t* bp = packed_out.data() + (static_cast<size_t>(g) * n_blk + b) * Q2_LUT_16X64_BLOCK_BYTES;
            uint8_t qvals[16][64];
            for (int r = 0; r < 16; ++r) {
                alignas(64) float blk[64];
                const float* src_r = w_f32 + static_cast<size_t>(g * 16 + r) * cols + static_cast<size_t>(b) * 64;
                std::memcpy(blk, src_r, 64 * sizeof(float));
                if (apply_hadamard) fwht_block64_inplace(blk);

                float wmin = blk[0], wmax = blk[0];
                double mean_v = 0.0;
                for (int k = 0; k < 64; ++k) {
                    if (blk[k] < wmin) wmin = blk[k];
                    if (blk[k] > wmax) wmax = blk[k];
                    mean_v += blk[k];
                }
                const float mean_f = static_cast<float>(mean_v / 64.0);
                uint16_t best_sf16 = f32_to_f16((wmax > wmin) ? ((wmax - wmin) / 3.0f) : 0.0f);
                uint16_t best_mf16 = f32_to_f16(wmin);
                if (apply_hadamard && wmax > wmin) {
                    // MSE-optimal clipped range search (zero extra storage, eliminates Gaussian tail waste).
                    double best_sse = 1e30;
                    static constexpr float kClip[5] = {1.00f, 0.90f, 0.82f, 0.74f, 0.66f};
                    const float lo_span = wmin - mean_f;
                    const float hi_span = wmax - mean_f;
                    for (float c : kClip) {
                        const float c_lo = mean_f + lo_span * c;
                        const float c_hi = mean_f + hi_span * c;
                        const float sc_raw = (c_hi > c_lo) ? ((c_hi - c_lo) / 3.0f) : 0.0f;
                        const uint16_t sf = f32_to_f16(sc_raw);
                        const uint16_t mf = f32_to_f16(c_lo);
                        const float sq = f16_to_f32(sf);
                        const float mq = f16_to_f32(mf);
                        const float inv_s = (sq > 0.0f) ? (1.0f / sq) : 0.0f;
                        double sse = 0.0;
                        for (int k = 0; k < 64; ++k) {
                            const int q = std::clamp(static_cast<int>(std::lrint((blk[k] - mq) * inv_s)), 0, 3);
                            const float d = blk[k] - (mq + sq * static_cast<float>(q));
                            sse += static_cast<double>(d) * static_cast<double>(d);
                        }
                        if (sse < best_sse) {
                            best_sse = sse;
                            best_sf16 = sf;
                            best_mf16 = mf;
                        }
                    }
                }
                const float s_q = f16_to_f32(best_sf16);
                const float m_q = f16_to_f32(best_mf16);
                std::memcpy(bp + static_cast<size_t>(r) * 2, &best_sf16, 2);
                std::memcpy(bp + 32 + static_cast<size_t>(r) * 2, &best_mf16, 2);
                const float inv = (s_q > 0.0f) ? (1.0f / s_q) : 0.0f;
                for (int k = 0; k < 64; ++k) {
                    const int q = static_cast<int>(std::lrint((blk[k] - m_q) * inv));
                    qvals[r][k] = static_cast<uint8_t>(std::clamp(q, 0, 3));
                }
            }
            uint8_t* nibs = bp + 64;
            for (int c = 0; c < 16; ++c) {
                for (int r = 0; r < 16; ++r) {
                    const int col0 = c * 4;
                    nibs[static_cast<size_t>(c) * 16 + r] = static_cast<uint8_t>(
                        qvals[r][col0 + 0] | (qvals[r][col0 + 1] << 2) |
                        (qvals[r][col0 + 2] << 4) | (qvals[r][col0 + 3] << 6));
                }
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Kernel 1: FP32 Dot Product (ARM64 NEON 4x unrolled + portable fallback)
// -----------------------------------------------------------------------------
inline float dot_fp32(const uint8_t* w_bytes, const float* x, int n) {
    const float* w = reinterpret_cast<const float*>(w_bytes);
#if defined(__aarch64__)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    float32x4_t acc2 = vdupq_n_f32(0.0f);
    float32x4_t acc3 = vdupq_n_f32(0.0f);

    int i = 0;
    for (; i + 16 <= n; i += 16) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(w + i + 0), vld1q_f32(x + i + 0));
        acc1 = vfmaq_f32(acc1, vld1q_f32(w + i + 4), vld1q_f32(x + i + 4));
        acc2 = vfmaq_f32(acc2, vld1q_f32(w + i + 8), vld1q_f32(x + i + 8));
        acc3 = vfmaq_f32(acc3, vld1q_f32(w + i + 12), vld1q_f32(x + i + 12));
    }
    acc0 = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
    float sum = vaddvq_f32(acc0);
    for (; i < n; ++i) {
        sum += w[i] * x[i];
    }
    return sum;
#else
    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        sum0 += w[i + 0] * x[i + 0];
        sum1 += w[i + 1] * x[i + 1];
        sum2 += w[i + 2] * x[i + 2];
        sum3 += w[i + 3] * x[i + 3];
    }
    float sum = (sum0 + sum1) + (sum2 + sum3);
    for (; i < n; ++i) {
        sum += w[i] * x[i];
    }
    return sum;
#endif
}



// -----------------------------------------------------------------------------
// Kernel 2A: Pre-quantized Q4_0 x Q8_0 Dot Product (ZERO float quantization in inner loop!)
// Snapdragon 855 (ARMv8.2-A): pure vdotq_s32 (SDOT) over unpacked int8x16 pairs
// -----------------------------------------------------------------------------
inline float dot_q4_0_q8(const uint8_t* w_blocks, const Q8Block* x_blocks, int n) {
    const int num_blocks = (n + QK - 1) / QK;
    constexpr int BLOCK_BYTES = sizeof(float) + QK / 2;  // 20 bytes
    float total = 0.0f;

#if defined(__aarch64__)
    const uint8x16_t low_mask = vdupq_n_u8(0x0F);
    const int8x16_t bias = vdupq_n_s8(-8);

    for (int b = 0; b < num_blocks; ++b) {
        const float scale_x = x_blocks[b].scale;
        if (scale_x == 0.0f) continue;

        const uint8_t* blk = w_blocks + b * BLOCK_BYTES;
        const float scale_w = read_f32_unaligned(blk);
        const uint8_t* nibs = blk + sizeof(float);

        const uint8x16_t packed = vld1q_u8(nibs);
        // Split-Half Q4_0 layout: low nibbles = weights [0..15], high nibbles = weights [16..31] (NO vzipq_s8!)
        const int8x16_t w0 = vaddq_s8(vreinterpretq_s8_u8(vandq_u8(packed, low_mask)), bias);
        const int8x16_t w1 = vaddq_s8(vreinterpretq_s8_u8(vshrq_n_u8(packed, 4)), bias);

        const int8x16_t x0 = vld1q_s8(x_blocks[b].qs);
        const int8x16_t x1 = vld1q_s8(x_blocks[b].qs + 16);

        int32_t idot = 0;
#if defined(__ARM_FEATURE_DOTPROD)
        int32x4_t acc = vdupq_n_s32(0);
        acc = vdotq_s32(acc, w0, x0);
        acc = vdotq_s32(acc, w1, x1);
        idot = vaddvq_s32(acc);
#else
        int16x8_t p0 = vmull_s8(vget_low_s8(w0), vget_low_s8(x0));
        int16x8_t p1 = vmull_s8(vget_high_s8(w0), vget_high_s8(x0));
        int16x8_t p2 = vmull_s8(vget_low_s8(w1), vget_low_s8(x1));
        int16x8_t p3 = vmull_s8(vget_high_s8(w1), vget_high_s8(x1));
        int32x4_t s32 = vdupq_n_s32(0);
        s32 = vpadalq_s16(s32, p0);
        s32 = vpadalq_s16(s32, p1);
        s32 = vpadalq_s16(s32, p2);
        s32 = vpadalq_s16(s32, p3);
        idot = vaddvq_s32(s32);
#endif
        total += static_cast<float>(idot) * (scale_w * scale_x);
    }
#else
    for (int b = 0; b < num_blocks; ++b) {
        const float scale_x = x_blocks[b].scale;
        if (scale_x == 0.0f) continue;

        const uint8_t* blk = w_blocks + b * BLOCK_BYTES;
        const float scale_w = read_f32_unaligned(blk);
        const uint8_t* nibs = blk + sizeof(float);
        const int8_t* qx = x_blocks[b].qs;

        int32_t idot = 0;
        for (int j = 0; j < 16; ++j) {
            const uint8_t bv = nibs[j];
            const int q0 = static_cast<int>(bv & 0x0F) - 8;
            const int q1 = static_cast<int>(bv >> 4) - 8;
            idot += q0 * static_cast<int>(qx[j]) + q1 * static_cast<int>(qx[j + 16]);
        }
        total += static_cast<float>(idot) * (scale_w * scale_x);
    }
#endif
    return total;
}

// Kernel 2B: On-the-fly Q4_0 x FP32 fallback
inline float dot_q4_0(const uint8_t* w_blocks, const float* x, int n) {
    const int num_blocks = (n + QK - 1) / QK;
    constexpr int BLOCK_BYTES = sizeof(float) + QK / 2;
    float total = 0.0f;
    for (int b = 0; b < num_blocks; ++b) {
        Q8Block xb{};
        const int valid = std::min(QK, n - b * QK);
        quantize_block_q8_0(x + b * QK, valid, xb.qs, xb.scale);
        if (xb.scale == 0.0f) continue;
        total += dot_q4_0_q8(w_blocks + b * BLOCK_BYTES, &xb, valid);
    }
    return total;
}

// -----------------------------------------------------------------------------
// Kernel 3: Ternary 1.58-bit Dot Product (Microsoft BitNet style)
// ZERO weight-activation multiplications in the inner loop:
// code 00 -> 0, code 01 -> +x[i], code 10 -> -x[i], scaled once per 32-block.
// -----------------------------------------------------------------------------
inline float dot_ternary_158(const uint8_t* w_blocks, const float* x, int n) {
    const int num_blocks = (n + QK - 1) / QK;
    constexpr int BLOCK_BYTES = sizeof(float) + QK / 4;  // 12 bytes
    float total = 0.0f;

#if defined(__aarch64__)
    const uint32x4_t shift_0123 = {0, 2, 4, 6};
    const uint32x4_t code_one = vdupq_n_u32(1);
    const uint32x4_t code_two = vdupq_n_u32(2);
    const uint32x4_t mask_2b = vdupq_n_u32(3);

    for (int b = 0; b < num_blocks; ++b) {
        const uint8_t* blk = w_blocks + b * BLOCK_BYTES;
        const float scale_w = read_f32_unaligned(blk);
        const uint8_t* trits = blk + sizeof(float);
        const float* xb = x + b * QK;
        const int valid = std::min(QK, n - b * QK);

        if (valid == QK) {
            float32x4_t pos_acc = vdupq_n_f32(0.0f);
            float32x4_t neg_acc = vdupq_n_f32(0.0f);
            for (int byte_idx = 0; byte_idx < 8; ++byte_idx) {
                const uint32x4_t packed = vdupq_n_u32(static_cast<uint32_t>(trits[byte_idx]));
                const uint32x4_t codes = vandq_u32(vshlq_u32(packed, vnegq_s32(vreinterpretq_s32_u32(shift_0123))), mask_2b);
                const uint32x4_t pos_mask = vceqq_u32(codes, code_one);
                const uint32x4_t neg_mask = vceqq_u32(codes, code_two);

                const float32x4_t xv = vld1q_f32(xb + byte_idx * 4);
                const float32x4_t x_pos = vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(xv), pos_mask));
                const float32x4_t x_neg = vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(xv), neg_mask));
                pos_acc = vaddq_f32(pos_acc, x_pos);
                neg_acc = vaddq_f32(neg_acc, x_neg);
            }
            const float bsum = vaddvq_f32(vsubq_f32(pos_acc, neg_acc));
            total += bsum * scale_w;
        } else {
            float bsum = 0.0f;
            for (int i = 0; i < valid; ++i) {
                const uint8_t code = (trits[i >> 2] >> ((i & 3) * 2)) & 0x03;
                if (code == 1) bsum += xb[i];
                else if (code == 2) bsum -= xb[i];
            }
            total += bsum * scale_w;
        }
    }
#else
    for (int b = 0; b < num_blocks; ++b) {
        const uint8_t* blk = w_blocks + b * BLOCK_BYTES;
        const float scale_w = read_f32_unaligned(blk);
        const uint8_t* trits = blk + sizeof(float);
        const float* xb = x + b * QK;
        const int valid = std::min(QK, n - b * QK);

        float pos_sum = 0.0f;
        float neg_sum = 0.0f;
        for (int i = 0; i < valid; ++i) {
            const uint8_t code = (trits[i >> 2] >> ((i & 3) * 2)) & 0x03;
            if (code == 1) {
                pos_sum += xb[i];
            } else if (code == 2) {
                neg_sum += xb[i];
            }
        }
        total += (pos_sum - neg_sum) * scale_w;
    }
#endif
    return total;
}

inline float dispatch_dot(QuantMode mode, const uint8_t* w_row, const float* x, int n) {
    switch (mode) {
        case QuantMode::FP32:
            return dot_fp32(w_row, x, n);
        case QuantMode::Q4_0:
            return dot_q4_0(w_row, x, n);
        case QuantMode::TERNARY_158:
            return dot_ternary_158(w_row, x, n);
        default:
            return 0.0f;
    }
}

// -----------------------------------------------------------------------------
// 2-Site MPO Tensor Contractions (Sliceable along dimensions for Multi-Dim Parallelism)
// -----------------------------------------------------------------------------
inline void mpo_contract_stage1_range(
    const QTMLayer& layer,
    QuantMode mode,
    const float* x,
    float* T_out,
    int row_start,
    int row_end) {
    const int m2 = static_cast<int>(layer.m2);
    const int n1 = static_cast<int>(layer.n1);
    const int n2 = static_cast<int>(layer.n2);
    const int chi = static_cast<int>(layer.chi);
    const size_t g2_stride = row_bytes_for_cols(n2, mode);
    const uint8_t* g2_base = layer.g2_data.get();

    for (int km = row_start; km < row_end; ++km) {
        const int k = km / m2;
        const int i2 = km % m2;
        const uint8_t* g2_row = g2_base + static_cast<size_t>(km) * g2_stride;
        float* t_dst_base = T_out + (static_cast<size_t>(i2) * chi + k) * n1;
        for (int j1 = 0; j1 < n1; ++j1) {
            t_dst_base[j1] = dispatch_dot(mode, g2_row, x + static_cast<size_t>(j1) * n2, n2);
        }
    }
}

inline void mpo_contract_stage2_range(
    const QTMLayer& layer,
    QuantMode mode,
    const float* T_in,
    float* y_out,
    int m1_start,
    int m1_end) {
    const int m2 = static_cast<int>(layer.m2);
    const int g1_cols = layer.g1_cols();
    const size_t g1_stride = row_bytes_for_cols(g1_cols, mode);
    const uint8_t* g1_base = layer.g1_data.get();

    for (int i1 = m1_start; i1 < m1_end; ++i1) {
        const uint8_t* g1_row = g1_base + static_cast<size_t>(i1) * g1_stride;
        float* y_row = y_out + static_cast<size_t>(i1) * m2;
        for (int i2 = 0; i2 < m2; ++i2) {
            const float* t_vec = T_in + static_cast<size_t>(i2) * g1_cols;
            y_row[i2] = dispatch_dot(mode, g1_row, t_vec, g1_cols);
        }
    }
}

// -----------------------------------------------------------------------------
// Kernel 2C: Hand-written AArch64 Assembly + 4-Row NEON SDOT Micro-Kernel
// Uses caller-saved v0..v7, v16..v31 (zero spills), prfm pldl1strm,
// 4-row interleaved sdot, and 3-instruction addp + scvtf + fmla reduction.
// -----------------------------------------------------------------------------
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
inline void q4_0_q8_4row_asm(
    const uint8_t* r0,
    const uint8_t* r1,
    const uint8_t* r2,
    const uint8_t* r3,
    const Q8Block* xp,
    float* yp,
    int num_blocks) {
    if (num_blocks <= 0) {
        yp[0] = yp[1] = yp[2] = yp[3] = 0.0f;
        return;
    }
    int64_t cnt = num_blocks;
    asm volatile(
        "movi   v30.16b, #0x0f          \n"
        "movi   v31.16b, #0xf8          \n"
        "movi   v29.4s,  #0             \n"
        "1:                             \n"
        "prfm   pldl1strm, [%[r0], #160]\n"
        "prfm   pldl1strm, [%[r1], #160]\n"
        "prfm   pldl1strm, [%[r2], #160]\n"
        "prfm   pldl1strm, [%[r3], #160]\n"
        "ld1r   {v0.4s}, [%[xp]]        \n"
        "ldur   q1, [%[xp], #4]         \n"
        "ldur   q2, [%[xp], #20]        \n"
        "add    %[xp], %[xp], #64       \n"
        "ld1    {v3.s}[0], [%[r0]], #4  \n"
        "ldr    q4, [%[r0]], #16        \n"
        "ld1    {v3.s}[1], [%[r1]], #4  \n"
        "ldr    q5, [%[r1]], #16        \n"
        "ld1    {v3.s}[2], [%[r2]], #4  \n"
        "ldr    q6, [%[r2]], #16        \n"
        "ld1    {v3.s}[3], [%[r3]], #4  \n"
        "ldr    q7, [%[r3]], #16        \n"
        "fmul   v3.4s, v3.4s, v0.4s     \n"
        "movi   v16.4s, #0              \n"
        "movi   v17.4s, #0              \n"
        "movi   v18.4s, #0              \n"
        "movi   v19.4s, #0              \n"
        "and    v20.16b, v4.16b, v30.16b\n"
        "ushr   v21.16b, v4.16b, #4     \n"
        "and    v22.16b, v5.16b, v30.16b\n"
        "ushr   v23.16b, v5.16b, #4     \n"
        "add    v20.16b, v20.16b, v31.16b\n"
        "add    v21.16b, v21.16b, v31.16b\n"
        "add    v22.16b, v22.16b, v31.16b\n"
        "add    v23.16b, v23.16b, v31.16b\n"
        "sdot   v16.4s, v20.16b, v1.16b \n"
        "sdot   v16.4s, v21.16b, v2.16b \n"
        "sdot   v17.4s, v22.16b, v1.16b \n"
        "sdot   v17.4s, v23.16b, v2.16b \n"
        "and    v20.16b, v6.16b, v30.16b\n"
        "ushr   v21.16b, v6.16b, #4     \n"
        "and    v22.16b, v7.16b, v30.16b\n"
        "ushr   v23.16b, v7.16b, #4     \n"
        "add    v20.16b, v20.16b, v31.16b\n"
        "add    v21.16b, v21.16b, v31.16b\n"
        "add    v22.16b, v22.16b, v31.16b\n"
        "add    v23.16b, v23.16b, v31.16b\n"
        "sdot   v18.4s, v20.16b, v1.16b \n"
        "sdot   v18.4s, v21.16b, v2.16b \n"
        "sdot   v19.4s, v22.16b, v1.16b \n"
        "sdot   v19.4s, v23.16b, v2.16b \n"
        "addp   v16.4s, v16.4s, v17.4s  \n"
        "addp   v18.4s, v18.4s, v19.4s  \n"
        "addp   v16.4s, v16.4s, v18.4s  \n"
        "scvtf  v16.4s, v16.4s          \n"
        "fmla   v29.4s, v16.4s, v3.4s   \n"
        "subs   %[cnt], %[cnt], #1      \n"
        "b.ne   1b                      \n"
        "str    q29, [%[yp]]            \n"
        : [r0] "+r"(r0), [r1] "+r"(r1), [r2] "+r"(r2), [r3] "+r"(r3),
          [xp] "+r"(xp), [cnt] "+r"(cnt)
        : [yp] "r"(yp)
        : "cc", "memory",
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
          "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
          "v29", "v30", "v31");
}
#endif

inline void gemv_q4_0_q8_4row(
    const uint8_t* w_base,
    size_t row_stride,
    const Q8Block* x_blocks,
    float* y_out,
    int cols,
    int row_start,
    int row_end) {
    const int num_blocks = (cols + QK - 1) / QK;
    constexpr int BLOCK_BYTES = sizeof(float) + QK / 2;  // 20 bytes

    int r = row_start;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    for (; r + 4 <= row_end; r += 4) {
        q4_0_q8_4row_asm(
            w_base + static_cast<size_t>(r + 0) * row_stride,
            w_base + static_cast<size_t>(r + 1) * row_stride,
            w_base + static_cast<size_t>(r + 2) * row_stride,
            w_base + static_cast<size_t>(r + 3) * row_stride,
            x_blocks,
            y_out + r,
            num_blocks);
    }
#elif defined(__aarch64__)
    const uint8x16_t low_mask = vdupq_n_u8(0x0F);
    const int8x16_t bias = vdupq_n_s8(-8);

    for (; r + 4 <= row_end; r += 4) {
        const uint8_t* r0 = w_base + static_cast<size_t>(r + 0) * row_stride;
        const uint8_t* r1 = w_base + static_cast<size_t>(r + 1) * row_stride;
        const uint8_t* r2 = w_base + static_cast<size_t>(r + 2) * row_stride;
        const uint8_t* r3 = w_base + static_cast<size_t>(r + 3) * row_stride;

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

        for (int b = 0; b < num_blocks; ++b) {
            const float sx = x_blocks[b].scale;
            if (sx == 0.0f) continue;

            const size_t off = static_cast<size_t>(b) * BLOCK_BYTES;
            const int8x16_t x0 = vld1q_s8(x_blocks[b].qs);
            const int8x16_t x1 = vld1q_s8(x_blocks[b].qs + 16);

            auto block_vmull = [&](const uint8_t* blk) -> float {
                const float sw = read_f32_unaligned(blk);
                const uint8x16_t packed = vld1q_u8(blk + sizeof(float));
                const int8x16_t w0 = vaddq_s8(vreinterpretq_s8_u8(vandq_u8(packed, low_mask)), bias);
                const int8x16_t w1 = vaddq_s8(vreinterpretq_s8_u8(vshrq_n_u8(packed, 4)), bias);
                int16x8_t p0 = vmull_s8(vget_low_s8(w0), vget_low_s8(x0));
                int16x8_t p1 = vmull_s8(vget_high_s8(w0), vget_high_s8(x0));
                int16x8_t p2 = vmull_s8(vget_low_s8(w1), vget_low_s8(x1));
                int16x8_t p3 = vmull_s8(vget_high_s8(w1), vget_high_s8(x1));
                int32x4_t s32 = vdupq_n_s32(0);
                s32 = vpadalq_s16(s32, p0);
                s32 = vpadalq_s16(s32, p1);
                s32 = vpadalq_s16(s32, p2);
                s32 = vpadalq_s16(s32, p3);
                return static_cast<float>(vaddvq_s32(s32)) * (sw * sx);
            };

            acc0 += block_vmull(r0 + off);
            acc1 += block_vmull(r1 + off);
            acc2 += block_vmull(r2 + off);
            acc3 += block_vmull(r3 + off);
        }

        y_out[r + 0] = acc0;
        y_out[r + 1] = acc1;
        y_out[r + 2] = acc2;
        y_out[r + 3] = acc3;
    }
#else
    for (; r + 4 <= row_end; r += 4) {
        y_out[r + 0] = dot_q4_0_q8(w_base + static_cast<size_t>(r + 0) * row_stride, x_blocks, cols);
        y_out[r + 1] = dot_q4_0_q8(w_base + static_cast<size_t>(r + 1) * row_stride, x_blocks, cols);
        y_out[r + 2] = dot_q4_0_q8(w_base + static_cast<size_t>(r + 2) * row_stride, x_blocks, cols);
        y_out[r + 3] = dot_q4_0_q8(w_base + static_cast<size_t>(r + 3) * row_stride, x_blocks, cols);
    }
#endif
    for (; r < row_end; ++r) {
        y_out[r] = dot_q4_0_q8(w_base + static_cast<size_t>(r) * row_stride, x_blocks, cols);
    }
}

// -----------------------------------------------------------------------------
// Kernel 2D: Single-Stream Interleaved Q4_0_4x + FP16 Scale AArch64 Micro-Kernel
// 72 bytes per 4x32 block -> 1 pointer, 1x ldr d3, 2x ldp q, fcvtl, 8x sdot, 3x addp.
// -----------------------------------------------------------------------------
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
inline void q4_0_4x_fp16_asm(
    const uint8_t* wp,
    const Q8Block* xp,
    float* yp,
    int num_blocks) {
    if (num_blocks <= 0) {
        yp[0] = yp[1] = yp[2] = yp[3] = 0.0f;
        return;
    }
    int64_t cnt = num_blocks;
    asm volatile(
        "movi   v30.16b, #0x0f          \n"
        "movi   v31.16b, #0xf8          \n"
        "movi   v29.4s,  #0             \n"
        "1:                             \n"
        "prfm   pldl1strm, [%[wp], #576]\n"
        "ldr    d3, [%[wp]], #8         \n"
        "ldp    q4, q5, [%[wp]], #32    \n"
        "ldp    q6, q7, [%[wp]], #32    \n"
        "ld1r   {v0.4s}, [%[xp]]        \n"
        "ldur   q1, [%[xp], #4]         \n"
        "ldur   q2, [%[xp], #20]        \n"
        "add    %[xp], %[xp], #64       \n"
        "fcvtl  v3.4s, v3.4h            \n"
        "fmul   v3.4s, v3.4s, v0.4s     \n"
        "movi   v16.4s, #0              \n"
        "movi   v17.4s, #0              \n"
        "movi   v18.4s, #0              \n"
        "movi   v19.4s, #0              \n"
        "and    v20.16b, v4.16b, v30.16b\n"
        "ushr   v21.16b, v4.16b, #4     \n"
        "and    v22.16b, v5.16b, v30.16b\n"
        "ushr   v23.16b, v5.16b, #4     \n"
        "add    v20.16b, v20.16b, v31.16b\n"
        "add    v21.16b, v21.16b, v31.16b\n"
        "add    v22.16b, v22.16b, v31.16b\n"
        "add    v23.16b, v23.16b, v31.16b\n"
        "sdot   v16.4s, v20.16b, v1.16b \n"
        "sdot   v16.4s, v21.16b, v2.16b \n"
        "sdot   v17.4s, v22.16b, v1.16b \n"
        "sdot   v17.4s, v23.16b, v2.16b \n"
        "and    v20.16b, v6.16b, v30.16b\n"
        "ushr   v21.16b, v6.16b, #4     \n"
        "and    v22.16b, v7.16b, v30.16b\n"
        "ushr   v23.16b, v7.16b, #4     \n"
        "add    v20.16b, v20.16b, v31.16b\n"
        "add    v21.16b, v21.16b, v31.16b\n"
        "add    v22.16b, v22.16b, v31.16b\n"
        "add    v23.16b, v23.16b, v31.16b\n"
        "sdot   v18.4s, v20.16b, v1.16b \n"
        "sdot   v18.4s, v21.16b, v2.16b \n"
        "sdot   v19.4s, v22.16b, v1.16b \n"
        "sdot   v19.4s, v23.16b, v2.16b \n"
        "addp   v16.4s, v16.4s, v17.4s  \n"
        "addp   v18.4s, v18.4s, v19.4s  \n"
        "addp   v16.4s, v16.4s, v18.4s  \n"
        "scvtf  v16.4s, v16.4s          \n"
        "fmla   v29.4s, v16.4s, v3.4s   \n"
        "subs   %[cnt], %[cnt], #1      \n"
        "b.ne   1b                      \n"
        "str    q29, [%[yp]]            \n"
        : [wp] "+r"(wp), [xp] "+r"(xp), [cnt] "+r"(cnt)
        : [yp] "r"(yp)
        : "cc", "memory",
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
          "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
          "v29", "v30", "v31");
}

// Dual-Stream Fused Gate + Up 4-row group ASM kernel: loads x[32] ONCE per block and streams wg + wu concurrently.
inline void q4_0_4x_gate_up_fp16_asm(
    const uint8_t* wg,
    const uint8_t* wu,
    const Q8Block* xp,
    float* yg,
    float* yu,
    int num_blocks) {
    if (num_blocks <= 0) {
        yg[0] = yg[1] = yg[2] = yg[3] = 0.0f;
        yu[0] = yu[1] = yu[2] = yu[3] = 0.0f;
        return;
    }
    int64_t cnt = num_blocks;
    asm volatile(
        "movi   v30.16b, #0x0f          \n"
        "movi   v31.16b, #0xf8          \n"
        "movi   v28.4s,  #0             \n"
        "movi   v29.4s,  #0             \n"
        "1:                             \n"
        "prfm   pldl1strm, [%[wg], #576]\n"
        "prfm   pldl1strm, [%[wu], #576]\n"
        "ld1r   {v0.4s}, [%[xp]]        \n"
        "ldur   q1, [%[xp], #4]         \n"
        "ldur   q2, [%[xp], #20]        \n"
        "add    %[xp], %[xp], #64       \n"
        // Stream 1: Gate 4 rows
        "ldr    d3, [%[wg]], #8         \n"
        "ldp    q4, q5, [%[wg]], #32    \n"
        "ldp    q6, q7, [%[wg]], #32    \n"
        "fcvtl  v3.4s, v3.4h            \n"
        "fmul   v3.4s, v3.4s, v0.4s     \n"
        "movi   v16.4s, #0              \n"
        "movi   v17.4s, #0              \n"
        "movi   v18.4s, #0              \n"
        "movi   v19.4s, #0              \n"
        "and    v20.16b, v4.16b, v30.16b\n"
        "ushr   v21.16b, v4.16b, #4     \n"
        "and    v22.16b, v5.16b, v30.16b\n"
        "ushr   v23.16b, v5.16b, #4     \n"
        "add    v20.16b, v20.16b, v31.16b\n"
        "add    v21.16b, v21.16b, v31.16b\n"
        "add    v22.16b, v22.16b, v31.16b\n"
        "add    v23.16b, v23.16b, v31.16b\n"
        "sdot   v16.4s, v20.16b, v1.16b \n"
        "sdot   v16.4s, v21.16b, v2.16b \n"
        "sdot   v17.4s, v22.16b, v1.16b \n"
        "sdot   v17.4s, v23.16b, v2.16b \n"
        "and    v20.16b, v6.16b, v30.16b\n"
        "ushr   v21.16b, v6.16b, #4     \n"
        "and    v22.16b, v7.16b, v30.16b\n"
        "ushr   v23.16b, v7.16b, #4     \n"
        "add    v20.16b, v20.16b, v31.16b\n"
        "add    v21.16b, v21.16b, v31.16b\n"
        "add    v22.16b, v22.16b, v31.16b\n"
        "add    v23.16b, v23.16b, v31.16b\n"
        "sdot   v18.4s, v20.16b, v1.16b \n"
        "sdot   v18.4s, v21.16b, v2.16b \n"
        "sdot   v19.4s, v22.16b, v1.16b \n"
        "sdot   v19.4s, v23.16b, v2.16b \n"
        "addp   v16.4s, v16.4s, v17.4s  \n"
        "addp   v18.4s, v18.4s, v19.4s  \n"
        "addp   v16.4s, v16.4s, v18.4s  \n"
        "scvtf  v16.4s, v16.4s          \n"
        "fmla   v28.4s, v16.4s, v3.4s   \n"
        // Stream 2: Up 4 rows (reusing x in v0..v2)
        "ldr    d3, [%[wu]], #8         \n"
        "ldp    q4, q5, [%[wu]], #32    \n"
        "ldp    q6, q7, [%[wu]], #32    \n"
        "fcvtl  v3.4s, v3.4h            \n"
        "fmul   v3.4s, v3.4s, v0.4s     \n"
        "movi   v16.4s, #0              \n"
        "movi   v17.4s, #0              \n"
        "movi   v18.4s, #0              \n"
        "movi   v19.4s, #0              \n"
        "and    v20.16b, v4.16b, v30.16b\n"
        "ushr   v21.16b, v4.16b, #4     \n"
        "and    v22.16b, v5.16b, v30.16b\n"
        "ushr   v23.16b, v5.16b, #4     \n"
        "add    v20.16b, v20.16b, v31.16b\n"
        "add    v21.16b, v21.16b, v31.16b\n"
        "add    v22.16b, v22.16b, v31.16b\n"
        "add    v23.16b, v23.16b, v31.16b\n"
        "sdot   v16.4s, v20.16b, v1.16b \n"
        "sdot   v16.4s, v21.16b, v2.16b \n"
        "sdot   v17.4s, v22.16b, v1.16b \n"
        "sdot   v17.4s, v23.16b, v2.16b \n"
        "and    v20.16b, v6.16b, v30.16b\n"
        "ushr   v21.16b, v6.16b, #4     \n"
        "and    v22.16b, v7.16b, v30.16b\n"
        "ushr   v23.16b, v7.16b, #4     \n"
        "add    v20.16b, v20.16b, v31.16b\n"
        "add    v21.16b, v21.16b, v31.16b\n"
        "add    v22.16b, v22.16b, v31.16b\n"
        "add    v23.16b, v23.16b, v31.16b\n"
        "sdot   v18.4s, v20.16b, v1.16b \n"
        "sdot   v18.4s, v21.16b, v2.16b \n"
        "sdot   v19.4s, v22.16b, v1.16b \n"
        "sdot   v19.4s, v23.16b, v2.16b \n"
        "addp   v16.4s, v16.4s, v17.4s  \n"
        "addp   v18.4s, v18.4s, v19.4s  \n"
        "addp   v16.4s, v16.4s, v18.4s  \n"
        "scvtf  v16.4s, v16.4s          \n"
        "fmla   v29.4s, v16.4s, v3.4s   \n"
        "subs   %[cnt], %[cnt], #1      \n"
        "b.ne   1b                      \n"
        "str    q28, [%[yg]]            \n"
        "str    q29, [%[yu]]            \n"
        : [wg] "+r"(wg), [wu] "+r"(wu), [xp] "+r"(xp), [cnt] "+r"(cnt)
        : [yg] "r"(yg), [yu] "r"(yu)
        : "cc", "memory",
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
          "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
          "v28", "v29", "v30", "v31");
}

// Block-32 Activation-Sparse Q4_0_4x_FP16 ASM kernel: jumps directly across selected active Q8Block indices.
inline void q4_0_4x_fp16_sparse_blocks_asm(
    const uint8_t* wp_base,
    const Q8Block* x_base,
    const uint16_t* active_idx,
    int n_act,
    float* yp) {
    if (n_act <= 0) {
        yp[0] = yp[1] = yp[2] = yp[3] = 0.0f;
        return;
    }
    int64_t cnt = n_act;
    const int64_t s72 = static_cast<int64_t>(Q4_4X_BLOCK_BYTES);
    int64_t b = 0;
    int64_t off_w = 0;
    const uint8_t* wp = nullptr;
    const Q8Block* xp = nullptr;
    asm volatile(
        "movi   v30.16b, #0x0f          \n"
        "movi   v31.16b, #0xf8          \n"
        "movi   v29.4s,  #0             \n"
        "1:                             \n"
        "ldrh   %w[b], [%[idx]], #2     \n"
        "mul    %[off_w], %[b], %[s72]  \n"
        "add    %[wp], %[wp_base], %[off_w]\n"
        "add    %[xp], %[x_base], %[b], lsl #6\n"
        "ldr    d3, [%[wp]], #8         \n"
        "ldp    q4, q5, [%[wp]], #32    \n"
        "ldp    q6, q7, [%[wp]], #32    \n"
        "ld1r   {v0.4s}, [%[xp]]        \n"
        "ldur   q1, [%[xp], #4]         \n"
        "ldur   q2, [%[xp], #20]        \n"
        "fcvtl  v3.4s, v3.4h            \n"
        "fmul   v3.4s, v3.4s, v0.4s     \n"
        "movi   v16.4s, #0              \n"
        "movi   v17.4s, #0              \n"
        "movi   v18.4s, #0              \n"
        "movi   v19.4s, #0              \n"
        "and    v20.16b, v4.16b, v30.16b\n"
        "ushr   v21.16b, v4.16b, #4     \n"
        "and    v22.16b, v5.16b, v30.16b\n"
        "ushr   v23.16b, v5.16b, #4     \n"
        "add    v20.16b, v20.16b, v31.16b\n"
        "add    v21.16b, v21.16b, v31.16b\n"
        "add    v22.16b, v22.16b, v31.16b\n"
        "add    v23.16b, v23.16b, v31.16b\n"
        "sdot   v16.4s, v20.16b, v1.16b \n"
        "sdot   v16.4s, v21.16b, v2.16b \n"
        "sdot   v17.4s, v22.16b, v1.16b \n"
        "sdot   v17.4s, v23.16b, v2.16b \n"
        "and    v20.16b, v6.16b, v30.16b\n"
        "ushr   v21.16b, v6.16b, #4     \n"
        "and    v22.16b, v7.16b, v30.16b\n"
        "ushr   v23.16b, v7.16b, #4     \n"
        "add    v20.16b, v20.16b, v31.16b\n"
        "add    v21.16b, v21.16b, v31.16b\n"
        "add    v22.16b, v22.16b, v31.16b\n"
        "add    v23.16b, v23.16b, v31.16b\n"
        "sdot   v18.4s, v20.16b, v1.16b \n"
        "sdot   v18.4s, v21.16b, v2.16b \n"
        "sdot   v19.4s, v22.16b, v1.16b \n"
        "sdot   v19.4s, v23.16b, v2.16b \n"
        "addp   v16.4s, v16.4s, v17.4s  \n"
        "addp   v18.4s, v18.4s, v19.4s  \n"
        "addp   v16.4s, v16.4s, v18.4s  \n"
        "scvtf  v16.4s, v16.4s          \n"
        "fmla   v29.4s, v16.4s, v3.4s   \n"
        "subs   %[cnt], %[cnt], #1      \n"
        "b.ne   1b                      \n"
        "str    q29, [%[yp]]            \n"
        : [idx] "+r"(active_idx), [cnt] "+r"(cnt),
          [b] "=&r"(b), [off_w] "=&r"(off_w), [wp] "=&r"(wp), [xp] "=&r"(xp)
        : [wp_base] "r"(wp_base), [x_base] "r"(x_base), [s72] "r"(s72), [yp] "r"(yp)
        : "cc", "memory",
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
          "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
          "v29", "v30", "v31");
}

#define QTENSOR_Q4_4X_UNPACK_AND_TOK0 \
    "1:\n" \
    "prfm   pldl1strm, [%[wp], #576]\n" \
    "ldr    d3, [%[wp]], #8\n" \
    "ldp    q4, q5, [%[wp]], #32\n" \
    "ldp    q6, q7, [%[wp]], #32\n" \
    "fcvtl  v3.4s, v3.4h\n" \
    "ushr   v20.16b, v4.16b, #4\n" \
    "ushr   v21.16b, v5.16b, #4\n" \
    "ushr   v22.16b, v6.16b, #4\n" \
    "ushr   v23.16b, v7.16b, #4\n" \
    "add    v20.16b, v20.16b, v31.16b\n" \
    "add    v21.16b, v21.16b, v31.16b\n" \
    "add    v22.16b, v22.16b, v31.16b\n" \
    "add    v23.16b, v23.16b, v31.16b\n" \
    "and    v4.16b, v4.16b, v30.16b\n" \
    "and    v5.16b, v5.16b, v30.16b\n" \
    "and    v6.16b, v6.16b, v30.16b\n" \
    "and    v7.16b, v7.16b, v30.16b\n" \
    "add    v4.16b, v4.16b, v31.16b\n" \
    "add    v5.16b, v5.16b, v31.16b\n" \
    "add    v6.16b, v6.16b, v31.16b\n" \
    "add    v7.16b, v7.16b, v31.16b\n"

#define QTENSOR_Q4_4X_DOT_TOK(PTR_REG, ACC_VREG) \
    "ld1r   {v0.4s}, [" PTR_REG "]\n" \
    "ldur   q1, [" PTR_REG ", #4]\n" \
    "ldur   q2, [" PTR_REG ", #20]\n" \
    "fmul   v0.4s, v3.4s, v0.4s\n" \
    "movi   v16.4s, #0\n" \
    "movi   v17.4s, #0\n" \
    "movi   v18.4s, #0\n" \
    "movi   v19.4s, #0\n" \
    "sdot   v16.4s, v4.16b, v1.16b\n" \
    "sdot   v16.4s, v20.16b, v2.16b\n" \
    "sdot   v17.4s, v5.16b, v1.16b\n" \
    "sdot   v17.4s, v21.16b, v2.16b\n" \
    "sdot   v18.4s, v6.16b, v1.16b\n" \
    "sdot   v18.4s, v22.16b, v2.16b\n" \
    "sdot   v19.4s, v7.16b, v1.16b\n" \
    "sdot   v19.4s, v23.16b, v2.16b\n" \
    "addp   v16.4s, v16.4s, v17.4s\n" \
    "addp   v18.4s, v18.4s, v19.4s\n" \
    "addp   v16.4s, v16.4s, v18.4s\n" \
    "scvtf  v16.4s, v16.4s\n" \
    "fmla   " ACC_VREG ".4s, v16.4s, v0.4s\n"

inline void q4_0_4x_fp16_b2_asm(
    const uint8_t* wp, const Q8Block* x_base, float* yb,
    int num_blocks, int64_t x_stride_bytes, int64_t y_stride_bytes) {
    if (num_blocks <= 0) {
        std::memset(yb, 0, 16);
        std::memset(reinterpret_cast<uint8_t*>(yb) + y_stride_bytes, 0, 16);
        return;
    }
    const uint8_t* xp = reinterpret_cast<const uint8_t*>(x_base);
    int64_t cnt = num_blocks;
    const uint8_t* xt = nullptr;
    asm volatile(
        "movi   v30.16b, #0x0f\n"
        "movi   v31.16b, #0xf8\n"
        "movi   v29.4s, #0\n"
        "movi   v28.4s, #0\n"
        QTENSOR_Q4_4X_UNPACK_AND_TOK0
        QTENSOR_Q4_4X_DOT_TOK("%[xp]", "v29")
        "add    %[xt], %[xp], %[xs]\n"
        QTENSOR_Q4_4X_DOT_TOK("%[xt]", "v28")
        "add    %[xp], %[xp], #64\n"
        "subs   %[cnt], %[cnt], #1\n"
        "b.ne   1b\n"
        "str    q29, [%[yb]]\n"
        "add    %[yb], %[yb], %[ys]\n"
        "str    q28, [%[yb]]\n"
        : [wp] "+r"(wp), [xp] "+r"(xp), [yb] "+r"(yb), [cnt] "+r"(cnt), [xt] "=&r"(xt)
        : [xs] "r"(x_stride_bytes), [ys] "r"(y_stride_bytes)
        : "cc", "memory",
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
          "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
          "v28", "v29", "v30", "v31");
}

inline void q4_0_4x_fp16_b3_asm(
    const uint8_t* wp, const Q8Block* x_base, float* yb,
    int num_blocks, int64_t x_stride_bytes, int64_t y_stride_bytes) {
    if (num_blocks <= 0) {
        for (int t = 0; t < 3; ++t) std::memset(reinterpret_cast<uint8_t*>(yb) + t * y_stride_bytes, 0, 16);
        return;
    }
    const uint8_t* xp = reinterpret_cast<const uint8_t*>(x_base);
    int64_t cnt = num_blocks;
    const uint8_t* xt = nullptr;
    asm volatile(
        "movi   v30.16b, #0x0f\n"
        "movi   v31.16b, #0xf8\n"
        "movi   v29.4s, #0\n"
        "movi   v28.4s, #0\n"
        "movi   v27.4s, #0\n"
        QTENSOR_Q4_4X_UNPACK_AND_TOK0
        QTENSOR_Q4_4X_DOT_TOK("%[xp]", "v29")
        "add    %[xt], %[xp], %[xs]\n"
        QTENSOR_Q4_4X_DOT_TOK("%[xt]", "v28")
        "add    %[xt], %[xt], %[xs]\n"
        QTENSOR_Q4_4X_DOT_TOK("%[xt]", "v27")
        "add    %[xp], %[xp], #64\n"
        "subs   %[cnt], %[cnt], #1\n"
        "b.ne   1b\n"
        "str    q29, [%[yb]]\n"
        "add    %[yb], %[yb], %[ys]\n"
        "str    q28, [%[yb]]\n"
        "add    %[yb], %[yb], %[ys]\n"
        "str    q27, [%[yb]]\n"
        : [wp] "+r"(wp), [xp] "+r"(xp), [yb] "+r"(yb), [cnt] "+r"(cnt), [xt] "=&r"(xt)
        : [xs] "r"(x_stride_bytes), [ys] "r"(y_stride_bytes)
        : "cc", "memory",
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
          "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
          "v27", "v28", "v29", "v30", "v31");
}

inline void q4_0_4x_fp16_b4_asm(
    const uint8_t* wp, const Q8Block* x_base, float* yb,
    int num_blocks, int64_t x_stride_bytes, int64_t y_stride_bytes) {
    if (num_blocks <= 0) {
        for (int t = 0; t < 4; ++t) std::memset(reinterpret_cast<uint8_t*>(yb) + t * y_stride_bytes, 0, 16);
        return;
    }
    const uint8_t* xp = reinterpret_cast<const uint8_t*>(x_base);
    int64_t cnt = num_blocks;
    const uint8_t* xt = nullptr;
    asm volatile(
        "movi   v30.16b, #0x0f\n"
        "movi   v31.16b, #0xf8\n"
        "movi   v29.4s, #0\n"
        "movi   v28.4s, #0\n"
        "movi   v27.4s, #0\n"
        "movi   v26.4s, #0\n"
        QTENSOR_Q4_4X_UNPACK_AND_TOK0
        QTENSOR_Q4_4X_DOT_TOK("%[xp]", "v29")
        "add    %[xt], %[xp], %[xs]\n"
        QTENSOR_Q4_4X_DOT_TOK("%[xt]", "v28")
        "add    %[xt], %[xt], %[xs]\n"
        QTENSOR_Q4_4X_DOT_TOK("%[xt]", "v27")
        "add    %[xt], %[xt], %[xs]\n"
        QTENSOR_Q4_4X_DOT_TOK("%[xt]", "v26")
        "add    %[xp], %[xp], #64\n"
        "subs   %[cnt], %[cnt], #1\n"
        "b.ne   1b\n"
        "str    q29, [%[yb]]\n"
        "add    %[yb], %[yb], %[ys]\n"
        "str    q28, [%[yb]]\n"
        "add    %[yb], %[yb], %[ys]\n"
        "str    q27, [%[yb]]\n"
        "add    %[yb], %[yb], %[ys]\n"
        "str    q26, [%[yb]]\n"
        : [wp] "+r"(wp), [xp] "+r"(xp), [yb] "+r"(yb), [cnt] "+r"(cnt), [xt] "=&r"(xt)
        : [xs] "r"(x_stride_bytes), [ys] "r"(y_stride_bytes)
        : "cc", "memory",
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
          "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
          "v26", "v27", "v28", "v29", "v30", "v31");
}

inline void q4_0_4x_fp16_b5_asm(
    const uint8_t* wp, const Q8Block* x_base, float* yb,
    int num_blocks, int64_t x_stride_bytes, int64_t y_stride_bytes) {
    if (num_blocks <= 0) {
        for (int t = 0; t < 5; ++t) std::memset(reinterpret_cast<uint8_t*>(yb) + t * y_stride_bytes, 0, 16);
        return;
    }
    const uint8_t* xp = reinterpret_cast<const uint8_t*>(x_base);
    int64_t cnt = num_blocks;
    const uint8_t* xt = nullptr;
    asm volatile(
        "movi   v30.16b, #0x0f\n"
        "movi   v31.16b, #0xf8\n"
        "movi   v29.4s, #0\n"
        "movi   v28.4s, #0\n"
        "movi   v27.4s, #0\n"
        "movi   v26.4s, #0\n"
        "movi   v25.4s, #0\n"
        QTENSOR_Q4_4X_UNPACK_AND_TOK0
        QTENSOR_Q4_4X_DOT_TOK("%[xp]", "v29")
        "add    %[xt], %[xp], %[xs]\n"
        QTENSOR_Q4_4X_DOT_TOK("%[xt]", "v28")
        "add    %[xt], %[xt], %[xs]\n"
        QTENSOR_Q4_4X_DOT_TOK("%[xt]", "v27")
        "add    %[xt], %[xt], %[xs]\n"
        QTENSOR_Q4_4X_DOT_TOK("%[xt]", "v26")
        "add    %[xt], %[xt], %[xs]\n"
        QTENSOR_Q4_4X_DOT_TOK("%[xt]", "v25")
        "add    %[xp], %[xp], #64\n"
        "subs   %[cnt], %[cnt], #1\n"
        "b.ne   1b\n"
        "str    q29, [%[yb]]\n"
        "add    %[yb], %[yb], %[ys]\n"
        "str    q28, [%[yb]]\n"
        "add    %[yb], %[yb], %[ys]\n"
        "str    q27, [%[yb]]\n"
        "add    %[yb], %[yb], %[ys]\n"
        "str    q26, [%[yb]]\n"
        "add    %[yb], %[yb], %[ys]\n"
        "str    q25, [%[yb]]\n"
        : [wp] "+r"(wp), [xp] "+r"(xp), [yb] "+r"(yb), [cnt] "+r"(cnt), [xt] "=&r"(xt)
        : [xs] "r"(x_stride_bytes), [ys] "r"(y_stride_bytes)
        : "cc", "memory",
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
          "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
          "v25", "v26", "v27", "v28", "v29", "v30", "v31");
}

#undef QTENSOR_Q4_4X_UNPACK_AND_TOK0
#undef QTENSOR_Q4_4X_DOT_TOK
#endif

#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
// Kernel 2D-I8MM: True ARMv8.6 SMMLA (vmmlaq_s32) Batched Q4_0_4x Micro-Kernels (libqtensor_v86.so).
// Unpacks each 72-byte 4x32 block ONCE, packs 2x8 weight tiles, and executes 64 int8 MACs/instruction!
inline void q4_0_4x_fp16_b2_i8mm(
    const uint8_t* wp,
    const Q8Block* x0,
    const Q8Block* x1,
    float* y0,
    float* y1,
    int num_blocks) {
    if (num_blocks <= 0) {
        std::memset(y0, 0, 16);
        std::memset(y1, 0, 16);
        return;
    }
    const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
    const int8x16_t bias_8 = vdupq_n_s8(-8);
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);

    for (int blk = 0; blk < num_blocks; ++blk) {
        const uint8_t* bp = wp + static_cast<size_t>(blk) * Q4_4X_BLOCK_BYTES;
        if (blk + 4 < num_blocks) {
            __builtin_prefetch(bp + 4 * Q4_4X_BLOCK_BYTES, 0, 0);
        }
        const float32x4_t sw = vcvt_f32_f16(vld1_f16(reinterpret_cast<const float16_t*>(bp)));

        const uint8x16_t r0 = vld1q_u8(bp + 8);
        const uint8x16_t r1 = vld1q_u8(bp + 24);
        const uint8x16_t r2 = vld1q_u8(bp + 40);
        const uint8x16_t r3 = vld1q_u8(bp + 56);

        const int8x16_t w0_lo = vaddq_s8(vreinterpretq_s8_u8(vandq_u8(r0, mask_lo)), bias_8);
        const int8x16_t w0_hi = vaddq_s8(vreinterpretq_s8_u8(vshrq_n_u8(r0, 4)), bias_8);
        const int8x16_t w1_lo = vaddq_s8(vreinterpretq_s8_u8(vandq_u8(r1, mask_lo)), bias_8);
        const int8x16_t w1_hi = vaddq_s8(vreinterpretq_s8_u8(vshrq_n_u8(r1, 4)), bias_8);
        const int8x16_t w2_lo = vaddq_s8(vreinterpretq_s8_u8(vandq_u8(r2, mask_lo)), bias_8);
        const int8x16_t w2_hi = vaddq_s8(vreinterpretq_s8_u8(vshrq_n_u8(r2, 4)), bias_8);
        const int8x16_t w3_lo = vaddq_s8(vreinterpretq_s8_u8(vandq_u8(r3, mask_lo)), bias_8);
        const int8x16_t w3_hi = vaddq_s8(vreinterpretq_s8_u8(vshrq_n_u8(r3, 4)), bias_8);

        const int8x16_t a01_0 = vcombine_s8(vget_low_s8(w0_lo), vget_low_s8(w1_lo));
        const int8x16_t a01_1 = vcombine_s8(vget_high_s8(w0_lo), vget_high_s8(w1_lo));
        const int8x16_t a01_2 = vcombine_s8(vget_low_s8(w0_hi), vget_low_s8(w1_hi));
        const int8x16_t a01_3 = vcombine_s8(vget_high_s8(w0_hi), vget_high_s8(w1_hi));

        const int8x16_t a23_0 = vcombine_s8(vget_low_s8(w2_lo), vget_low_s8(w3_lo));
        const int8x16_t a23_1 = vcombine_s8(vget_high_s8(w2_lo), vget_high_s8(w3_lo));
        const int8x16_t a23_2 = vcombine_s8(vget_low_s8(w2_hi), vget_low_s8(w3_hi));
        const int8x16_t a23_3 = vcombine_s8(vget_high_s8(w2_hi), vget_high_s8(w3_hi));

        const Q8Block& xb0 = x0[blk];
        const Q8Block& xb1 = x1[blk];
        const int8x16_t x0_lo = vld1q_s8(xb0.qs);
        const int8x16_t x0_hi = vld1q_s8(xb0.qs + 16);
        const int8x16_t x1_lo = vld1q_s8(xb1.qs);
        const int8x16_t x1_hi = vld1q_s8(xb1.qs + 16);

        const int8x16_t b0 = vcombine_s8(vget_low_s8(x0_lo), vget_low_s8(x1_lo));
        const int8x16_t b1 = vcombine_s8(vget_high_s8(x0_lo), vget_high_s8(x1_lo));
        const int8x16_t b2 = vcombine_s8(vget_low_s8(x0_hi), vget_low_s8(x1_hi));
        const int8x16_t b3 = vcombine_s8(vget_high_s8(x0_hi), vget_high_s8(x1_hi));

        int32x4_t m01 = vdupq_n_s32(0);
        int32x4_t m23 = vdupq_n_s32(0);
        m01 = vmmlaq_s32(m01, a01_0, b0);
        m23 = vmmlaq_s32(m23, a23_0, b0);
        m01 = vmmlaq_s32(m01, a01_1, b1);
        m23 = vmmlaq_s32(m23, a23_1, b1);
        m01 = vmmlaq_s32(m01, a01_2, b2);
        m23 = vmmlaq_s32(m23, a23_2, b2);
        m01 = vmmlaq_s32(m01, a01_3, b3);
        m23 = vmmlaq_s32(m23, a23_3, b3);

        const int32x4_t dot0 = vuzp1q_s32(m01, m23);
        const int32x4_t dot1 = vuzp2q_s32(m01, m23);
        acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(dot0), vmulq_n_f32(sw, xb0.scale));
        acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(dot1), vmulq_n_f32(sw, xb1.scale));
    }

    vst1q_f32(y0, acc0);
    vst1q_f32(y1, acc1);
}

inline void q4_0_4x_fp16_b4_i8mm(
    const uint8_t* wp,
    const Q8Block* x0,
    const Q8Block* x1,
    const Q8Block* x2,
    const Q8Block* x3,
    float* y0,
    float* y1,
    float* y2,
    float* y3,
    int num_blocks) {
    if (num_blocks <= 0) {
        std::memset(y0, 0, 16);
        std::memset(y1, 0, 16);
        std::memset(y2, 0, 16);
        std::memset(y3, 0, 16);
        return;
    }
    const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
    const int8x16_t bias_8 = vdupq_n_s8(-8);
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    float32x4_t acc2 = vdupq_n_f32(0.0f);
    float32x4_t acc3 = vdupq_n_f32(0.0f);

    for (int blk = 0; blk < num_blocks; ++blk) {
        const uint8_t* bp = wp + static_cast<size_t>(blk) * Q4_4X_BLOCK_BYTES;
        if (blk + 4 < num_blocks) {
            __builtin_prefetch(bp + 4 * Q4_4X_BLOCK_BYTES, 0, 0);
        }
        const float32x4_t sw = vcvt_f32_f16(vld1_f16(reinterpret_cast<const float16_t*>(bp)));

        const uint8x16_t r0 = vld1q_u8(bp + 8);
        const uint8x16_t r1 = vld1q_u8(bp + 24);
        const uint8x16_t r2 = vld1q_u8(bp + 40);
        const uint8x16_t r3 = vld1q_u8(bp + 56);

        const int8x16_t w0_lo = vaddq_s8(vreinterpretq_s8_u8(vandq_u8(r0, mask_lo)), bias_8);
        const int8x16_t w0_hi = vaddq_s8(vreinterpretq_s8_u8(vshrq_n_u8(r0, 4)), bias_8);
        const int8x16_t w1_lo = vaddq_s8(vreinterpretq_s8_u8(vandq_u8(r1, mask_lo)), bias_8);
        const int8x16_t w1_hi = vaddq_s8(vreinterpretq_s8_u8(vshrq_n_u8(r1, 4)), bias_8);
        const int8x16_t w2_lo = vaddq_s8(vreinterpretq_s8_u8(vandq_u8(r2, mask_lo)), bias_8);
        const int8x16_t w2_hi = vaddq_s8(vreinterpretq_s8_u8(vshrq_n_u8(r2, 4)), bias_8);
        const int8x16_t w3_lo = vaddq_s8(vreinterpretq_s8_u8(vandq_u8(r3, mask_lo)), bias_8);
        const int8x16_t w3_hi = vaddq_s8(vreinterpretq_s8_u8(vshrq_n_u8(r3, 4)), bias_8);

        const int8x16_t a01_0 = vcombine_s8(vget_low_s8(w0_lo), vget_low_s8(w1_lo));
        const int8x16_t a01_1 = vcombine_s8(vget_high_s8(w0_lo), vget_high_s8(w1_lo));
        const int8x16_t a01_2 = vcombine_s8(vget_low_s8(w0_hi), vget_low_s8(w1_hi));
        const int8x16_t a01_3 = vcombine_s8(vget_high_s8(w0_hi), vget_high_s8(w1_hi));

        const int8x16_t a23_0 = vcombine_s8(vget_low_s8(w2_lo), vget_low_s8(w3_lo));
        const int8x16_t a23_1 = vcombine_s8(vget_high_s8(w2_lo), vget_high_s8(w3_lo));
        const int8x16_t a23_2 = vcombine_s8(vget_low_s8(w2_hi), vget_low_s8(w3_hi));
        const int8x16_t a23_3 = vcombine_s8(vget_high_s8(w2_hi), vget_high_s8(w3_hi));

        // Token pair (0, 1)
        {
            const Q8Block& xb0 = x0[blk];
            const Q8Block& xb1 = x1[blk];
            const int8x16_t x0_lo = vld1q_s8(xb0.qs);
            const int8x16_t x0_hi = vld1q_s8(xb0.qs + 16);
            const int8x16_t x1_lo = vld1q_s8(xb1.qs);
            const int8x16_t x1_hi = vld1q_s8(xb1.qs + 16);

            const int8x16_t b0 = vcombine_s8(vget_low_s8(x0_lo), vget_low_s8(x1_lo));
            const int8x16_t b1 = vcombine_s8(vget_high_s8(x0_lo), vget_high_s8(x1_lo));
            const int8x16_t b2 = vcombine_s8(vget_low_s8(x0_hi), vget_low_s8(x1_hi));
            const int8x16_t b3 = vcombine_s8(vget_high_s8(x0_hi), vget_high_s8(x1_hi));

            int32x4_t m01 = vdupq_n_s32(0);
            int32x4_t m23 = vdupq_n_s32(0);
            m01 = vmmlaq_s32(m01, a01_0, b0);
            m23 = vmmlaq_s32(m23, a23_0, b0);
            m01 = vmmlaq_s32(m01, a01_1, b1);
            m23 = vmmlaq_s32(m23, a23_1, b1);
            m01 = vmmlaq_s32(m01, a01_2, b2);
            m23 = vmmlaq_s32(m23, a23_2, b2);
            m01 = vmmlaq_s32(m01, a01_3, b3);
            m23 = vmmlaq_s32(m23, a23_3, b3);

            const int32x4_t dot0 = vuzp1q_s32(m01, m23);
            const int32x4_t dot1 = vuzp2q_s32(m01, m23);
            acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(dot0), vmulq_n_f32(sw, xb0.scale));
            acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(dot1), vmulq_n_f32(sw, xb1.scale));
        }

        // Token pair (2, 3)
        {
            const Q8Block& xb2 = x2[blk];
            const Q8Block& xb3 = x3[blk];
            const int8x16_t x2_lo = vld1q_s8(xb2.qs);
            const int8x16_t x2_hi = vld1q_s8(xb2.qs + 16);
            const int8x16_t x3_lo = vld1q_s8(xb3.qs);
            const int8x16_t x3_hi = vld1q_s8(xb3.qs + 16);

            const int8x16_t b0 = vcombine_s8(vget_low_s8(x2_lo), vget_low_s8(x3_lo));
            const int8x16_t b1 = vcombine_s8(vget_high_s8(x2_lo), vget_high_s8(x3_lo));
            const int8x16_t b2 = vcombine_s8(vget_low_s8(x2_hi), vget_low_s8(x3_hi));
            const int8x16_t b3 = vcombine_s8(vget_high_s8(x2_hi), vget_high_s8(x3_hi));

            int32x4_t m01 = vdupq_n_s32(0);
            int32x4_t m23 = vdupq_n_s32(0);
            m01 = vmmlaq_s32(m01, a01_0, b0);
            m23 = vmmlaq_s32(m23, a23_0, b0);
            m01 = vmmlaq_s32(m01, a01_1, b1);
            m23 = vmmlaq_s32(m23, a23_1, b1);
            m01 = vmmlaq_s32(m01, a01_2, b2);
            m23 = vmmlaq_s32(m23, a23_2, b2);
            m01 = vmmlaq_s32(m01, a01_3, b3);
            m23 = vmmlaq_s32(m23, a23_3, b3);

            const int32x4_t dot2 = vuzp1q_s32(m01, m23);
            const int32x4_t dot3 = vuzp2q_s32(m01, m23);
            acc2 = vfmaq_f32(acc2, vcvtq_f32_s32(dot2), vmulq_n_f32(sw, xb2.scale));
            acc3 = vfmaq_f32(acc3, vcvtq_f32_s32(dot3), vmulq_n_f32(sw, xb3.scale));
        }
    }

    vst1q_f32(y0, acc0);
    vst1q_f32(y1, acc1);
    vst1q_f32(y2, acc2);
    vst1q_f32(y3, acc3);
}
#endif

inline void gemv_q4_0_4x_one_group(
    const uint8_t* wp,
    const Q8Block* x_blocks,
    float* yp,
    int num_blocks) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    q4_0_4x_fp16_asm(wp, x_blocks, yp, num_blocks);
#elif defined(__aarch64__)
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint8x16_t mask0f = vdupq_n_u8(0x0F);
    const int8x16_t bias8 = vdupq_n_s8(8);
    for (int b = 0; b < num_blocks; ++b) {
        const float sx = x_blocks[b].scale;
        if (sx == 0.0f) continue;
        const uint8_t* blk = wp + static_cast<size_t>(b) * Q4_4X_BLOCK_BYTES;
        uint16_t hs[4]{};
        std::memcpy(hs, blk, sizeof(hs));
        const int8x16_t x_lo = vld1q_s8(x_blocks[b].qs);
        const int8x16_t x_hi = vld1q_s8(x_blocks[b].qs + 16);
        for (int r = 0; r < 4; ++r) {
            const uint8x16_t packed = vld1q_u8(blk + 8 + r * 16);
            const int8x16_t w_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(packed, mask0f)), bias8);
            const int8x16_t w_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(packed, 4)), bias8);
            int16x8_t p0 = vmull_s8(vget_low_s8(w_lo), vget_low_s8(x_lo));
            p0 = vmlal_high_s8(p0, w_lo, x_lo);
            int16x8_t p1 = vmull_s8(vget_low_s8(w_hi), vget_low_s8(x_hi));
            p1 = vmlal_high_s8(p1, w_hi, x_hi);
            const int32x4_t s32 = vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1));
            acc[r] += static_cast<float>(vaddvq_s32(s32)) * (f16_to_f32(hs[r]) * sx);
        }
    }
    std::memcpy(yp, acc, sizeof(acc));
#else
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = 0; b < num_blocks; ++b) {
        const float sx = x_blocks[b].scale;
        if (sx == 0.0f) continue;
        const uint8_t* blk = wp + static_cast<size_t>(b) * Q4_4X_BLOCK_BYTES;
        uint16_t hs[4]{};
        std::memcpy(hs, blk, sizeof(hs));
        const int8_t* qx = x_blocks[b].qs;
        for (int r = 0; r < 4; ++r) {
            const float sw = f16_to_f32(hs[r]);
            const uint8_t* nibs = blk + 8 + r * 16;
            int32_t idot = 0;
            for (int j = 0; j < 16; ++j) {
                const uint8_t bv = nibs[j];
                const int q0 = static_cast<int>(bv & 0x0F) - 8;
                const int q1 = static_cast<int>(bv >> 4) - 8;
                idot += q0 * static_cast<int>(qx[j]) + q1 * static_cast<int>(qx[j + 16]);
            }
            acc[r] += static_cast<float>(idot) * (sw * sx);
        }
    }
    std::memcpy(yp, acc, sizeof(acc));
#endif
}



inline void gemv_q4_0_4x_q8(
    const uint8_t* packed_4x,
    const Q8Block* x_blocks,
    float* y_out,
    int cols,
    int group_start,
    int group_end) {
    const int num_blocks = (cols + QK - 1) / QK;
    const size_t group_stride = static_cast<size_t>(num_blocks) * Q4_4X_BLOCK_BYTES;

    for (int g = group_start; g < group_end; ++g) {
        gemv_q4_0_4x_one_group(
            packed_4x + static_cast<size_t>(g) * group_stride,
            x_blocks,
            y_out + static_cast<size_t>(g) * 4,
            num_blocks);
    }
}

// Writes [group_start, group_end) outputs into zero-based L1 stack tiles g_tile[(g-group_start)*4], u_tile[(g-group_start)*4].
inline void gemv_q4_0_4x_gate_up_tile_q8(
    const uint8_t* w_gate,
    const uint8_t* w_up,
    const Q8Block* x_blocks,
    float* g_tile,
    float* u_tile,
    int cols,
    int group_start,
    int group_end) {
    const int num_blocks = (cols + QK - 1) / QK;
    const size_t group_stride = static_cast<size_t>(num_blocks) * Q4_4X_BLOCK_BYTES;
    for (int g = group_start; g < group_end; ++g) {
        const size_t off = static_cast<size_t>(g) * group_stride;
        float* yg = g_tile + static_cast<size_t>(g - group_start) * 4;
        float* yu = u_tile + static_cast<size_t>(g - group_start) * 4;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
        q4_0_4x_gate_up_fp16_asm(w_gate + off, w_up + off, x_blocks, yg, yu, num_blocks);
#else
        gemv_q4_0_4x_one_group(w_gate + off, x_blocks, yg, num_blocks);
        gemv_q4_0_4x_one_group(w_up + off, x_blocks, yu, num_blocks);
#endif
    }
}

inline void gemv_q4_0_4x_q8_sparse_blocks(
    const uint8_t* packed_4x,
    const Q8Block* x_blocks,
    const uint16_t* active_idx,
    int n_act,
    float* y_out,
    int cols,
    int group_start,
    int group_end) {
    const int num_blocks = (cols + QK - 1) / QK;
    const size_t group_stride = static_cast<size_t>(num_blocks) * Q4_4X_BLOCK_BYTES;
    for (int g = group_start; g < group_end; ++g) {
        const uint8_t* wp_base = packed_4x + static_cast<size_t>(g) * group_stride;
        float* yp = y_out + static_cast<size_t>(g) * 4;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
        q4_0_4x_fp16_sparse_blocks_asm(wp_base, x_blocks, active_idx, n_act, yp);
#else
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int bi = 0; bi < n_act; ++bi) {
            const int b = static_cast<int>(active_idx[bi]);
            const float sx = x_blocks[b].scale;
            if (sx == 0.0f) continue;
            const uint8_t* blk = wp_base + static_cast<size_t>(b) * Q4_4X_BLOCK_BYTES;
            uint16_t hs[4]{};
            std::memcpy(hs, blk, sizeof(hs));
            const int8_t* qx = x_blocks[b].qs;
            for (int r = 0; r < 4; ++r) {
                const float sw = f16_to_f32(hs[r]);
                const uint8_t* nibs = blk + 8 + r * 16;
                int32_t idot = 0;
                for (int j = 0; j < 16; ++j) {
                    const uint8_t bv = nibs[j];
                    const int q0 = static_cast<int>(bv & 0x0F) - 8;
                    const int q1 = static_cast<int>(bv >> 4) - 8;
                    idot += q0 * static_cast<int>(qx[j]) + q1 * static_cast<int>(qx[j + 16]);
                }
                acc[r] += static_cast<float>(idot) * (sw * sx);
            }
        }
        std::memcpy(yp, acc, sizeof(acc));
#endif
    }
}

// Batched Q4_0_4x_FP16 x Q8_0 GEMM (B <= 8 tokens per single LPDDR4X weight stream!).
// Reads each 72-byte weight super-block ONCE, unpacks 4 weight rows into NEON registers,
// and executes 8x SDOT against all B L1-resident input tokens before advancing wp.
inline void gemm_q4_0_4x_q8_batch(
    const uint8_t* packed_4x,
    const Q8Block* x_batch,  // [batch * num_blocks]
    float* y_batch,          // [batch * out_dim]
    int cols,
    int out_dim,
    int batch,
    int group_start,
    int group_end) {
    if (batch <= 0) return;
    if (batch == 1) {
        gemv_q4_0_4x_q8(packed_4x, x_batch, y_batch, cols, group_start, group_end);
        return;
    }

    const int num_blocks = (cols + QK - 1) / QK;
    const size_t group_stride = static_cast<size_t>(num_blocks) * Q4_4X_BLOCK_BYTES;

#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    for (int b0 = 0; b0 < batch; b0 += 4) {
        const int bn = std::min(4, batch - b0);
        const Q8Block* xb0 = x_batch + static_cast<size_t>(b0) * num_blocks;
        float* yb0 = y_batch + static_cast<size_t>(b0) * out_dim;
        if (bn == 1) {
            gemv_q4_0_4x_q8(packed_4x, xb0, yb0, cols, group_start, group_end);
        } else if (bn == 2) {
            const Q8Block* xb1 = xb0 + num_blocks;
            float* yb1 = yb0 + out_dim;
            for (int g = group_start; g < group_end; ++g) {
                q4_0_4x_fp16_b2_i8mm(
                    packed_4x + static_cast<size_t>(g) * group_stride,
                    xb0, xb1, yb0 + static_cast<size_t>(g) * 4, yb1 + static_cast<size_t>(g) * 4, num_blocks);
            }
        } else if (bn == 3) {
            const Q8Block* xb1 = xb0 + num_blocks;
            const Q8Block* xb2 = xb1 + num_blocks;
            float* yb1 = yb0 + out_dim;
            float* yb2 = yb1 + out_dim;
            for (int g = group_start; g < group_end; ++g) {
                q4_0_4x_fp16_b2_i8mm(
                    packed_4x + static_cast<size_t>(g) * group_stride,
                    xb0, xb1, yb0 + static_cast<size_t>(g) * 4, yb1 + static_cast<size_t>(g) * 4, num_blocks);
            }
            gemv_q4_0_4x_q8(packed_4x, xb2, yb2, cols, group_start, group_end);
        } else {
            const Q8Block* xb1 = xb0 + num_blocks;
            const Q8Block* xb2 = xb1 + num_blocks;
            const Q8Block* xb3 = xb2 + num_blocks;
            float* yb1 = yb0 + out_dim;
            float* yb2 = yb1 + out_dim;
            float* yb3 = yb2 + out_dim;
            for (int g = group_start; g < group_end; ++g) {
                q4_0_4x_fp16_b4_i8mm(
                    packed_4x + static_cast<size_t>(g) * group_stride,
                    xb0, xb1, xb2, xb3,
                    yb0 + static_cast<size_t>(g) * 4, yb1 + static_cast<size_t>(g) * 4,
                    yb2 + static_cast<size_t>(g) * 4, yb3 + static_cast<size_t>(g) * 4, num_blocks);
            }
        }
    }
#elif defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    const int64_t x_stride_bytes = static_cast<int64_t>(num_blocks) * static_cast<int64_t>(sizeof(Q8Block));
    const int64_t y_stride_bytes = static_cast<int64_t>(out_dim) * static_cast<int64_t>(sizeof(float));
    for (int b0 = 0; b0 < batch; b0 += 5) {
        const int bn = std::min(5, batch - b0);
        const Q8Block* xb_base = x_batch + static_cast<size_t>(b0) * num_blocks;
        float* yb_base = y_batch + static_cast<size_t>(b0) * out_dim;
        if (bn == 1) {
            gemv_q4_0_4x_q8(packed_4x, xb_base, yb_base, cols, group_start, group_end);
        } else if (bn == 2) {
            for (int g = group_start; g < group_end; ++g) {
                q4_0_4x_fp16_b2_asm(packed_4x + static_cast<size_t>(g) * group_stride, xb_base,
                                    yb_base + static_cast<size_t>(g) * 4, num_blocks, x_stride_bytes, y_stride_bytes);
            }
        } else if (bn == 3) {
            for (int g = group_start; g < group_end; ++g) {
                q4_0_4x_fp16_b3_asm(packed_4x + static_cast<size_t>(g) * group_stride, xb_base,
                                    yb_base + static_cast<size_t>(g) * 4, num_blocks, x_stride_bytes, y_stride_bytes);
            }
        } else if (bn == 4) {
            for (int g = group_start; g < group_end; ++g) {
                q4_0_4x_fp16_b4_asm(packed_4x + static_cast<size_t>(g) * group_stride, xb_base,
                                    yb_base + static_cast<size_t>(g) * 4, num_blocks, x_stride_bytes, y_stride_bytes);
            }
        } else {
            for (int g = group_start; g < group_end; ++g) {
                q4_0_4x_fp16_b5_asm(packed_4x + static_cast<size_t>(g) * group_stride, xb_base,
                                    yb_base + static_cast<size_t>(g) * 4, num_blocks, x_stride_bytes, y_stride_bytes);
            }
        }
    }
#else
    // Tile along batch in chunks of up to 8 tokens to keep all accumulators in NEON registers
    for (int b0 = 0; b0 < batch; b0 += 8) {
        const int bn = std::min(8, batch - b0);
        const Q8Block* xb_base = x_batch + static_cast<size_t>(b0) * num_blocks;
        float* yb_base = y_batch + static_cast<size_t>(b0) * out_dim;

        for (int g = group_start; g < group_end; ++g) {
            const uint8_t* wp = packed_4x + static_cast<size_t>(g) * group_stride;
            float acc[8][4] = {};
            for (int blk = 0; blk < num_blocks; ++blk) {
                const uint8_t* bp = wp + static_cast<size_t>(blk) * Q4_4X_BLOCK_BYTES;
                uint16_t hs[4]{};
                std::memcpy(hs, bp, sizeof(hs));
                float sw[4] = {f16_to_f32(hs[0]), f16_to_f32(hs[1]), f16_to_f32(hs[2]), f16_to_f32(hs[3])};
                int8_t wq[4][32];
                for (int r = 0; r < 4; ++r) {
                    const uint8_t* nibs = bp + 8 + r * 16;
                    for (int j = 0; j < 16; ++j) {
                        wq[r][j] = static_cast<int8_t>(static_cast<int>(nibs[j] & 0x0F) - 8);
                        wq[r][j + 16] = static_cast<int8_t>(static_cast<int>(nibs[j] >> 4) - 8);
                    }
                }
                for (int t = 0; t < bn; ++t) {
                    const Q8Block& xb = xb_base[static_cast<size_t>(t) * num_blocks + blk];
                    if (xb.scale == 0.0f) continue;
                    for (int r = 0; r < 4; ++r) {
                        int32_t idot = 0;
                        for (int j = 0; j < 32; ++j) {
                            idot += static_cast<int32_t>(wq[r][j]) * static_cast<int32_t>(xb.qs[j]);
                        }
                        acc[t][r] += static_cast<float>(idot) * (sw[r] * xb.scale);
                    }
                }
            }
            for (int t = 0; t < bn; ++t) {
                std::memcpy(yb_base + static_cast<size_t>(t) * out_dim + static_cast<size_t>(g) * 4, acc[t], 16);
            }
        }
    }
#endif
}



// -----------------------------------------------------------------------------
// Kernel 2D-Q8: Single-Stream Interleaved Q8_0_4x + FP16 Scale AArch64 Kernel
// 136 bytes per 4x32 super-block (8B FP16 scales + 4x32B int8 weights = 8.50 bpw).
// Zero nibble unpack shifts; feeds 8x SDOT directly from L1/LPDDR4X.
// -----------------------------------------------------------------------------
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
#define QTENSOR_Q8_4X_LOAD \
    "1:\n" \
    "prfm   pldl1strm, [%[wp], #544]\n" \
    "ldr    d3, [%[wp]], #8\n" \
    "ldp    q4, q5, [%[wp]], #32\n" \
    "ldp    q6, q7, [%[wp]], #32\n" \
    "ldp    q20, q21, [%[wp]], #32\n" \
    "ldp    q22, q23, [%[wp]], #32\n" \
    "fcvtl  v3.4s, v3.4h\n"

#define QTENSOR_Q8_4X_DOT_TOK(PTR_REG, ACC_VREG) \
    "ld1r   {v0.4s}, [" PTR_REG "]\n" \
    "ldur   q1, [" PTR_REG ", #4]\n" \
    "ldur   q2, [" PTR_REG ", #20]\n" \
    "fmul   v0.4s, v3.4s, v0.4s\n" \
    "movi   v16.4s, #0\n" \
    "movi   v17.4s, #0\n" \
    "movi   v18.4s, #0\n" \
    "movi   v19.4s, #0\n" \
    "sdot   v16.4s, v4.16b, v1.16b\n" \
    "sdot   v16.4s, v5.16b, v2.16b\n" \
    "sdot   v17.4s, v6.16b, v1.16b\n" \
    "sdot   v17.4s, v7.16b, v2.16b\n" \
    "sdot   v18.4s, v20.16b, v1.16b\n" \
    "sdot   v18.4s, v21.16b, v2.16b\n" \
    "sdot   v19.4s, v22.16b, v1.16b\n" \
    "sdot   v19.4s, v23.16b, v2.16b\n" \
    "addp   v16.4s, v16.4s, v17.4s\n" \
    "addp   v18.4s, v18.4s, v19.4s\n" \
    "addp   v16.4s, v16.4s, v18.4s\n" \
    "scvtf  v16.4s, v16.4s\n" \
    "fmla   " ACC_VREG ".4s, v16.4s, v0.4s\n"

inline void q8_0_4x_fp16_asm(
    const uint8_t* wp,
    const Q8Block* xp,
    float* yp,
    int num_blocks) {
    if (num_blocks <= 0) {
        yp[0] = yp[1] = yp[2] = yp[3] = 0.0f;
        return;
    }
    int64_t cnt = num_blocks;
    asm volatile(
        "movi   v29.4s, #0\n"
        QTENSOR_Q8_4X_LOAD
        QTENSOR_Q8_4X_DOT_TOK("%[xp]", "v29")
        "add    %[xp], %[xp], #64\n"
        "subs   %[cnt], %[cnt], #1\n"
        "b.ne   1b\n"
        "str    q29, [%[yp]]\n"
        : [wp] "+r"(wp), [xp] "+r"(xp), [cnt] "+r"(cnt)
        : [yp] "r"(yp)
        : "cc", "memory",
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
          "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
          "v29");
}

inline void q8_0_4x_fp16_b2_asm(
    const uint8_t* wp, const Q8Block* x_base, float* yb,
    int num_blocks, int64_t x_stride_bytes, int64_t y_stride_bytes) {
    if (num_blocks <= 0) {
        std::memset(yb, 0, 16);
        std::memset(reinterpret_cast<uint8_t*>(yb) + y_stride_bytes, 0, 16);
        return;
    }
    const uint8_t* xp = reinterpret_cast<const uint8_t*>(x_base);
    int64_t cnt = num_blocks;
    const uint8_t* xt = nullptr;
    asm volatile(
        "movi   v29.4s, #0\n"
        "movi   v28.4s, #0\n"
        QTENSOR_Q8_4X_LOAD
        QTENSOR_Q8_4X_DOT_TOK("%[xp]", "v29")
        "add    %[xt], %[xp], %[xs]\n"
        QTENSOR_Q8_4X_DOT_TOK("%[xt]", "v28")
        "add    %[xp], %[xp], #64\n"
        "subs   %[cnt], %[cnt], #1\n"
        "b.ne   1b\n"
        "str    q29, [%[yb]]\n"
        "add    %[yb], %[yb], %[ys]\n"
        "str    q28, [%[yb]]\n"
        : [wp] "+r"(wp), [xp] "+r"(xp), [yb] "+r"(yb), [cnt] "+r"(cnt), [xt] "=&r"(xt)
        : [xs] "r"(x_stride_bytes), [ys] "r"(y_stride_bytes)
        : "cc", "memory",
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
          "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
          "v28", "v29");
}

inline void q8_0_4x_fp16_b3_asm(
    const uint8_t* wp, const Q8Block* x_base, float* yb,
    int num_blocks, int64_t x_stride_bytes, int64_t y_stride_bytes) {
    if (num_blocks <= 0) {
        for (int t = 0; t < 3; ++t) std::memset(reinterpret_cast<uint8_t*>(yb) + t * y_stride_bytes, 0, 16);
        return;
    }
    const uint8_t* xp = reinterpret_cast<const uint8_t*>(x_base);
    int64_t cnt = num_blocks;
    const uint8_t* xt = nullptr;
    asm volatile(
        "movi   v29.4s, #0\n"
        "movi   v28.4s, #0\n"
        "movi   v27.4s, #0\n"
        QTENSOR_Q8_4X_LOAD
        QTENSOR_Q8_4X_DOT_TOK("%[xp]", "v29")
        "add    %[xt], %[xp], %[xs]\n"
        QTENSOR_Q8_4X_DOT_TOK("%[xt]", "v28")
        "add    %[xt], %[xt], %[xs]\n"
        QTENSOR_Q8_4X_DOT_TOK("%[xt]", "v27")
        "add    %[xp], %[xp], #64\n"
        "subs   %[cnt], %[cnt], #1\n"
        "b.ne   1b\n"
        "str    q29, [%[yb]]\n"
        "add    %[yb], %[yb], %[ys]\n"
        "str    q28, [%[yb]]\n"
        "add    %[yb], %[yb], %[ys]\n"
        "str    q27, [%[yb]]\n"
        : [wp] "+r"(wp), [xp] "+r"(xp), [yb] "+r"(yb), [cnt] "+r"(cnt), [xt] "=&r"(xt)
        : [xs] "r"(x_stride_bytes), [ys] "r"(y_stride_bytes)
        : "cc", "memory",
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
          "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
          "v27", "v28", "v29");
}

inline void q8_0_4x_fp16_b4_asm(
    const uint8_t* wp, const Q8Block* x_base, float* yb,
    int num_blocks, int64_t x_stride_bytes, int64_t y_stride_bytes) {
    if (num_blocks <= 0) {
        for (int t = 0; t < 4; ++t) std::memset(reinterpret_cast<uint8_t*>(yb) + t * y_stride_bytes, 0, 16);
        return;
    }
    const uint8_t* xp = reinterpret_cast<const uint8_t*>(x_base);
    int64_t cnt = num_blocks;
    const uint8_t* xt = nullptr;
    asm volatile(
        "movi   v29.4s, #0\n"
        "movi   v28.4s, #0\n"
        "movi   v27.4s, #0\n"
        "movi   v26.4s, #0\n"
        QTENSOR_Q8_4X_LOAD
        QTENSOR_Q8_4X_DOT_TOK("%[xp]", "v29")
        "add    %[xt], %[xp], %[xs]\n"
        QTENSOR_Q8_4X_DOT_TOK("%[xt]", "v28")
        "add    %[xt], %[xt], %[xs]\n"
        QTENSOR_Q8_4X_DOT_TOK("%[xt]", "v27")
        "add    %[xt], %[xt], %[xs]\n"
        QTENSOR_Q8_4X_DOT_TOK("%[xt]", "v26")
        "add    %[xp], %[xp], #64\n"
        "subs   %[cnt], %[cnt], #1\n"
        "b.ne   1b\n"
        "str    q29, [%[yb]]\n"
        "add    %[yb], %[yb], %[ys]\n"
        "str    q28, [%[yb]]\n"
        "add    %[yb], %[yb], %[ys]\n"
        "str    q27, [%[yb]]\n"
        "add    %[yb], %[yb], %[ys]\n"
        "str    q26, [%[yb]]\n"
        : [wp] "+r"(wp), [xp] "+r"(xp), [yb] "+r"(yb), [cnt] "+r"(cnt), [xt] "=&r"(xt)
        : [xs] "r"(x_stride_bytes), [ys] "r"(y_stride_bytes)
        : "cc", "memory",
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
          "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
          "v26", "v27", "v28", "v29");
}

inline void q8_0_4x_fp16_b5_asm(
    const uint8_t* wp, const Q8Block* x_base, float* yb,
    int num_blocks, int64_t x_stride_bytes, int64_t y_stride_bytes) {
    if (num_blocks <= 0) {
        for (int t = 0; t < 5; ++t) std::memset(reinterpret_cast<uint8_t*>(yb) + t * y_stride_bytes, 0, 16);
        return;
    }
    const uint8_t* xp = reinterpret_cast<const uint8_t*>(x_base);
    int64_t cnt = num_blocks;
    const uint8_t* xt = nullptr;
    asm volatile(
        "movi   v29.4s, #0\n"
        "movi   v28.4s, #0\n"
        "movi   v27.4s, #0\n"
        "movi   v26.4s, #0\n"
        "movi   v25.4s, #0\n"
        QTENSOR_Q8_4X_LOAD
        QTENSOR_Q8_4X_DOT_TOK("%[xp]", "v29")
        "add    %[xt], %[xp], %[xs]\n"
        QTENSOR_Q8_4X_DOT_TOK("%[xt]", "v28")
        "add    %[xt], %[xt], %[xs]\n"
        QTENSOR_Q8_4X_DOT_TOK("%[xt]", "v27")
        "add    %[xt], %[xt], %[xs]\n"
        QTENSOR_Q8_4X_DOT_TOK("%[xt]", "v26")
        "add    %[xt], %[xt], %[xs]\n"
        QTENSOR_Q8_4X_DOT_TOK("%[xt]", "v25")
        "add    %[xp], %[xp], #64\n"
        "subs   %[cnt], %[cnt], #1\n"
        "b.ne   1b\n"
        "str    q29, [%[yb]]\n"
        "add    %[yb], %[yb], %[ys]\n"
        "str    q28, [%[yb]]\n"
        "add    %[yb], %[yb], %[ys]\n"
        "str    q27, [%[yb]]\n"
        "add    %[yb], %[yb], %[ys]\n"
        "str    q26, [%[yb]]\n"
        "add    %[yb], %[yb], %[ys]\n"
        "str    q25, [%[yb]]\n"
        : [wp] "+r"(wp), [xp] "+r"(xp), [yb] "+r"(yb), [cnt] "+r"(cnt), [xt] "=&r"(xt)
        : [xs] "r"(x_stride_bytes), [ys] "r"(y_stride_bytes)
        : "cc", "memory",
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
          "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
          "v25", "v26", "v27", "v28", "v29");
}

// Block-32 Activation-Sparse Q8_0_4x_FP16 ASM kernel: jumps directly across selected active Q8Block indices.
inline void q8_0_4x_fp16_sparse_blocks_asm(
    const uint8_t* wp_base,
    const Q8Block* x_base,
    const uint16_t* active_idx,
    int n_act,
    float* yp) {
    if (n_act <= 0) {
        yp[0] = yp[1] = yp[2] = yp[3] = 0.0f;
        return;
    }
    int64_t cnt = n_act;
    const int64_t s136 = static_cast<int64_t>(Q8_4X_BLOCK_BYTES);
    int64_t b = 0;
    int64_t off_w = 0;
    const uint8_t* wp = nullptr;
    const uint8_t* xp = nullptr;
    asm volatile(
        "movi   v29.4s, #0\n"
        "1:\n"
        "ldrh   %w[b], [%[idx]], #2\n"
        "mul    %[off_w], %[b], %[s136]\n"
        "add    %[wp], %[wp_base], %[off_w]\n"
        "add    %[xp], %[x_base], %[b], lsl #6\n"
        "ldr    d3, [%[wp]], #8\n"
        "ldp    q4, q5, [%[wp]], #32\n"
        "ldp    q6, q7, [%[wp]], #32\n"
        "ldp    q20, q21, [%[wp]], #32\n"
        "ldp    q22, q23, [%[wp]], #32\n"
        "fcvtl  v3.4s, v3.4h\n"
        QTENSOR_Q8_4X_DOT_TOK("%[xp]", "v29")
        "subs   %[cnt], %[cnt], #1\n"
        "b.ne   1b\n"
        "str    q29, [%[yp]]\n"
        : [idx] "+r"(active_idx), [cnt] "+r"(cnt),
          [b] "=&r"(b), [off_w] "=&r"(off_w), [wp] "=&r"(wp), [xp] "=&r"(xp)
        : [wp_base] "r"(wp_base), [x_base] "r"(x_base), [s136] "r"(s136), [yp] "r"(yp)
        : "cc", "memory",
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
          "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
          "v29");
}

#undef QTENSOR_Q8_4X_LOAD
#undef QTENSOR_Q8_4X_DOT_TOK
#endif

inline void gemv_q8_0_4x_q8(
    const uint8_t* packed_4x,
    const Q8Block* x_blocks,
    float* y_out,
    int cols,
    int group_start,
    int group_end) {
    const int num_blocks = (cols + QK - 1) / QK;
    const size_t group_stride = static_cast<size_t>(num_blocks) * Q8_4X_BLOCK_BYTES;

    for (int g = group_start; g < group_end; ++g) {
        const uint8_t* wp = packed_4x + static_cast<size_t>(g) * group_stride;
        float* yp = y_out + static_cast<size_t>(g) * 4;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
        q8_0_4x_fp16_asm(wp, x_blocks, yp, num_blocks);
#elif defined(__aarch64__)
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int b = 0; b < num_blocks; ++b) {
            const float sx = x_blocks[b].scale;
            if (sx == 0.0f) continue;
            const uint8_t* blk = wp + static_cast<size_t>(b) * Q8_4X_BLOCK_BYTES;
            uint16_t hs[4]{};
            std::memcpy(hs, blk, sizeof(hs));
            const int8x16_t x_lo = vld1q_s8(x_blocks[b].qs);
            const int8x16_t x_hi = vld1q_s8(x_blocks[b].qs + 16);
            for (int r = 0; r < 4; ++r) {
                const int8_t* wq = reinterpret_cast<const int8_t*>(blk + 8 + r * 32);
                const int8x16_t w_lo = vld1q_s8(wq);
                const int8x16_t w_hi = vld1q_s8(wq + 16);
                int16x8_t p0 = vmull_s8(vget_low_s8(w_lo), vget_low_s8(x_lo));
                p0 = vmlal_high_s8(p0, w_lo, x_lo);
                int16x8_t p1 = vmull_s8(vget_low_s8(w_hi), vget_low_s8(x_hi));
                p1 = vmlal_high_s8(p1, w_hi, x_hi);
                const int32x4_t s32 = vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1));
                acc[r] += static_cast<float>(vaddvq_s32(s32)) * (f16_to_f32(hs[r]) * sx);
            }
        }
        std::memcpy(yp, acc, sizeof(acc));
#else
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int b = 0; b < num_blocks; ++b) {
            const float sx = x_blocks[b].scale;
            if (sx == 0.0f) continue;
            const uint8_t* blk = wp + static_cast<size_t>(b) * Q8_4X_BLOCK_BYTES;
            uint16_t hs[4]{};
            std::memcpy(hs, blk, sizeof(hs));
            const int8_t* qx = x_blocks[b].qs;
            for (int r = 0; r < 4; ++r) {
                const int8_t* wq = reinterpret_cast<const int8_t*>(blk + 8 + r * 32);
                int32_t idot = 0;
                for (int j = 0; j < 32; ++j) {
                    idot += static_cast<int32_t>(wq[j]) * static_cast<int32_t>(qx[j]);
                }
                acc[r] += static_cast<float>(idot) * (f16_to_f32(hs[r]) * sx);
            }
        }
        std::memcpy(yp, acc, sizeof(acc));
#endif
    }
}

inline void gemv_q8_0_4x_q8_sparse_blocks(
    const uint8_t* packed_4x,
    const Q8Block* x_blocks,
    const uint16_t* active_idx,
    int n_act,
    float* y_out,
    int cols,
    int group_start,
    int group_end) {
    const int num_blocks = (cols + QK - 1) / QK;
    const size_t group_stride = static_cast<size_t>(num_blocks) * Q8_4X_BLOCK_BYTES;
    for (int g = group_start; g < group_end; ++g) {
        const uint8_t* wp_base = packed_4x + static_cast<size_t>(g) * group_stride;
        float* yp = y_out + static_cast<size_t>(g) * 4;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
        q8_0_4x_fp16_sparse_blocks_asm(wp_base, x_blocks, active_idx, n_act, yp);
#else
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int bi = 0; bi < n_act; ++bi) {
            const int b = static_cast<int>(active_idx[bi]);
            const float sx = x_blocks[b].scale;
            if (sx == 0.0f) continue;
            const uint8_t* blk = wp_base + static_cast<size_t>(b) * Q8_4X_BLOCK_BYTES;
            uint16_t hs[4]{};
            std::memcpy(hs, blk, sizeof(hs));
            const int8_t* qx = x_blocks[b].qs;
            for (int r = 0; r < 4; ++r) {
                const int8_t* wq = reinterpret_cast<const int8_t*>(blk + 8 + r * 32);
                int32_t idot = 0;
                for (int j = 0; j < 32; ++j) {
                    idot += static_cast<int32_t>(wq[j]) * static_cast<int32_t>(qx[j]);
                }
                acc[r] += static_cast<float>(idot) * (f16_to_f32(hs[r]) * sx);
            }
        }
        std::memcpy(yp, acc, sizeof(acc));
#endif
    }
}

inline void gemm_q8_0_4x_q8_batch(
    const uint8_t* packed_4x,
    const Q8Block* x_batch,
    float* y_batch,
    int cols,
    int out_dim,
    int batch,
    int group_start,
    int group_end) {
    if (batch <= 0) return;
    if (batch == 1) {
        gemv_q8_0_4x_q8(packed_4x, x_batch, y_batch, cols, group_start, group_end);
        return;
    }

    const int num_blocks = (cols + QK - 1) / QK;
    const size_t group_stride = static_cast<size_t>(num_blocks) * Q8_4X_BLOCK_BYTES;

#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    const int64_t x_stride_bytes = static_cast<int64_t>(num_blocks) * static_cast<int64_t>(sizeof(Q8Block));
    const int64_t y_stride_bytes = static_cast<int64_t>(out_dim) * static_cast<int64_t>(sizeof(float));
    // Keep weight group L1-resident across the entire token batch to minimize DRAM bandwidth.
    for (int g = group_start; g < group_end; ++g) {
        const uint8_t* wp = packed_4x + static_cast<size_t>(g) * group_stride;
        for (int b0 = 0; b0 < batch; b0 += 5) {
            const int bn = std::min(5, batch - b0);
            const Q8Block* xb_base = x_batch + static_cast<size_t>(b0) * num_blocks;
            float* yb_base = y_batch + static_cast<size_t>(b0) * out_dim + static_cast<size_t>(g) * 4;
            if (bn == 5) {
                q8_0_4x_fp16_b5_asm(wp, xb_base, yb_base, num_blocks, x_stride_bytes, y_stride_bytes);
            } else if (bn == 4) {
                q8_0_4x_fp16_b4_asm(wp, xb_base, yb_base, num_blocks, x_stride_bytes, y_stride_bytes);
            } else if (bn == 3) {
                q8_0_4x_fp16_b3_asm(wp, xb_base, yb_base, num_blocks, x_stride_bytes, y_stride_bytes);
            } else if (bn == 2) {
                q8_0_4x_fp16_b2_asm(wp, xb_base, yb_base, num_blocks, x_stride_bytes, y_stride_bytes);
            } else {
                gemv_q8_0_4x_q8(packed_4x, xb_base, y_batch + static_cast<size_t>(b0) * out_dim, cols, g, g + 1);
            }
        }
    }
#else
    for (int b0 = 0; b0 < batch; b0 += 8) {
        const int bn = std::min(8, batch - b0);
        const Q8Block* xb_base = x_batch + static_cast<size_t>(b0) * num_blocks;
        float* yb_base = y_batch + static_cast<size_t>(b0) * out_dim;

        for (int g = group_start; g < group_end; ++g) {
            const uint8_t* wp = packed_4x + static_cast<size_t>(g) * group_stride;
            float acc[8][4] = {};
            for (int blk = 0; blk < num_blocks; ++blk) {
                const uint8_t* bp = wp + static_cast<size_t>(blk) * Q8_4X_BLOCK_BYTES;
                uint16_t hs[4]{};
                std::memcpy(hs, bp, sizeof(hs));
                const float sw[4] = {f16_to_f32(hs[0]), f16_to_f32(hs[1]), f16_to_f32(hs[2]), f16_to_f32(hs[3])};
                const int8_t* wq[4] = {
                    reinterpret_cast<const int8_t*>(bp + 8 + 0 * 32),
                    reinterpret_cast<const int8_t*>(bp + 8 + 1 * 32),
                    reinterpret_cast<const int8_t*>(bp + 8 + 2 * 32),
                    reinterpret_cast<const int8_t*>(bp + 8 + 3 * 32)
                };
                for (int t = 0; t < bn; ++t) {
                    const Q8Block& xb = xb_base[static_cast<size_t>(t) * num_blocks + blk];
                    if (xb.scale == 0.0f) continue;
                    for (int r = 0; r < 4; ++r) {
                        int32_t idot = 0;
                        for (int j = 0; j < 32; ++j) {
                            idot += static_cast<int32_t>(wq[r][j]) * static_cast<int32_t>(xb.qs[j]);
                        }
                        acc[t][r] += static_cast<float>(idot) * (sw[r] * xb.scale);
                    }
                }
            }
            for (int t = 0; t < bn; ++t) {
                std::memcpy(yb_base + static_cast<size_t>(t) * out_dim + static_cast<size_t>(g) * 4, acc[t], 16);
            }
        }
    }
#endif
}



// -----------------------------------------------------------------------------
// Kernel 2D2: ARM64 NEON + SDOT Q4_K_4x_FP16 Asymmetric GEMV & Batched GEMM (qtype=5)
// -----------------------------------------------------------------------------
inline void gemv_q4_k_4x_q8(
    const uint8_t* packed_4x,
    const Q8Block* x_blocks,
    float* y_out,
    int cols,
    int group_start,
    int group_end) {
    const int num_blocks = (cols + QK - 1) / QK;
    const size_t group_stride = static_cast<size_t>(num_blocks) * Q4_K_4X_BLOCK_BYTES;

    for (int g = group_start; g < group_end; ++g) {
        const uint8_t* wp = packed_4x + static_cast<size_t>(g) * group_stride;
        float* yp = y_out + static_cast<size_t>(g) * 4;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#if defined(__aarch64__)
        const uint8x16_t mask0f = vdupq_n_u8(0x0F);
#endif
        for (int b = 0; b < num_blocks; ++b) {
            const float sx = x_blocks[b].scale;
            if (sx == 0.0f) continue;
            const uint8_t* blk = wp + static_cast<size_t>(b) * Q4_K_4X_BLOCK_BYTES;
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
            float d_arr[4]{}, m_arr[4]{};
            vst1q_f32(d_arr, vcvt_f32_f16(vld1_f16(reinterpret_cast<const __fp16*>(blk + 0))));
            vst1q_f32(m_arr, vcvt_f32_f16(vld1_f16(reinterpret_cast<const __fp16*>(blk + 8))));
#else
            uint16_t hd[4]{}, hm[4]{};
            std::memcpy(hd, blk + 0, sizeof(hd));
            std::memcpy(hm, blk + 8, sizeof(hm));
#endif
            const int8_t* qx = x_blocks[b].qs;
#if defined(__aarch64__)
            const int8x16_t qx0 = vld1q_s8(qx);
            const int8x16_t qx1 = vld1q_s8(qx + 16);
            const int32_t sum_qx = static_cast<int32_t>(vaddlvq_s8(qx0)) + static_cast<int32_t>(vaddlvq_s8(qx1));
            const float sum_x_f = static_cast<float>(sum_qx) * sx;
            for (int r = 0; r < 4; ++r) {
                const uint8x16_t bv = vld1q_u8(blk + 16 + static_cast<size_t>(r) * 16);
                const int8x16_t wlo = vreinterpretq_s8_u8(vandq_u8(bv, mask0f));
                const int8x16_t whi = vreinterpretq_s8_u8(vshrq_n_u8(bv, 4));
#if defined(__ARM_FEATURE_DOTPROD)
                int32x4_t vd = vdotq_s32(vdupq_n_s32(0), wlo, qx0);
                vd = vdotq_s32(vd, whi, qx1);
                const int32_t idot = vaddvq_s32(vd);
#else
                int32x4_t vd = vpaddlq_s16(vmull_s8(vget_low_s8(wlo), vget_low_s8(qx0)));
                vd = vpadalq_s16(vd, vmull_s8(vget_high_s8(wlo), vget_high_s8(qx0)));
                vd = vpadalq_s16(vd, vmull_s8(vget_low_s8(whi), vget_low_s8(qx1)));
                vd = vpadalq_s16(vd, vmull_s8(vget_high_s8(whi), vget_high_s8(qx1)));
                const int32_t idot = vaddvq_s32(vd);
#endif
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
                acc[r] += static_cast<float>(idot) * (d_arr[r] * sx) + m_arr[r] * sum_x_f;
#else
                acc[r] += static_cast<float>(idot) * (f16_to_f32(hd[r]) * sx) + f16_to_f32(hm[r]) * sum_x_f;
#endif
            }
#else
            int32_t sum_qx = 0;
            for (int j = 0; j < QK; ++j) sum_qx += static_cast<int32_t>(qx[j]);
            const float sum_x_f = static_cast<float>(sum_qx) * sx;
            for (int r = 0; r < 4; ++r) {
                const uint8_t* nibs = blk + 16 + r * 16;
                int32_t idot = 0;
                for (int j = 0; j < 16; ++j) {
                    const uint8_t bv = nibs[j];
                    idot += static_cast<int32_t>(bv & 0x0F) * static_cast<int32_t>(qx[j]);
                    idot += static_cast<int32_t>(bv >> 4) * static_cast<int32_t>(qx[j + 16]);
                }
                acc[r] += static_cast<float>(idot) * (f16_to_f32(hd[r]) * sx) + f16_to_f32(hm[r]) * sum_x_f;
            }
#endif
        }
        std::memcpy(yp, acc, sizeof(acc));
    }
}

inline void gemm_q4_k_4x_q8_batch(
    const uint8_t* packed_4x,
    const Q8Block* x_batch,
    float* y_batch,
    int cols,
    int out_dim,
    int batch,
    int group_start,
    int group_end) {
    if (batch <= 0) return;
    if (batch == 1) {
        gemv_q4_k_4x_q8(packed_4x, x_batch, y_batch, cols, group_start, group_end);
        return;
    }
    const int num_blocks = (cols + QK - 1) / QK;
    const size_t group_stride = static_cast<size_t>(num_blocks) * Q4_K_4X_BLOCK_BYTES;
#if defined(__aarch64__)
    const uint8x16_t mask0f = vdupq_n_u8(0x0F);
    for (int b0 = 0; b0 < batch; b0 += 4) {
        const int bn = std::min(4, batch - b0);
        const Q8Block* xb_base = x_batch + static_cast<size_t>(b0) * num_blocks;
        float* yb_base = y_batch + static_cast<size_t>(b0) * out_dim;
        for (int g = group_start; g < group_end; ++g) {
            const uint8_t* wp = packed_4x + static_cast<size_t>(g) * group_stride;
            float acc[4][4] = {};
            for (int blk = 0; blk < num_blocks; ++blk) {
                const uint8_t* bp = wp + static_cast<size_t>(blk) * Q4_K_4X_BLOCK_BYTES;
                uint16_t hd[4]{}, hm[4]{};
                std::memcpy(hd, bp + 0, sizeof(hd));
                std::memcpy(hm, bp + 8, sizeof(hm));
                const float dw[4] = {f16_to_f32(hd[0]), f16_to_f32(hd[1]), f16_to_f32(hd[2]), f16_to_f32(hd[3])};
                const float mw[4] = {f16_to_f32(hm[0]), f16_to_f32(hm[1]), f16_to_f32(hm[2]), f16_to_f32(hm[3])};

                int8x16_t wlo[4], whi[4];
                for (int r = 0; r < 4; ++r) {
                    const uint8x16_t bv = vld1q_u8(bp + 16 + static_cast<size_t>(r) * 16);
                    wlo[r] = vreinterpretq_s8_u8(vandq_u8(bv, mask0f));
                    whi[r] = vreinterpretq_s8_u8(vshrq_n_u8(bv, 4));
                }

                for (int t = 0; t < bn; ++t) {
                    const Q8Block& xb = xb_base[static_cast<size_t>(t) * num_blocks + blk];
                    const float sx = xb.scale;
                    if (sx == 0.0f) continue;
                    const int8x16_t qx0 = vld1q_s8(xb.qs);
                    const int8x16_t qx1 = vld1q_s8(xb.qs + 16);
                    const float sum_x_f =
                        static_cast<float>(static_cast<int32_t>(vaddlvq_s8(qx0)) + static_cast<int32_t>(vaddlvq_s8(qx1))) * sx;
                    for (int r = 0; r < 4; ++r) {
#if defined(__ARM_FEATURE_DOTPROD)
                        int32x4_t vd = vdotq_s32(vdupq_n_s32(0), wlo[r], qx0);
                        vd = vdotq_s32(vd, whi[r], qx1);
                        const int32_t idot = vaddvq_s32(vd);
#else
                        int32x4_t vd = vpaddlq_s16(vmull_s8(vget_low_s8(wlo[r]), vget_low_s8(qx0)));
                        vd = vpadalq_s16(vd, vmull_s8(vget_high_s8(wlo[r]), vget_high_s8(qx0)));
                        vd = vpadalq_s16(vd, vmull_s8(vget_low_s8(whi[r]), vget_low_s8(qx1)));
                        vd = vpadalq_s16(vd, vmull_s8(vget_high_s8(whi[r]), vget_high_s8(qx1)));
                        const int32_t idot = vaddvq_s32(vd);
#endif
                        acc[t][r] += static_cast<float>(idot) * (dw[r] * sx) + mw[r] * sum_x_f;
                    }
                }
            }
            for (int t = 0; t < bn; ++t) {
                std::memcpy(yb_base + static_cast<size_t>(t) * out_dim + static_cast<size_t>(g) * 4, acc[t], 16);
            }
        }
    }
#else
    for (int t = 0; t < batch; ++t) {
        gemv_q4_k_4x_q8(
            packed_4x,
            x_batch + static_cast<size_t>(t) * num_blocks,
            y_batch + static_cast<size_t>(t) * out_dim,
            cols,
            group_start,
            group_end);
    }
    (void)group_stride;
#endif
}



// -----------------------------------------------------------------------------
// Kernel 2D-Raw: Native Zero-Repack GGML_Q4_K 4-Row GEMV & Batch GEMM Kernel
// Operates directly on standard 144-byte GGML Q4_K superblocks (256 weights)
// with zero dequantization or repack at load time and zero precision loss.
// -----------------------------------------------------------------------------
inline void gemv_ggml_q4_k_raw_4row_q8(
    const uint8_t* raw_q4k,
    const Q8Block* x_blocks,
    float* y_out,
    int cols,
    int group_start,
    int group_end) {
    const int nb = cols / 256;
    const size_t row_stride = static_cast<size_t>(nb) * 144ULL;
#if defined(__aarch64__)
    const uint8x16_t mask0f = vdupq_n_u8(0x0F);
#endif
    for (int g = group_start; g < group_end; ++g) {
        const uint8_t* r0_base = raw_q4k + static_cast<size_t>(g * 4) * row_stride;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int b = 0; b < nb; ++b) {
            const Q8Block* xb = x_blocks + static_cast<size_t>(b) * 8;
            float sx[8], sum_x[8];
#if defined(__aarch64__)
            int8x16_t qx0[8], qx1[8];
            for (int k = 0; k < 8; ++k) {
                sx[k] = xb[k].scale;
                sum_x[k] = xb[k].sum_x;
                qx0[k] = vld1q_s8(xb[k].qs);
                qx1[k] = vld1q_s8(xb[k].qs + 16);
            }
            const float32x4_t vsx03 = vld1q_f32(sx + 0);
            const float32x4_t vsx47 = vld1q_f32(sx + 4);
            const float32x4_t vsum03 = vld1q_f32(sum_x + 0);
            const float32x4_t vsum47 = vld1q_f32(sum_x + 4);
#else
            for (int k = 0; k < 8; ++k) {
                sx[k] = xb[k].scale;
                sum_x[k] = xb[k].sum_x;
            }
#endif
            const size_t blk_off = static_cast<size_t>(b) * 144ULL;
            for (int r = 0; r < 4; ++r) {
                const uint8_t* blk = r0_base + static_cast<size_t>(r) * row_stride + blk_off;
#if defined(__aarch64__)
                if (b + 2 < nb) {
                    __builtin_prefetch(blk + 288, 0, 0);
                }
#endif
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
                __fp16 hd_val, hm_val;
                std::memcpy(&hd_val, blk + 0, sizeof(__fp16));
                std::memcpy(&hm_val, blk + 2, sizeof(__fp16));
                const float d = static_cast<float>(hd_val);
                const float dmin = static_cast<float>(hm_val);
#else
                uint16_t hd_raw = 0, hm_raw = 0;
                std::memcpy(&hd_raw, blk + 0, 2);
                std::memcpy(&hm_raw, blk + 2, 2);
                const float d = f16_to_f32(hd_raw);
                const float dmin = f16_to_f32(hm_raw);
#endif
                const uint8_t* scales = blk + 4;
                uint8_t sc[8], m[8];
                for (int is = 0; is < 4; ++is) {
                    sc[is] = scales[is] & 63;
                    m[is]  = scales[is + 4] & 63;
                }
                for (int is = 4; is < 8; ++is) {
                    sc[is] = static_cast<uint8_t>((scales[is + 4] & 0x0F) | ((scales[is - 4] >> 6) << 4));
                    m[is]  = static_cast<uint8_t>((scales[is + 4] >> 4)   | ((scales[is] >> 6) << 4));
                }

#if defined(__aarch64__)
                int32x4_t vd[8];
                for (int j = 0; j < 4; ++j) {
                    const int k0 = j * 2;
                    const int k1 = k0 + 1;
                    const uint8_t* qp = blk + 16 + static_cast<size_t>(j) * 32;
                    const uint8x16_t bv0 = vld1q_u8(qp);
                    const uint8x16_t bv1 = vld1q_u8(qp + 16);
                    const int8x16_t lo0 = vreinterpretq_s8_u8(vandq_u8(bv0, mask0f));
                    const int8x16_t lo1 = vreinterpretq_s8_u8(vandq_u8(bv1, mask0f));
                    const int8x16_t hi0 = vreinterpretq_s8_u8(vshrq_n_u8(bv0, 4));
                    const int8x16_t hi1 = vreinterpretq_s8_u8(vshrq_n_u8(bv1, 4));
#if defined(__ARM_FEATURE_DOTPROD)
                    int32x4_t v0 = vdotq_s32(vdupq_n_s32(0), lo0, qx0[k0]);
                    v0 = vdotq_s32(v0, lo1, qx1[k0]);
                    int32x4_t v1 = vdotq_s32(vdupq_n_s32(0), hi0, qx0[k1]);
                    v1 = vdotq_s32(v1, hi1, qx1[k1]);
#else
                    int32x4_t v0 = vpaddlq_s16(vmull_s8(vget_low_s8(lo0), vget_low_s8(qx0[k0])));
                    v0 = vpadalq_s16(v0, vmull_s8(vget_high_s8(lo0), vget_high_s8(qx0[k0])));
                    v0 = vpadalq_s16(v0, vmull_s8(vget_low_s8(lo1), vget_low_s8(qx1[k0])));
                    v0 = vpadalq_s16(v0, vmull_s8(vget_high_s8(lo1), vget_high_s8(qx1[k0])));
                    int32x4_t v1 = vpaddlq_s16(vmull_s8(vget_low_s8(hi0), vget_low_s8(qx0[k1])));
                    v1 = vpadalq_s16(v1, vmull_s8(vget_high_s8(hi0), vget_high_s8(qx0[k1])));
                    v1 = vpadalq_s16(v1, vmull_s8(vget_low_s8(hi1), vget_low_s8(qx1[k1])));
                    v1 = vpadalq_s16(v1, vmull_s8(vget_high_s8(hi1), vget_high_s8(qx1[k1])));
#endif
                    vd[k0] = v0;
                    vd[k1] = v1;
                }
                // Vector pairwise reduction (replaces 8x scalar vaddvq_s32 per row with 6x vpaddq_s32)
                const int32x4_t p01 = vpaddq_s32(vd[0], vd[1]);
                const int32x4_t p23 = vpaddq_s32(vd[2], vd[3]);
                const int32x4_t dot03 = vpaddq_s32(p01, p23);
                const int32x4_t p45 = vpaddq_s32(vd[4], vd[5]);
                const int32x4_t p67 = vpaddq_s32(vd[6], vd[7]);
                const int32x4_t dot47 = vpaddq_s32(p45, p67);

                const uint16x8_t sc16 = vmovl_u8(vld1_u8(sc));
                const uint16x8_t m16  = vmovl_u8(vld1_u8(m));
                const float32x4_t vsc03 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(sc16)));
                const float32x4_t vsc47 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(sc16)));
                const float32x4_t vm03  = vcvtq_f32_u32(vmovl_u16(vget_low_u16(m16)));
                const float32x4_t vm47  = vcvtq_f32_u32(vmovl_u16(vget_high_u16(m16)));

                const float32x4_t ad = vfmaq_f32(
                    vmulq_f32(vmulq_f32(vsc03, vsx03), vcvtq_f32_s32(dot03)),
                    vmulq_f32(vsc47, vsx47), vcvtq_f32_s32(dot47));
                const float32x4_t am = vfmaq_f32(vmulq_f32(vm03, vsum03), vm47, vsum47);
                acc[r] += d * vaddvq_f32(ad) - dmin * vaddvq_f32(am);
#else
                float acc_d = 0.0f;
                float acc_m = 0.0f;
                for (int j = 0; j < 4; ++j) {
                    const int k0 = j * 2;
                    const int k1 = k0 + 1;
                    const uint8_t* qp = blk + 16 + static_cast<size_t>(j) * 32;
                    int32_t idot0 = 0, idot1 = 0;
                    for (int l = 0; l < 32; ++l) {
                        const uint8_t bv = qp[l];
                        idot0 += static_cast<int32_t>(bv & 0x0F) * static_cast<int32_t>(xb[k0].qs[l]);
                        idot1 += static_cast<int32_t>(bv >> 4)   * static_cast<int32_t>(xb[k1].qs[l]);
                    }
                    acc_d += (static_cast<float>(sc[k0]) * sx[k0]) * static_cast<float>(idot0) +
                             (static_cast<float>(sc[k1]) * sx[k1]) * static_cast<float>(idot1);
                    acc_m += static_cast<float>(m[k0]) * sum_x[k0] +
                             static_cast<float>(m[k1]) * sum_x[k1];
                }
                acc[r] += d * acc_d - dmin * acc_m;
#endif
            }
        }
        std::memcpy(y_out + static_cast<size_t>(g) * 4, acc, sizeof(acc));
    }
}

// Single-weight-pass tiled Q4_K Raw GEMM (reads & unpacks each Q4_K super-block ONCE per 4 tokens -> 4x less DRAM traffic!)
inline void gemm_ggml_q4_k_raw_batch(
    const uint8_t* raw_q4k,
    const Q8Block* x_batch,
    float* y_batch,
    int cols,
    int out_dim,
    int batch,
    int group_start,
    int group_end) {
    if (batch <= 1) {
        if (batch == 1) {
            gemv_ggml_q4_k_raw_4row_q8(raw_q4k, x_batch, y_batch, cols, group_start, group_end);
        }
        return;
    }
    const int nb = cols / 256;
    const int nblocks = cols / QK;
    const size_t row_stride = static_cast<size_t>(nb) * 144ULL;
#if defined(__aarch64__)
    const uint8x16_t mask0f = vdupq_n_u8(0x0F);
#endif
    for (int t0 = 0; t0 < batch; t0 += 4) {
        const int bt = std::min(4, batch - t0);
        if (bt == 1) {
            gemv_ggml_q4_k_raw_4row_q8(
                raw_q4k, x_batch + static_cast<size_t>(t0) * nblocks,
                y_batch + static_cast<size_t>(t0) * out_dim, cols, group_start, group_end);
            continue;
        }
        for (int g = group_start; g < group_end; ++g) {
            const uint8_t* r0_base = raw_q4k + static_cast<size_t>(g * 4) * row_stride;
            float acc[4][4] = {};
            for (int b = 0; b < nb; ++b) {
                const size_t blk_off = static_cast<size_t>(b) * 144ULL;
                const Q8Block* xbt[4];
                for (int t = 0; t < bt; ++t) {
                    xbt[t] = x_batch + static_cast<size_t>(t0 + t) * nblocks + static_cast<size_t>(b) * 8;
                }
                for (int r = 0; r < 4; ++r) {
                    const uint8_t* blk = r0_base + static_cast<size_t>(r) * row_stride + blk_off;
#if defined(__aarch64__)
                    if (b + 1 < nb) {
                        __builtin_prefetch(blk + 144, 0, 0);
                    }
#endif
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
                    __fp16 hd_val, hm_val;
                    std::memcpy(&hd_val, blk + 0, sizeof(__fp16));
                    std::memcpy(&hm_val, blk + 2, sizeof(__fp16));
                    const float d = static_cast<float>(hd_val);
                    const float dmin = static_cast<float>(hm_val);
#else
                    uint16_t hd_raw = 0, hm_raw = 0;
                    std::memcpy(&hd_raw, blk + 0, 2);
                    std::memcpy(&hm_raw, blk + 2, 2);
                    const float d = f16_to_f32(hd_raw);
                    const float dmin = f16_to_f32(hm_raw);
#endif
                    const uint8_t* scales = blk + 4;
                    uint8_t sc[8], m[8];
                    for (int is = 0; is < 4; ++is) {
                        sc[is] = scales[is] & 63;
                        m[is]  = scales[is + 4] & 63;
                    }
                    for (int is = 4; is < 8; ++is) {
                        sc[is] = static_cast<uint8_t>((scales[is + 4] & 0x0F) | ((scales[is - 4] >> 6) << 4));
                        m[is]  = static_cast<uint8_t>((scales[is + 4] >> 4)   | ((scales[is] >> 6) << 4));
                    }
#if defined(__aarch64__)
                    int32x4_t vd[4][8];
                    for (int j = 0; j < 4; ++j) {
                        const int k0 = j * 2;
                        const int k1 = k0 + 1;
                        const uint8_t* qp = blk + 16 + static_cast<size_t>(j) * 32;
                        const uint8x16_t bv0 = vld1q_u8(qp);
                        const uint8x16_t bv1 = vld1q_u8(qp + 16);
                        const int8x16_t lo0 = vreinterpretq_s8_u8(vandq_u8(bv0, mask0f));
                        const int8x16_t lo1 = vreinterpretq_s8_u8(vandq_u8(bv1, mask0f));
                        const int8x16_t hi0 = vreinterpretq_s8_u8(vshrq_n_u8(bv0, 4));
                        const int8x16_t hi1 = vreinterpretq_s8_u8(vshrq_n_u8(bv1, 4));
                        for (int t = 0; t < bt; ++t) {
                            const Q8Block& bk0 = xbt[t][k0];
                            const Q8Block& bk1 = xbt[t][k1];
#if defined(__ARM_FEATURE_DOTPROD)
                            int32x4_t v0 = vdotq_s32(vdupq_n_s32(0), lo0, vld1q_s8(bk0.qs));
                            v0 = vdotq_s32(v0, lo1, vld1q_s8(bk0.qs + 16));
                            int32x4_t v1 = vdotq_s32(vdupq_n_s32(0), hi0, vld1q_s8(bk1.qs));
                            v1 = vdotq_s32(v1, hi1, vld1q_s8(bk1.qs + 16));
#else
                            const int8x16_t q0a = vld1q_s8(bk0.qs), q0b = vld1q_s8(bk0.qs + 16);
                            const int8x16_t q1a = vld1q_s8(bk1.qs), q1b = vld1q_s8(bk1.qs + 16);
                            int32x4_t v0 = vpaddlq_s16(vmull_s8(vget_low_s8(lo0), vget_low_s8(q0a)));
                            v0 = vpadalq_s16(v0, vmull_s8(vget_high_s8(lo0), vget_high_s8(q0a)));
                            v0 = vpadalq_s16(v0, vmull_s8(vget_low_s8(lo1), vget_low_s8(q0b)));
                            v0 = vpadalq_s16(v0, vmull_s8(vget_high_s8(lo1), vget_high_s8(q0b)));
                            int32x4_t v1 = vpaddlq_s16(vmull_s8(vget_low_s8(hi0), vget_low_s8(q1a)));
                            v1 = vpadalq_s16(v1, vmull_s8(vget_high_s8(hi0), vget_high_s8(q1a)));
                            v1 = vpadalq_s16(v1, vmull_s8(vget_low_s8(hi1), vget_low_s8(q1b)));
                            v1 = vpadalq_s16(v1, vmull_s8(vget_high_s8(hi1), vget_high_s8(q1b)));
#endif
                            vd[t][k0] = v0;
                            vd[t][k1] = v1;
                        }
                    }
                    const uint16x8_t sc16 = vmovl_u8(vld1_u8(sc));
                    const uint16x8_t m16  = vmovl_u8(vld1_u8(m));
                    const float32x4_t vsc03 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(sc16)));
                    const float32x4_t vsc47 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(sc16)));
                    const float32x4_t vm03  = vcvtq_f32_u32(vmovl_u16(vget_low_u16(m16)));
                    const float32x4_t vm47  = vcvtq_f32_u32(vmovl_u16(vget_high_u16(m16)));
                    for (int t = 0; t < bt; ++t) {
                        const int32x4_t dot03 = vpaddq_s32(vpaddq_s32(vd[t][0], vd[t][1]), vpaddq_s32(vd[t][2], vd[t][3]));
                        const int32x4_t dot47 = vpaddq_s32(vpaddq_s32(vd[t][4], vd[t][5]), vpaddq_s32(vd[t][6], vd[t][7]));
                        const float sx_arr[8] = {
                            xbt[t][0].scale, xbt[t][1].scale, xbt[t][2].scale, xbt[t][3].scale,
                            xbt[t][4].scale, xbt[t][5].scale, xbt[t][6].scale, xbt[t][7].scale
                        };
                        const float sm_arr[8] = {
                            xbt[t][0].sum_x, xbt[t][1].sum_x, xbt[t][2].sum_x, xbt[t][3].sum_x,
                            xbt[t][4].sum_x, xbt[t][5].sum_x, xbt[t][6].sum_x, xbt[t][7].sum_x
                        };
                        const float32x4_t ad = vfmaq_f32(
                            vmulq_f32(vmulq_f32(vsc03, vld1q_f32(sx_arr + 0)), vcvtq_f32_s32(dot03)),
                            vmulq_f32(vsc47, vld1q_f32(sx_arr + 4)), vcvtq_f32_s32(dot47));
                        const float32x4_t am = vfmaq_f32(
                            vmulq_f32(vm03, vld1q_f32(sm_arr + 0)),
                            vm47, vld1q_f32(sm_arr + 4));
                        acc[t][r] += d * vaddvq_f32(ad) - dmin * vaddvq_f32(am);
                    }
#else
                    float acc_d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    float acc_m[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    for (int j = 0; j < 4; ++j) {
                        const int k0 = j * 2;
                        const int k1 = k0 + 1;
                        const uint8_t* qp = blk + 16 + static_cast<size_t>(j) * 32;
                        for (int t = 0; t < bt; ++t) {
                            const Q8Block& bk0 = xbt[t][k0];
                            const Q8Block& bk1 = xbt[t][k1];
                            int32_t idot0 = 0, idot1 = 0;
                            for (int l = 0; l < 32; ++l) {
                                const uint8_t bv = qp[l];
                                idot0 += static_cast<int32_t>(bv & 0x0F) * static_cast<int32_t>(bk0.qs[l]);
                                idot1 += static_cast<int32_t>(bv >> 4)   * static_cast<int32_t>(bk1.qs[l]);
                            }
                            acc_d[t] += (static_cast<float>(sc[k0]) * bk0.scale) * static_cast<float>(idot0) +
                                        (static_cast<float>(sc[k1]) * bk1.scale) * static_cast<float>(idot1);
                            acc_m[t] += static_cast<float>(m[k0]) * bk0.sum_x +
                                        static_cast<float>(m[k1]) * bk1.sum_x;
                        }
                    }
                    for (int t = 0; t < bt; ++t) {
                        acc[t][r] += d * acc_d[t] - dmin * acc_m[t];
                    }
#endif
                }
            }
            for (int t = 0; t < bt; ++t) {
                std::memcpy(y_batch + static_cast<size_t>(t0 + t) * out_dim + static_cast<size_t>(g) * 4,
                            acc[t], 4 * sizeof(float));
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Kernel 2E: Hand-written AArch64 Single-Stream Q3_0_4x_FP16 Assembly Kernel
// 56 bytes per 4x32 super-block (8B FP16 scales + 32B low2 + 16B hi1 = 3.5 bpw,
// 22.2% smaller than Q4_0_4x_FP16!).
// Uses MVN + CMTST + BIT sign-extension trick:
//   q_signed = (h == 0 ? 0xFC : 0x00) | (lo & 0x03)  -> exact int8 in [-4, +3]
// Cuts unpack ops from 44 (13 shifts) -> 24 (7 shifts), flipping MLP back from
// Cortex-A76 vector-pipe compute-bound to 100% LPDDR4X memory-bandwidth-bound!
// Zero register spills, 100% caller-saved v-regs (v0..v7, v16..v31).
// -----------------------------------------------------------------------------
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
inline void q3_0_4x_fp16_asm(
    const uint8_t* wp,
    const Q8Block* xp,
    float* yp,
    int num_blocks) {
    if (num_blocks <= 0) {
        yp[0] = yp[1] = yp[2] = yp[3] = 0.0f;
        return;
    }
    int64_t cnt = num_blocks;
    asm volatile(
        "movi   v30.16b, #0x03          \n"
        "movi   v26.16b, #0x01          \n"
        "movi   v27.16b, #0x02          \n"
        "movi   v28.16b, #0x04          \n"
        "movi   v31.16b, #0x08          \n"
        "movi   v29.4s,  #0             \n"
        "1:                             \n"
        "prfm   pldl1strm, [%[wp], #448]\n"
        "ldr    d3, [%[wp]], #8         \n"
        "ldp    q4, q5, [%[wp]], #32    \n"
        "ldr    q6, [%[wp]], #16        \n"
        "ld1r   {v0.4s}, [%[xp]]        \n"
        "ldur   q1, [%[xp], #4]         \n"
        "ldur   q2, [%[xp], #20]        \n"
        "add    %[xp], %[xp], #64       \n"
        "mvn    v6.16b, v6.16b          \n"
        "fcvtl  v3.4s, v3.4h            \n"
        "fmul   v3.4s, v3.4s, v0.4s     \n"
        "movi   v16.4s, #0              \n"
        "movi   v17.4s, #0              \n"
        "movi   v18.4s, #0              \n"
        "movi   v19.4s, #0              \n"
        // Rows 0 & 1: issue shifts + cmtst in parallel to hide 2-cycle latency
        "ushr   v21.16b, v4.16b, #2     \n"
        "cmtst  v20.16b, v6.16b, v26.16b\n"
        "ushr   v22.16b, v4.16b, #4     \n"
        "cmtst  v24.16b, v6.16b, v27.16b\n"
        "ushr   v23.16b, v4.16b, #6     \n"
        "cmtst  v25.16b, v6.16b, v28.16b\n"
        "cmtst  v7.16b,  v6.16b, v31.16b\n"
        "ushr   v6.16b,  v6.16b, #4     \n"
        "bit    v20.16b, v4.16b,  v30.16b\n"
        "bit    v24.16b, v21.16b, v30.16b\n"
        "bit    v25.16b, v22.16b, v30.16b\n"
        "bit    v7.16b,  v23.16b, v30.16b\n"
        "sdot   v16.4s, v20.16b, v1.16b \n"
        "ushr   v21.16b, v5.16b, #2     \n"
        "sdot   v16.4s, v24.16b, v2.16b \n"
        "ushr   v22.16b, v5.16b, #4     \n"
        "sdot   v17.4s, v25.16b, v1.16b \n"
        "ushr   v23.16b, v5.16b, #6     \n"
        "sdot   v17.4s, v7.16b,  v2.16b \n"
        // Rows 2 & 3
        "cmtst  v20.16b, v6.16b, v26.16b\n"
        "cmtst  v24.16b, v6.16b, v27.16b\n"
        "cmtst  v25.16b, v6.16b, v28.16b\n"
        "cmtst  v7.16b,  v6.16b, v31.16b\n"
        "bit    v20.16b, v5.16b,  v30.16b\n"
        "bit    v24.16b, v21.16b, v30.16b\n"
        "bit    v25.16b, v22.16b, v30.16b\n"
        "bit    v7.16b,  v23.16b, v30.16b\n"
        "sdot   v18.4s, v20.16b, v1.16b \n"
        "sdot   v18.4s, v24.16b, v2.16b \n"
        "sdot   v19.4s, v25.16b, v1.16b \n"
        "sdot   v19.4s, v7.16b,  v2.16b \n"
        // Reduce 4 rows
        "addp   v16.4s, v16.4s, v17.4s  \n"
        "addp   v18.4s, v18.4s, v19.4s  \n"
        "addp   v16.4s, v16.4s, v18.4s  \n"
        "scvtf  v16.4s, v16.4s          \n"
        "fmla   v29.4s, v16.4s, v3.4s   \n"
        "subs   %[cnt], %[cnt], #1      \n"
        "b.ne   1b                      \n"
        "str    q29, [%[yp]]            \n"
        : [wp] "+r"(wp), [xp] "+r"(xp), [cnt] "+r"(cnt)
        : [yp] "r"(yp)
        : "cc", "memory",
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
          "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25",
          "v26", "v27", "v28", "v29", "v30", "v31");
}
#endif

inline void gemv_q3_0_4x_q8(
    const uint8_t* packed_4x,
    const Q8Block* x_blocks,
    float* y_out,
    int cols,
    int group_start,
    int group_end) {
    const int num_blocks = (cols + QK - 1) / QK;
    const size_t group_stride = static_cast<size_t>(num_blocks) * Q3_4X_BLOCK_BYTES;

    for (int g = group_start; g < group_end; ++g) {
        const uint8_t* wp = packed_4x + static_cast<size_t>(g) * group_stride;
        float* yp = y_out + static_cast<size_t>(g) * 4;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
        q3_0_4x_fp16_asm(wp, x_blocks, yp, num_blocks);
#else
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int b = 0; b < num_blocks; ++b) {
            const float sx = x_blocks[b].scale;
            if (sx == 0.0f) continue;
            const uint8_t* blk = wp + static_cast<size_t>(b) * Q3_4X_BLOCK_BYTES;
            uint16_t hs[4]{};
            std::memcpy(hs, blk, sizeof(hs));
            const uint8_t* lo01 = blk + 8;
            const uint8_t* lo23 = blk + 24;
            const uint8_t* hi = blk + 40;
            const int8_t* qx = x_blocks[b].qs;
            int32_t d[4] = {0, 0, 0, 0};
            for (int j = 0; j < 16; ++j) {
                const uint8_t l01 = lo01[j];
                const uint8_t l23 = lo23[j];
                const uint8_t h = hi[j];
                const int q0l = static_cast<int>((l01 & 3u) | ((h & 1u) << 2)) - 4;
                const int q0h = static_cast<int>(((l01 >> 2) & 3u) | (((h >> 1) & 1u) << 2)) - 4;
                const int q1l = static_cast<int>(((l01 >> 4) & 3u) | (((h >> 2) & 1u) << 2)) - 4;
                const int q1h = static_cast<int>(((l01 >> 6) & 3u) | (((h >> 3) & 1u) << 2)) - 4;
                const int q2l = static_cast<int>((l23 & 3u) | (((h >> 4) & 1u) << 2)) - 4;
                const int q2h = static_cast<int>(((l23 >> 2) & 3u) | (((h >> 5) & 1u) << 2)) - 4;
                const int q3l = static_cast<int>(((l23 >> 4) & 3u) | (((h >> 6) & 1u) << 2)) - 4;
                const int q3h = static_cast<int>(((l23 >> 6) & 3u) | (((h >> 7) & 1u) << 2)) - 4;
                const int xl = static_cast<int>(qx[j]);
                const int xh = static_cast<int>(qx[j + 16]);
                d[0] += q0l * xl + q0h * xh;
                d[1] += q1l * xl + q1h * xh;
                d[2] += q2l * xl + q2h * xh;
                d[3] += q3l * xl + q3h * xh;
            }
            for (int r = 0; r < 4; ++r) acc[r] += static_cast<float>(d[r]) * (f16_to_f32(hs[r]) * sx);
        }
        std::memcpy(yp, acc, sizeof(acc));
#endif
    }
}

inline void gemm_q3_0_4x_q8_batch(
    const uint8_t* packed_4x,
    const Q8Block* x_batch,
    float* y_batch,
    int cols,
    int out_dim,
    int batch,
    int group_start,
    int group_end) {
    if (batch <= 0) return;
    if (batch == 1) {
        gemv_q3_0_4x_q8(packed_4x, x_batch, y_batch, cols, group_start, group_end);
        return;
    }
    const int num_blocks = (cols + QK - 1) / QK;
    const size_t group_stride = static_cast<size_t>(num_blocks) * Q3_4X_BLOCK_BYTES;

    for (int b0 = 0; b0 < batch; b0 += 8) {
        const int bn = std::min(8, batch - b0);
        const Q8Block* xb_base = x_batch + static_cast<size_t>(b0) * num_blocks;
        float* yb_base = y_batch + static_cast<size_t>(b0) * out_dim;

        for (int g = group_start; g < group_end; ++g) {
            const uint8_t* wp = packed_4x + static_cast<size_t>(g) * group_stride;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
            const uint8x16_t m2 = vdupq_n_u8(0x03);
            const uint8x16_t b0m = vdupq_n_u8(0x01);
            const uint8x16_t b1m = vdupq_n_u8(0x02);
            const uint8x16_t b2m = vdupq_n_u8(0x04);
            const uint8x16_t b3m = vdupq_n_u8(0x08);
            float32x4_t acc[8];
            for (int t = 0; t < bn; ++t) acc[t] = vdupq_n_f32(0.0f);

            for (int blk = 0; blk < num_blocks; ++blk) {
                const uint8_t* bp = wp + static_cast<size_t>(blk) * Q3_4X_BLOCK_BYTES;
                if (blk + 4 < num_blocks) __builtin_prefetch(bp + 4 * Q3_4X_BLOCK_BYTES, 0, 0);
                const float32x4_t sw = vcvt_f32_f16(vld1_f16(reinterpret_cast<const float16_t*>(bp)));
                const uint8x16_t l01 = vld1q_u8(bp + 8);
                const uint8x16_t l23 = vld1q_u8(bp + 24);
                const uint8x16_t nh0 = vmvnq_u8(vld1q_u8(bp + 40));
                const uint8x16_t nh1 = vshrq_n_u8(nh0, 4);

                const int8x16_t w0_lo = vreinterpretq_s8_u8(vbslq_u8(m2, l01, vtstq_u8(nh0, b0m)));
                const int8x16_t w0_hi = vreinterpretq_s8_u8(vbslq_u8(m2, vshrq_n_u8(l01, 2), vtstq_u8(nh0, b1m)));
                const int8x16_t w1_lo = vreinterpretq_s8_u8(vbslq_u8(m2, vshrq_n_u8(l01, 4), vtstq_u8(nh0, b2m)));
                const int8x16_t w1_hi = vreinterpretq_s8_u8(vbslq_u8(m2, vshrq_n_u8(l01, 6), vtstq_u8(nh0, b3m)));
                const int8x16_t w2_lo = vreinterpretq_s8_u8(vbslq_u8(m2, l23, vtstq_u8(nh1, b0m)));
                const int8x16_t w2_hi = vreinterpretq_s8_u8(vbslq_u8(m2, vshrq_n_u8(l23, 2), vtstq_u8(nh1, b1m)));
                const int8x16_t w3_lo = vreinterpretq_s8_u8(vbslq_u8(m2, vshrq_n_u8(l23, 4), vtstq_u8(nh1, b2m)));
                const int8x16_t w3_hi = vreinterpretq_s8_u8(vbslq_u8(m2, vshrq_n_u8(l23, 6), vtstq_u8(nh1, b3m)));

                for (int t = 0; t < bn; ++t) {
                    const Q8Block& xb = xb_base[static_cast<size_t>(t) * num_blocks + blk];
                    const int8x16_t x_lo = vld1q_s8(xb.qs);
                    const int8x16_t x_hi = vld1q_s8(xb.qs + 16);
                    int32x4_t d0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0_lo, x_lo), w0_hi, x_hi);
                    int32x4_t d1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w1_lo, x_lo), w1_hi, x_hi);
                    int32x4_t d2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w2_lo, x_lo), w2_hi, x_hi);
                    int32x4_t d3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w3_lo, x_lo), w3_hi, x_hi);
                    const float32x4_t fdot = vcvtq_f32_s32(vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3)));
                    acc[t] = vfmaq_f32(acc[t], fdot, vmulq_n_f32(sw, xb.scale));
                }
            }
            for (int t = 0; t < bn; ++t) {
                vst1q_f32(yb_base + static_cast<size_t>(t) * out_dim + static_cast<size_t>(g) * 4, acc[t]);
            }
#else
            float acc[8][4] = {};
            for (int blk = 0; blk < num_blocks; ++blk) {
                const uint8_t* bp = wp + static_cast<size_t>(blk) * Q3_4X_BLOCK_BYTES;
                uint16_t hs[4]{};
                std::memcpy(hs, bp, sizeof(hs));
                float sw[4] = {f16_to_f32(hs[0]), f16_to_f32(hs[1]), f16_to_f32(hs[2]), f16_to_f32(hs[3])};
                const uint8_t* lo01 = bp + 8;
                const uint8_t* lo23 = bp + 24;
                const uint8_t* hi = bp + 40;
                int8_t wq[4][32];
                for (int j = 0; j < 16; ++j) {
                    const uint8_t l01 = lo01[j], l23 = lo23[j], h = hi[j];
                    wq[0][j] = static_cast<int8_t>(static_cast<int>((l01 & 3u) | ((h & 1u) << 2)) - 4);
                    wq[0][j + 16] = static_cast<int8_t>(static_cast<int>(((l01 >> 2) & 3u) | (((h >> 1) & 1u) << 2)) - 4);
                    wq[1][j] = static_cast<int8_t>(static_cast<int>(((l01 >> 4) & 3u) | (((h >> 2) & 1u) << 2)) - 4);
                    wq[1][j + 16] = static_cast<int8_t>(static_cast<int>(((l01 >> 6) & 3u) | (((h >> 3) & 1u) << 2)) - 4);
                    wq[2][j] = static_cast<int8_t>(static_cast<int>((l23 & 3u) | (((h >> 4) & 1u) << 2)) - 4);
                    wq[2][j + 16] = static_cast<int8_t>(static_cast<int>(((l23 >> 2) & 3u) | (((h >> 5) & 1u) << 2)) - 4);
                    wq[3][j] = static_cast<int8_t>(static_cast<int>(((l23 >> 4) & 3u) | (((h >> 6) & 1u) << 2)) - 4);
                    wq[3][j + 16] = static_cast<int8_t>(static_cast<int>(((l23 >> 6) & 3u) | (((h >> 7) & 1u) << 2)) - 4);
                }
                for (int t = 0; t < bn; ++t) {
                    const Q8Block& xb = xb_base[static_cast<size_t>(t) * num_blocks + blk];
                    if (xb.scale == 0.0f) continue;
                    for (int r = 0; r < 4; ++r) {
                        int32_t idot = 0;
                        for (int j = 0; j < 32; ++j) idot += static_cast<int32_t>(wq[r][j]) * static_cast<int32_t>(xb.qs[j]);
                        acc[t][r] += static_cast<float>(idot) * (sw[r] * xb.scale);
                    }
                }
            }
            for (int t = 0; t < bn; ++t) {
                std::memcpy(yb_base + static_cast<size_t>(t) * out_dim + static_cast<size_t>(g) * 4, acc[t], 16);
            }
#endif
        }
    }
}

// -----------------------------------------------------------------------------
// Kernel 2F: Hand-written AArch64 Single-Stream Q2_64_4x_FP16 Assembly Kernel
// 80 bytes per 4x64 super-block (4x FP16 scales [8B] + 4x FP16 mins [8B] +
// 4x 16B packed 2-bit weights [64B] = 2.50 bpw, asymmetric affine w = min + scale * q).
// Cuts MLP weight traffic 44.4% vs Q4_0_4x_FP16 and 28.6% vs Q3_0_4x_FP16!
// Uses caller-saved v-regs only (v0..v7, v16..v23, v26..v30).
// -----------------------------------------------------------------------------
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
inline void q2_64_4x_fp16_asm(
    const uint8_t* wp,
    const Q8Block64* xp,
    float* yp,
    int num_blocks) {
    if (num_blocks <= 0) {
        yp[0] = yp[1] = yp[2] = yp[3] = 0.0f;
        return;
    }
    int64_t cnt = num_blocks;
    asm volatile(
        "movi   v30.16b, #0x03          \n"
        "movi   v29.4s,  #0             \n"
        "1:                             \n"
        "prfm   pldl1strm, [%[wp], #640]\n"
        "ldr    q26, [%[wp]], #16       \n"
        "ldp    q4, q5, [%[wp]], #32    \n"
        "ldp    q6, q7, [%[wp]], #32    \n"
        "ldp    q0, q1, [%[xp]], #32    \n"
        "ldp    q2, q3, [%[xp]], #32    \n"
        "ldr    d28, [%[xp]], #16       \n"
        "fcvtl2 v27.4s, v26.8h          \n"
        "fcvtl  v26.4s, v26.4h          \n"
        "fmla   v29.4s, v27.4s, v28.s[1]\n"
        "fmul   v26.4s, v26.4s, v28.s[0]\n"
        "movi   v16.4s, #0              \n"
        "movi   v17.4s, #0              \n"
        "movi   v18.4s, #0              \n"
        "movi   v19.4s, #0              \n"
        // Row 0
        "and    v20.16b, v4.16b, v30.16b\n"
        "ushr   v21.16b, v4.16b, #2     \n"
        "ushr   v22.16b, v4.16b, #4     \n"
        "ushr   v23.16b, v4.16b, #6     \n"
        "sdot   v16.4s, v20.16b, v0.16b \n"
        "and    v21.16b, v21.16b, v30.16b\n"
        "and    v22.16b, v22.16b, v30.16b\n"
        "sdot   v16.4s, v23.16b, v3.16b \n"
        "sdot   v16.4s, v21.16b, v1.16b \n"
        "sdot   v16.4s, v22.16b, v2.16b \n"
        // Row 1
        "and    v20.16b, v5.16b, v30.16b\n"
        "ushr   v21.16b, v5.16b, #2     \n"
        "ushr   v22.16b, v5.16b, #4     \n"
        "ushr   v23.16b, v5.16b, #6     \n"
        "sdot   v17.4s, v20.16b, v0.16b \n"
        "and    v21.16b, v21.16b, v30.16b\n"
        "and    v22.16b, v22.16b, v30.16b\n"
        "sdot   v17.4s, v23.16b, v3.16b \n"
        "sdot   v17.4s, v21.16b, v1.16b \n"
        "sdot   v17.4s, v22.16b, v2.16b \n"
        // Row 2
        "and    v20.16b, v6.16b, v30.16b\n"
        "ushr   v21.16b, v6.16b, #2     \n"
        "ushr   v22.16b, v6.16b, #4     \n"
        "ushr   v23.16b, v6.16b, #6     \n"
        "sdot   v18.4s, v20.16b, v0.16b \n"
        "and    v21.16b, v21.16b, v30.16b\n"
        "and    v22.16b, v22.16b, v30.16b\n"
        "sdot   v18.4s, v23.16b, v3.16b \n"
        "sdot   v18.4s, v21.16b, v1.16b \n"
        "sdot   v18.4s, v22.16b, v2.16b \n"
        // Row 3
        "and    v20.16b, v7.16b, v30.16b\n"
        "ushr   v21.16b, v7.16b, #2     \n"
        "ushr   v22.16b, v7.16b, #4     \n"
        "ushr   v23.16b, v7.16b, #6     \n"
        "sdot   v19.4s, v20.16b, v0.16b \n"
        "and    v21.16b, v21.16b, v30.16b\n"
        "and    v22.16b, v22.16b, v30.16b\n"
        "sdot   v19.4s, v23.16b, v3.16b \n"
        "sdot   v19.4s, v21.16b, v1.16b \n"
        "sdot   v19.4s, v22.16b, v2.16b \n"
        // Reduce 4 rows
        "addp   v16.4s, v16.4s, v17.4s  \n"
        "addp   v18.4s, v18.4s, v19.4s  \n"
        "addp   v16.4s, v16.4s, v18.4s  \n"
        "scvtf  v16.4s, v16.4s          \n"
        "fmla   v29.4s, v16.4s, v26.4s  \n"
        "subs   %[cnt], %[cnt], #1      \n"
        "b.ne   1b                      \n"
        "str    q29, [%[yp]]            \n"
        : [wp] "+r"(wp), [xp] "+r"(xp), [cnt] "+r"(cnt)
        : [yp] "r"(yp)
        : "cc", "memory",
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
          "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
          "v26", "v27", "v28", "v29", "v30");
}
#endif

inline void gemv_q2_64_4x_q8(
    const uint8_t* packed_4x,
    const Q8Block64* x_blocks,
    float* y_out,
    int cols,
    int group_start,
    int group_end) {
    const int num_blocks = (cols + 63) / 64;
    const size_t group_stride = static_cast<size_t>(num_blocks) * Q2_64_4X_BLOCK_BYTES;

    for (int g = group_start; g < group_end; ++g) {
        const uint8_t* wp = packed_4x + static_cast<size_t>(g) * group_stride;
        float* yp = y_out + static_cast<size_t>(g) * 4;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
        q2_64_4x_fp16_asm(wp, x_blocks, yp, num_blocks);
#else
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int b = 0; b < num_blocks; ++b) {
            const float sx = x_blocks[b].scale;
            const float sum_x = x_blocks[b].sum_x;
            if (sx == 0.0f && sum_x == 0.0f) continue;
            const uint8_t* blk = wp + static_cast<size_t>(b) * Q2_64_4X_BLOCK_BYTES;
            uint16_t sm[8]{};
            std::memcpy(sm, blk, sizeof(sm));
            const int8_t* qx = x_blocks[b].qs;
            for (int r = 0; r < 4; ++r) {
                const float sw = f16_to_f32(sm[r]);
                const float mw = f16_to_f32(sm[4 + r]);
                const uint8_t* pb = blk + 16 + r * 16;
                int32_t idot = 0;
                for (int j = 0; j < 16; ++j) {
                    const uint8_t v = pb[j];
                    idot += static_cast<int>(v & 3u) * static_cast<int>(qx[j])
                          + static_cast<int>((v >> 2) & 3u) * static_cast<int>(qx[j + 16])
                          + static_cast<int>((v >> 4) & 3u) * static_cast<int>(qx[j + 32])
                          + static_cast<int>(v >> 6) * static_cast<int>(qx[j + 48]);
                }
                acc[r] += static_cast<float>(idot) * (sw * sx) + mw * sum_x;
            }
        }
        std::memcpy(yp, acc, sizeof(acc));
#endif
    }
}

inline void gemm_q2_64_4x_q8_batch(
    const uint8_t* packed_4x,
    const Q8Block64* x_batch,
    float* y_batch,
    int cols,
    int out_dim,
    int batch,
    int group_start,
    int group_end) {
    if (batch <= 0) return;
    if (batch == 1) {
        gemv_q2_64_4x_q8(packed_4x, x_batch, y_batch, cols, group_start, group_end);
        return;
    }
    const int num_blocks = (cols + 63) / 64;
    const size_t group_stride = static_cast<size_t>(num_blocks) * Q2_64_4X_BLOCK_BYTES;

    for (int b0 = 0; b0 < batch; b0 += 8) {
        const int bn = std::min(8, batch - b0);
        const Q8Block64* xb_base = x_batch + static_cast<size_t>(b0) * num_blocks;
        float* yb_base = y_batch + static_cast<size_t>(b0) * out_dim;

        for (int g = group_start; g < group_end; ++g) {
            const uint8_t* wp = packed_4x + static_cast<size_t>(g) * group_stride;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
            const uint8x16_t m2 = vdupq_n_u8(0x03);
            float32x4_t acc[8];
            for (int t = 0; t < bn; ++t) acc[t] = vdupq_n_f32(0.0f);

            for (int blk = 0; blk < num_blocks; ++blk) {
                const uint8_t* bp = wp + static_cast<size_t>(blk) * Q2_64_4X_BLOCK_BYTES;
                if (blk + 4 < num_blocks) __builtin_prefetch(bp + 4 * Q2_64_4X_BLOCK_BYTES, 0, 0);
                const float16x8_t sm16 = vld1q_f16(reinterpret_cast<const float16_t*>(bp));
                const float32x4_t sw = vcvt_f32_f16(vget_low_f16(sm16));
                const float32x4_t mw = vcvt_f32_f16(vget_high_f16(sm16));

                const uint8x16_t p0 = vld1q_u8(bp + 16);
                const uint8x16_t p1 = vld1q_u8(bp + 32);
                const uint8x16_t p2 = vld1q_u8(bp + 48);
                const uint8x16_t p3 = vld1q_u8(bp + 64);

                const int8x16_t w0_0 = vreinterpretq_s8_u8(vandq_u8(p0, m2));
                const int8x16_t w0_1 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(p0, 2), m2));
                const int8x16_t w0_2 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(p0, 4), m2));
                const int8x16_t w0_3 = vreinterpretq_s8_u8(vshrq_n_u8(p0, 6));

                const int8x16_t w1_0 = vreinterpretq_s8_u8(vandq_u8(p1, m2));
                const int8x16_t w1_1 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(p1, 2), m2));
                const int8x16_t w1_2 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(p1, 4), m2));
                const int8x16_t w1_3 = vreinterpretq_s8_u8(vshrq_n_u8(p1, 6));

                const int8x16_t w2_0 = vreinterpretq_s8_u8(vandq_u8(p2, m2));
                const int8x16_t w2_1 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(p2, 2), m2));
                const int8x16_t w2_2 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(p2, 4), m2));
                const int8x16_t w2_3 = vreinterpretq_s8_u8(vshrq_n_u8(p2, 6));

                const int8x16_t w3_0 = vreinterpretq_s8_u8(vandq_u8(p3, m2));
                const int8x16_t w3_1 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(p3, 2), m2));
                const int8x16_t w3_2 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(p3, 4), m2));
                const int8x16_t w3_3 = vreinterpretq_s8_u8(vshrq_n_u8(p3, 6));

                for (int t = 0; t < bn; ++t) {
                    const Q8Block64& xb = xb_base[static_cast<size_t>(t) * num_blocks + blk];
                    acc[t] = vfmaq_n_f32(acc[t], mw, xb.sum_x);
                    const int8x16_t x0 = vld1q_s8(xb.qs + 0);
                    const int8x16_t x1 = vld1q_s8(xb.qs + 16);
                    const int8x16_t x2 = vld1q_s8(xb.qs + 32);
                    const int8x16_t x3 = vld1q_s8(xb.qs + 48);

                    int32x4_t d0 = vdotq_s32(vdupq_n_s32(0), w0_0, x0);
                    d0 = vdotq_s32(d0, w0_1, x1);
                    d0 = vdotq_s32(d0, w0_2, x2);
                    d0 = vdotq_s32(d0, w0_3, x3);

                    int32x4_t d1 = vdotq_s32(vdupq_n_s32(0), w1_0, x0);
                    d1 = vdotq_s32(d1, w1_1, x1);
                    d1 = vdotq_s32(d1, w1_2, x2);
                    d1 = vdotq_s32(d1, w1_3, x3);

                    int32x4_t d2 = vdotq_s32(vdupq_n_s32(0), w2_0, x0);
                    d2 = vdotq_s32(d2, w2_1, x1);
                    d2 = vdotq_s32(d2, w2_2, x2);
                    d2 = vdotq_s32(d2, w2_3, x3);

                    int32x4_t d3 = vdotq_s32(vdupq_n_s32(0), w3_0, x0);
                    d3 = vdotq_s32(d3, w3_1, x1);
                    d3 = vdotq_s32(d3, w3_2, x2);
                    d3 = vdotq_s32(d3, w3_3, x3);

                    const float32x4_t fdot = vcvtq_f32_s32(vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3)));
                    acc[t] = vfmaq_f32(acc[t], fdot, vmulq_n_f32(sw, xb.scale));
                }
            }
            for (int t = 0; t < bn; ++t) {
                vst1q_f32(yb_base + static_cast<size_t>(t) * out_dim + static_cast<size_t>(g) * 4, acc[t]);
            }
#else
            float acc[8][4] = {};
            for (int blk = 0; blk < num_blocks; ++blk) {
                const uint8_t* bp = wp + static_cast<size_t>(blk) * Q2_64_4X_BLOCK_BYTES;
                uint16_t sm[8]{};
                std::memcpy(sm, bp, sizeof(sm));
                float sw[4], mw[4];
                for (int r = 0; r < 4; ++r) {
                    sw[r] = f16_to_f32(sm[r]);
                    mw[r] = f16_to_f32(sm[4 + r]);
                }
                int8_t wq[4][64];
                for (int r = 0; r < 4; ++r) {
                    const uint8_t* pb = bp + 16 + r * 16;
                    for (int j = 0; j < 16; ++j) {
                        const uint8_t v = pb[j];
                        wq[r][j] = static_cast<int8_t>(v & 3u);
                        wq[r][j + 16] = static_cast<int8_t>((v >> 2) & 3u);
                        wq[r][j + 32] = static_cast<int8_t>((v >> 4) & 3u);
                        wq[r][j + 48] = static_cast<int8_t>(v >> 6);
                    }
                }
                for (int t = 0; t < bn; ++t) {
                    const Q8Block64& xb = xb_base[static_cast<size_t>(t) * num_blocks + blk];
                    if (xb.scale == 0.0f && xb.sum_x == 0.0f) continue;
                    for (int r = 0; r < 4; ++r) {
                        int32_t idot = 0;
                        for (int j = 0; j < 64; ++j) idot += static_cast<int32_t>(wq[r][j]) * static_cast<int32_t>(xb.qs[j]);
                        acc[t][r] += static_cast<float>(idot) * (sw[r] * xb.scale) + mw[r] * xb.sum_x;
                    }
                }
            }
            for (int t = 0; t < bn; ++t) {
                std::memcpy(yb_base + static_cast<size_t>(t) * out_dim + static_cast<size_t>(g) * 4, acc[t], 16);
            }
#endif
        }
    }
}

// -----------------------------------------------------------------------------
// Kernel 2G: T-MAC VTBL 2-bit LUT ARM64 ASM Kernel (Q2_LUT_16x64_FP16, 2.50 bpw)
// 320 bytes per 16x64 block (32B FP16 scales + 32B FP16 mins + 256B nibbles).
// Replaces arithmetic SDOT decode with 16-row parallel TBL lookups!
// -----------------------------------------------------------------------------
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
inline void q2_lut_16x64_fp16_asm(
    const uint8_t* wp,
    const Q2LutBlock64* lp,
    float* yp,
    int num_blocks) {
    if (num_blocks <= 0) {
        std::memset(yp, 0, 16 * sizeof(float));
        return;
    }
    int64_t cnt = num_blocks;
    const uint8_t* sm = nullptr;
    int64_t inner = 0;
    asm volatile(
        "movi   v30.16b, #0x0F          \n"
        "movi   v26.4s, #0              \n"
        "movi   v27.4s, #0              \n"
        "movi   v28.4s, #0              \n"
        "movi   v29.4s, #0              \n"
        "1:                             \n"
        "prfm   pldl1strm, [%[wp], #640]\n"
        "prfm   pldl1strm, [%[wp], #960]\n"
        "mov    %[sm], %[wp]            \n"
        "add    %[wp], %[wp], #64       \n"
        "movi   v24.8h, #0              \n"
        "movi   v25.8h, #0              \n"
        "mov    %[in], #8               \n"
        "2:                             \n"
        "ldp    q0, q1, [%[lp]], #32    \n"
        "ldp    q2, q3, [%[lp]], #32    \n"
        "ldp    q4, q5, [%[wp]], #32    \n"
        "and    v16.16b, v4.16b, v30.16b\n"
        "ushr   v17.16b, v4.16b, #4     \n"
        "and    v18.16b, v5.16b, v30.16b\n"
        "ushr   v19.16b, v5.16b, #4     \n"
        "tbl    v16.16b, {v0.16b}, v16.16b\n"
        "tbl    v17.16b, {v1.16b}, v17.16b\n"
        "tbl    v18.16b, {v2.16b}, v18.16b\n"
        "tbl    v19.16b, {v3.16b}, v19.16b\n"
        "saddw  v24.8h, v24.8h, v16.8b  \n"
        "saddw2 v25.8h, v25.8h, v16.16b \n"
        "saddw  v24.8h, v24.8h, v17.8b  \n"
        "saddw2 v25.8h, v25.8h, v17.16b \n"
        "saddw  v24.8h, v24.8h, v18.8b  \n"
        "saddw2 v25.8h, v25.8h, v18.16b \n"
        "saddw  v24.8h, v24.8h, v19.8b  \n"
        "saddw2 v25.8h, v25.8h, v19.16b \n"
        "subs   %[in], %[in], #1        \n"
        "b.ne   2b                      \n"
        "ldr    d23, [%[lp]], #64       \n"
        "ldp    q0, q1, [%[sm]]         \n"
        "ldp    q2, q3, [%[sm], #32]    \n"
        "sxtl   v16.4s, v24.4h          \n"
        "sxtl2  v17.4s, v24.8h          \n"
        "sxtl   v18.4s, v25.4h          \n"
        "sxtl2  v19.4s, v25.8h          \n"
        "scvtf  v16.4s, v16.4s          \n"
        "scvtf  v17.4s, v17.4s          \n"
        "scvtf  v18.4s, v18.4s          \n"
        "scvtf  v19.4s, v19.4s          \n"
        "fcvtl2 v4.4s,  v0.8h           \n"
        "fcvtl  v0.4s,  v0.4h           \n"
        "fcvtl2 v5.4s,  v1.8h           \n"
        "fcvtl  v1.4s,  v1.4h           \n"
        "fcvtl2 v6.4s,  v2.8h           \n"
        "fcvtl  v2.4s,  v2.4h           \n"
        "fcvtl2 v7.4s,  v3.8h           \n"
        "fcvtl  v3.4s,  v3.4h           \n"
        "fmla   v26.4s, v2.4s, v23.s[1] \n"
        "fmla   v27.4s, v6.4s, v23.s[1] \n"
        "fmla   v28.4s, v3.4s, v23.s[1] \n"
        "fmla   v29.4s, v7.4s, v23.s[1] \n"
        "fmul   v0.4s,  v0.4s, v23.s[0] \n"
        "fmul   v4.4s,  v4.4s, v23.s[0] \n"
        "fmul   v1.4s,  v1.4s, v23.s[0] \n"
        "fmul   v5.4s,  v5.4s, v23.s[0] \n"
        "fmla   v26.4s, v16.4s, v0.4s   \n"
        "fmla   v27.4s, v17.4s, v4.4s   \n"
        "fmla   v28.4s, v18.4s, v1.4s   \n"
        "fmla   v29.4s, v19.4s, v5.4s   \n"
        "subs   %[cnt], %[cnt], #1      \n"
        "b.ne   1b                      \n"
        "stp    q26, q27, [%[yp]]       \n"
        "stp    q28, q29, [%[yp], #32]  \n"
        : [wp] "+r"(wp), [lp] "+r"(lp), [cnt] "+r"(cnt), [sm] "=&r"(sm), [in] "=&r"(inner)
        : [yp] "r"(yp)
        : "cc", "memory",
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
          "v16", "v17", "v18", "v19", "v23", "v24", "v25",
          "v26", "v27", "v28", "v29", "v30");
}
#endif

inline void gemv_q2_lut_16x64(
    const uint8_t* packed_16x,
    const Q2LutBlock64* x_luts,
    float* y_out,
    int cols,
    int g16_start,
    int g16_end) {
    const int num_blocks = (cols + 63) / 64;
    const size_t group_stride = static_cast<size_t>(num_blocks) * Q2_LUT_16X64_BLOCK_BYTES;

    for (int g = g16_start; g < g16_end; ++g) {
        const uint8_t* wp = packed_16x + static_cast<size_t>(g) * group_stride;
        float* yp = y_out + static_cast<size_t>(g) * 16;
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
        q2_lut_16x64_fp16_asm(wp, x_luts, yp, num_blocks);
#else
        float acc[16] = {};
        for (int b = 0; b < num_blocks; ++b) {
            const float sx = x_luts[b].scale;
            const float sum_x = x_luts[b].sum_x;
            if (sx == 0.0f && sum_x == 0.0f) continue;
            const uint8_t* bp = wp + static_cast<size_t>(b) * Q2_LUT_16X64_BLOCK_BYTES;
            uint16_t sm[32]{};
            std::memcpy(sm, bp, sizeof(sm));
            const uint8_t* nibs = bp + 64;
            int32_t idot[16] = {};
            for (int c = 0; c < 16; ++c) {
                const int8_t* lut0 = x_luts[b].lut[2 * c + 0];
                const int8_t* lut1 = x_luts[b].lut[2 * c + 1];
                const uint8_t* col = nibs + static_cast<size_t>(c) * 16;
                for (int r = 0; r < 16; ++r) {
                    const uint8_t v = col[r];
                    idot[r] += static_cast<int32_t>(lut0[v & 0x0Fu]) + static_cast<int32_t>(lut1[v >> 4]);
                }
            }
            for (int r = 0; r < 16; ++r) {
                acc[r] += static_cast<float>(idot[r]) * (f16_to_f32(sm[r]) * sx) + f16_to_f32(sm[16 + r]) * sum_x;
            }
        }
        std::memcpy(yp, acc, sizeof(acc));
#endif
    }
}

inline void gemm_q2_lut_16x64_batch(
    const uint8_t* packed_16x,
    const Q2LutBlock64* x_batch,
    float* y_batch,
    int cols,
    int out_dim,
    int batch,
    int g16_start,
    int g16_end) {
    if (batch <= 0) return;
    if (batch == 1) {
        gemv_q2_lut_16x64(packed_16x, x_batch, y_batch, cols, g16_start, g16_end);
        return;
    }
    const int num_blocks = (cols + 63) / 64;
    const size_t group_stride = static_cast<size_t>(num_blocks) * Q2_LUT_16X64_BLOCK_BYTES;

    for (int b0 = 0; b0 < batch; b0 += 8) {
        const int bn = std::min(8, batch - b0);
        const Q2LutBlock64* xb_base = x_batch + static_cast<size_t>(b0) * num_blocks;
        float* yb_base = y_batch + static_cast<size_t>(b0) * out_dim;

        for (int g = g16_start; g < g16_end; ++g) {
            const uint8_t* wp = packed_16x + static_cast<size_t>(g) * group_stride;
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
            const uint8x16_t m4 = vdupq_n_u8(0x0F);
            float32x4_t acc0[8], acc1[8], acc2[8], acc3[8];
            for (int t = 0; t < bn; ++t) {
                acc0[t] = acc1[t] = acc2[t] = acc3[t] = vdupq_n_f32(0.0f);
            }
            for (int blk = 0; blk < num_blocks; ++blk) {
                const uint8_t* bp = wp + static_cast<size_t>(blk) * Q2_LUT_16X64_BLOCK_BYTES;
                if (blk + 3 < num_blocks) __builtin_prefetch(bp + 3 * Q2_LUT_16X64_BLOCK_BYTES, 0, 0);
                const float16x8_t s_lo16 = vld1q_f16(reinterpret_cast<const float16_t*>(bp));
                const float16x8_t s_hi16 = vld1q_f16(reinterpret_cast<const float16_t*>(bp + 16));
                const float16x8_t m_lo16 = vld1q_f16(reinterpret_cast<const float16_t*>(bp + 32));
                const float16x8_t m_hi16 = vld1q_f16(reinterpret_cast<const float16_t*>(bp + 48));
                const float32x4_t sw0 = vcvt_f32_f16(vget_low_f16(s_lo16));
                const float32x4_t sw1 = vcvt_f32_f16(vget_high_f16(s_lo16));
                const float32x4_t sw2 = vcvt_f32_f16(vget_low_f16(s_hi16));
                const float32x4_t sw3 = vcvt_f32_f16(vget_high_f16(s_hi16));
                const float32x4_t mw0 = vcvt_f32_f16(vget_low_f16(m_lo16));
                const float32x4_t mw1 = vcvt_f32_f16(vget_high_f16(m_lo16));
                const float32x4_t mw2 = vcvt_f32_f16(vget_low_f16(m_hi16));
                const float32x4_t mw3 = vcvt_f32_f16(vget_high_f16(m_hi16));

                uint8x16_t idx0[16], idx1[16];
                const uint8_t* nibs = bp + 64;
                for (int c = 0; c < 16; ++c) {
                    const uint8x16_t vc = vld1q_u8(nibs + static_cast<size_t>(c) * 16);
                    idx0[c] = vandq_u8(vc, m4);
                    idx1[c] = vshrq_n_u8(vc, 4);
                }

                for (int t = 0; t < bn; ++t) {
                    const Q2LutBlock64& xb = xb_base[static_cast<size_t>(t) * num_blocks + blk];
                    acc0[t] = vfmaq_n_f32(acc0[t], mw0, xb.sum_x);
                    acc1[t] = vfmaq_n_f32(acc1[t], mw1, xb.sum_x);
                    acc2[t] = vfmaq_n_f32(acc2[t], mw2, xb.sum_x);
                    acc3[t] = vfmaq_n_f32(acc3[t], mw3, xb.sum_x);

                    int16x8_t sum_lo = vdupq_n_s16(0);
                    int16x8_t sum_hi = vdupq_n_s16(0);
                    for (int c = 0; c < 16; ++c) {
                        const int8x16_t l0 = vld1q_s8(xb.lut[2 * c + 0]);
                        const int8x16_t l1 = vld1q_s8(xb.lut[2 * c + 1]);
                        const int8x16_t v0 = vqtbl1q_s8(l0, idx0[c]);
                        const int8x16_t v1 = vqtbl1q_s8(l1, idx1[c]);
                        sum_lo = vaddw_s8(sum_lo, vget_low_s8(v0));
                        sum_hi = vaddw_high_s8(sum_hi, v0);
                        sum_lo = vaddw_s8(sum_lo, vget_low_s8(v1));
                        sum_hi = vaddw_high_s8(sum_hi, v1);
                    }
                    const float32x4_t f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(sum_lo)));
                    const float32x4_t f1 = vcvtq_f32_s32(vmovl_high_s16(sum_lo));
                    const float32x4_t f2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(sum_hi)));
                    const float32x4_t f3 = vcvtq_f32_s32(vmovl_high_s16(sum_hi));
                    acc0[t] = vfmaq_f32(acc0[t], f0, vmulq_n_f32(sw0, xb.scale));
                    acc1[t] = vfmaq_f32(acc1[t], f1, vmulq_n_f32(sw1, xb.scale));
                    acc2[t] = vfmaq_f32(acc2[t], f2, vmulq_n_f32(sw2, xb.scale));
                    acc3[t] = vfmaq_f32(acc3[t], f3, vmulq_n_f32(sw3, xb.scale));
                }
            }
            for (int t = 0; t < bn; ++t) {
                float* dst = yb_base + static_cast<size_t>(t) * out_dim + static_cast<size_t>(g) * 16;
                vst1q_f32(dst + 0, acc0[t]);
                vst1q_f32(dst + 4, acc1[t]);
                vst1q_f32(dst + 8, acc2[t]);
                vst1q_f32(dst + 12, acc3[t]);
            }
#else
            float acc[8][16] = {};
            for (int blk = 0; blk < num_blocks; ++blk) {
                const uint8_t* bp = wp + static_cast<size_t>(blk) * Q2_LUT_16X64_BLOCK_BYTES;
                uint16_t sm[32]{};
                std::memcpy(sm, bp, sizeof(sm));
                float sw[16], mw[16];
                for (int r = 0; r < 16; ++r) {
                    sw[r] = f16_to_f32(sm[r]);
                    mw[r] = f16_to_f32(sm[16 + r]);
                }
                const uint8_t* nibs = bp + 64;
                for (int t = 0; t < bn; ++t) {
                    const Q2LutBlock64& xb = xb_base[static_cast<size_t>(t) * num_blocks + blk];
                    if (xb.scale == 0.0f && xb.sum_x == 0.0f) continue;
                    int32_t idot[16] = {};
                    for (int c = 0; c < 16; ++c) {
                        const int8_t* lut0 = xb.lut[2 * c + 0];
                        const int8_t* lut1 = xb.lut[2 * c + 1];
                        const uint8_t* col = nibs + static_cast<size_t>(c) * 16;
                        for (int r = 0; r < 16; ++r) {
                            const uint8_t v = col[r];
                            idot[r] += static_cast<int32_t>(lut0[v & 0x0Fu]) + static_cast<int32_t>(lut1[v >> 4]);
                        }
                    }
                    for (int r = 0; r < 16; ++r) {
                        acc[t][r] += static_cast<float>(idot[r]) * (sw[r] * xb.scale) + mw[r] * xb.sum_x;
                    }
                }
            }
            for (int t = 0; t < bn; ++t) {
                std::memcpy(yb_base + static_cast<size_t>(t) * out_dim + static_cast<size_t>(g) * 16, acc[t], 64);
            }
#endif
        }
    }
}

// Pre-quantized Q4_0 x Q8_0 Stage 1 & Stage 2 paths (fast SDOT path)
inline void mpo_contract_stage1_range_q4(
    const QTMLayer& layer,
    const Q8Block* q8_x,
    float* T_out,
    int row_start,
    int row_end) {
    const int m2 = static_cast<int>(layer.m2);
    const int n1 = static_cast<int>(layer.n1);
    const int n2 = static_cast<int>(layer.n2);
    const int chi = static_cast<int>(layer.chi);
    const int blocks_per_n2 = (n2 + QK - 1) / QK;
    const size_t g2_stride = row_bytes_for_cols(n2, QuantMode::Q4_0);
    const uint8_t* g2_base = layer.g2_data.get();

    // Low-Rank SVD fast path (m2 == 1 && n1 == 1): 4-row register-blocked GEMV
    if (m2 == 1 && n1 == 1) {
        gemv_q4_0_q8_4row(g2_base, g2_stride, q8_x, T_out, n2, row_start, row_end);
        return;
    }

    for (int km = row_start; km < row_end; ++km) {
        const int k = km / m2;
        const int i2 = km % m2;
        const uint8_t* g2_row = g2_base + static_cast<size_t>(km) * g2_stride;
        float* t_dst_base = T_out + (static_cast<size_t>(i2) * chi + k) * n1;
        for (int j1 = 0; j1 < n1; ++j1) {
            t_dst_base[j1] = dot_q4_0_q8(g2_row, q8_x + static_cast<size_t>(j1) * blocks_per_n2, n2);
        }
    }
}

inline void mpo_contract_stage2_range_q4(
    const QTMLayer& layer,
    const Q8Block* q8_T,
    float* y_out,
    int m1_start,
    int m1_end) {
    const int m2 = static_cast<int>(layer.m2);
    const int n1 = static_cast<int>(layer.n1);
    const int g1_cols = layer.g1_cols();
    const int blocks_per_g1 = (g1_cols + QK - 1) / QK;
    const size_t g1_stride = row_bytes_for_cols(g1_cols, QuantMode::Q4_0);
    const uint8_t* g1_base = layer.g1_data.get();

    // Low-Rank SVD fast path (m2 == 1 && n1 == 1): 4-row register-blocked GEMV
    if (m2 == 1 && n1 == 1) {
        gemv_q4_0_q8_4row(g1_base, g1_stride, q8_T, y_out, g1_cols, m1_start, m1_end);
        return;
    }

    for (int i1 = m1_start; i1 < m1_end; ++i1) {
        const uint8_t* g1_row = g1_base + static_cast<size_t>(i1) * g1_stride;
        float* y_row = y_out + static_cast<size_t>(i1) * m2;
        for (int i2 = 0; i2 < m2; ++i2) {
            y_row[i2] = dot_q4_0_q8(g1_row, q8_T + static_cast<size_t>(i2) * blocks_per_g1, g1_cols);
        }
    }
}

// Single-row Q4_0_1x_FP16 (18B per 32 weights) dot product against Q8_0 input vector.
// Used for sparse SwiGLU w_up active neurons (~50% skipped).
inline float gemv_q4_0_1x_q8_row(const uint8_t* row_ptr, const Q8Block* x_blocks, int num_blocks) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
    const int8x16_t bias_8 = vdupq_n_s8(-8);
    float sum = 0.0f;
    for (int b = 0; b < num_blocks; ++b) {
        const uint8_t* bp = row_ptr + static_cast<size_t>(b) * Q4_1X_BLOCK_BYTES;
        if (b + 4 < num_blocks) __builtin_prefetch(bp + 4 * Q4_1X_BLOCK_BYTES, 0, 0);
        float16_t hs = 0;
        std::memcpy(&hs, bp, 2);
        const float sw = static_cast<float>(hs);
        const Q8Block& xb = x_blocks[b];
        const uint8x16_t nib = vld1q_u8(bp + 2);
        const int8x16_t w_lo = vaddq_s8(vreinterpretq_s8_u8(vandq_u8(nib, mask_lo)), bias_8);
        const int8x16_t w_hi = vaddq_s8(vreinterpretq_s8_u8(vshrq_n_u8(nib, 4)), bias_8);
        int32x4_t d = vdotq_s32(vdupq_n_s32(0), w_lo, vld1q_s8(xb.qs));
        d = vdotq_s32(d, w_hi, vld1q_s8(xb.qs + 16));
        sum += static_cast<float>(vaddvq_s32(d)) * (sw * xb.scale);
    }
    return sum;
#else
    float sum = 0.0f;
    for (int b = 0; b < num_blocks; ++b) {
        const uint8_t* bp = row_ptr + static_cast<size_t>(b) * Q4_1X_BLOCK_BYTES;
        uint16_t hs = 0;
        std::memcpy(&hs, bp, 2);
        const float sw = f16_to_f32(hs);
        const float sx = x_blocks[b].scale;
        if (sx == 0.0f) continue;
        const uint8_t* nibs = bp + 2;
        const int8_t* qx = x_blocks[b].qs;
        int32_t d = 0;
        for (int j = 0; j < 16; ++j) {
            const uint8_t bv = nibs[j];
            d += (static_cast<int>(bv & 0x0F) - 8) * static_cast<int>(qx[j]);
            d += (static_cast<int>(bv >> 4) - 8) * static_cast<int>(qx[j + 16]);
        }
        sum += static_cast<float>(d) * (sw * sx);
    }
    return sum;
#endif
}



// Column-major sparse AXPY for SwiGLU w_down:
//   out_f32[hb*32 .. (hb+1)*32) += sum_{a in active} active_val[a] * W_col[active_idx[a], hb]
// Uses L1D-hot FP16 accumulation over 8-way NEON vfmaq_f16 vectors on ARM64.
inline void axpy_q4_0_col_sparse(
    const uint8_t* col_major_w,
    const int* active_idx,
    const float* active_val,
    int n_active,
    float* out_f32,
    int h_blocks_total,
    int hb_start,
    int hb_end) {
    if (hb_start >= hb_end) return;
    const size_t stride_bytes = static_cast<size_t>(h_blocks_total) * Q4_1X_BLOCK_BYTES;
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
    const int8x16_t bias_8 = vdupq_n_s8(-8);
    constexpr int kTileBlocks = 80;
    for (int tb0 = hb_start; tb0 < hb_end; tb0 += kTileBlocks) {
        const int tb_cnt = std::min(kTileBlocks, hb_end - tb0);
        float16_t acc_f16[kTileBlocks * QK];
        std::memset(acc_f16, 0, static_cast<size_t>(tb_cnt * QK) * sizeof(float16_t));
        const size_t block_byte_off = static_cast<size_t>(tb0) * Q4_1X_BLOCK_BYTES;

        for (int a = 0; a < n_active; ++a) {
            const float aval = active_val[a];
            if (aval == 0.0f) continue;
            const uint8_t* cp = col_major_w + static_cast<size_t>(active_idx[a]) * stride_bytes + block_byte_off;
            if (a + 1 < n_active) {
                const uint8_t* np = col_major_w + static_cast<size_t>(active_idx[a + 1]) * stride_bytes + block_byte_off;
                __builtin_prefetch(np, 0, 0);
                if (tb_cnt > 14) __builtin_prefetch(np + 256, 0, 0);
            }
            for (int b = 0; b < tb_cnt; ++b) {
                const uint8_t* bp = cp + static_cast<size_t>(b) * Q4_1X_BLOCK_BYTES;
                float16_t hs = 0;
                std::memcpy(&hs, bp, 2);
                const float16_t coef = static_cast<float16_t>(aval * static_cast<float>(hs));
                const float16x8_t vcoef = vdupq_n_f16(coef);

                const uint8x16_t nib = vld1q_u8(bp + 2);
                const int8x16_t q_lo = vaddq_s8(vreinterpretq_s8_u8(vandq_u8(nib, mask_lo)), bias_8);
                const int8x16_t q_hi = vaddq_s8(vreinterpretq_s8_u8(vshrq_n_u8(nib, 4)), bias_8);

                const int16x8_t s0 = vmovl_s8(vget_low_s8(q_lo));
                const int16x8_t s1 = vmovl_high_s8(q_lo);
                const int16x8_t s2 = vmovl_s8(vget_low_s8(q_hi));
                const int16x8_t s3 = vmovl_high_s8(q_hi);

                float16_t* ap = acc_f16 + static_cast<size_t>(b) * QK;
                vst1q_f16(ap + 0,  vfmaq_f16(vld1q_f16(ap + 0),  vcvtq_f16_s16(s0), vcoef));
                vst1q_f16(ap + 8,  vfmaq_f16(vld1q_f16(ap + 8),  vcvtq_f16_s16(s1), vcoef));
                vst1q_f16(ap + 16, vfmaq_f16(vld1q_f16(ap + 16), vcvtq_f16_s16(s2), vcoef));
                vst1q_f16(ap + 24, vfmaq_f16(vld1q_f16(ap + 24), vcvtq_f16_s16(s3), vcoef));
            }
        }
        float* op = out_f32 + static_cast<size_t>(tb0) * QK;
        for (int b = 0; b < tb_cnt; ++b) {
            const float16_t* ap = acc_f16 + static_cast<size_t>(b) * QK;
            float* dp = op + static_cast<size_t>(b) * QK;
            for (int k = 0; k < QK; k += 8) {
                const float16x8_t h8 = vld1q_f16(ap + k);
                vst1q_f32(dp + k + 0, vcvt_f32_f16(vget_low_f16(h8)));
                vst1q_f32(dp + k + 4, vcvt_f32_f16(vget_high_f16(h8)));
            }
        }
    }
#else
    std::memset(out_f32 + static_cast<size_t>(hb_start) * QK, 0,
                static_cast<size_t>(hb_end - hb_start) * QK * sizeof(float));
    for (int a = 0; a < n_active; ++a) {
        const float aval = active_val[a];
        if (aval == 0.0f) continue;
        const uint8_t* col_base = col_major_w + static_cast<size_t>(active_idx[a]) * stride_bytes;
        for (int b = hb_start; b < hb_end; ++b) {
            const uint8_t* bp = col_base + static_cast<size_t>(b) * Q4_1X_BLOCK_BYTES;
            uint16_t hs = 0;
            std::memcpy(&hs, bp, 2);
            const float coef = aval * f16_to_f32(hs);
            const uint8_t* nibs = bp + 2;
            float* op = out_f32 + static_cast<size_t>(b) * QK;
            for (int j = 0; j < 16; ++j) {
                const uint8_t bv = nibs[j];
                op[j]      += coef * static_cast<float>(static_cast<int>(bv & 0x0F) - 8);
                op[j + 16] += coef * static_cast<float>(static_cast<int>(bv >> 4) - 8);
            }
        }
    }
#endif
}



// Single-pass batched Column-Sparse accumulation:
//   out_batch[t * H + hb*32 .. (hb+1)*32) += sum_{i=0..n_cols-1} in_batch[t * n_cols + i] * W_col[i, hb]
// Reads each W_col[i, hb] block ONCE from DRAM for up to 8 tokens simultaneously (8 KB L1D FP16 tile).
inline void axpy_q4_0_col_batch(
    const uint8_t* col_major_w,
    const float* in_batch,
    int n_cols,
    int batch,
    float* out_batch,
    int h_blocks_total,
    int hb_start,
    int hb_end) {
    if (hb_start >= hb_end || batch <= 0 || n_cols <= 0) return;
    const size_t stride_bytes = static_cast<size_t>(h_blocks_total) * Q4_1X_BLOCK_BYTES;
    const int H = h_blocks_total * QK;

    for (int t0 = 0; t0 < batch; t0 += 8) {
        const int cur_b = std::min(8, batch - t0);
        const float* in_sub = in_batch + static_cast<size_t>(t0) * n_cols;
        float* out_sub = out_batch + static_cast<size_t>(t0) * H;
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
        const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
        const int8x16_t bias_8 = vdupq_n_s8(-8);
        constexpr int kTileBlocks = 16;  // 8 * 16 * 32 * 2B = 8 KB L1D-resident accumulators
        for (int tb0 = hb_start; tb0 < hb_end; tb0 += kTileBlocks) {
            const int tb_cnt = std::min(kTileBlocks, hb_end - tb0);
            float16_t acc_f16[8][kTileBlocks * QK];
            for (int t = 0; t < cur_b; ++t) {
                std::memset(acc_f16[t], 0, static_cast<size_t>(tb_cnt * QK) * sizeof(float16_t));
            }
            const size_t block_byte_off = static_cast<size_t>(tb0) * Q4_1X_BLOCK_BYTES;

            for (int i = 0; i < n_cols; ++i) {
                bool any_nz = false;
                for (int t = 0; t < cur_b; ++t) {
                    if (in_sub[static_cast<size_t>(t) * n_cols + i] != 0.0f) {
                        any_nz = true;
                        break;
                    }
                }
                if (!any_nz) continue;

                const uint8_t* cp = col_major_w + static_cast<size_t>(i) * stride_bytes + block_byte_off;
                if (i + 1 < n_cols) {
                    const uint8_t* np = col_major_w + static_cast<size_t>(i + 1) * stride_bytes + block_byte_off;
                    __builtin_prefetch(np, 0, 0);
                    if (tb_cnt > 14) __builtin_prefetch(np + 256, 0, 0);
                }

                for (int b = 0; b < tb_cnt; ++b) {
                    const uint8_t* bp = cp + static_cast<size_t>(b) * Q4_1X_BLOCK_BYTES;
                    float16_t hs = 0;
                    std::memcpy(&hs, bp, 2);
                    const float hs_f32 = static_cast<float>(hs);

                    const uint8x16_t nib = vld1q_u8(bp + 2);
                    const int8x16_t q_lo = vaddq_s8(vreinterpretq_s8_u8(vandq_u8(nib, mask_lo)), bias_8);
                    const int8x16_t q_hi = vaddq_s8(vreinterpretq_s8_u8(vshrq_n_u8(nib, 4)), bias_8);

                    const float16x8_t w0 = vcvtq_f16_s16(vmovl_s8(vget_low_s8(q_lo)));
                    const float16x8_t w1 = vcvtq_f16_s16(vmovl_high_s8(q_lo));
                    const float16x8_t w2 = vcvtq_f16_s16(vmovl_s8(vget_low_s8(q_hi)));
                    const float16x8_t w3 = vcvtq_f16_s16(vmovl_high_s8(q_hi));

                    for (int t = 0; t < cur_b; ++t) {
                        const float aval = in_sub[static_cast<size_t>(t) * n_cols + i];
                        if (aval == 0.0f) continue;
                        const float16x8_t vcoef = vdupq_n_f16(static_cast<float16_t>(aval * hs_f32));
                        float16_t* ap = acc_f16[t] + static_cast<size_t>(b) * QK;
                        vst1q_f16(ap + 0,  vfmaq_f16(vld1q_f16(ap + 0),  w0, vcoef));
                        vst1q_f16(ap + 8,  vfmaq_f16(vld1q_f16(ap + 8),  w1, vcoef));
                        vst1q_f16(ap + 16, vfmaq_f16(vld1q_f16(ap + 16), w2, vcoef));
                        vst1q_f16(ap + 24, vfmaq_f16(vld1q_f16(ap + 24), w3, vcoef));
                    }
                }
            }

            for (int t = 0; t < cur_b; ++t) {
                float* op = out_sub + static_cast<size_t>(t) * H + static_cast<size_t>(tb0) * QK;
                for (int b = 0; b < tb_cnt; ++b) {
                    const float16_t* ap = acc_f16[t] + static_cast<size_t>(b) * QK;
                    float* dp = op + static_cast<size_t>(b) * QK;
                    for (int k = 0; k < QK; k += 8) {
                        const float16x8_t h8 = vld1q_f16(ap + k);
                        vst1q_f32(dp + k + 0, vcvt_f32_f16(vget_low_f16(h8)));
                        vst1q_f32(dp + k + 4, vcvt_f32_f16(vget_high_f16(h8)));
                    }
                }
            }
        }
#else
        for (int t = 0; t < cur_b; ++t) {
            std::memset(out_sub + static_cast<size_t>(t) * H + static_cast<size_t>(hb_start) * QK, 0,
                        static_cast<size_t>(hb_end - hb_start) * QK * sizeof(float));
        }
        for (int i = 0; i < n_cols; ++i) {
            const uint8_t* col_base = col_major_w + static_cast<size_t>(i) * stride_bytes;
            for (int b = hb_start; b < hb_end; ++b) {
                const uint8_t* bp = col_base + static_cast<size_t>(b) * Q4_1X_BLOCK_BYTES;
                uint16_t hs = 0;
                std::memcpy(&hs, bp, 2);
                const float hs_f = f16_to_f32(hs);
                const uint8_t* nibs = bp + 2;
                for (int t = 0; t < cur_b; ++t) {
                    const float aval = in_sub[static_cast<size_t>(t) * n_cols + i];
                    if (aval == 0.0f) continue;
                    const float coef = aval * hs_f;
                    float* op = out_sub + static_cast<size_t>(t) * H + static_cast<size_t>(b) * QK;
                    for (int j = 0; j < 16; ++j) {
                        const uint8_t bv = nibs[j];
                        op[j]      += coef * static_cast<float>(static_cast<int>(bv & 0x0F) - 8);
                        op[j + 16] += coef * static_cast<float>(static_cast<int>(bv >> 4) - 8);
                    }
                }
            }
        }
#endif
    }
}

// 4-element Q8 packet for Group-4 Sparse SwiGLU w_up -> w_down projection
struct Q8G4Packet {
    float scale;
    int8_t q[4];
};

// Sparse Group-4 w_up GEMV + fused SiLU/GeGLU activation + Q8G4Packet quantization.
// Calls native 4-row SDOT Q4_0_4x kernel on active 4-neuron groups only (zero w_up repack).
inline void gemv_q4_0_4x_q8_indexed(
    const uint8_t* w_up_4x,
    const Q8Block* x_blocks,
    const float* act_gate,
    const int* active_groups,
    int k_start,
    int k_end,
    int cols,
    Q8G4Packet* out_packets) {
    const int num_blocks = (cols + QK - 1) / QK;
    const size_t group_stride = static_cast<size_t>(num_blocks) * Q4_4X_BLOCK_BYTES;
    for (int k = k_start; k < k_end; ++k) {
        if (k + 2 < k_end) {
#if defined(__GNUC__) || defined(__clang__)
            const int ng = active_groups[k + 2];
            __builtin_prefetch(w_up_4x + static_cast<size_t>(ng) * group_stride, 0, 0);
#endif
        }
        const int g = active_groups[k];
        float u[4];
        gemv_q4_0_4x_q8(w_up_4x + static_cast<size_t>(g) * group_stride, x_blocks, u, cols, 0, 1);
        const float* sg = act_gate + static_cast<size_t>(g) * 4;
        float v[4];
        float amax = 0.0f;
        for (int r = 0; r < 4; ++r) {
            v[r] = sg[r] * u[r];
            const float av = std::fabs(v[r]);
            if (av > amax) amax = av;
        }
        Q8G4Packet& pkt = out_packets[k];
        if (amax == 0.0f) {
            pkt.scale = 0.0f;
            pkt.q[0] = pkt.q[1] = pkt.q[2] = pkt.q[3] = 0;
        } else {
            pkt.scale = amax / 127.0f;
            const float inv = 127.0f / amax;
            for (int r = 0; r < 4; ++r) {
                const int qv = static_cast<int>(std::lrint(v[r] * inv));
                pkt.q[r] = static_cast<int8_t>(std::max(-127, std::min(127, qv)));
            }
        }
    }
}

// Sparse Group-4 SDOT AXPY for SwiGLU w_down in Q4_G4_SDOT layout:
// Layout: [tile = 0..H/64-1][g = 0..I/4-1][sub = 0..1], each sub = 72B (4x FP16 scales + 4x 16B nibbles).
// Each 16B nibble block j stores 8 H-rows x 4 I-cols: low nibbles = rows j*8+0..3, high = rows j*8+4..7.
inline void axpy_q4_g4_sdot(
    const uint8_t* g4_w,
    const float* row_scale,
    const int* active_groups,
    const Q8G4Packet* active_g4,
    int n_active_groups,
    int i_groups_total,
    float* out_f32,
    int tile_start,
    int tile_end) {
    if (tile_start >= tile_end) return;
    constexpr size_t kSubBytes = 72;
    constexpr size_t kGroupBytes = 144;  // 2 * 72B = 64 H-rows x 4 I-cols
    const size_t tile_stride = static_cast<size_t>(i_groups_total) * kGroupBytes;

    for (int tile = tile_start; tile < tile_end; ++tile) {
        const uint8_t* tile_base = g4_w + static_cast<size_t>(tile) * tile_stride;
        float* op = out_f32 + static_cast<size_t>(tile) * 64;
        const float* rsp = row_scale ? (row_scale + static_cast<size_t>(tile) * 64) : nullptr;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
        const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
        const int8x16_t bias_8 = vdupq_n_s8(-8);
        float32x4_t acc[16];
        for (int a = 0; a < 16; ++a) acc[a] = vdupq_n_f32(0.0f);

        for (int k = 0; k < n_active_groups; ++k) {
            const Q8G4Packet& pkt = active_g4[k];
            if (pkt.scale == 0.0f) continue;
            if (k + 4 < n_active_groups) {
                const uint8_t* np = tile_base + static_cast<size_t>(active_groups[k + 4]) * kGroupBytes;
                __builtin_prefetch(np, 0, 0);
                __builtin_prefetch(np + 64, 0, 0);
                __builtin_prefetch(np + 128, 0, 0);
            }
            const uint8_t* gp = tile_base + static_cast<size_t>(active_groups[k]) * kGroupBytes;
            int32_t q4 = 0;
            std::memcpy(&q4, pkt.q, 4);
            const int8x16_t vq = vreinterpretq_s8_s32(vdupq_n_s32(q4));
            const float32x4_t vsv = vdupq_n_f32(pkt.scale);

            auto accum_sub = [&](const uint8_t* bp, int acc_base) {
                const float32x4_t sw = vcvt_f32_f16(vld1_f16(reinterpret_cast<const float16_t*>(bp)));
                const float32x4_t sc = vmulq_f32(sw, vsv);
                const uint8x16_t b0 = vld1q_u8(bp + 8);
                const uint8x16_t b1 = vld1q_u8(bp + 24);
                const uint8x16_t b2 = vld1q_u8(bp + 40);
                const uint8x16_t b3 = vld1q_u8(bp + 56);

                auto step_j = [&](uint8x16_t bx, int out_off, int lane_idx) {
                    const int8x16_t w_lo = vaddq_s8(vreinterpretq_s8_u8(vandq_u8(bx, mask_lo)), bias_8);
                    const int8x16_t w_hi = vaddq_s8(vreinterpretq_s8_u8(vshrq_n_u8(bx, 4)), bias_8);
                    const int32x4_t d_lo = vdotq_s32(vdupq_n_s32(0), w_lo, vq);
                    const int32x4_t d_hi = vdotq_s32(vdupq_n_s32(0), w_hi, vq);
                    const float32x4_t vs = (lane_idx == 0) ? vdupq_laneq_f32(sc, 0)
                                         : (lane_idx == 1) ? vdupq_laneq_f32(sc, 1)
                                         : (lane_idx == 2) ? vdupq_laneq_f32(sc, 2)
                                                           : vdupq_laneq_f32(sc, 3);
                    acc[out_off + 0] = vfmaq_f32(acc[out_off + 0], vcvtq_f32_s32(d_lo), vs);
                    acc[out_off + 1] = vfmaq_f32(acc[out_off + 1], vcvtq_f32_s32(d_hi), vs);
                };
                step_j(b0, acc_base + 0, 0);
                step_j(b1, acc_base + 2, 1);
                step_j(b2, acc_base + 4, 2);
                step_j(b3, acc_base + 6, 3);
            };
            accum_sub(gp, 0);
            accum_sub(gp + kSubBytes, 8);
        }

        if (rsp) {
            for (int a = 0; a < 16; ++a) {
                vst1q_f32(op + a * 4, vmulq_f32(acc[a], vld1q_f32(rsp + a * 4)));
            }
        } else {
            for (int a = 0; a < 16; ++a) {
                vst1q_f32(op + a * 4, acc[a]);
            }
        }
#else
        std::memset(op, 0, 64 * sizeof(float));
        for (int k = 0; k < n_active_groups; ++k) {
            const Q8G4Packet& pkt = active_g4[k];
            if (pkt.scale == 0.0f) continue;
            const uint8_t* gp = tile_base + static_cast<size_t>(active_groups[k]) * kGroupBytes;
            for (int sub = 0; sub < 2; ++sub) {
                const uint8_t* bp = gp + static_cast<size_t>(sub) * kSubBytes;
                uint16_t hs[4]{};
                std::memcpy(hs, bp, sizeof(hs));
                for (int j = 0; j < 4; ++j) {
                    const float sc = f16_to_f32(hs[j]) * pkt.scale;
                    const uint8_t* nibs = bp + 8 + static_cast<size_t>(j) * 16;
                    const int h_base = sub * 32 + j * 8;
                    for (int hl = 0; hl < 4; ++hl) {
                        int32_t d_lo = 0;
                        int32_t d_hi = 0;
                        for (int c = 0; c < 4; ++c) {
                            const uint8_t bv = nibs[hl * 4 + c];
                            const int qc = static_cast<int>(pkt.q[c]);
                            d_lo += (static_cast<int>(bv & 0x0F) - 8) * qc;
                            d_hi += (static_cast<int>(bv >> 4) - 8) * qc;
                        }
                        op[h_base + hl]     += static_cast<float>(d_lo) * sc;
                        op[h_base + 4 + hl] += static_cast<float>(d_hi) * sc;
                    }
                }
            }
        }
        if (rsp) {
            for (int h = 0; h < 64; ++h) op[h] *= rsp[h];
        }
#endif
    }
}

// Quantizes dense SwiGLU/GeGLU intermediate vectors [batch * I] into Q8G4Packet [batch * i_groups].
inline void prequantize_rows_to_q8_g4(
    const float* x_batch,
    int batch,
    int intermediate_size,
    std::vector<Q8G4Packet>& out_packets) {
    const int i_groups = intermediate_size / 4;
    out_packets.resize(static_cast<size_t>(batch) * i_groups);
    for (int t = 0; t < batch; ++t) {
        const float* src = x_batch + static_cast<size_t>(t) * intermediate_size;
        Q8G4Packet* dst = out_packets.data() + static_cast<size_t>(t) * i_groups;
        for (int g = 0; g < i_groups; ++g) {
            const float* sg = src + static_cast<size_t>(g) * 4;
            float amax = 0.0f;
            for (int r = 0; r < 4; ++r) {
                const float av = std::fabs(sg[r]);
                if (av > amax) amax = av;
            }
            if (amax == 0.0f) {
                dst[g].scale = 0.0f;
                dst[g].q[0] = dst[g].q[1] = dst[g].q[2] = dst[g].q[3] = 0;
            } else {
                dst[g].scale = amax / 127.0f;
                const float inv = 127.0f / amax;
                for (int r = 0; r < 4; ++r) {
                    const int qv = static_cast<int>(std::lrint(sg[r] * inv));
                    dst[g].q[r] = static_cast<int8_t>(std::max(-127, std::min(127, qv)));
                }
            }
        }
    }
}

// Batched Dense GEMM on Q4_G4_SDOT weights (B = 1..8 tokens per single weight read for prefill).
inline void gemm_q4_g4_sdot_batch(
    const uint8_t* g4_w,
    const float* row_scale,
    const Q8G4Packet* x_g4_batch,  // [batch * i_groups_total]
    float* out_batch,              // [batch * H]
    int H,
    int i_groups_total,
    int batch,
    int tile_start,
    int tile_end) {
    if (tile_start >= tile_end || batch <= 0) return;
    constexpr size_t kSubBytes = 72;
    constexpr size_t kGroupBytes = 144;
    const size_t tile_stride = static_cast<size_t>(i_groups_total) * kGroupBytes;

    for (int t0 = 0; t0 < batch; t0 += 4) {
        const int bn = std::min(4, batch - t0);
        const Q8G4Packet* xb = x_g4_batch + static_cast<size_t>(t0) * i_groups_total;
        float* ob = out_batch + static_cast<size_t>(t0) * H;

        for (int tile = tile_start; tile < tile_end; ++tile) {
            const uint8_t* tile_base = g4_w + static_cast<size_t>(tile) * tile_stride;
            const float* rsp = row_scale ? (row_scale + static_cast<size_t>(tile) * 64) : nullptr;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
            const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
            const int8x16_t bias_8 = vdupq_n_s8(-8);
            for (int sub = 0; sub < 2; ++sub) {
                float32x4_t acc[4][8];
                for (int t = 0; t < bn; ++t) {
                    for (int a = 0; a < 8; ++a) acc[t][a] = vdupq_n_f32(0.0f);
                }
                const size_t sub_off = static_cast<size_t>(sub) * kSubBytes;
                for (int g = 0; g < i_groups_total; ++g) {
                    const uint8_t* bp = tile_base + static_cast<size_t>(g) * kGroupBytes + sub_off;
                    if (g + 4 < i_groups_total) {
                        __builtin_prefetch(tile_base + static_cast<size_t>(g + 4) * kGroupBytes + sub_off, 0, 0);
                    }
                    const float32x4_t sw = vcvt_f32_f16(vld1_f16(reinterpret_cast<const float16_t*>(bp)));
                    const uint8x16_t b0 = vld1q_u8(bp + 8);
                    const uint8x16_t b1 = vld1q_u8(bp + 24);
                    const uint8x16_t b2 = vld1q_u8(bp + 40);
                    const uint8x16_t b3 = vld1q_u8(bp + 56);

                    const int8x16_t w0_lo = vaddq_s8(vreinterpretq_s8_u8(vandq_u8(b0, mask_lo)), bias_8);
                    const int8x16_t w0_hi = vaddq_s8(vreinterpretq_s8_u8(vshrq_n_u8(b0, 4)), bias_8);
                    const int8x16_t w1_lo = vaddq_s8(vreinterpretq_s8_u8(vandq_u8(b1, mask_lo)), bias_8);
                    const int8x16_t w1_hi = vaddq_s8(vreinterpretq_s8_u8(vshrq_n_u8(b1, 4)), bias_8);
                    const int8x16_t w2_lo = vaddq_s8(vreinterpretq_s8_u8(vandq_u8(b2, mask_lo)), bias_8);
                    const int8x16_t w2_hi = vaddq_s8(vreinterpretq_s8_u8(vshrq_n_u8(b2, 4)), bias_8);
                    const int8x16_t w3_lo = vaddq_s8(vreinterpretq_s8_u8(vandq_u8(b3, mask_lo)), bias_8);
                    const int8x16_t w3_hi = vaddq_s8(vreinterpretq_s8_u8(vshrq_n_u8(b3, 4)), bias_8);

                    for (int t = 0; t < bn; ++t) {
                        const Q8G4Packet& pkt = xb[static_cast<size_t>(t) * i_groups_total + g];
                        if (pkt.scale == 0.0f) continue;
                        int32_t q4 = 0;
                        std::memcpy(&q4, pkt.q, 4);
                        const int8x16_t vq = vreinterpretq_s8_s32(vdupq_n_s32(q4));
                        const float32x4_t sc = vmulq_f32(sw, vdupq_n_f32(pkt.scale));

                        const float32x4_t s0 = vdupq_laneq_f32(sc, 0);
                        acc[t][0] = vfmaq_f32(acc[t][0], vcvtq_f32_s32(vdotq_s32(vdupq_n_s32(0), w0_lo, vq)), s0);
                        acc[t][1] = vfmaq_f32(acc[t][1], vcvtq_f32_s32(vdotq_s32(vdupq_n_s32(0), w0_hi, vq)), s0);
                        const float32x4_t s1 = vdupq_laneq_f32(sc, 1);
                        acc[t][2] = vfmaq_f32(acc[t][2], vcvtq_f32_s32(vdotq_s32(vdupq_n_s32(0), w1_lo, vq)), s1);
                        acc[t][3] = vfmaq_f32(acc[t][3], vcvtq_f32_s32(vdotq_s32(vdupq_n_s32(0), w1_hi, vq)), s1);
                        const float32x4_t s2 = vdupq_laneq_f32(sc, 2);
                        acc[t][4] = vfmaq_f32(acc[t][4], vcvtq_f32_s32(vdotq_s32(vdupq_n_s32(0), w2_lo, vq)), s2);
                        acc[t][5] = vfmaq_f32(acc[t][5], vcvtq_f32_s32(vdotq_s32(vdupq_n_s32(0), w2_hi, vq)), s2);
                        const float32x4_t s3 = vdupq_laneq_f32(sc, 3);
                        acc[t][6] = vfmaq_f32(acc[t][6], vcvtq_f32_s32(vdotq_s32(vdupq_n_s32(0), w3_lo, vq)), s3);
                        acc[t][7] = vfmaq_f32(acc[t][7], vcvtq_f32_s32(vdotq_s32(vdupq_n_s32(0), w3_hi, vq)), s3);
                    }
                }
                const float* rs_sub = rsp ? (rsp + sub * 32) : nullptr;
                for (int t = 0; t < bn; ++t) {
                    float* dst = ob + static_cast<size_t>(t) * H + static_cast<size_t>(tile) * 64 + sub * 32;
                    if (rs_sub) {
                        for (int a = 0; a < 8; ++a) {
                            vst1q_f32(dst + a * 4, vmulq_f32(acc[t][a], vld1q_f32(rs_sub + a * 4)));
                        }
                    } else {
                        for (int a = 0; a < 8; ++a) {
                            vst1q_f32(dst + a * 4, acc[t][a]);
                        }
                    }
                }
            }
#else
            for (int t = 0; t < bn; ++t) {
                float* op = ob + static_cast<size_t>(t) * H + static_cast<size_t>(tile) * 64;
                std::memset(op, 0, 64 * sizeof(float));
                const Q8G4Packet* x_t = xb + static_cast<size_t>(t) * i_groups_total;
                for (int g = 0; g < i_groups_total; ++g) {
                    const Q8G4Packet& pkt = x_t[g];
                    if (pkt.scale == 0.0f) continue;
                    const uint8_t* gp = tile_base + static_cast<size_t>(g) * kGroupBytes;
                    for (int sub = 0; sub < 2; ++sub) {
                        const uint8_t* bp = gp + static_cast<size_t>(sub) * kSubBytes;
                        uint16_t hs[4]{};
                        std::memcpy(hs, bp, sizeof(hs));
                        for (int j = 0; j < 4; ++j) {
                            const float sc = f16_to_f32(hs[j]) * pkt.scale;
                            const uint8_t* nibs = bp + 8 + static_cast<size_t>(j) * 16;
                            const int h_base = sub * 32 + j * 8;
                            for (int hl = 0; hl < 4; ++hl) {
                                int32_t d_lo = 0;
                                int32_t d_hi = 0;
                                for (int c = 0; c < 4; ++c) {
                                    const uint8_t bv = nibs[hl * 4 + c];
                                    const int qc = static_cast<int>(pkt.q[c]);
                                    d_lo += (static_cast<int>(bv & 0x0F) - 8) * qc;
                                    d_hi += (static_cast<int>(bv >> 4) - 8) * qc;
                                }
                                op[h_base + hl]     += static_cast<float>(d_lo) * sc;
                                op[h_base + 4 + hl] += static_cast<float>(d_hi) * sc;
                            }
                        }
                    }
                }
                if (rsp) {
                    for (int h = 0; h < 64; ++h) op[h] *= rsp[h];
                }
            }
#endif
        }
    }
}

}  // namespace qtensor::kernels
