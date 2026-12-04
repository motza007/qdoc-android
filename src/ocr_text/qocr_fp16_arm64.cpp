#include <algorithm>
#include <cstdint>
#include <vector>

#include "../core/hybrid_scheduler.hpp"

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace qtensor::ocr::text::detail {

#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
namespace {

inline void pack_f32_rows_to_f16(int rows, int cols, const float* src, int src_stride, float16_t* dst) {
    for (int r = 0; r < rows; ++r) {
        const float* sr = src + static_cast<size_t>(r) * src_stride;
        float16_t* dr = dst + static_cast<size_t>(r) * cols;
        int c = 0;
        for (; c + 8 <= cols; c += 8) {
            vst1_f16(dr + c, vcvt_f16_f32(vld1q_f32(sr + c)));
            vst1_f16(dr + c + 4, vcvt_f16_f32(vld1q_f32(sr + c + 4)));
        }
        for (; c + 4 <= cols; c += 4) {
            vst1_f16(dr + c, vcvt_f16_f32(vld1q_f32(sr + c)));
        }
        for (; c < cols; ++c) {
            dr[c] = static_cast<float16_t>(sr[c]);
        }
    }
}

}  // namespace

void sgemm_nn_f16_arm64(int M, int N, int K, const float* A, int lda, const float* B, int ldb,
                        float* C, int ldc, const float* bias, qtensor::PersistentThreadPool* pool) {
    constexpr int NB = 64;
    constexpr int KB_ACC = 64;
    const int n_tiles = (N + NB - 1) / NB;
    const int m_blocks = (M + 3) / 4;

    auto run_mb_range_f16 = [&](int mb0, int mb1, int n0, int nlen, const float16_t* b_buf) {
        thread_local std::vector<float16_t> a_pack_f16;
        a_pack_f16.resize(static_cast<size_t>(4) * K);
        float16_t* ap0 = a_pack_f16.data();
        float16_t* ap1 = ap0 + K;
        float16_t* ap2 = ap1 + K;
        float16_t* ap3 = ap2 + K;

        for (int mb = mb0; mb < mb1; ++mb) {
            const int m0 = mb * 4;
            const int m1 = std::min(m0 + 4, M);
            const int rows = m1 - m0;
            if (rows == 4) {
                pack_f32_rows_to_f16(4, K, A + static_cast<size_t>(m0) * lda, lda, ap0);
                float* c0 = C + static_cast<size_t>(m0 + 0) * ldc + n0;
                float* c1 = C + static_cast<size_t>(m0 + 1) * ldc + n0;
                float* c2 = C + static_cast<size_t>(m0 + 2) * ldc + n0;
                float* c3 = C + static_cast<size_t>(m0 + 3) * ldc + n0;
                const float b_0 = bias ? bias[m0 + 0] : 0.0f;
                const float b_1 = bias ? bias[m0 + 1] : 0.0f;
                const float b_2 = bias ? bias[m0 + 2] : 0.0f;
                const float b_3 = bias ? bias[m0 + 3] : 0.0f;

                int n = 0;
                for (; n + 16 <= nlen; n += 16) {
                    float32x4_t f00 = vdupq_n_f32(b_0), f01 = f00, f02 = f00, f03 = f00;
                    float32x4_t f10 = vdupq_n_f32(b_1), f11 = f10, f12 = f10, f13 = f10;
                    float32x4_t f20 = vdupq_n_f32(b_2), f21 = f20, f22 = f20, f23 = f20;
                    float32x4_t f30 = vdupq_n_f32(b_3), f31 = f30, f32 = f30, f33 = f30;
                    for (int kb = 0; kb < K; kb += KB_ACC) {
                        const int kend = std::min(K, kb + KB_ACC);
                        float16x8_t acc00 = vdupq_n_f16(0), acc01 = acc00;
                        float16x8_t acc10 = vdupq_n_f16(0), acc11 = acc10;
                        float16x8_t acc20 = vdupq_n_f16(0), acc21 = acc20;
                        float16x8_t acc30 = vdupq_n_f16(0), acc31 = acc30;
                        const float16_t* bp = b_buf + static_cast<size_t>(kb) * nlen + n;
                        int k = kb;
                        for (; k + 4 <= kend; k += 4, bp += 4 * nlen) {
                            __builtin_prefetch(bp + 4 * nlen);
                            const float16x4_t va0 = vld1_f16(ap0 + k);
                            const float16x4_t va1 = vld1_f16(ap1 + k);
                            const float16x4_t va2 = vld1_f16(ap2 + k);
                            const float16x4_t va3 = vld1_f16(ap3 + k);
                            {
                                const float16x8_t vb0 = vld1q_f16(bp);
                                const float16x8_t vb1 = vld1q_f16(bp + 8);
                                acc00 = vfmaq_lane_f16(acc00, vb0, va0, 0); acc01 = vfmaq_lane_f16(acc01, vb1, va0, 0);
                                acc10 = vfmaq_lane_f16(acc10, vb0, va1, 0); acc11 = vfmaq_lane_f16(acc11, vb1, va1, 0);
                                acc20 = vfmaq_lane_f16(acc20, vb0, va2, 0); acc21 = vfmaq_lane_f16(acc21, vb1, va2, 0);
                                acc30 = vfmaq_lane_f16(acc30, vb0, va3, 0); acc31 = vfmaq_lane_f16(acc31, vb1, va3, 0);
                            }
                            {
                                const float16x8_t vb0 = vld1q_f16(bp + nlen);
                                const float16x8_t vb1 = vld1q_f16(bp + nlen + 8);
                                acc00 = vfmaq_lane_f16(acc00, vb0, va0, 1); acc01 = vfmaq_lane_f16(acc01, vb1, va0, 1);
                                acc10 = vfmaq_lane_f16(acc10, vb0, va1, 1); acc11 = vfmaq_lane_f16(acc11, vb1, va1, 1);
                                acc20 = vfmaq_lane_f16(acc20, vb0, va2, 1); acc21 = vfmaq_lane_f16(acc21, vb1, va2, 1);
                                acc30 = vfmaq_lane_f16(acc30, vb0, va3, 1); acc31 = vfmaq_lane_f16(acc31, vb1, va3, 1);
                            }
                            {
                                const float16x8_t vb0 = vld1q_f16(bp + 2 * nlen);
                                const float16x8_t vb1 = vld1q_f16(bp + 2 * nlen + 8);
                                acc00 = vfmaq_lane_f16(acc00, vb0, va0, 2); acc01 = vfmaq_lane_f16(acc01, vb1, va0, 2);
                                acc10 = vfmaq_lane_f16(acc10, vb0, va1, 2); acc11 = vfmaq_lane_f16(acc11, vb1, va1, 2);
                                acc20 = vfmaq_lane_f16(acc20, vb0, va2, 2); acc21 = vfmaq_lane_f16(acc21, vb1, va2, 2);
                                acc30 = vfmaq_lane_f16(acc30, vb0, va3, 2); acc31 = vfmaq_lane_f16(acc31, vb1, va3, 2);
                            }
                            {
                                const float16x8_t vb0 = vld1q_f16(bp + 3 * nlen);
                                const float16x8_t vb1 = vld1q_f16(bp + 3 * nlen + 8);
                                acc00 = vfmaq_lane_f16(acc00, vb0, va0, 3); acc01 = vfmaq_lane_f16(acc01, vb1, va0, 3);
                                acc10 = vfmaq_lane_f16(acc10, vb0, va1, 3); acc11 = vfmaq_lane_f16(acc11, vb1, va1, 3);
                                acc20 = vfmaq_lane_f16(acc20, vb0, va2, 3); acc21 = vfmaq_lane_f16(acc21, vb1, va2, 3);
                                acc30 = vfmaq_lane_f16(acc30, vb0, va3, 3); acc31 = vfmaq_lane_f16(acc31, vb1, va3, 3);
                            }
                        }
                        for (; k < kend; ++k, bp += nlen) {
                            const float16x8_t vb0 = vld1q_f16(bp);
                            const float16x8_t vb1 = vld1q_f16(bp + 8);
                            acc00 = vfmaq_n_f16(acc00, vb0, ap0[k]); acc01 = vfmaq_n_f16(acc01, vb1, ap0[k]);
                            acc10 = vfmaq_n_f16(acc10, vb0, ap1[k]); acc11 = vfmaq_n_f16(acc11, vb1, ap1[k]);
                            acc20 = vfmaq_n_f16(acc20, vb0, ap2[k]); acc21 = vfmaq_n_f16(acc21, vb1, ap2[k]);
                            acc30 = vfmaq_n_f16(acc30, vb0, ap3[k]); acc31 = vfmaq_n_f16(acc31, vb1, ap3[k]);
                        }
                        f00 = vaddq_f32(f00, vcvt_f32_f16(vget_low_f16(acc00)));
                        f01 = vaddq_f32(f01, vcvt_f32_f16(vget_high_f16(acc00)));
                        f02 = vaddq_f32(f02, vcvt_f32_f16(vget_low_f16(acc01)));
                        f03 = vaddq_f32(f03, vcvt_f32_f16(vget_high_f16(acc01)));
                        f10 = vaddq_f32(f10, vcvt_f32_f16(vget_low_f16(acc10)));
                        f11 = vaddq_f32(f11, vcvt_f32_f16(vget_high_f16(acc10)));
                        f12 = vaddq_f32(f12, vcvt_f32_f16(vget_low_f16(acc11)));
                        f13 = vaddq_f32(f13, vcvt_f32_f16(vget_high_f16(acc11)));
                        f20 = vaddq_f32(f20, vcvt_f32_f16(vget_low_f16(acc20)));
                        f21 = vaddq_f32(f21, vcvt_f32_f16(vget_high_f16(acc20)));
                        f22 = vaddq_f32(f22, vcvt_f32_f16(vget_low_f16(acc21)));
                        f23 = vaddq_f32(f23, vcvt_f32_f16(vget_high_f16(acc21)));
                        f30 = vaddq_f32(f30, vcvt_f32_f16(vget_low_f16(acc30)));
                        f31 = vaddq_f32(f31, vcvt_f32_f16(vget_high_f16(acc30)));
                        f32 = vaddq_f32(f32, vcvt_f32_f16(vget_low_f16(acc31)));
                        f33 = vaddq_f32(f33, vcvt_f32_f16(vget_high_f16(acc31)));
                    }
                    vst1q_f32(c0 + n, f00); vst1q_f32(c0 + n + 4, f01); vst1q_f32(c0 + n + 8, f02); vst1q_f32(c0 + n + 12, f03);
                    vst1q_f32(c1 + n, f10); vst1q_f32(c1 + n + 4, f11); vst1q_f32(c1 + n + 8, f12); vst1q_f32(c1 + n + 12, f13);
                    vst1q_f32(c2 + n, f20); vst1q_f32(c2 + n + 4, f21); vst1q_f32(c2 + n + 8, f22); vst1q_f32(c2 + n + 12, f23);
                    vst1q_f32(c3 + n, f30); vst1q_f32(c3 + n + 4, f31); vst1q_f32(c3 + n + 8, f32); vst1q_f32(c3 + n + 12, f33);
                }
                for (; n < nlen; ++n) {
                    float s0 = b_0, s1 = b_1, s2 = b_2, s3 = b_3;
                    const float16_t* bp = b_buf + n;
                    for (int k = 0; k < K; ++k, bp += nlen) {
                        const float bv = static_cast<float>(*bp);
                        s0 += static_cast<float>(ap0[k]) * bv;
                        s1 += static_cast<float>(ap1[k]) * bv;
                        s2 += static_cast<float>(ap2[k]) * bv;
                        s3 += static_cast<float>(ap3[k]) * bv;
                    }
                    c0[n] = s0; c1[n] = s1; c2[n] = s2; c3[n] = s3;
                }
            } else {
                for (int m = m0; m < m1; ++m) {
                    pack_f32_rows_to_f16(1, K, A + static_cast<size_t>(m) * lda, lda, ap0);
                    float* cm = C + static_cast<size_t>(m) * ldc + n0;
                    const float bv = bias ? bias[m] : 0.0f;
                    int n = 0;
                    for (; n + 8 <= nlen; n += 8) {
                        float32x4_t f0 = vdupq_n_f32(bv), f1 = f0;
                        for (int kb = 0; kb < K; kb += KB_ACC) {
                            const int kend = std::min(K, kb + KB_ACC);
                            float16x8_t acc = vdupq_n_f16(0);
                            const float16_t* bp = b_buf + static_cast<size_t>(kb) * nlen + n;
                            for (int k = kb; k < kend; ++k, bp += nlen) {
                                acc = vfmaq_n_f16(acc, vld1q_f16(bp), ap0[k]);
                            }
                            f0 = vaddq_f32(f0, vcvt_f32_f16(vget_low_f16(acc)));
                            f1 = vaddq_f32(f1, vcvt_f32_f16(vget_high_f16(acc)));
                        }
                        vst1q_f32(cm + n, f0);
                        vst1q_f32(cm + n + 4, f1);
                    }
                    for (; n < nlen; ++n) {
                        float s = bv;
                        const float16_t* bp = b_buf + n;
                        for (int k = 0; k < K; ++k, bp += nlen) {
                            s += static_cast<float>(ap0[k]) * static_cast<float>(*bp);
                        }
                        cm[n] = s;
                    }
                }
            }
        }
    };

    auto run_ntiles_f16 = [&](int nt0, int nt1) {
        thread_local std::vector<float16_t> b_pack_f16;
        for (int nt = nt0; nt < nt1; ++nt) {
            const int n0 = nt * NB;
            const int n1 = std::min(n0 + NB, N);
            const int nlen = n1 - n0;
            b_pack_f16.resize(static_cast<size_t>(K) * nlen);
            pack_f32_rows_to_f16(K, nlen, B + n0, ldb, b_pack_f16.data());
            run_mb_range_f16(0, m_blocks, n0, nlen, b_pack_f16.data());
        }
    };

    if (static_cast<int64_t>(M) * N * K >= 131072 && n_tiles >= 4 && pool && pool->size() > 1) {
        pool->parallel_for(0, n_tiles, run_ntiles_f16);
    } else if (static_cast<int64_t>(M) * N * K >= 131072 && m_blocks >= 4 && pool && pool->size() > 1) {
        thread_local std::vector<float16_t> b_shared_f16;
        for (int nt = 0; nt < n_tiles; ++nt) {
            const int n0 = nt * NB;
            const int n1 = std::min(n0 + NB, N);
            const int nlen = n1 - n0;
            b_shared_f16.resize(static_cast<size_t>(K) * nlen);
            pack_f32_rows_to_f16(K, nlen, B + n0, ldb, b_shared_f16.data());
            const float16_t* b_ptr = b_shared_f16.data();
            pool->parallel_for(0, m_blocks, [&, b_ptr](int mb0, int mb1) {
                run_mb_range_f16(mb0, mb1, n0, nlen, b_ptr);
            });
        }
    } else {
        run_ntiles_f16(0, n_tiles);
    }
}
#endif

}  // namespace qtensor::ocr::text::detail
