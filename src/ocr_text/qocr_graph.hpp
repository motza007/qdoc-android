#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "../core/device_caps.hpp"
#include "../core/hybrid_scheduler.hpp"

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#elif defined(__AVX2__)
#include <immintrin.h>
#endif

namespace qtensor::ocr::text {

enum class OpType : uint32_t {
    Conv = 0,
    ConvTranspose = 1,
    Add = 2,
    Mul = 3,
    Div = 4,
    Erf = 5,
    Relu = 6,
    Sigmoid = 7,
    HardSigmoid = 8,
    HardSwish = 9,
    MaxPool = 10,
    AveragePool = 11,
    GlobalAveragePool = 12,
    ReduceMean = 13,
    Resize = 14,
    Concat = 15,
    MatMul = 16,
    Gemm = 17,
    Softmax = 18,
    Squeeze = 19,
    Transpose = 20,
    Flatten = 21,
    Gather = 22,
    Cast = 23,
    Sqrt = 24,
    Reshape = 25,
    Split = 26,
};

struct NodeAttrs {
    int32_t strides[2] = {1, 1};
    int32_t dilations[2] = {1, 1};
    int32_t pads[4] = {0, 0, 0, 0};
    int32_t kernel_shape[2] = {0, 0};
    int32_t group = 1;
    int32_t auto_pad = 0;  // 0=NOTSET, 1=SAME_UPPER
    int32_t axis = 0;
    int32_t keepdims = 1;
    int32_t transA = 0;
    int32_t transB = 0;
    int32_t count_include_pad = 1;
    int32_t perm[4] = {0, 1, 2, 3};
    int32_t reserved[3] = {0, 0, 0};
    float alpha = 1.0f;
    float beta = 1.0f;
};
static_assert(sizeof(NodeAttrs) == 104, "NodeAttrs must match export_openthai_text.py");

struct RuntimeTensor {
    uint32_t dtype = 1;
    std::vector<int64_t> dims;
    std::vector<float> f32;
    std::vector<int64_t> i64;

    size_t numel() const {
        if (dims.empty()) return dtype == 7 ? i64.size() : f32.size();
        size_t n = 1;
        for (int64_t d : dims) n *= static_cast<size_t>(std::max<int64_t>(0, d));
        return n;
    }
};

struct StaticTensor : public RuntimeTensor {
    bool is_static = false;
};

struct GraphNode {
    OpType op = OpType::Add;
    std::vector<uint32_t> inputs;
    std::vector<uint32_t> outputs;
    NodeAttrs attrs{};
};

struct QOcrGraph {
    std::string name;
    std::vector<uint32_t> input_ids;
    std::vector<uint32_t> output_ids;
    std::vector<StaticTensor> tensors;
    std::vector<GraphNode> nodes;
};

namespace detail {

inline void sgemm_nn(int M, int N, int K, const float* A, int lda, const float* B, int ldb,
                     float* C, int ldc, const float* bias, qtensor::PersistentThreadPool* pool) {
    constexpr int NB = 64;
    const int n_tiles = (N + NB - 1) / NB;
    const int m_blocks = (M + 3) / 4;

    auto run_mb_range = [&](int mb0, int mb1, int n0, int nlen, const float* b_buf) {
        for (int mb = mb0; mb < mb1; ++mb) {
            const int m0 = mb * 4;
            const int m1 = std::min(m0 + 4, M);
            const int rows = m1 - m0;
#if defined(__aarch64__)
            if (rows == 4) {
                const float* a0 = A + static_cast<size_t>(m0 + 0) * lda;
                const float* a1 = A + static_cast<size_t>(m0 + 1) * lda;
                const float* a2 = A + static_cast<size_t>(m0 + 2) * lda;
                const float* a3 = A + static_cast<size_t>(m0 + 3) * lda;
                float* c0 = C + static_cast<size_t>(m0 + 0) * ldc + n0;
                float* c1 = C + static_cast<size_t>(m0 + 1) * ldc + n0;
                float* c2 = C + static_cast<size_t>(m0 + 2) * ldc + n0;
                float* c3 = C + static_cast<size_t>(m0 + 3) * ldc + n0;
                const float b_0 = bias ? bias[m0 + 0] : 0.0f;
                const float b_1 = bias ? bias[m0 + 1] : 0.0f;
                const float b_2 = bias ? bias[m0 + 2] : 0.0f;
                const float b_3 = bias ? bias[m0 + 3] : 0.0f;

                int n = 0;
                for (; n + 8 <= nlen; n += 8) {
                    float32x4_t acc00 = vdupq_n_f32(b_0), acc01 = vdupq_n_f32(b_0);
                    float32x4_t acc10 = vdupq_n_f32(b_1), acc11 = vdupq_n_f32(b_1);
                    float32x4_t acc20 = vdupq_n_f32(b_2), acc21 = vdupq_n_f32(b_2);
                    float32x4_t acc30 = vdupq_n_f32(b_3), acc31 = vdupq_n_f32(b_3);
                    const float* bp = b_buf + n;
                    int k = 0;
                    for (; k + 4 <= K; k += 4, bp += 4 * nlen) {
                        __builtin_prefetch(bp + 4 * nlen);
                        const float32x4_t va0 = vld1q_f32(a0 + k);
                        const float32x4_t va1 = vld1q_f32(a1 + k);
                        const float32x4_t va2 = vld1q_f32(a2 + k);
                        const float32x4_t va3 = vld1q_f32(a3 + k);
                        {
                            const float32x4_t vb0 = vld1q_f32(bp);
                            const float32x4_t vb1 = vld1q_f32(bp + 4);
                            acc00 = vfmaq_laneq_f32(acc00, vb0, va0, 0); acc01 = vfmaq_laneq_f32(acc01, vb1, va0, 0);
                            acc10 = vfmaq_laneq_f32(acc10, vb0, va1, 0); acc11 = vfmaq_laneq_f32(acc11, vb1, va1, 0);
                            acc20 = vfmaq_laneq_f32(acc20, vb0, va2, 0); acc21 = vfmaq_laneq_f32(acc21, vb1, va2, 0);
                            acc30 = vfmaq_laneq_f32(acc30, vb0, va3, 0); acc31 = vfmaq_laneq_f32(acc31, vb1, va3, 0);
                        }
                        {
                            const float32x4_t vb0 = vld1q_f32(bp + nlen);
                            const float32x4_t vb1 = vld1q_f32(bp + nlen + 4);
                            acc00 = vfmaq_laneq_f32(acc00, vb0, va0, 1); acc01 = vfmaq_laneq_f32(acc01, vb1, va0, 1);
                            acc10 = vfmaq_laneq_f32(acc10, vb0, va1, 1); acc11 = vfmaq_laneq_f32(acc11, vb1, va1, 1);
                            acc20 = vfmaq_laneq_f32(acc20, vb0, va2, 1); acc21 = vfmaq_laneq_f32(acc21, vb1, va2, 1);
                            acc30 = vfmaq_laneq_f32(acc30, vb0, va3, 1); acc31 = vfmaq_laneq_f32(acc31, vb1, va3, 1);
                        }
                        {
                            const float32x4_t vb0 = vld1q_f32(bp + 2 * nlen);
                            const float32x4_t vb1 = vld1q_f32(bp + 2 * nlen + 4);
                            acc00 = vfmaq_laneq_f32(acc00, vb0, va0, 2); acc01 = vfmaq_laneq_f32(acc01, vb1, va0, 2);
                            acc10 = vfmaq_laneq_f32(acc10, vb0, va1, 2); acc11 = vfmaq_laneq_f32(acc11, vb1, va1, 2);
                            acc20 = vfmaq_laneq_f32(acc20, vb0, va2, 2); acc21 = vfmaq_laneq_f32(acc21, vb1, va2, 2);
                            acc30 = vfmaq_laneq_f32(acc30, vb0, va3, 2); acc31 = vfmaq_laneq_f32(acc31, vb1, va3, 2);
                        }
                        {
                            const float32x4_t vb0 = vld1q_f32(bp + 3 * nlen);
                            const float32x4_t vb1 = vld1q_f32(bp + 3 * nlen + 4);
                            acc00 = vfmaq_laneq_f32(acc00, vb0, va0, 3); acc01 = vfmaq_laneq_f32(acc01, vb1, va0, 3);
                            acc10 = vfmaq_laneq_f32(acc10, vb0, va1, 3); acc11 = vfmaq_laneq_f32(acc11, vb1, va1, 3);
                            acc20 = vfmaq_laneq_f32(acc20, vb0, va2, 3); acc21 = vfmaq_laneq_f32(acc21, vb1, va2, 3);
                            acc30 = vfmaq_laneq_f32(acc30, vb0, va3, 3); acc31 = vfmaq_laneq_f32(acc31, vb1, va3, 3);
                        }
                    }
                    for (; k < K; ++k, bp += nlen) {
                        const float32x4_t vb0 = vld1q_f32(bp);
                        const float32x4_t vb1 = vld1q_f32(bp + 4);
                        const float32x4_t va0 = vdupq_n_f32(a0[k]);
                        const float32x4_t va1 = vdupq_n_f32(a1[k]);
                        const float32x4_t va2 = vdupq_n_f32(a2[k]);
                        const float32x4_t va3 = vdupq_n_f32(a3[k]);
                        acc00 = vfmaq_f32(acc00, va0, vb0); acc01 = vfmaq_f32(acc01, va0, vb1);
                        acc10 = vfmaq_f32(acc10, va1, vb0); acc11 = vfmaq_f32(acc11, va1, vb1);
                        acc20 = vfmaq_f32(acc20, va2, vb0); acc21 = vfmaq_f32(acc21, va2, vb1);
                        acc30 = vfmaq_f32(acc30, va3, vb0); acc31 = vfmaq_f32(acc31, va3, vb1);
                    }
                    vst1q_f32(c0 + n, acc00); vst1q_f32(c0 + n + 4, acc01);
                    vst1q_f32(c1 + n, acc10); vst1q_f32(c1 + n + 4, acc11);
                    vst1q_f32(c2 + n, acc20); vst1q_f32(c2 + n + 4, acc21);
                    vst1q_f32(c3 + n, acc30); vst1q_f32(c3 + n + 4, acc31);
                }
                for (; n < nlen; ++n) {
                    float s0 = b_0, s1 = b_1, s2 = b_2, s3 = b_3;
                    const float* bp = b_buf + n;
                    for (int k = 0; k < K; ++k, bp += nlen) {
                        const float bv = *bp;
                        s0 += a0[k] * bv; s1 += a1[k] * bv;
                        s2 += a2[k] * bv; s3 += a3[k] * bv;
                    }
                    c0[n] = s0; c1[n] = s1; c2[n] = s2; c3[n] = s3;
                }
            } else {
                for (int m = m0; m < m1; ++m) {
                    const float* am = A + static_cast<size_t>(m) * lda;
                    float* cm = C + static_cast<size_t>(m) * ldc + n0;
                    const float bv = bias ? bias[m] : 0.0f;
                    int n = 0;
                    for (; n + 8 <= nlen; n += 8) {
                        float32x4_t acc0 = vdupq_n_f32(bv), acc1 = vdupq_n_f32(bv);
                        const float* bp = b_buf + n;
                        for (int k = 0; k < K; ++k, bp += nlen) {
                            const float32x4_t va = vdupq_n_f32(am[k]);
                            acc0 = vfmaq_f32(acc0, va, vld1q_f32(bp));
                            acc1 = vfmaq_f32(acc1, va, vld1q_f32(bp + 4));
                        }
                        vst1q_f32(cm + n, acc0);
                        vst1q_f32(cm + n + 4, acc1);
                    }
                    for (; n < nlen; ++n) {
                        float s = bv;
                        const float* bp = b_buf + n;
                        for (int k = 0; k < K; ++k, bp += nlen) s += am[k] * (*bp);
                        cm[n] = s;
                    }
                }
            }
#elif defined(__AVX2__)
            if (rows == 4) {
                const float* a0 = A + static_cast<size_t>(m0 + 0) * lda;
                const float* a1 = A + static_cast<size_t>(m0 + 1) * lda;
                const float* a2 = A + static_cast<size_t>(m0 + 2) * lda;
                const float* a3 = A + static_cast<size_t>(m0 + 3) * lda;
                float* c0 = C + static_cast<size_t>(m0 + 0) * ldc + n0;
                float* c1 = C + static_cast<size_t>(m0 + 1) * ldc + n0;
                float* c2 = C + static_cast<size_t>(m0 + 2) * ldc + n0;
                float* c3 = C + static_cast<size_t>(m0 + 3) * ldc + n0;
                const float b_0 = bias ? bias[m0 + 0] : 0.0f;
                const float b_1 = bias ? bias[m0 + 1] : 0.0f;
                const float b_2 = bias ? bias[m0 + 2] : 0.0f;
                const float b_3 = bias ? bias[m0 + 3] : 0.0f;

                int n = 0;
                for (; n + 8 <= nlen; n += 8) {
                    __m256 acc0 = _mm256_set1_ps(b_0);
                    __m256 acc1 = _mm256_set1_ps(b_1);
                    __m256 acc2 = _mm256_set1_ps(b_2);
                    __m256 acc3 = _mm256_set1_ps(b_3);
                    const float* bp = b_buf + n;
                    for (int k = 0; k < K; ++k, bp += nlen) {
                        const __m256 vb = _mm256_loadu_ps(bp);
                        acc0 = _mm256_fmadd_ps(_mm256_set1_ps(a0[k]), vb, acc0);
                        acc1 = _mm256_fmadd_ps(_mm256_set1_ps(a1[k]), vb, acc1);
                        acc2 = _mm256_fmadd_ps(_mm256_set1_ps(a2[k]), vb, acc2);
                        acc3 = _mm256_fmadd_ps(_mm256_set1_ps(a3[k]), vb, acc3);
                    }
                    _mm256_storeu_ps(c0 + n, acc0);
                    _mm256_storeu_ps(c1 + n, acc1);
                    _mm256_storeu_ps(c2 + n, acc2);
                    _mm256_storeu_ps(c3 + n, acc3);
                }
                for (; n < nlen; ++n) {
                    float s0 = b_0, s1 = b_1, s2 = b_2, s3 = b_3;
                    const float* bp = b_buf + n;
                    for (int k = 0; k < K; ++k, bp += nlen) {
                        const float bv = *bp;
                        s0 += a0[k] * bv; s1 += a1[k] * bv;
                        s2 += a2[k] * bv; s3 += a3[k] * bv;
                    }
                    c0[n] = s0; c1[n] = s1; c2[n] = s2; c3[n] = s3;
                }
            } else {
                for (int m = m0; m < m1; ++m) {
                    const float* am = A + static_cast<size_t>(m) * lda;
                    float* cm = C + static_cast<size_t>(m) * ldc + n0;
                    const float bv = bias ? bias[m] : 0.0f;
                    int n = 0;
                    for (; n + 8 <= nlen; n += 8) {
                        __m256 acc = _mm256_set1_ps(bv);
                        const float* bp = b_buf + n;
                        for (int k = 0; k < K; ++k, bp += nlen) {
                            acc = _mm256_fmadd_ps(_mm256_set1_ps(am[k]), _mm256_loadu_ps(bp), acc);
                        }
                        _mm256_storeu_ps(cm + n, acc);
                    }
                    for (; n < nlen; ++n) {
                        float s = bv;
                        const float* bp = b_buf + n;
                        for (int k = 0; k < K; ++k, bp += nlen) s += am[k] * (*bp);
                        cm[n] = s;
                    }
                }
            }
#else
            for (int m = m0; m < m1; ++m) {
                const float* am = A + static_cast<size_t>(m) * lda;
                float* cm = C + static_cast<size_t>(m) * ldc + n0;
                const float bv = bias ? bias[m] : 0.0f;
                for (int n = 0; n < nlen; ++n) {
                    float s = bv;
                    const float* bp = b_buf + n;
                    for (int k = 0; k < K; ++k, bp += nlen) s += am[k] * (*bp);
                    cm[n] = s;
                }
            }
#endif
        }
    };

    // Parallelize over N-tiles when N is large enough; each thread packs its own [K, n_len] panel into L1/L2 cache!
    auto run_ntiles = [&](int nt0, int nt1) {
        thread_local std::vector<float> b_pack;
        for (int nt = nt0; nt < nt1; ++nt) {
            const int n0 = nt * NB;
            const int n1 = std::min(n0 + NB, N);
            const int nlen = n1 - n0;

            b_pack.resize(static_cast<size_t>(K) * nlen);
            for (int k = 0; k < K; ++k) {
                std::memcpy(b_pack.data() + static_cast<size_t>(k) * nlen,
                            B + static_cast<size_t>(k) * ldb + n0,
                            static_cast<size_t>(nlen) * sizeof(float));
            }
            run_mb_range(0, m_blocks, n0, nlen, b_pack.data());
        }
    };

    if (static_cast<int64_t>(M) * N * K >= 131072 && n_tiles >= 4 && pool && pool->size() > 1) {
        pool->parallel_for(0, n_tiles, run_ntiles);
    } else if (static_cast<int64_t>(M) * N * K >= 131072 && m_blocks >= 4 && pool && pool->size() > 1) {
        // Fallback for small N (e.g., MatMul/1D): pack B tile once and run SIMD 4x8 microkernel over M blocks
        thread_local std::vector<float> b_shared;
        for (int nt = 0; nt < n_tiles; ++nt) {
            const int n0 = nt * NB;
            const int n1 = std::min(n0 + NB, N);
            const int nlen = n1 - n0;
            b_shared.resize(static_cast<size_t>(K) * nlen);
            for (int k = 0; k < K; ++k) {
                std::memcpy(b_shared.data() + static_cast<size_t>(k) * nlen,
                            B + static_cast<size_t>(k) * ldb + n0,
                            static_cast<size_t>(nlen) * sizeof(float));
            }
            const float* b_ptr = b_shared.data();
            pool->parallel_for(0, m_blocks, [&, b_ptr](int mb0, int mb1) {
                run_mb_range(mb0, mb1, n0, nlen, b_ptr);
            });
        }
    } else {
        run_ntiles(0, n_tiles);
    }
}

inline void sgemm_nn(int M, int N, int K, const float* A, int lda, const float* B, int ldb,
                     float* C, int ldc, const float* bias, qtensor::PersistentThreadPool& pool) {
    sgemm_nn(M, N, K, A, lda, B, ldb, C, ldc, bias, &pool);
}

#if defined(__aarch64__) && defined(QTENSOR_HAS_RUNTIME_FP16)
void sgemm_nn_f16_arm64(int M, int N, int K, const float* A, int lda, const float* B, int ldb,
                        float* C, int ldc, const float* bias, qtensor::PersistentThreadPool* pool);
#endif

inline void sgemm_conv(int M, int N, int K, const float* A, int lda, const float* B, int ldb,
                       float* C, int ldc, const float* bias, qtensor::PersistentThreadPool* pool) {
#if defined(__aarch64__) && defined(QTENSOR_HAS_RUNTIME_FP16)
    static const bool kCpuHasFp16 = qtensor::detect_arm64_isa().has_fp16;
    if (kCpuHasFp16 && static_cast<int64_t>(M) * N * K >= 262144 && M >= 16 && N >= 64) {
        sgemm_nn_f16_arm64(M, N, K, A, lda, B, ldb, C, ldc, bias, pool);
        return;
    }
#endif
    sgemm_nn(M, N, K, A, lda, B, ldb, C, ldc, bias, pool);
}

inline void compute_same_upper_pad(int H, int W, int kH, int kW, int sH, int sW, int dH, int dW,
                                   int& pTop, int& pLeft, int& pBottom, int& pRight) {
    const int ekH = (kH - 1) * dH + 1;
    const int ekW = (kW - 1) * dW + 1;
    const int oH = (H + sH - 1) / sH;
    const int oW = (W + sW - 1) / sW;
    const int padH = std::max(0, (oH - 1) * sH + ekH - H);
    const int padW = std::max(0, (oW - 1) * sW + ekW - W);
    pTop = padH / 2;
    pBottom = padH - pTop;
    pLeft = padW / 2;
    pRight = padW - pLeft;
}

inline void broadcast_shape(const std::vector<int64_t>& a, const std::vector<int64_t>& b,
                            std::vector<int64_t>& out,
                            std::array<int64_t, 8>& stride_a,
                            std::array<int64_t, 8>& stride_b) {
    const size_t nd = std::max(a.size(), b.size());
    out.resize(nd);
    stride_a.fill(0);
    stride_b.fill(0);

    int64_t sa = 1, sb = 1;
    for (size_t i = 0; i < nd; ++i) {
        const size_t ia = a.size() > i ? a.size() - 1 - i : SIZE_MAX;
        const size_t ib = b.size() > i ? b.size() - 1 - i : SIZE_MAX;
        const int64_t da = (ia != SIZE_MAX) ? a[ia] : 1;
        const int64_t db = (ib != SIZE_MAX) ? b[ib] : 1;
        const int64_t do_dim = std::max(da, db);
        out[nd - 1 - i] = do_dim;
        stride_a[nd - 1 - i] = (da == do_dim && ia != SIZE_MAX) ? sa : 0;
        stride_b[nd - 1 - i] = (db == do_dim && ib != SIZE_MAX) ? sb : 0;
        if (ia != SIZE_MAX) sa *= da;
        if (ib != SIZE_MAX) sb *= db;
    }
}

template <typename Fn>
inline void eval_binary_broadcast(const RuntimeTensor& A, const RuntimeTensor& B,
                                  RuntimeTensor& Y, Fn fn) {
    Y.dtype = 1;
    if (A.dims == B.dims && !A.dims.empty()) {
        Y.dims = A.dims;
        const size_t n = A.f32.size();
        Y.f32.resize(n);
        for (size_t i = 0; i < n; ++i) Y.f32[i] = fn(A.f32[i], B.f32[i]);
        return;
    }
    if (B.f32.size() == 1 && !A.dims.empty()) {
        Y.dims = A.dims;
        const float bv = B.f32[0];
        const size_t n = A.f32.size();
        Y.f32.resize(n);
        for (size_t i = 0; i < n; ++i) Y.f32[i] = fn(A.f32[i], bv);
        return;
    }
    if (A.f32.size() == 1 && !B.dims.empty()) {
        Y.dims = B.dims;
        const float av = A.f32[0];
        const size_t n = B.f32.size();
        Y.f32.resize(n);
        for (size_t i = 0; i < n; ++i) Y.f32[i] = fn(av, B.f32[i]);
        return;
    }

    std::array<int64_t, 8> sa{}, sb{};
    broadcast_shape(A.dims, B.dims, Y.dims, sa, sb);
    const size_t nd = Y.dims.size();
    const size_t total = Y.numel();
    Y.f32.resize(total);
    if (nd == 0) {
        Y.f32[0] = fn(A.f32[0], B.f32[0]);
        return;
    }

    // Fast path for 4D [N, C, H, W] with [1, C, 1, 1] or [C, 1, 1]
    if (nd == 4 && sa[0] > 0 && sa[1] > 0 && sa[2] > 0 && sa[3] == 1 &&
        sb[0] == 0 && sb[2] == 0 && sb[3] == 0) {
        const int64_t N = Y.dims[0], C = Y.dims[1], HW = Y.dims[2] * Y.dims[3];
        for (int64_t n = 0; n < N; ++n) {
            for (int64_t c = 0; c < C; ++c) {
                const float bv = B.f32[c * sb[1]];
                const float* ap = A.f32.data() + (n * C + c) * HW;
                float* yp = Y.f32.data() + (n * C + c) * HW;
                for (int64_t k = 0; k < HW; ++k) yp[k] = fn(ap[k], bv);
            }
        }
        return;
    }

    std::array<int64_t, 8> coord{};
    for (size_t idx = 0; idx < total; ++idx) {
        int64_t ia = 0, ib = 0;
        for (size_t d = 0; d < nd; ++d) {
            ia += coord[d] * sa[d];
            ib += coord[d] * sb[d];
        }
        Y.f32[idx] = fn(A.f32[ia], B.f32[ib]);
        for (int d = static_cast<int>(nd) - 1; d >= 0; --d) {
            coord[d]++;
            if (coord[d] < Y.dims[d]) break;
            coord[d] = 0;
        }
    }
}

inline float fp16_to_fp32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            // Subnormal FP16 -> normalized FP32
            uint32_t m = mant;
            uint32_t e = 127 - 14;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                --e;
            }
            bits = sign | (e << 23) | ((m & 0x03FFu) << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
}

}  // namespace detail

class QOcrBundle {
public:
    std::string config_json;
    std::vector<std::string> dict_chars;  // ["", ...rec_dict..., " "]
    std::unordered_map<std::string, QOcrGraph> graphs;

    void load(const std::string& path) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) throw std::runtime_error("Cannot open QOCR1 model: " + path);

        char magic[8]{};
        ifs.read(magic, 8);
        if (std::memcmp(magic, "QOCR1\0\0\0", 8) != 0) {
            throw std::runtime_error("Invalid QOCR1 magic in " + path);
        }

        uint32_t version = 0, num_graphs = 0, cfg_len = 0, dict_len = 0;
        ifs.read(reinterpret_cast<char*>(&version), 4);
        ifs.read(reinterpret_cast<char*>(&num_graphs), 4);
        ifs.read(reinterpret_cast<char*>(&cfg_len), 4);
        ifs.read(reinterpret_cast<char*>(&dict_len), 4);
        if (version != 1) throw std::runtime_error("Unsupported QOCR version");

        config_json.resize(cfg_len);
        if (cfg_len > 0) ifs.read(config_json.data(), cfg_len);

        std::string dict_raw(dict_len, '\0');
        if (dict_len > 0) ifs.read(dict_raw.data(), dict_len);
        dict_chars.clear();
        dict_chars.push_back("");  // CTC blank index 0
        size_t pos = 0;
        while (pos < dict_raw.size()) {
            size_t nl = dict_raw.find('\n', pos);
            if (nl == std::string::npos) nl = dict_raw.size();
            std::string tok = dict_raw.substr(pos, nl - pos);
            if (!tok.empty() && tok.back() == '\r') tok.pop_back();
            if (!tok.empty()) dict_chars.push_back(tok);
            pos = nl + 1;
        }
        dict_chars.push_back(" ");  // trailing space appended by PaddleOCR/line_engine

        graphs.clear();
        for (uint32_t gi = 0; gi < num_graphs; ++gi) {
            QOcrGraph g;
            char gname[32]{};
            ifs.read(gname, 32);
            g.name = std::string(gname);

            uint32_t n_in = 0, n_out = 0, n_ten = 0;
            ifs.read(reinterpret_cast<char*>(&n_in), 4);
            ifs.read(reinterpret_cast<char*>(&n_out), 4);
            ifs.read(reinterpret_cast<char*>(&n_ten), 4);

            g.input_ids.resize(n_in);
            if (n_in) ifs.read(reinterpret_cast<char*>(g.input_ids.data()), n_in * 4);
            g.output_ids.resize(n_out);
            if (n_out) ifs.read(reinterpret_cast<char*>(g.output_ids.data()), n_out * 4);

            g.tensors.resize(n_ten);
            for (uint32_t ti = 0; ti < n_ten; ++ti) {
                uint32_t dt = 0, ndim = 0;
                int64_t dims[8]{};
                uint64_t data_bytes = 0;
                ifs.read(reinterpret_cast<char*>(&dt), 4);
                ifs.read(reinterpret_cast<char*>(&ndim), 4);
                ifs.read(reinterpret_cast<char*>(dims), 64);
                ifs.read(reinterpret_cast<char*>(&data_bytes), 8);

                auto& st = g.tensors[ti];
                st.dtype = dt;
                st.dims.assign(dims, dims + ndim);
                if (data_bytes > 0) {
                    st.is_static = true;
                    if (dt == 1) {
                        st.f32.resize(data_bytes / 4);
                        ifs.read(reinterpret_cast<char*>(st.f32.data()), static_cast<std::streamsize>(data_bytes));
                    } else if (dt == 10) {
                        const size_t cnt = static_cast<size_t>(data_bytes / 2);
                        std::vector<uint16_t> fp16_buf(cnt);
                        ifs.read(reinterpret_cast<char*>(fp16_buf.data()), static_cast<std::streamsize>(cnt * 2));
                        st.f32.resize(cnt);
                        for (size_t k = 0; k < cnt; ++k) {
                            st.f32[k] = detail::fp16_to_fp32(fp16_buf[k]);
                        }
                        st.dtype = 1;
                    } else if (dt == 7) {
                        st.i64.resize(data_bytes / 8);
                        ifs.read(reinterpret_cast<char*>(st.i64.data()), static_cast<std::streamsize>(data_bytes));
                    } else {
                        ifs.seekg(static_cast<std::streamoff>(data_bytes), std::ios::cur);
                    }
                }
            }

            uint32_t n_nodes = 0;
            ifs.read(reinterpret_cast<char*>(&n_nodes), 4);
            g.nodes.resize(n_nodes);
            for (uint32_t ni = 0; ni < n_nodes; ++ni) {
                uint32_t op_id = 0, nin = 0, nout = 0;
                uint32_t in_pad[8]{}, out_pad[4]{};
                ifs.read(reinterpret_cast<char*>(&op_id), 4);
                ifs.read(reinterpret_cast<char*>(&nin), 4);
                ifs.read(reinterpret_cast<char*>(&nout), 4);
                ifs.read(reinterpret_cast<char*>(in_pad), 32);
                ifs.read(reinterpret_cast<char*>(out_pad), 16);
                auto& nd = g.nodes[ni];
                nd.op = static_cast<OpType>(op_id);
                nd.inputs.assign(in_pad, in_pad + nin);
                nd.outputs.assign(out_pad, out_pad + nout);
                ifs.read(reinterpret_cast<char*>(&nd.attrs), sizeof(NodeAttrs));
            }
            if (!ifs) throw std::runtime_error("Truncated QOCR1 file at graph " + g.name);
            graphs[g.name] = std::move(g);
        }
    }

    const QOcrGraph& graph(const std::string& name) const {
        auto it = graphs.find(name);
        if (it == graphs.end()) throw std::runtime_error("Missing graph in bundle: " + name);
        return it->second;
    }
};

class QOcrExecutor {
public:
    std::vector<RuntimeTensor> run(const QOcrGraph& g,
                                   const std::vector<RuntimeTensor>& inputs,
                                   qtensor::PersistentThreadPool& pool) {
        return run_impl(g, inputs, &pool);
    }

    std::vector<RuntimeTensor> run_serial(const QOcrGraph& g,
                                          const std::vector<RuntimeTensor>& inputs) {
        return run_impl(g, inputs, nullptr);
    }

private:
    std::vector<RuntimeTensor> slots_;
    std::vector<float> im2col_buf_;

    std::vector<RuntimeTensor> run_impl(const QOcrGraph& g,
                                        const std::vector<RuntimeTensor>& inputs,
                                        qtensor::PersistentThreadPool* pool) {
        if (inputs.size() != g.input_ids.size()) {
            throw std::runtime_error("Input count mismatch for graph " + g.name);
        }
        if (slots_.size() < g.tensors.size()) {
            slots_.resize(g.tensors.size());
        }
        std::vector<int> last_use(g.tensors.size(), -1);
        for (size_t ni = 0; ni < g.nodes.size(); ++ni) {
            for (uint32_t tid : g.nodes[ni].inputs) {
                if (tid < g.tensors.size() && !g.tensors[tid].is_static) {
                    last_use[tid] = static_cast<int>(ni);
                }
            }
        }
        for (uint32_t oid : g.output_ids) {
            if (oid < g.tensors.size()) {
                last_use[oid] = static_cast<int>(g.nodes.size());
            }
        }
        for (size_t i = 0; i < g.input_ids.size(); ++i) {
            slots_[g.input_ids[i]] = inputs[i];
        }

        for (size_t ni = 0; ni < g.nodes.size(); ++ni) {
            const auto& nd = g.nodes[ni];
            exec_node(nd, g, slots_, im2col_buf_, pool);
            for (uint32_t tid : nd.inputs) {
                if (tid < g.tensors.size() && !g.tensors[tid].is_static &&
                    last_use[tid] == static_cast<int>(ni)) {
                    std::vector<float>().swap(slots_[tid].f32);
                    std::vector<int64_t>().swap(slots_[tid].i64);
                    slots_[tid].dims.clear();
                }
            }
        }

        std::vector<RuntimeTensor> outs;
        outs.reserve(g.output_ids.size());
        for (uint32_t oid : g.output_ids) {
            if (g.tensors[oid].is_static) {
                outs.push_back(static_cast<const RuntimeTensor&>(g.tensors[oid]));
            } else {
                outs.push_back(std::move(slots_[oid]));
            }
        }
        if (pool != nullptr) {
            // Release large single-run buffers (det, layout, table) before next stage runs
            std::vector<float>().swap(im2col_buf_);
            std::vector<RuntimeTensor>().swap(slots_);
        } else if (im2col_buf_.capacity() > static_cast<size_t>(4) * 1024 * 1024) {
            std::vector<float>().swap(im2col_buf_);
        }
        return outs;
    }

    static void exec_node(const GraphNode& nd, const QOcrGraph& g, std::vector<RuntimeTensor>& slots,
                          std::vector<float>& im2col_buf, qtensor::PersistentThreadPool* pool) {
        auto get = [&](size_t idx) -> const RuntimeTensor& {
            const uint32_t tid = nd.inputs[idx];
            return g.tensors[tid].is_static ? static_cast<const RuntimeTensor&>(g.tensors[tid]) : slots[tid];
        };
        auto& Y = slots[nd.outputs[0]];

        switch (nd.op) {
            case OpType::Conv: {
                const auto& X = get(0);
                const auto& W = get(1);
                const float* bias = (nd.inputs.size() >= 3 && nd.inputs[2] != 0xFFFFFFFFu)
                                        ? get(2).f32.data() : nullptr;
                const bool is_1d = (X.dims.size() == 3);
                const int N = static_cast<int>(X.dims[0]);
                const int C_in = static_cast<int>(X.dims[1]);
                const int H = is_1d ? 1 : static_cast<int>(X.dims[2]);
                const int W_in = is_1d ? static_cast<int>(X.dims[2]) : static_cast<int>(X.dims[3]);
                const int C_out = static_cast<int>(W.dims[0]);
                const int kH = is_1d ? 1 : static_cast<int>(W.dims[2]);
                const int kW = is_1d ? static_cast<int>(W.dims[2]) : static_cast<int>(W.dims[3]);
                const int sH = is_1d ? 1 : nd.attrs.strides[0];
                const int sW = is_1d ? nd.attrs.strides[0] : nd.attrs.strides[1];
                const int dH = is_1d ? 1 : nd.attrs.dilations[0];
                const int dW = is_1d ? nd.attrs.dilations[0] : nd.attrs.dilations[1];
                const int group = nd.attrs.group;

                int pT = is_1d ? 0 : nd.attrs.pads[0];
                int pL = is_1d ? nd.attrs.pads[0] : nd.attrs.pads[1];
                int pB = is_1d ? 0 : nd.attrs.pads[2];
                int pR = is_1d ? nd.attrs.pads[1] : nd.attrs.pads[3];
                if (nd.attrs.auto_pad == 1) {
                    detail::compute_same_upper_pad(H, W_in, kH, kW, sH, sW, dH, dW, pT, pL, pB, pR);
                }
                const int ekH = (kH - 1) * dH + 1;
                const int ekW = (kW - 1) * dW + 1;
                const int outH = (H + pT + pB - ekH) / sH + 1;
                const int outW = (W_in + pL + pR - ekW) / sW + 1;

                Y.dtype = 1;
                if (is_1d) {
                    Y.dims = {N, C_out, outW};
                } else {
                    Y.dims = {N, C_out, outH, outW};
                }
                Y.f32.resize(static_cast<size_t>(N) * C_out * outH * outW);

                if (group == C_in && group == C_out) {
                    // Depthwise Conv2D: parallelized over (n, c)
                    const int total_ch = N * C_out;
                    auto run_dw = [&](int c0, int c1) {
                        for (int idx = c0; idx < c1; ++idx) {
                            const int n = idx / C_out;
                            const int c = idx % C_out;
                            const float* x_c = X.f32.data() + (static_cast<size_t>(n) * C_in + c) * H * W_in;
                            const float* w_c = W.f32.data() + static_cast<size_t>(c) * kH * kW;
                            float* y_c = Y.f32.data() + (static_cast<size_t>(n) * C_out + c) * outH * outW;
                            const float bval = bias ? bias[c] : 0.0f;

                            const int ow_int0 = (sW == 1 && dW == 1) ? std::clamp(pL, 0, outW) : outW;
                            const int ow_int1 = (sW == 1 && dW == 1) ? std::clamp(W_in - kW + 1 + pL, ow_int0, outW) : outW;
                            for (int oh = 0; oh < outH; ++oh) {
                                const int ih0 = oh * sH - pT;
                                float* y_row = y_c + static_cast<size_t>(oh) * outW;
                                const bool row_inside = (ih0 >= 0 && ih0 + (kH - 1) * dH < H);
                                if (row_inside && ow_int0 < ow_int1) {
                                    // Fast interior fill + accumulate with zero bounds checks inside k-loop
                                    std::fill(y_row + ow_int0, y_row + ow_int1, bval);
                                    for (int kh = 0; kh < kH; ++kh) {
                                        const float* x_row = x_c + static_cast<size_t>(ih0 + kh * dH) * W_in;
                                        const float* w_row = w_c + kh * kW;
                                        for (int kw = 0; kw < kW; ++kw) {
                                            const float wv = w_row[kw];
                                            const int x_off = -pL + kw;
                                            int ow = ow_int0;
#if defined(__aarch64__)
                                            const float32x4_t vwv = vdupq_n_f32(wv);
                                            for (; ow + 4 <= ow_int1; ow += 4) {
                                                float32x4_t acc = vld1q_f32(y_row + ow);
                                                const float32x4_t xv = vld1q_f32(x_row + ow + x_off);
                                                acc = vfmaq_f32(acc, xv, vwv);
                                                vst1q_f32(y_row + ow, acc);
                                            }
#endif
                                            for (; ow < ow_int1; ++ow) {
                                                y_row[ow] += x_row[ow + x_off] * wv;
                                            }
                                        }
                                    }
                                    // Border columns
                                    auto do_dw_px = [&](int ow) {
                                        const int iw0 = ow * sW - pL;
                                        float acc = bval;
                                        for (int kh = 0; kh < kH; ++kh) {
                                            const float* x_row = x_c + static_cast<size_t>(ih0 + kh * dH) * W_in;
                                            const float* w_row = w_c + kh * kW;
                                            for (int kw = 0; kw < kW; ++kw) {
                                                const int iw = iw0 + kw;
                                                if (static_cast<unsigned>(iw) < static_cast<unsigned>(W_in)) {
                                                    acc += x_row[iw] * w_row[kw];
                                                }
                                            }
                                        }
                                        y_row[ow] = acc;
                                    };
                                    for (int ow = 0; ow < ow_int0; ++ow) do_dw_px(ow);
                                    for (int ow = ow_int1; ow < outW; ++ow) do_dw_px(ow);
                                } else {
                                    for (int ow = 0; ow < outW; ++ow) {
                                        const int iw0 = ow * sW - pL;
                                        float acc = bval;
                                        for (int kh = 0; kh < kH; ++kh) {
                                            const int ih = ih0 + kh * dH;
                                            if (static_cast<unsigned>(ih) >= static_cast<unsigned>(H)) continue;
                                            const float* x_row = x_c + static_cast<size_t>(ih) * W_in;
                                            const float* w_row = w_c + kh * kW;
                                            for (int kw = 0; kw < kW; ++kw) {
                                                const int iw = iw0 + kw * dW;
                                                if (static_cast<unsigned>(iw) < static_cast<unsigned>(W_in)) {
                                                    acc += x_row[iw] * w_row[kw];
                                                }
                                            }
                                        }
                                        y_row[ow] = acc;
                                    }
                                }
                            }
                        }
                    };
                    if (total_ch >= 8 && outH * outW >= 64 && pool && pool->size() > 1) {
                        pool->parallel_for(0, total_ch, run_dw);
                    } else {
                        run_dw(0, total_ch);
                    }
                    break;
                }

                // General grouped / standard Conv2D via im2col + sgemm_nn
                const int c_in_g = C_in / group;
                const int c_out_g = C_out / group;
                const int K_g = c_in_g * kH * kW;
                const int out_hw = outH * outW;
                const bool is_1x1 = (kH == 1 && kW == 1 && sH == 1 && sW == 1 && pT == 0 && pL == 0 && pB == 0 && pR == 0);

                if (!is_1x1) {
                    im2col_buf.resize(static_cast<size_t>(K_g) * out_hw);
                }
                for (int n = 0; n < N; ++n) {
                    for (int g = 0; g < group; ++g) {
                        const float* x_g = X.f32.data() + (static_cast<size_t>(n) * C_in + g * c_in_g) * H * W_in;
                        const float* w_g = W.f32.data() + static_cast<size_t>(g * c_out_g) * K_g;
                        float* y_g = Y.f32.data() + (static_cast<size_t>(n) * C_out + g * c_out_g) * out_hw;
                        const float* b_g = bias ? (bias + g * c_out_g) : nullptr;

                        if (is_1x1) {
                            detail::sgemm_conv(c_out_g, out_hw, K_g, w_g, K_g, x_g, out_hw, y_g, out_hw, b_g, pool);
                        } else {
                            // im2col parallelized over kernel rows
                            auto run_col = [&](int k0, int k1) {
                                for (int c_k = k0; c_k < k1; ++c_k) {
                                    const int ic = c_k / (kH * kW);
                                    const int rem = c_k % (kH * kW);
                                    const int kh = rem / kW;
                                    const int kw = rem % kW;
                                    const float* x_plane = x_g + static_cast<size_t>(ic) * H * W_in;
                                    float* col_row = im2col_buf.data() + static_cast<size_t>(c_k) * out_hw;
                                    for (int oh = 0; oh < outH; ++oh) {
                                        const int ih = oh * sH - pT + kh * dH;
                                        float* dst = col_row + static_cast<size_t>(oh) * outW;
                                        if (static_cast<unsigned>(ih) >= static_cast<unsigned>(H)) {
                                            std::memset(dst, 0, static_cast<size_t>(outW) * sizeof(float));
                                            continue;
                                        }
                                        const float* x_row = x_plane + static_cast<size_t>(ih) * W_in;
                                        if (dW == 1 && sW == 1) {
                                            const int iw_start = -pL + kw;
                                            const int ow0 = std::clamp(-iw_start, 0, outW);
                                            const int ow1 = std::clamp(W_in - iw_start, ow0, outW);
                                            if (ow0 > 0) {
                                                std::memset(dst, 0, static_cast<size_t>(ow0) * sizeof(float));
                                            }
                                            if (ow1 > ow0) {
                                                std::memcpy(dst + ow0, x_row + iw_start + ow0,
                                                            static_cast<size_t>(ow1 - ow0) * sizeof(float));
                                            }
                                            if (ow1 < outW) {
                                                std::memset(dst + ow1, 0, static_cast<size_t>(outW - ow1) * sizeof(float));
                                            }
                                        } else {
                                            for (int ow = 0; ow < outW; ++ow) {
                                                const int iw = ow * sW - pL + kw * dW;
                                                dst[ow] = (static_cast<unsigned>(iw) < static_cast<unsigned>(W_in)) ? x_row[iw] : 0.0f;
                                            }
                                        }
                                    }
                                }
                            };
                            if (K_g * out_hw >= 16384 && K_g >= 4 && pool && pool->size() > 1) {
                                pool->parallel_for(0, K_g, run_col);
                            } else {
                                run_col(0, K_g);
                            }
                            detail::sgemm_conv(c_out_g, out_hw, K_g, w_g, K_g, im2col_buf.data(), out_hw, y_g, out_hw, b_g, pool);
                        }
                    }
                }
                break;
            }
            case OpType::ConvTranspose: {
                const auto& X = get(0);
                const auto& W = get(1);  // [C_in, C_out/group, kH, kW]
                const float* bias = (nd.inputs.size() >= 3 && nd.inputs[2] != 0xFFFFFFFFu)
                                        ? get(2).f32.data() : nullptr;
                const int N = static_cast<int>(X.dims[0]);
                const int C_in = static_cast<int>(X.dims[1]);
                const int H = static_cast<int>(X.dims[2]);
                const int W_in = static_cast<int>(X.dims[3]);
                const int C_out = static_cast<int>(W.dims[1]) * nd.attrs.group;
                const int kH = static_cast<int>(W.dims[2]);
                const int kW = static_cast<int>(W.dims[3]);
                const int sH = nd.attrs.strides[0], sW = nd.attrs.strides[1];
                const int dH = nd.attrs.dilations[0], dW = nd.attrs.dilations[1];
                const int pT = nd.attrs.pads[0], pL = nd.attrs.pads[1];
                const int pB = nd.attrs.pads[2], pR = nd.attrs.pads[3];
                const int outH = (H - 1) * sH + (kH - 1) * dH + 1 - pT - pB;
                const int outW = (W_in - 1) * sW + (kW - 1) * dW + 1 - pL - pR;

                Y.dtype = 1;
                Y.dims = {N, C_out, outH, outW};
                const size_t y_total = static_cast<size_t>(N) * C_out * outH * outW;

                if (nd.attrs.group == 1 && dH == 1 && dW == 1 && kH == sH && kW == sW &&
                    pT == 0 && pL == 0 && pB == 0 && pR == 0) {
                    Y.f32.resize(y_total);
                    const int kHW = kH * kW;
                    const int M_gemm = C_out * kHW;
                    const int hw_in = H * W_in;
                    thread_local std::vector<float> w_col;
                    thread_local std::vector<float> y_col;
                    w_col.resize(static_cast<size_t>(M_gemm) * C_in);
                    for (int oc = 0; oc < C_out; ++oc) {
                        for (int kh = 0; kh < kH; ++kh) {
                            for (int kw = 0; kw < kW; ++kw) {
                                float* dst_w = w_col.data() + static_cast<size_t>(oc * kHW + kh * kW + kw) * C_in;
                                for (int ic = 0; ic < C_in; ++ic) {
                                    dst_w[ic] = W.f32[(static_cast<size_t>(ic) * C_out + oc) * kHW + kh * kW + kw];
                                }
                            }
                        }
                    }
                    y_col.resize(static_cast<size_t>(M_gemm) * hw_in);
                    const float* y_col_ptr = y_col.data();
                    for (int n = 0; n < N; ++n) {
                        const float* x_n = X.f32.data() + static_cast<size_t>(n) * C_in * hw_in;
                        detail::sgemm_nn(M_gemm, hw_in, C_in, w_col.data(), C_in, x_n, hw_in, y_col.data(), hw_in, nullptr, pool);
                        auto scatter_oc = [&, y_col_ptr](int oc0, int oc1) {
                            for (int oc = oc0; oc < oc1; ++oc) {
                                const float bv = bias ? bias[oc] : 0.0f;
                                float* y_plane = Y.f32.data() + (static_cast<size_t>(n) * C_out + oc) * outH * outW;
                                for (int kh = 0; kh < kH; ++kh) {
                                    for (int kw = 0; kw < kW; ++kw) {
                                        const float* src = y_col_ptr + static_cast<size_t>(oc * kHW + kh * kW + kw) * hw_in;
                                        for (int ih = 0; ih < H; ++ih) {
                                            float* dst_row = y_plane + static_cast<size_t>(ih * sH + kh) * outW + kw;
                                            const float* src_row = src + static_cast<size_t>(ih) * W_in;
                                            for (int iw = 0; iw < W_in; ++iw) {
                                                dst_row[static_cast<size_t>(iw) * sW] = src_row[iw] + bv;
                                            }
                                        }
                                    }
                                }
                            }
                        };
                        if (C_out >= 4 && pool && pool->size() > 1) {
                            pool->parallel_for(0, C_out, scatter_oc);
                        } else {
                            scatter_oc(0, C_out);
                        }
                    }
                    if (y_col.capacity() > static_cast<size_t>(4) * 1024 * 1024) {
                        std::vector<float>().swap(y_col);
                    }
                } else {
                    Y.f32.assign(y_total, 0.0f);
                    for (int n = 0; n < N; ++n) {
                        auto run_oc = [&](int oc0, int oc1) {
                            for (int oc = oc0; oc < oc1; ++oc) {
                                float* y_plane = Y.f32.data() + (static_cast<size_t>(n) * C_out + oc) * outH * outW;
                                if (bias) {
                                    std::fill(y_plane, y_plane + static_cast<size_t>(outH) * outW, bias[oc]);
                                }
                                for (int ic = 0; ic < C_in; ++ic) {
                                    const float* x_plane = X.f32.data() + (static_cast<size_t>(n) * C_in + ic) * H * W_in;
                                    const float* w_plane = W.f32.data() + (static_cast<size_t>(ic) * C_out + oc) * kH * kW;
                                    for (int ih = 0; ih < H; ++ih) {
                                        for (int iw = 0; iw < W_in; ++iw) {
                                            const float xv = x_plane[static_cast<size_t>(ih) * W_in + iw];
                                            for (int kh = 0; kh < kH; ++kh) {
                                                const int oh = ih * sH - pT + kh * dH;
                                                if (static_cast<unsigned>(oh) >= static_cast<unsigned>(outH)) continue;
                                                for (int kw = 0; kw < kW; ++kw) {
                                                    const int ow = iw * sW - pL + kw * dW;
                                                    if (static_cast<unsigned>(ow) < static_cast<unsigned>(outW)) {
                                                        y_plane[static_cast<size_t>(oh) * outW + ow] += xv * w_plane[kh * kW + kw];
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        };
                        if (C_out >= 4 && pool && pool->size() > 1) {
                            pool->parallel_for(0, C_out, run_oc);
                        } else {
                            run_oc(0, C_out);
                        }
                    }
                }
                break;
            }
            case OpType::Add:
                detail::eval_binary_broadcast(get(0), get(1), Y, [](float a, float b) { return a + b; });
                break;
            case OpType::Mul:
                detail::eval_binary_broadcast(get(0), get(1), Y, [](float a, float b) { return a * b; });
                break;
            case OpType::Div:
                detail::eval_binary_broadcast(get(0), get(1), Y, [](float a, float b) { return a / b; });
                break;
            case OpType::Erf: {
                const auto& X = get(0);
                Y.dtype = 1;
                Y.dims = X.dims;
                Y.f32.resize(X.f32.size());
                for (size_t i = 0; i < X.f32.size(); ++i) Y.f32[i] = std::erff(X.f32[i]);
                break;
            }
            case OpType::Relu: {
                const auto& X = get(0);
                Y.dtype = 1;
                Y.dims = X.dims;
                const size_t n = X.f32.size();
                Y.f32.resize(n);
                size_t i = 0;
#if defined(__aarch64__)
                const float32x4_t vzero = vdupq_n_f32(0.0f);
                for (; i + 4 <= n; i += 4) {
                    const float32x4_t vx = vld1q_f32(X.f32.data() + i);
                    vst1q_f32(Y.f32.data() + i, vmaxq_f32(vx, vzero));
                }
#endif
                for (; i < n; ++i) Y.f32[i] = X.f32[i] > 0.0f ? X.f32[i] : 0.0f;
                break;
            }
            case OpType::Sigmoid: {
                const auto& X = get(0);
                Y.dtype = 1;
                Y.dims = X.dims;
                Y.f32.resize(X.f32.size());
                for (size_t i = 0; i < X.f32.size(); ++i) Y.f32[i] = 1.0f / (1.0f + std::exp(-X.f32[i]));
                break;
            }
            case OpType::HardSigmoid: {
                const auto& X = get(0);
                const float a = nd.attrs.alpha, b = nd.attrs.beta;
                Y.dtype = 1;
                Y.dims = X.dims;
                Y.f32.resize(X.f32.size());
                for (size_t i = 0; i < X.f32.size(); ++i) {
                    Y.f32[i] = std::clamp(a * X.f32[i] + b, 0.0f, 1.0f);
                }
                break;
            }
            case OpType::HardSwish: {
                const auto& X = get(0);
                Y.dtype = 1;
                Y.dims = X.dims;
                const size_t n = X.f32.size();
                Y.f32.resize(n);
                size_t i = 0;
#if defined(__aarch64__)
                const float32x4_t vzero = vdupq_n_f32(0.0f);
                const float32x4_t vone = vdupq_n_f32(1.0f);
                const float32x4_t vhalf = vdupq_n_f32(0.5f);
                const float32x4_t vinv6 = vdupq_n_f32(1.0f / 6.0f);
                for (; i + 4 <= n; i += 4) {
                    const float32x4_t vx = vld1q_f32(X.f32.data() + i);
                    float32x4_t hs = vfmaq_f32(vhalf, vx, vinv6);
                    hs = vminq_f32(vmaxq_f32(hs, vzero), vone);
                    vst1q_f32(Y.f32.data() + i, vmulq_f32(vx, hs));
                }
#endif
                for (; i < n; ++i) {
                    const float x = X.f32[i];
                    Y.f32[i] = x * std::clamp(x / 6.0f + 0.5f, 0.0f, 1.0f);
                }
                break;
            }
            case OpType::MaxPool: {
                const auto& X = get(0);
                const int N = static_cast<int>(X.dims[0]);
                const int C = static_cast<int>(X.dims[1]);
                const int H = static_cast<int>(X.dims[2]);
                const int W = static_cast<int>(X.dims[3]);
                const int kH = nd.attrs.kernel_shape[0], kW = nd.attrs.kernel_shape[1];
                const int sH = nd.attrs.strides[0], sW = nd.attrs.strides[1];
                int pT = nd.attrs.pads[0], pL = nd.attrs.pads[1];
                int pB = nd.attrs.pads[2], pR = nd.attrs.pads[3];
                if (nd.attrs.auto_pad == 1) {
                    detail::compute_same_upper_pad(H, W, kH, kW, sH, sW, 1, 1, pT, pL, pB, pR);
                }
                const int outH = (H + pT + pB - kH) / sH + 1;
                const int outW = (W + pL + pR - kW) / sW + 1;
                Y.dtype = 1;
                Y.dims = {N, C, outH, outW};
                Y.f32.resize(static_cast<size_t>(N) * C * outH * outW);
                for (int n = 0; n < N; ++n) {
                    for (int c = 0; c < C; ++c) {
                        const float* xp = X.f32.data() + (static_cast<size_t>(n) * C + c) * H * W;
                        float* yp = Y.f32.data() + (static_cast<size_t>(n) * C + c) * outH * outW;
                        for (int oh = 0; oh < outH; ++oh) {
                            for (int ow = 0; ow < outW; ++ow) {
                                float mx = -1e38f;
                                for (int kh = 0; kh < kH; ++kh) {
                                    const int ih = oh * sH - pT + kh;
                                    if (static_cast<unsigned>(ih) >= static_cast<unsigned>(H)) continue;
                                    for (int kw = 0; kw < kW; ++kw) {
                                        const int iw = ow * sW - pL + kw;
                                        if (static_cast<unsigned>(iw) < static_cast<unsigned>(W)) {
                                            mx = std::max(mx, xp[static_cast<size_t>(ih) * W + iw]);
                                        }
                                    }
                                }
                                yp[static_cast<size_t>(oh) * outW + ow] = mx;
                            }
                        }
                    }
                }
                break;
            }
            case OpType::AveragePool: {
                const auto& X = get(0);
                const int N = static_cast<int>(X.dims[0]);
                const int C = static_cast<int>(X.dims[1]);
                const int H = static_cast<int>(X.dims[2]);
                const int W = static_cast<int>(X.dims[3]);
                const int kH = nd.attrs.kernel_shape[0], kW = nd.attrs.kernel_shape[1];
                const int sH = nd.attrs.strides[0], sW = nd.attrs.strides[1];
                const int pT = nd.attrs.pads[0], pL = nd.attrs.pads[1];
                const int pB = nd.attrs.pads[2], pR = nd.attrs.pads[3];
                const int outH = (H + pT + pB - kH) / sH + 1;
                const int outW = (W + pL + pR - kW) / sW + 1;
                Y.dtype = 1;
                Y.dims = {N, C, outH, outW};
                Y.f32.resize(static_cast<size_t>(N) * C * outH * outW);
                for (int n = 0; n < N; ++n) {
                    for (int c = 0; c < C; ++c) {
                        const float* xp = X.f32.data() + (static_cast<size_t>(n) * C + c) * H * W;
                        float* yp = Y.f32.data() + (static_cast<size_t>(n) * C + c) * outH * outW;
                        for (int oh = 0; oh < outH; ++oh) {
                            for (int ow = 0; ow < outW; ++ow) {
                                float sum = 0.0f;
                                int cnt = 0;
                                for (int kh = 0; kh < kH; ++kh) {
                                    const int ih = oh * sH - pT + kh;
                                    for (int kw = 0; kw < kW; ++kw) {
                                        const int iw = ow * sW - pL + kw;
                                        if (static_cast<unsigned>(ih) < static_cast<unsigned>(H) &&
                                            static_cast<unsigned>(iw) < static_cast<unsigned>(W)) {
                                            sum += xp[static_cast<size_t>(ih) * W + iw];
                                            ++cnt;
                                        } else if (nd.attrs.count_include_pad) {
                                            ++cnt;
                                        }
                                    }
                                }
                                yp[static_cast<size_t>(oh) * outW + ow] = cnt > 0 ? (sum / cnt) : 0.0f;
                            }
                        }
                    }
                }
                break;
            }
            case OpType::GlobalAveragePool:
            case OpType::ReduceMean: {
                const auto& X = get(0);
                const int N = static_cast<int>(X.dims[0]);
                const int C = static_cast<int>(X.dims[1]);
                const int H = static_cast<int>(X.dims[2]);
                const int W = static_cast<int>(X.dims[3]);
                const size_t hw = static_cast<size_t>(H) * W;
                Y.dtype = 1;
                Y.dims = {N, C, 1, 1};
                Y.f32.resize(static_cast<size_t>(N) * C);
                for (int nc = 0; nc < N * C; ++nc) {
                    const float* xp = X.f32.data() + static_cast<size_t>(nc) * hw;
                    double sum = 0.0;
                    for (size_t i = 0; i < hw; ++i) sum += xp[i];
                    Y.f32[nc] = static_cast<float>(sum / static_cast<double>(hw));
                }
                break;
            }
            case OpType::Resize: {
                const auto& X = get(0);
                const int N = static_cast<int>(X.dims[0]);
                const int C = static_cast<int>(X.dims[1]);
                const int H = static_cast<int>(X.dims[2]);
                const int W = static_cast<int>(X.dims[3]);
                int outH = H;
                int outW = W;
                float inv_sH = 1.0f;
                float inv_sW = 1.0f;
                if (nd.inputs.size() >= 4 && nd.inputs[3] != 0xFFFFFFFFu && get(3).i64.size() >= 4) {
                    const auto& sz = get(3).i64;
                    outH = static_cast<int>(sz[2]);
                    outW = static_cast<int>(sz[3]);
                    inv_sH = static_cast<float>(H) / static_cast<float>(std::max(1, outH));
                    inv_sW = static_cast<float>(W) / static_cast<float>(std::max(1, outW));
                } else {
                    const auto& scales = get(2).f32;  // [1, 1, sH, sW]
                    outH = static_cast<int>(std::floor(H * scales[2]));
                    outW = static_cast<int>(std::floor(W * scales[3]));
                    inv_sH = 1.0f / scales[2];
                    inv_sW = 1.0f / scales[3];
                }
                Y.dtype = 1;
                Y.dims = {N, C, outH, outW};
                Y.f32.resize(static_cast<size_t>(N) * C * outH * outW);
                for (int n = 0; n < N; ++n) {
                    for (int c = 0; c < C; ++c) {
                        const float* xp = X.f32.data() + (static_cast<size_t>(n) * C + c) * H * W;
                        float* yp = Y.f32.data() + (static_cast<size_t>(n) * C + c) * outH * outW;
                        for (int oh = 0; oh < outH; ++oh) {
                            const int ih = std::min(H - 1, static_cast<int>(std::floor(oh * inv_sH)));
                            const float* x_row = xp + static_cast<size_t>(ih) * W;
                            float* y_row = yp + static_cast<size_t>(oh) * outW;
                            for (int ow = 0; ow < outW; ++ow) {
                                const int iw = std::min(W - 1, static_cast<int>(std::floor(ow * inv_sW)));
                                y_row[ow] = x_row[iw];
                            }
                        }
                    }
                }
                break;
            }
            case OpType::Concat: {
                const auto& X0 = get(0);
                const int ndim = static_cast<int>(X0.dims.size());
                int axis = nd.attrs.axis;
                if (axis < 0) axis += ndim;
                int64_t total_ax = 0;
                for (size_t i = 0; i < nd.inputs.size(); ++i) {
                    total_ax += get(i).dims[axis];
                }
                Y.dtype = X0.dtype;
                Y.dims = X0.dims;
                Y.dims[axis] = total_ax;
                int64_t outer = 1, inner = 1;
                for (int d = 0; d < axis; ++d) outer *= X0.dims[d];
                for (int d = axis + 1; d < ndim; ++d) inner *= X0.dims[d];
                const size_t total = static_cast<size_t>(outer) * total_ax * inner;
                if (Y.dtype == 7) {
                    Y.i64.resize(total);
                    for (int64_t o = 0; o < outer; ++o) {
                        int64_t ax_off = 0;
                        for (size_t i = 0; i < nd.inputs.size(); ++i) {
                            const auto& Xi = get(i);
                            const int64_t chunk = Xi.dims[axis] * inner;
                            std::memcpy(Y.i64.data() + (o * total_ax + ax_off) * inner,
                                        Xi.i64.data() + o * chunk,
                                        static_cast<size_t>(chunk) * sizeof(int64_t));
                            ax_off += Xi.dims[axis];
                        }
                    }
                } else {
                    Y.f32.resize(total);
                    for (int64_t o = 0; o < outer; ++o) {
                        int64_t ax_off = 0;
                        for (size_t i = 0; i < nd.inputs.size(); ++i) {
                            const auto& Xi = get(i);
                            const int64_t chunk = Xi.dims[axis] * inner;
                            std::memcpy(Y.f32.data() + (o * total_ax + ax_off) * inner,
                                        Xi.f32.data() + o * chunk,
                                        static_cast<size_t>(chunk) * sizeof(float));
                            ax_off += Xi.dims[axis];
                        }
                    }
                }
                break;
            }
            case OpType::MatMul: {
                const auto& A = get(0);
                const auto& B = get(1);
                if (B.dims.size() == 1) {
                    const int K = static_cast<int>(B.dims[0]);
                    const int rows = static_cast<int>(A.numel() / K);
                    Y.dtype = 1;
                    Y.dims = A.dims;
                    if (!Y.dims.empty()) Y.dims.pop_back();
                    Y.f32.resize(static_cast<size_t>(rows));
                    for (int r = 0; r < rows; ++r) {
                        const float* ap = A.f32.data() + static_cast<size_t>(r) * K;
                        float acc = 0.0f;
                        for (int k = 0; k < K; ++k) acc += ap[k] * B.f32[k];
                        Y.f32[r] = acc;
                    }
                } else {
                    const int K = static_cast<int>(B.dims[0]);
                    const int M = static_cast<int>(B.dims[1]);
                    const int rows = static_cast<int>(A.numel() / K);
                    Y.dtype = 1;
                    Y.dims = A.dims;
                    Y.dims.back() = M;
                    Y.f32.resize(static_cast<size_t>(rows) * M);
                    detail::sgemm_nn(rows, M, K, A.f32.data(), K, B.f32.data(), M, Y.f32.data(), M, nullptr, pool);
                }
                break;
            }
            case OpType::Gemm: {
                const auto& A = get(0);  // [M, K]
                const auto& B = get(1);  // [N, K] if transB else [K, N]
                const float* bias = (nd.inputs.size() >= 3 && nd.inputs[2] != 0xFFFFFFFFu)
                                        ? get(2).f32.data() : nullptr;
                const int M = static_cast<int>(A.dims[0]);
                const int K = static_cast<int>(A.dims[1]);
                const int N = nd.attrs.transB ? static_cast<int>(B.dims[0]) : static_cast<int>(B.dims[1]);
                Y.dtype = 1;
                Y.dims = {M, N};
                Y.f32.resize(static_cast<size_t>(M) * N);
                for (int m = 0; m < M; ++m) {
                    const float* ar = A.f32.data() + static_cast<size_t>(m) * K;
                    for (int n = 0; n < N; ++n) {
                        double acc = 0.0;
                        if (nd.attrs.transB) {
                            const float* br = B.f32.data() + static_cast<size_t>(n) * K;
                            for (int k = 0; k < K; ++k) acc += ar[k] * br[k];
                        } else {
                            for (int k = 0; k < K; ++k) acc += ar[k] * B.f32[static_cast<size_t>(k) * N + n];
                        }
                        acc = nd.attrs.alpha * acc + (bias ? nd.attrs.beta * bias[n] : 0.0);
                        Y.f32[static_cast<size_t>(m) * N + n] = static_cast<float>(acc);
                    }
                }
                break;
            }
            case OpType::Softmax: {
                const auto& X = get(0);
                int axis = nd.attrs.axis;
                if (axis < 0) axis += static_cast<int>(X.dims.size());
                const int D = static_cast<int>(X.dims[axis]);
                const int outer = static_cast<int>(X.numel() / D);
                Y.dtype = 1;
                Y.dims = X.dims;
                Y.f32.resize(X.f32.size());
                for (int o = 0; o < outer; ++o) {
                    const float* xp = X.f32.data() + static_cast<size_t>(o) * D;
                    float* yp = Y.f32.data() + static_cast<size_t>(o) * D;
                    float mx = xp[0];
                    for (int d = 1; d < D; ++d) mx = std::max(mx, xp[d]);
                    double sum = 0.0;
                    for (int d = 0; d < D; ++d) {
                        const float e = std::exp(xp[d] - mx);
                        yp[d] = e;
                        sum += e;
                    }
                    const float inv = static_cast<float>(1.0 / sum);
                    for (int d = 0; d < D; ++d) yp[d] *= inv;
                }
                break;
            }
            case OpType::Squeeze: {
                const auto& X = get(0);
                Y.dtype = X.dtype;
                Y.f32 = X.f32;
                Y.dims.clear();
                if (nd.inputs.size() >= 2 && nd.inputs[1] != 0xFFFFFFFFu) {
                    const auto& axes = get(1).i64;
                    for (size_t i = 0; i < X.dims.size(); ++i) {
                        bool drop = false;
                        for (int64_t a : axes) {
                            if (a < 0) a += static_cast<int64_t>(X.dims.size());
                            if (a == static_cast<int64_t>(i)) drop = true;
                        }
                        if (!drop) Y.dims.push_back(X.dims[i]);
                    }
                } else {
                    for (int64_t d : X.dims) if (d != 1) Y.dims.push_back(d);
                }
                break;
            }
            case OpType::Transpose: {
                const auto& X = get(0);
                const size_t ndim = X.dims.size();
                Y.dtype = 1;
                Y.dims.resize(ndim);
                for (size_t i = 0; i < ndim; ++i) Y.dims[i] = X.dims[nd.attrs.perm[i]];
                Y.f32.resize(X.f32.size());
                if (ndim == 3 && nd.attrs.perm[0] == 0 && nd.attrs.perm[1] == 2 && nd.attrs.perm[2] == 1) {
                    const int N = static_cast<int>(X.dims[0]);
                    const int C = static_cast<int>(X.dims[1]);
                    const int T = static_cast<int>(X.dims[2]);
                    for (int n = 0; n < N; ++n) {
                        const float* src = X.f32.data() + static_cast<size_t>(n) * C * T;
                        float* dst = Y.f32.data() + static_cast<size_t>(n) * T * C;
                        for (int c = 0; c < C; ++c) {
                            for (int t = 0; t < T; ++t) {
                                dst[static_cast<size_t>(t) * C + c] = src[static_cast<size_t>(c) * T + t];
                            }
                        }
                    }
                } else if (ndim == 4 && nd.attrs.perm[0] == 0 && nd.attrs.perm[1] == 2 &&
                           nd.attrs.perm[2] == 3 && nd.attrs.perm[3] == 1) {
                    const int N = static_cast<int>(X.dims[0]);
                    const int C = static_cast<int>(X.dims[1]);
                    const int H = static_cast<int>(X.dims[2]);
                    const int W = static_cast<int>(X.dims[3]);
                    const size_t HW = static_cast<size_t>(H) * W;
                    for (int n = 0; n < N; ++n) {
                        const float* src = X.f32.data() + static_cast<size_t>(n) * C * HW;
                        float* dst = Y.f32.data() + static_cast<size_t>(n) * HW * C;
                        for (size_t p = 0; p < HW; ++p) {
                            float* dp = dst + p * C;
                            for (int c = 0; c < C; ++c) {
                                dp[c] = src[static_cast<size_t>(c) * HW + p];
                            }
                        }
                    }
                } else if (ndim <= 4) {
                    int64_t in_str[4]{1, 1, 1, 1};
                    for (int i = static_cast<int>(ndim) - 2; i >= 0; --i) {
                        in_str[i] = in_str[i + 1] * X.dims[i + 1];
                    }
                    int64_t out_coord[4]{0, 0, 0, 0};
                    const size_t tot = Y.f32.size();
                    for (size_t oi = 0; oi < tot; ++oi) {
                        int64_t ii = 0;
                        for (size_t d = 0; d < ndim; ++d) {
                            ii += out_coord[d] * in_str[nd.attrs.perm[d]];
                        }
                        Y.f32[oi] = X.f32[ii];
                        for (int d = static_cast<int>(ndim) - 1; d >= 0; --d) {
                            if (++out_coord[d] < Y.dims[d]) break;
                            out_coord[d] = 0;
                        }
                    }
                } else {
                    throw std::runtime_error("Unsupported Transpose permutation");
                }
                break;
            }
            case OpType::Flatten: {
                const auto& X = get(0);
                int axis = nd.attrs.axis;
                if (axis < 0) axis += static_cast<int>(X.dims.size());
                int64_t d0 = 1, d1 = 1;
                for (int i = 0; i < axis; ++i) d0 *= X.dims[i];
                for (size_t i = axis; i < X.dims.size(); ++i) d1 *= X.dims[i];
                Y.dtype = X.dtype;
                Y.dims = {d0, d1};
                Y.f32 = X.f32;
                break;
            }
            case OpType::Gather: {
                const auto& X = get(0);
                const auto& idx = get(1);
                int axis = nd.attrs.axis;
                if (axis < 0) axis += static_cast<int>(X.dims.size());
                if (axis == 1 && idx.dims.empty() && idx.i64.size() == 1 && X.dims.size() == 2) {
                    const int64_t N = X.dims[0], C = X.dims[1];
                    int64_t k = idx.i64[0];
                    if (k < 0) k += C;
                    Y.dtype = 1;
                    Y.dims = {N};
                    Y.f32.resize(static_cast<size_t>(N));
                    for (int64_t n = 0; n < N; ++n) Y.f32[n] = X.f32[n * C + k];
                } else {
                    throw std::runtime_error("Unsupported Gather shape");
                }
                break;
            }
            case OpType::Cast: {
                const auto& X = get(0);
                Y.dtype = 1;
                Y.dims = X.dims;
                Y.f32 = X.f32;
                break;
            }
            case OpType::Sqrt: {
                const auto& X = get(0);
                Y.dtype = 1;
                Y.dims = X.dims;
                Y.f32.resize(X.f32.size());
                for (size_t i = 0; i < X.f32.size(); ++i) {
                    Y.f32[i] = std::sqrt(std::max(0.0f, X.f32[i]));
                }
                break;
            }
            case OpType::Reshape: {
                const auto& X = get(0);
                const auto& tgt = get(1).i64;
                const int64_t total = static_cast<int64_t>(X.numel());
                std::vector<int64_t> out_dims(tgt.size());
                int neg_idx = -1;
                int64_t known = 1;
                for (size_t i = 0; i < tgt.size(); ++i) {
                    if (tgt[i] == -1) {
                        neg_idx = static_cast<int>(i);
                    } else if (tgt[i] == 0) {
                        out_dims[i] = X.dims[i];
                        known *= out_dims[i];
                    } else {
                        out_dims[i] = tgt[i];
                        known *= out_dims[i];
                    }
                }
                if (neg_idx >= 0) {
                    out_dims[neg_idx] = (known > 0) ? (total / known) : 0;
                }
                Y.dtype = X.dtype;
                Y.dims = std::move(out_dims);
                Y.f32 = X.f32;
                Y.i64 = X.i64;
                break;
            }
            case OpType::Split: {
                const auto& X = get(0);
                const int ndim = static_cast<int>(X.dims.size());
                int axis = nd.attrs.axis;
                if (axis < 0) axis += ndim;
                const size_t n_out = nd.outputs.size();
                std::vector<int64_t> splits(n_out, 0);
                if (nd.inputs.size() >= 2 && nd.inputs[1] != 0xFFFFFFFFu && !get(1).i64.empty()) {
                    const auto& sp = get(1).i64;
                    for (size_t k = 0; k < n_out; ++k) splits[k] = sp[k];
                } else {
                    const int64_t each = X.dims[axis] / static_cast<int64_t>(n_out);
                    for (size_t k = 0; k < n_out; ++k) splits[k] = each;
                }
                int64_t outer = 1, inner = 1;
                for (int d = 0; d < axis; ++d) outer *= X.dims[d];
                for (int d = axis + 1; d < ndim; ++d) inner *= X.dims[d];
                const int64_t ax_dim = X.dims[axis];

                int64_t ax_off = 0;
                for (size_t k = 0; k < n_out; ++k) {
                    auto& Yk = slots[nd.outputs[k]];
                    Yk.dtype = X.dtype;
                    Yk.dims = X.dims;
                    Yk.dims[axis] = splits[k];
                    const int64_t chunk = splits[k] * inner;
                    if (X.dtype == 7) {
                        Yk.i64.resize(static_cast<size_t>(outer) * chunk);
                        for (int64_t o = 0; o < outer; ++o) {
                            std::memcpy(Yk.i64.data() + o * chunk,
                                        X.i64.data() + (o * ax_dim + ax_off) * inner,
                                        static_cast<size_t>(chunk) * sizeof(int64_t));
                        }
                    } else {
                        Yk.f32.resize(static_cast<size_t>(outer) * chunk);
                        for (int64_t o = 0; o < outer; ++o) {
                            std::memcpy(Yk.f32.data() + o * chunk,
                                        X.f32.data() + (o * ax_dim + ax_off) * inner,
                                        static_cast<size_t>(chunk) * sizeof(float));
                        }
                    }
                    ax_off += splits[k];
                }
                break;
            }
        }
    }
};

}  // namespace qtensor::ocr::text
