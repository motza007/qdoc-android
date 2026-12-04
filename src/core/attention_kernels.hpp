#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "hybrid_scheduler.hpp"
#include "qtensor_format.hpp"

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif

namespace qtensor::attn {

struct AttentionConfig {
    int num_heads = 14;
    int num_kv_heads = 2;
    int head_dim = 64;
    int max_seq_len = 2048;
    float rope_theta = 1000000.0f;
    int quest_top_pages = 0;  // 0 = exact full scan; >0 = Quest K_min/K_max page-level sparse attention
};

struct RoPETable {
    int max_seq_len = 0;
    int head_dim = 0;
    int rotary_dim = 0;
    int half_dim = 0;
    std::vector<float> cos_tab;
    std::vector<float> sin_tab;

    void init(int max_seq, int hdim, float theta, int rdim = -1) {
        max_seq_len = max_seq;
        head_dim = hdim;
        rotary_dim = (rdim > 0 && rdim <= hdim) ? rdim : hdim;
        half_dim = rotary_dim / 2;
        cos_tab.resize(static_cast<size_t>(max_seq) * half_dim);
        sin_tab.resize(static_cast<size_t>(max_seq) * half_dim);

        std::vector<double> inv_freq(half_dim);
        for (int i = 0; i < half_dim; ++i) {
            const double exponent = static_cast<double>(2 * i) / static_cast<double>(rotary_dim);
            inv_freq[i] = 1.0 / std::pow(static_cast<double>(theta), exponent);
        }

        for (int pos = 0; pos < max_seq; ++pos) {
            float* c_row = cos_tab.data() + static_cast<size_t>(pos) * half_dim;
            float* s_row = sin_tab.data() + static_cast<size_t>(pos) * half_dim;
            for (int i = 0; i < half_dim; ++i) {
                const double angle = static_cast<double>(pos) * inv_freq[i];
                c_row[i] = static_cast<float>(std::cos(angle));
                s_row[i] = static_cast<float>(std::sin(angle));
            }
        }
    }
};

// Exact Qwen2 / Qwen3.5 half-split RoPE rotation in-place (supports partial RoPE via rope.half_dim).
inline void apply_rope_inplace(float* vec, int num_heads, int head_dim, int pos, const RoPETable& rope) {
    const int half = rope.half_dim;
    const int max_pos = (half > 0) ? static_cast<int>(rope.cos_tab.size() / static_cast<size_t>(half)) : 0;
    if (pos < 0 || pos >= max_pos) {
        throw std::out_of_range("RoPE position out of range");
    }
    const float* c = rope.cos_tab.data() + static_cast<size_t>(pos) * half;
    const float* s = rope.sin_tab.data() + static_cast<size_t>(pos) * half;

    for (int h = 0; h < num_heads; ++h) {
        float* x0 = vec + static_cast<size_t>(h) * head_dim;
        float* x1 = x0 + half;
        int i = 0;
#if defined(__aarch64__)
        for (; i + 4 <= half; i += 4) {
            const float32x4_t vx0 = vld1q_f32(x0 + i);
            const float32x4_t vx1 = vld1q_f32(x1 + i);
            const float32x4_t vc = vld1q_f32(c + i);
            const float32x4_t vs = vld1q_f32(s + i);
            // out0 = x0 * cos - x1 * sin
            const float32x4_t out0 = vfmsq_f32(vmulq_f32(vx0, vc), vx1, vs);
            // out1 = x1 * cos + x0 * sin
            const float32x4_t out1 = vfmaq_f32(vmulq_f32(vx1, vc), vx0, vs);
            vst1q_f32(x0 + i, out0);
            vst1q_f32(x1 + i, out1);
        }
#endif
        for (; i < half; ++i) {
            const float a = x0[i];
            const float b = x1[i];
            const float cv = c[i];
            const float sv = s[i];
            x0[i] = a * cv - b * sv;
            x1[i] = b * cv + a * sv;
        }
    }
}

// Exact Qwen3.5 / Qwen3-VL 3D Interleaved M-RoPE (IMRoPE) rotation in-place.
inline void apply_imrope_inplace(
    float* vec, int num_heads, int head_dim,
    int pt, int ph, int pw, int sec_h, int sec_w,
    const RoPETable& rope) {
    const int half = rope.half_dim;
    const int max_pos = (half > 0) ? static_cast<int>(rope.cos_tab.size() / static_cast<size_t>(half)) : 0;
    if (half <= 0 || half > 256 ||
        pt < 0 || pt >= max_pos ||
        ph < 0 || ph >= max_pos ||
        pw < 0 || pw >= max_pos) {
        throw std::out_of_range("IMRoPE position out of range");
    }
    const float* ct = rope.cos_tab.data() + static_cast<size_t>(pt) * half;
    const float* st = rope.sin_tab.data() + static_cast<size_t>(pt) * half;
    const float* ch = rope.cos_tab.data() + static_cast<size_t>(ph) * half;
    const float* sh = rope.sin_tab.data() + static_cast<size_t>(ph) * half;
    const float* cw = rope.cos_tab.data() + static_cast<size_t>(pw) * half;
    const float* sw = rope.sin_tab.data() + static_cast<size_t>(pw) * half;

    float c_row[256];
    float s_row[256];
    const int lim_h = std::min(half, sec_h * 3);
    const int lim_w = std::min(half, sec_w * 3);
    for (int i = 0; i < half; ++i) {
        const int mod3 = i % 3;
        if (mod3 == 1 && i < lim_h) {
            c_row[i] = ch[i];
            s_row[i] = sh[i];
        } else if (mod3 == 2 && i < lim_w) {
            c_row[i] = cw[i];
            s_row[i] = sw[i];
        } else {
            c_row[i] = ct[i];
            s_row[i] = st[i];
        }
    }

    for (int h = 0; h < num_heads; ++h) {
        float* x0 = vec + static_cast<size_t>(h) * head_dim;
        float* x1 = x0 + half;
        int i = 0;
#if defined(__aarch64__)
        for (; i + 4 <= half; i += 4) {
            const float32x4_t vx0 = vld1q_f32(x0 + i);
            const float32x4_t vx1 = vld1q_f32(x1 + i);
            const float32x4_t vc = vld1q_f32(c_row + i);
            const float32x4_t vs = vld1q_f32(s_row + i);
            const float32x4_t out0 = vfmsq_f32(vmulq_f32(vx0, vc), vx1, vs);
            const float32x4_t out1 = vfmaq_f32(vmulq_f32(vx1, vc), vx0, vs);
            vst1q_f32(x0 + i, out0);
            vst1q_f32(x1 + i, out1);
        }
#endif
        for (; i < half; ++i) {
            const float a = x0[i];
            const float b = x1[i];
            const float cv = c_row[i];
            const float sv = s_row[i];
            x0[i] = a * cv - b * sv;
            x1[i] = b * cv + a * sv;
        }
    }
}

// Adjacent-pair interleaved RoPE rotation in-place (GGML_ROPE_TYPE_NORM for Llama 3 / Mistral / DeepSeek).
inline void apply_rope_interleaved_inplace(float* vec, int num_heads, int head_dim, int pos, const RoPETable& rope) {
    const int half = rope.half_dim;
    const int max_pos = (half > 0) ? static_cast<int>(rope.cos_tab.size() / static_cast<size_t>(half)) : 0;
    if (pos < 0 || pos >= max_pos) {
        throw std::out_of_range("RoPE position out of range");
    }
    const float* c = rope.cos_tab.data() + static_cast<size_t>(pos) * half;
    const float* s = rope.sin_tab.data() + static_cast<size_t>(pos) * half;

    for (int h = 0; h < num_heads; ++h) {
        float* x = vec + static_cast<size_t>(h) * head_dim;
        for (int i = 0; i < half; ++i) {
            const float a = x[2 * i];
            const float b = x[2 * i + 1];
            const float cv = c[i];
            const float sv = s[i];
            x[2 * i]     = a * cv - b * sv;
            x[2 * i + 1] = b * cv + a * sv;
        }
    }
}

inline void f32_to_f16_vec(const float* src, uint16_t* dst, int n) {
    int i = 0;
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    for (; i + 4 <= n; i += 4) {
        const float32x4_t vf = vld1q_f32(src + i);
        const float16x4_t vh = vcvt_f16_f32(vf);
        vst1_u16(dst + i, vreinterpret_u16_f16(vh));
    }
#endif
    for (; i < n; ++i) {
        dst[i] = f32_to_f16(src[i]);
    }
}

inline void f16_to_f32_vec(const uint16_t* src, float* dst, int n) {
    int i = 0;
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    for (; i + 4 <= n; i += 4) {
        const uint16x4_t vu = vld1_u16(src + i);
        const float32x4_t vf = vcvt_f32_f16(vreinterpret_f16_u16(vu));
        vst1q_f32(dst + i, vf);
    }
#endif
    for (; i < n; ++i) {
        dst[i] = f16_to_f32(src[i]);
    }
}

// Cache-friendly FP16 KV Cache laid out as [kv_head][pos][head_dim] (64-byte aligned).
struct FP16KVCache {
    int num_kv_heads = 0;
    int max_seq_len = 0;
    int head_dim = 0;
    AlignedBuffer k_buf;
    AlignedBuffer v_buf;

    void init(int kv_heads, int max_seq, int hdim) {
        num_kv_heads = kv_heads;
        max_seq_len = max_seq;
        head_dim = hdim;
        const size_t total_bytes =
            static_cast<size_t>(kv_heads) * static_cast<size_t>(max_seq) * static_cast<size_t>(hdim) * sizeof(uint16_t);
        k_buf = make_aligned_buffer(total_bytes);
        v_buf = make_aligned_buffer(total_bytes);
    }

    uint16_t* k_ptr(int kv_h, int pos) {
        return reinterpret_cast<uint16_t*>(k_buf.get()) +
               (static_cast<size_t>(kv_h) * max_seq_len + pos) * head_dim;
    }

    uint16_t* v_ptr(int kv_h, int pos) {
        return reinterpret_cast<uint16_t*>(v_buf.get()) +
               (static_cast<size_t>(kv_h) * max_seq_len + pos) * head_dim;
    }

    const uint16_t* k_ptr(int kv_h, int pos) const {
        return reinterpret_cast<const uint16_t*>(k_buf.get()) +
               (static_cast<size_t>(kv_h) * max_seq_len + pos) * head_dim;
    }

    const uint16_t* v_ptr(int kv_h, int pos) const {
        return reinterpret_cast<const uint16_t*>(v_buf.get()) +
               (static_cast<size_t>(kv_h) * max_seq_len + pos) * head_dim;
    }

    void append_kv(int pos, const float* k_in, const float* v_in) {
        if (pos < 0 || pos >= max_seq_len) {
            throw std::out_of_range("KV cache position out of range");
        }
        for (int kv_h = 0; kv_h < num_kv_heads; ++kv_h) {
            f32_to_f16_vec(k_in + static_cast<size_t>(kv_h) * head_dim, k_ptr(kv_h, pos), head_dim);
            f32_to_f16_vec(v_in + static_cast<size_t>(kv_h) * head_dim, v_ptr(kv_h, pos), head_dim);
        }
    }
};

// Symmetric Q8_0 KV Cache: ~49% smaller RAM & ~2x lower Attention DRAM traffic vs FP16KVCache!
// Layout: int8 quantized vectors [kv_head][pos][head_dim] + per-(kv_head, pos) float32 scales.
inline void quantize_q8_head(const float* src, int dim, int8_t* dst, float& out_scale) {
    float amax = 0.0f;
    int i = 0;
#if defined(__aarch64__)
    float32x4_t vmax = vdupq_n_f32(0.0f);
    for (; i + 4 <= dim; i += 4) {
        vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(src + i)));
    }
    amax = vmaxvq_f32(vmax);
#endif
    for (; i < dim; ++i) {
        amax = std::max(amax, std::fabs(src[i]));
    }
    if (amax <= 0.0f) {
        out_scale = 0.0f;
        std::memset(dst, 0, static_cast<size_t>(dim));
        return;
    }
    out_scale = amax / 127.0f;
    const float inv = 127.0f / amax;
    i = 0;
#if defined(__aarch64__)
    const float32x4_t vinv = vdupq_n_f32(inv);
    for (; i + 16 <= dim; i += 16) {
        const int32x4_t q0 = vcvtaq_s32_f32(vmulq_f32(vld1q_f32(src + i + 0), vinv));
        const int32x4_t q1 = vcvtaq_s32_f32(vmulq_f32(vld1q_f32(src + i + 4), vinv));
        const int32x4_t q2 = vcvtaq_s32_f32(vmulq_f32(vld1q_f32(src + i + 8), vinv));
        const int32x4_t q3 = vcvtaq_s32_f32(vmulq_f32(vld1q_f32(src + i + 12), vinv));
        const int16x8_t p01 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
        const int16x8_t p23 = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
        vst1q_s8(dst + i, vcombine_s8(vqmovn_s16(p01), vqmovn_s16(p23)));
    }
#endif
    for (; i < dim; ++i) {
        dst[i] = static_cast<int8_t>(std::clamp<long>(std::lrint(src[i] * inv), -127L, 127L));
    }
}

inline void dequantize_q8_head(const int8_t* src, float scale, float* dst, int dim) {
    int i = 0;
#if defined(__aarch64__)
    const float32x4_t vsc = vdupq_n_f32(scale);
    for (; i + 16 <= dim; i += 16) {
        const int8x16_t s8 = vld1q_s8(src + i);
        const int16x8_t lo16 = vmovl_s8(vget_low_s8(s8));
        const int16x8_t hi16 = vmovl_s8(vget_high_s8(s8));
        vst1q_f32(dst + i + 0,  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))),  vsc));
        vst1q_f32(dst + i + 4,  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16))), vsc));
        vst1q_f32(dst + i + 8,  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))),  vsc));
        vst1q_f32(dst + i + 12, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16))), vsc));
    }
#endif
    for (; i < dim; ++i) {
        dst[i] = static_cast<float>(src[i]) * scale;
    }
}

constexpr int KV_PAGE_SIZE = 32;

struct Q8KVPage {
    int num_kv_heads = 0;
    int head_dim = 0;
    AlignedBuffer k_qs;
    AlignedBuffer v_qs;
    AlignedBuffer k_sc;
    AlignedBuffer v_sc;
    AlignedBuffer k_min;  // Quest-style per-page K bounding-box min [num_kv_heads * head_dim]
    AlignedBuffer k_max;  // Quest-style per-page K bounding-box max [num_kv_heads * head_dim]

    void init(int kv_heads, int hdim) {
        num_kv_heads = kv_heads;
        head_dim = hdim;
        const size_t q_bytes =
            static_cast<size_t>(kv_heads) * KV_PAGE_SIZE * static_cast<size_t>(hdim);
        const size_t s_bytes =
            static_cast<size_t>(kv_heads) * KV_PAGE_SIZE * sizeof(float);
        const size_t b_bytes =
            static_cast<size_t>(kv_heads) * static_cast<size_t>(hdim) * sizeof(float);
        k_qs = make_aligned_buffer(q_bytes);
        v_qs = make_aligned_buffer(q_bytes);
        k_sc = make_aligned_buffer(s_bytes);
        v_sc = make_aligned_buffer(s_bytes);
        k_min = make_aligned_buffer(b_bytes);
        k_max = make_aligned_buffer(b_bytes);
        const size_t n_b = static_cast<size_t>(kv_heads) * static_cast<size_t>(hdim);
        float* mn = reinterpret_cast<float*>(k_min.get());
        float* mx = reinterpret_cast<float*>(k_max.get());
        for (size_t i = 0; i < n_b; ++i) {
            mn[i] = 1e30f;
            mx[i] = -1e30f;
        }
    }

    size_t bytes() const {
        const size_t q_bytes =
            static_cast<size_t>(num_kv_heads) * KV_PAGE_SIZE * static_cast<size_t>(head_dim);
        const size_t s_bytes =
            static_cast<size_t>(num_kv_heads) * KV_PAGE_SIZE * sizeof(float);
        const size_t b_bytes =
            static_cast<size_t>(num_kv_heads) * static_cast<size_t>(head_dim) * sizeof(float);
        return (q_bytes + s_bytes + b_bytes) * 2ULL;
    }

    std::shared_ptr<Q8KVPage> clone() const {
        auto copy = std::make_shared<Q8KVPage>();
        copy->init(num_kv_heads, head_dim);
        const size_t q_bytes =
            static_cast<size_t>(num_kv_heads) * KV_PAGE_SIZE * static_cast<size_t>(head_dim);
        const size_t s_bytes =
            static_cast<size_t>(num_kv_heads) * KV_PAGE_SIZE * sizeof(float);
        const size_t b_bytes =
            static_cast<size_t>(num_kv_heads) * static_cast<size_t>(head_dim) * sizeof(float);
        if (k_qs.get() && copy->k_qs.get()) std::memcpy(copy->k_qs.get(), k_qs.get(), q_bytes);
        if (v_qs.get() && copy->v_qs.get()) std::memcpy(copy->v_qs.get(), v_qs.get(), q_bytes);
        if (k_sc.get() && copy->k_sc.get()) std::memcpy(copy->k_sc.get(), k_sc.get(), s_bytes);
        if (v_sc.get() && copy->v_sc.get()) std::memcpy(copy->v_sc.get(), v_sc.get(), s_bytes);
        if (k_min.get() && copy->k_min.get()) std::memcpy(copy->k_min.get(), k_min.get(), b_bytes);
        if (k_max.get() && copy->k_max.get()) std::memcpy(copy->k_max.get(), k_max.get(), b_bytes);
        return copy;
    }

    float* k_min_ptr(int kv_h) {
        return reinterpret_cast<float*>(k_min.get()) + static_cast<size_t>(kv_h) * head_dim;
    }
    float* k_max_ptr(int kv_h) {
        return reinterpret_cast<float*>(k_max.get()) + static_cast<size_t>(kv_h) * head_dim;
    }
    const float* k_min_ptr(int kv_h) const {
        return reinterpret_cast<const float*>(k_min.get()) + static_cast<size_t>(kv_h) * head_dim;
    }
    const float* k_max_ptr(int kv_h) const {
        return reinterpret_cast<const float*>(k_max.get()) + static_cast<size_t>(kv_h) * head_dim;
    }

    void update_k_bounds(int kv_h, const float* k_vec) {
        float* mn = k_min_ptr(kv_h);
        float* mx = k_max_ptr(kv_h);
        int i = 0;
#if defined(__aarch64__)
        for (; i + 4 <= head_dim; i += 4) {
            const float32x4_t kv = vld1q_f32(k_vec + i);
            vst1q_f32(mn + i, vminq_f32(vld1q_f32(mn + i), kv));
            vst1q_f32(mx + i, vmaxq_f32(vld1q_f32(mx + i), kv));
        }
#endif
        for (; i < head_dim; ++i) {
            if (k_vec[i] < mn[i]) mn[i] = k_vec[i];
            if (k_vec[i] > mx[i]) mx[i] = k_vec[i];
        }
    }

    int8_t* k_ptr(int kv_h, int in_page) {
        return reinterpret_cast<int8_t*>(k_qs.get()) +
               (static_cast<size_t>(kv_h) * KV_PAGE_SIZE + in_page) * head_dim;
    }

    int8_t* v_ptr(int kv_h, int in_page) {
        return reinterpret_cast<int8_t*>(v_qs.get()) +
               (static_cast<size_t>(kv_h) * KV_PAGE_SIZE + in_page) * head_dim;
    }

    const int8_t* k_ptr(int kv_h, int in_page) const {
        return reinterpret_cast<const int8_t*>(k_qs.get()) +
               (static_cast<size_t>(kv_h) * KV_PAGE_SIZE + in_page) * head_dim;
    }

    const int8_t* v_ptr(int kv_h, int in_page) const {
        return reinterpret_cast<const int8_t*>(v_qs.get()) +
               (static_cast<size_t>(kv_h) * KV_PAGE_SIZE + in_page) * head_dim;
    }

    float* k_scale_ptr(int kv_h, int in_page) {
        return reinterpret_cast<float*>(k_sc.get()) + static_cast<size_t>(kv_h) * KV_PAGE_SIZE + in_page;
    }

    float* v_scale_ptr(int kv_h, int in_page) {
        return reinterpret_cast<float*>(v_sc.get()) + static_cast<size_t>(kv_h) * KV_PAGE_SIZE + in_page;
    }

    const float* k_scale_ptr(int kv_h, int in_page) const {
        return reinterpret_cast<const float*>(k_sc.get()) + static_cast<size_t>(kv_h) * KV_PAGE_SIZE + in_page;
    }

    const float* v_scale_ptr(int kv_h, int in_page) const {
        return reinterpret_cast<const float*>(v_sc.get()) + static_cast<size_t>(kv_h) * KV_PAGE_SIZE + in_page;
    }
};

// Paged Copy-on-Write Q8_0 KV Cache: 0 bytes upfront until tokens arrive, CoW shared prefix pages!
struct Q8KVCache {
    int num_kv_heads = 0;
    int max_seq_len = 0;
    int head_dim = 0;
    int num_pages = 0;
    std::vector<std::shared_ptr<Q8KVPage>> pages;

    void init(int kv_heads, int max_seq, int hdim) {
        num_kv_heads = kv_heads;
        max_seq_len = max_seq;
        head_dim = hdim;
        num_pages = (max_seq > 0) ? ((max_seq + KV_PAGE_SIZE - 1) / KV_PAGE_SIZE) : 0;
        pages.assign(static_cast<size_t>(num_pages), nullptr);
    }

    void reset() {
        std::fill(pages.begin(), pages.end(), nullptr);
    }

    size_t total_bytes() const {
        size_t tot = 0;
        for (const auto& p : pages) {
            if (p) tot += p->bytes();
        }
        return tot;
    }

    Q8KVPage* ensure_writable_page(int page_idx) {
        if (page_idx < 0 || page_idx >= num_pages) {
            throw std::out_of_range("KV cache page out of range");
        }
        auto& sp = pages[static_cast<size_t>(page_idx)];
        if (!sp) {
            sp = std::make_shared<Q8KVPage>();
            sp->init(num_kv_heads, head_dim);
        } else if (sp.use_count() > 1) {
            sp = sp->clone();
        }
        return sp.get();
    }

    void reserve_writable_range(int start_pos, int count) {
        if (count <= 0) return;
        if (start_pos < 0 || start_pos + count > max_seq_len) {
            throw std::out_of_range("KV cache reserve position out of range");
        }
        const int p0 = start_pos / KV_PAGE_SIZE;
        const int p1 = (start_pos + count - 1) / KV_PAGE_SIZE;
        for (int p = p0; p <= p1; ++p) {
            ensure_writable_page(p);
        }
    }

    int8_t* k_ptr(int kv_h, int pos) {
        Q8KVPage* pg = ensure_writable_page(pos / KV_PAGE_SIZE);
        return pg->k_ptr(kv_h, pos % KV_PAGE_SIZE);
    }

    int8_t* v_ptr(int kv_h, int pos) {
        Q8KVPage* pg = ensure_writable_page(pos / KV_PAGE_SIZE);
        return pg->v_ptr(kv_h, pos % KV_PAGE_SIZE);
    }

    const int8_t* k_ptr(int kv_h, int pos) const {
        return pages[static_cast<size_t>(pos / KV_PAGE_SIZE)]->k_ptr(kv_h, pos % KV_PAGE_SIZE);
    }

    const int8_t* v_ptr(int kv_h, int pos) const {
        return pages[static_cast<size_t>(pos / KV_PAGE_SIZE)]->v_ptr(kv_h, pos % KV_PAGE_SIZE);
    }

    float* k_scale_ptr(int kv_h, int pos) {
        Q8KVPage* pg = ensure_writable_page(pos / KV_PAGE_SIZE);
        return pg->k_scale_ptr(kv_h, pos % KV_PAGE_SIZE);
    }

    float* v_scale_ptr(int kv_h, int pos) {
        Q8KVPage* pg = ensure_writable_page(pos / KV_PAGE_SIZE);
        return pg->v_scale_ptr(kv_h, pos % KV_PAGE_SIZE);
    }

    const float* k_scale_ptr(int kv_h, int pos) const {
        return pages[static_cast<size_t>(pos / KV_PAGE_SIZE)]->k_scale_ptr(kv_h, pos % KV_PAGE_SIZE);
    }

    const float* v_scale_ptr(int kv_h, int pos) const {
        return pages[static_cast<size_t>(pos / KV_PAGE_SIZE)]->v_scale_ptr(kv_h, pos % KV_PAGE_SIZE);
    }

    float k_scale(int kv_h, int pos) const { return *k_scale_ptr(kv_h, pos); }
    float v_scale(int kv_h, int pos) const { return *v_scale_ptr(kv_h, pos); }

    void append_kv(int pos, const float* k_in, const float* v_in) {
        if (pos < 0 || pos >= max_seq_len) {
            throw std::out_of_range("KV cache position out of range");
        }
        Q8KVPage* pg = ensure_writable_page(pos / KV_PAGE_SIZE);
        const int in_page = pos % KV_PAGE_SIZE;
        for (int kv_h = 0; kv_h < num_kv_heads; ++kv_h) {
            const float* k_src = k_in + static_cast<size_t>(kv_h) * head_dim;
            pg->update_k_bounds(kv_h, k_src);
            quantize_q8_head(k_src, head_dim,
                             pg->k_ptr(kv_h, in_page), *pg->k_scale_ptr(kv_h, in_page));
            quantize_q8_head(v_in + static_cast<size_t>(kv_h) * head_dim, head_dim,
                             pg->v_ptr(kv_h, in_page), *pg->v_scale_ptr(kv_h, in_page));
        }
    }
};

// Quest-style exact upper bound of dot(q, k) / sqrt(d) across all tokens in a KV page.
inline float quest_page_upper_bound(
    const float* q_head,
    const Q8KVPage& pg,
    int kv_h,
    int head_dim,
    float inv_sqrt_d) {
    const float* mn = pg.k_min_ptr(kv_h);
    const float* mx = pg.k_max_ptr(kv_h);
    float sum = 0.0f;
    int i = 0;
#if defined(__aarch64__)
    float32x4_t vacc = vdupq_n_f32(0.0f);
    for (; i + 4 <= head_dim; i += 4) {
        const float32x4_t qv = vld1q_f32(q_head + i);
        const float32x4_t p_lo = vmulq_f32(qv, vld1q_f32(mn + i));
        const float32x4_t p_hi = vmulq_f32(qv, vld1q_f32(mx + i));
        vacc = vaddq_f32(vacc, vmaxq_f32(p_lo, p_hi));
    }
    sum = vaddvq_f32(vacc);
#endif
    for (; i < head_dim; ++i) {
        const float qv = q_head[i];
        sum += std::max(qv * mn[i], qv * mx[i]);
    }
    return sum * inv_sqrt_d;
}

// Fast accurate exp(x) for x <= 0.0f (< 1e-6 relative error, zero libm overhead).
inline float fast_exp_neg(float x) {
    if (x <= -87.0f) return 0.0f;
    if (x >= 0.0f) return 1.0f;
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float LN2_HI = 0.693145751953125f;
    constexpr float LN2_LO = 1.428606765330187e-6f;
    const float kf = std::floor(x * LOG2E + 0.5f);
    const int32_t k = static_cast<int32_t>(kf);
    if (k + 127 <= 0) return 0.0f;
    const float r = (x - kf * LN2_HI) - kf * LN2_LO;
    const float poly = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * (0.04166667f + r * 0.00833333f))));
    const uint32_t pow2_bits = static_cast<uint32_t>(k + 127) << 23;
    float pow2k = 0.0f;
    std::memcpy(&pow2k, &pow2_bits, sizeof(pow2k));
    return poly * pow2k;
}

constexpr int ATTN_MAX_GROUP = 16;
constexpr int ATTN_MAX_HDIM = 256;

struct SplitPartial {
    float m_max[ATTN_MAX_GROUP];
    float l_sum[ATTN_MAX_GROUP];
    float acc[ATTN_MAX_GROUP][ATTN_MAX_HDIM];
};

// Reusable zero-allocation scratchpad for 2-pass Split-K GQA Flash-Decode & Tiled Prefill.
struct AttentionScratch {
    std::vector<SplitPartial> partials;
    std::vector<float> scores;       // [total_tasks * group_size * max_split_len]
    std::vector<float> prefill_acc;  // [total_tasks * 4 * group_size * head_dim]

    void ensure(int total_tasks, int group_size, int max_split_len) {
        if (static_cast<int>(partials.size()) < total_tasks) {
            partials.resize(static_cast<size_t>(total_tasks));
        }
        const size_t need = static_cast<size_t>(total_tasks) * static_cast<size_t>(group_size) *
                            static_cast<size_t>(max_split_len);
        if (scores.size() < need) {
            scores.resize(need);
        }
    }

    void ensure_prefill(int total_tasks, int group_size, int head_dim, int max_kv_len) {
        ensure(total_tasks, 4 * group_size, max_kv_len);
        const size_t need_acc = static_cast<size_t>(total_tasks) * 4ULL * static_cast<size_t>(group_size) *
                                static_cast<size_t>(head_dim);
        if (prefill_acc.size() < need_acc) {
            prefill_acc.resize(need_acc);
        }
    }
};

// Shared Split-K exact log-sum-exp merge helper across all KV cache backends.
inline void merge_split_partials(
    int head_dim,
    int group_size,
    int splits,
    const AttentionConfig& cfg,
    float* out,
    const AttentionScratch& scratch) {
    for (int kv_h = 0; kv_h < cfg.num_kv_heads; ++kv_h) {
        const int q_base = kv_h * group_size;
        for (int g = 0; g < group_size; ++g) {
            float m_global = -std::numeric_limits<float>::infinity();
            for (int sp = 0; sp < splits; ++sp) {
                m_global = std::max(m_global, scratch.partials[static_cast<size_t>(kv_h * splits + sp)].m_max[g]);
            }

            float merged[ATTN_MAX_HDIM];
            std::memset(merged, 0, static_cast<size_t>(head_dim) * sizeof(float));
            float l_global = 0.0f;

            for (int sp = 0; sp < splits; ++sp) {
                const SplitPartial& part = scratch.partials[static_cast<size_t>(kv_h * splits + sp)];
                if (part.l_sum[g] <= 0.0f) continue;
                const float w = fast_exp_neg(part.m_max[g] - m_global);
                l_global += part.l_sum[g] * w;
                const float* pa = part.acc[g];
#if defined(__aarch64__)
                const float32x4_t vw = vdupq_n_f32(w);
                int i = 0;
                for (; i + 4 <= head_dim; i += 4) {
                    vst1q_f32(merged + i, vfmaq_f32(vld1q_f32(merged + i), vld1q_f32(pa + i), vw));
                }
                for (; i < head_dim; ++i) merged[i] += pa[i] * w;
#else
                for (int i = 0; i < head_dim; ++i) merged[i] += pa[i] * w;
#endif
            }

            const float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
            float* dst = out + static_cast<size_t>(q_base + g) * head_dim;
            for (int i = 0; i < head_dim; ++i) {
                dst[i] = merged[i] * inv_l;
            }
        }
    }
}

// Zero-Alloc 2-Pass Split-K Native FP16 GQA Flash-Decode over FP16 KV Cache.
// Pass 1: Native ARMv8.2 FP16 (vfmaq_f16, 8-wide) QK dot products -> scores[g][t]
// Pass 2: Single fast_exp_neg softmax + Zero-Rescale sparse V accumulation (no acc*alpha!)
inline void gqa_attention_decode(
    const float* q,  // [num_heads * head_dim], already RoPE-rotated
    const FP16KVCache& kv,
    int seq_len,
    const AttentionConfig& cfg,
    float* out,  // [num_heads * head_dim]
    PersistentThreadPool& pool,
    AttentionScratch& scratch) {
    const int head_dim = cfg.head_dim;
    const int group_size = cfg.num_heads / cfg.num_kv_heads;
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(head_dim));

    const int splits = (seq_len >= 64 && pool.size() > cfg.num_kv_heads)
                           ? std::max(1, pool.size() / cfg.num_kv_heads)
                           : 1;
    const int total_tasks = cfg.num_kv_heads * splits;
    const int max_split_len = (seq_len + splits - 1) / splits + 1;
    scratch.ensure(total_tasks, group_size, max_split_len);

    const size_t task_score_stride = static_cast<size_t>(group_size) * static_cast<size_t>(max_split_len);

    pool.parallel_for(0, total_tasks, [&](int task_start, int task_end) {
        for (int task = task_start; task < task_end; ++task) {
            const int kv_h = task / splits;
            const int sp = task % splits;
            const int t_start = (seq_len * sp) / splits;
            const int t_end = (seq_len * (sp + 1)) / splits;
            const int len = t_end - t_start;
            const int q_base = kv_h * group_size;

            SplitPartial& part = scratch.partials[static_cast<size_t>(task)];
            float* task_scores = scratch.scores.data() + static_cast<size_t>(task) * task_score_stride;

            for (int g = 0; g < group_size; ++g) {
                std::memset(part.acc[g], 0, static_cast<size_t>(head_dim) * sizeof(float));
                part.m_max[g] = -std::numeric_limits<float>::infinity();
                part.l_sum[g] = 0.0f;
            }
            if (len <= 0) continue;

            // --- PASS 1: QK dot products ---
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
            // Keep Q in FP32 and accumulate widened FP16 KV reads in FP32 to avoid saturation/drift on long contexts.
            float q_grp[ATTN_MAX_GROUP][ATTN_MAX_HDIM];
            for (int g = 0; g < group_size; ++g) {
                std::memcpy(q_grp[g], q + static_cast<size_t>(q_base + g) * head_dim,
                            static_cast<size_t>(head_dim) * sizeof(float));
            }

            const float16_t* k_base_f16 = reinterpret_cast<const float16_t*>(kv.k_ptr(kv_h, t_start));
            for (int j = 0; j < len; ++j) {
                const float16_t* kp = k_base_f16 + static_cast<size_t>(j) * head_dim;
                if (j + 4 < len) {
                    __builtin_prefetch(kp + static_cast<size_t>(4) * head_dim, 0, 0);
                }

                if (head_dim == 64) {
                    const float16x8_t k0 = vld1q_f16(kp + 0);
                    const float16x8_t k1 = vld1q_f16(kp + 8);
                    const float16x8_t k2 = vld1q_f16(kp + 16);
                    const float16x8_t k3 = vld1q_f16(kp + 24);
                    const float16x8_t k4 = vld1q_f16(kp + 32);
                    const float16x8_t k5 = vld1q_f16(kp + 40);
                    const float16x8_t k6 = vld1q_f16(kp + 48);
                    const float16x8_t k7 = vld1q_f16(kp + 56);
                    const float32x4_t f0  = vcvt_f32_f16(vget_low_f16(k0));
                    const float32x4_t f1  = vcvt_f32_f16(vget_high_f16(k0));
                    const float32x4_t f2  = vcvt_f32_f16(vget_low_f16(k1));
                    const float32x4_t f3  = vcvt_f32_f16(vget_high_f16(k1));
                    const float32x4_t f4  = vcvt_f32_f16(vget_low_f16(k2));
                    const float32x4_t f5  = vcvt_f32_f16(vget_high_f16(k2));
                    const float32x4_t f6  = vcvt_f32_f16(vget_low_f16(k3));
                    const float32x4_t f7  = vcvt_f32_f16(vget_high_f16(k3));
                    const float32x4_t f8  = vcvt_f32_f16(vget_low_f16(k4));
                    const float32x4_t f9  = vcvt_f32_f16(vget_high_f16(k4));
                    const float32x4_t f10 = vcvt_f32_f16(vget_low_f16(k5));
                    const float32x4_t f11 = vcvt_f32_f16(vget_high_f16(k5));
                    const float32x4_t f12 = vcvt_f32_f16(vget_low_f16(k6));
                    const float32x4_t f13 = vcvt_f32_f16(vget_high_f16(k6));
                    const float32x4_t f14 = vcvt_f32_f16(vget_low_f16(k7));
                    const float32x4_t f15 = vcvt_f32_f16(vget_high_f16(k7));

                    for (int g = 0; g < group_size; ++g) {
                        const float* qg = q_grp[g];
                        float32x4_t a0 = vmulq_f32(vld1q_f32(qg + 0), f0);
                        float32x4_t a1 = vmulq_f32(vld1q_f32(qg + 4), f1);
                        float32x4_t a2 = vmulq_f32(vld1q_f32(qg + 8), f2);
                        float32x4_t a3 = vmulq_f32(vld1q_f32(qg + 12), f3);
                        a0 = vfmaq_f32(a0, vld1q_f32(qg + 16), f4);
                        a1 = vfmaq_f32(a1, vld1q_f32(qg + 20), f5);
                        a2 = vfmaq_f32(a2, vld1q_f32(qg + 24), f6);
                        a3 = vfmaq_f32(a3, vld1q_f32(qg + 28), f7);
                        a0 = vfmaq_f32(a0, vld1q_f32(qg + 32), f8);
                        a1 = vfmaq_f32(a1, vld1q_f32(qg + 36), f9);
                        a2 = vfmaq_f32(a2, vld1q_f32(qg + 40), f10);
                        a3 = vfmaq_f32(a3, vld1q_f32(qg + 44), f11);
                        a0 = vfmaq_f32(a0, vld1q_f32(qg + 48), f12);
                        a1 = vfmaq_f32(a1, vld1q_f32(qg + 52), f13);
                        a2 = vfmaq_f32(a2, vld1q_f32(qg + 56), f14);
                        a3 = vfmaq_f32(a3, vld1q_f32(qg + 60), f15);
                        const float32x4_t fsum = vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3));
                        const float sc = vaddvq_f32(fsum) * inv_sqrt_d;
                        task_scores[static_cast<size_t>(g) * len + j] = sc;
                        if (sc > part.m_max[g]) part.m_max[g] = sc;
                    }
                } else {
                    for (int g = 0; g < group_size; ++g) {
                        const float* qg = q_grp[g];
                        float32x4_t a0 = vdupq_n_f32(0.0f);
                        float32x4_t a1 = vdupq_n_f32(0.0f);
                        int i = 0;
                        for (; i + 8 <= head_dim; i += 8) {
                            const float16x8_t kh = vld1q_f16(kp + i);
                            a0 = vfmaq_f32(a0, vld1q_f32(qg + i + 0), vcvt_f32_f16(vget_low_f16(kh)));
                            a1 = vfmaq_f32(a1, vld1q_f32(qg + i + 4), vcvt_f32_f16(vget_high_f16(kh)));
                        }
                        float dot = vaddvq_f32(vaddq_f32(a0, a1));
                        for (; i < head_dim; ++i) {
                            dot += qg[i] * static_cast<float>(kp[i]);
                        }
                        const float sc = dot * inv_sqrt_d;
                        task_scores[static_cast<size_t>(g) * len + j] = sc;
                        if (sc > part.m_max[g]) part.m_max[g] = sc;
                    }
                }
            }
#else
            float q_grp[ATTN_MAX_GROUP][ATTN_MAX_HDIM];
            for (int g = 0; g < group_size; ++g) {
                std::memcpy(q_grp[g], q + static_cast<size_t>(q_base + g) * head_dim, static_cast<size_t>(head_dim) * sizeof(float));
            }
            float k_f32[ATTN_MAX_HDIM];
            for (int j = 0; j < len; ++j) {
                f16_to_f32_vec(kv.k_ptr(kv_h, t_start + j), k_f32, head_dim);
                for (int g = 0; g < group_size; ++g) {
                    const float* qg = q_grp[g];
                    float dot = 0.0f;
                    for (int i = 0; i < head_dim; ++i) dot += qg[i] * k_f32[i];
                    const float sc = dot * inv_sqrt_d;
                    task_scores[static_cast<size_t>(g) * len + j] = sc;
                    if (sc > part.m_max[g]) part.m_max[g] = sc;
                }
            }
#endif

            // --- PASS 2A: Vectorized Softmax probabilities (ONE fast_exp_neg per score, NO acc*alpha!) ---
            for (int g = 0; g < group_size; ++g) {
                const float mg = part.m_max[g];
                float* srow = task_scores + static_cast<size_t>(g) * len;
                float lsum = 0.0f;
                for (int j = 0; j < len; ++j) {
                    const float p = fast_exp_neg(srow[j] - mg);
                    srow[j] = p;
                    lsum += p;
                }
                part.l_sum[g] = lsum;
            }

            // --- PASS 2B: Sparse-Skip Zero-Rescale V Accumulation ---
            float v_f32[ATTN_MAX_HDIM];
            for (int j = 0; j < len; ++j) {
                bool any_active = false;
                for (int g = 0; g < group_size; ++g) {
                    if (task_scores[static_cast<size_t>(g) * len + j] > 1e-7f) {
                        any_active = true;
                        break;
                    }
                }
                if (!any_active) continue;

                const uint16_t* vp = kv.v_ptr(kv_h, t_start + j);
#if defined(__GNUC__) || defined(__clang__)
                if (j + 4 < len) {
                    __builtin_prefetch(vp + static_cast<size_t>(4) * head_dim, 0, 0);
                }
#endif
                f16_to_f32_vec(vp, v_f32, head_dim);

                for (int g = 0; g < group_size; ++g) {
                    const float p = task_scores[static_cast<size_t>(g) * len + j];
                    if (p <= 1e-7f) continue;
                    float* ag = part.acc[g];
#if defined(__aarch64__)
                    const float32x4_t vp_vec = vdupq_n_f32(p);
                    int i = 0;
                    for (; i + 8 <= head_dim; i += 8) {
                        vst1q_f32(ag + i + 0, vfmaq_f32(vld1q_f32(ag + i + 0), vld1q_f32(v_f32 + i + 0), vp_vec));
                        vst1q_f32(ag + i + 4, vfmaq_f32(vld1q_f32(ag + i + 4), vld1q_f32(v_f32 + i + 4), vp_vec));
                    }
                    for (; i < head_dim; ++i) ag[i] += v_f32[i] * p;
#else
                    for (int i = 0; i < head_dim; ++i) ag[i] += v_f32[i] * p;
#endif
                }
            }
        }
    });

    // Exact log-sum-exp reduction across splits per KV head
    merge_split_partials(head_dim, group_size, splits, cfg, out, scratch);
}

// Zero-Alloc 2-Pass Split-K SDOT Flash-Decode over Q8_0 KV Cache.
inline void gqa_attention_decode(
    const float* q,
    const Q8KVCache& kv,
    int seq_len,
    const AttentionConfig& cfg,
    float* out,
    PersistentThreadPool& pool,
    AttentionScratch& scratch) {
    const int head_dim = cfg.head_dim;
    const int group_size = cfg.num_heads / cfg.num_kv_heads;
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(head_dim));

    const int splits = (seq_len >= 64 && pool.size() > cfg.num_kv_heads)
                           ? std::max(1, pool.size() / cfg.num_kv_heads)
                           : 1;
    const int total_tasks = cfg.num_kv_heads * splits;
    const int max_split_len = (seq_len + splits - 1) / splits + 1;
    scratch.ensure(total_tasks, group_size, max_split_len);

    const size_t task_score_stride = static_cast<size_t>(group_size) * static_cast<size_t>(max_split_len);

    pool.parallel_for(0, total_tasks, [&](int task_start, int task_end) {
        for (int task = task_start; task < task_end; ++task) {
            const int kv_h = task / splits;
            const int sp = task % splits;
            const int t_start = (seq_len * sp) / splits;
            const int t_end = (seq_len * (sp + 1)) / splits;
            const int len = t_end - t_start;
            const int q_base = kv_h * group_size;

            SplitPartial& part = scratch.partials[static_cast<size_t>(task)];
            float* task_scores = scratch.scores.data() + static_cast<size_t>(task) * task_score_stride;

            for (int g = 0; g < group_size; ++g) {
                std::memset(part.acc[g], 0, static_cast<size_t>(head_dim) * sizeof(float));
                part.m_max[g] = -std::numeric_limits<float>::infinity();
                part.l_sum[g] = 0.0f;
            }
            if (len <= 0) continue;

            int8_t q_i8[ATTN_MAX_GROUP][ATTN_MAX_HDIM];
            float q_sc[ATTN_MAX_GROUP];
            for (int g = 0; g < group_size; ++g) {
                quantize_q8_head(q + static_cast<size_t>(q_base + g) * head_dim, head_dim, q_i8[g], q_sc[g]);
            }

            // Optional Quest-style Page-Level Sparse Pruning (Sink page 0 + last 4 pages + Top-K upper-bound pages)
            const int total_pages = (seq_len + KV_PAGE_SIZE - 1) / KV_PAGE_SIZE;
            const bool use_quest = (cfg.quest_top_pages > 0 && total_pages > cfg.quest_top_pages + 6);
            std::vector<uint8_t> page_keep;
            if (use_quest) {
                page_keep.assign(static_cast<size_t>(total_pages), 0);
                page_keep[0] = 1;  // Attention Sink
                const int win_start = std::max(1, total_pages - 4);
                for (int p = win_start; p < total_pages; ++p) page_keep[static_cast<size_t>(p)] = 1;
                std::vector<std::pair<float, int>> cand;
                cand.reserve(static_cast<size_t>(win_start - 1));
                for (int p = 1; p < win_start; ++p) {
                    const Q8KVPage* pg_c = (p < kv.num_pages) ? kv.pages[static_cast<size_t>(p)].get() : nullptr;
                    if (!pg_c) continue;
                    float best_ub = -1e30f;
                    for (int g = 0; g < group_size; ++g) {
                        const float ub = quest_page_upper_bound(
                            q + static_cast<size_t>(q_base + g) * head_dim, *pg_c, kv_h, head_dim, inv_sqrt_d);
                        if (ub > best_ub) best_ub = ub;
                    }
                    cand.emplace_back(best_ub, p);
                }
                const int k_keep = std::min<int>(cfg.quest_top_pages, static_cast<int>(cand.size()));
                if (k_keep > 0) {
                    std::nth_element(cand.begin(), cand.begin() + k_keep, cand.end(),
                                     [](const auto& a, const auto& b) { return a.first > b.first; });
                    for (int i = 0; i < k_keep; ++i) {
                        page_keep[static_cast<size_t>(cand[static_cast<size_t>(i)].second)] = 1;
                    }
                }
            }

            // --- PASS 1: SDOT (v82/v86) / NEON int8x8 (v80) QK dot products (Paged Q8 KV) ---
            int j_off = 0;
            for (int pos = t_start; pos < t_end;) {
                const int p_idx = pos / KV_PAGE_SIZE;
                const int in_pg = pos % KV_PAGE_SIZE;
                const int chunk = std::min(t_end - pos, KV_PAGE_SIZE - in_pg);
                const Q8KVPage* pg = (p_idx < kv.num_pages) ? kv.pages[static_cast<size_t>(p_idx)].get() : nullptr;
                if (!pg || (use_quest && !page_keep[static_cast<size_t>(p_idx)])) {
                    for (int g = 0; g < group_size; ++g) {
                        for (int lj = 0; lj < chunk; ++lj) {
                            task_scores[static_cast<size_t>(g) * len + j_off + lj] = -1e30f;
                        }
                    }
                    j_off += chunk;
                    pos += chunk;
                    continue;
                }
                const int8_t* k_base = pg->k_ptr(kv_h, in_pg);
                const float* ks_base = pg->k_scale_ptr(kv_h, in_pg);
                for (int lj = 0; lj < chunk; ++lj) {
                    const int j = j_off + lj;
                    const int8_t* kp = k_base + static_cast<size_t>(lj) * head_dim;
#if defined(__GNUC__) || defined(__clang__)
                    if (lj + 4 < chunk) {
                        __builtin_prefetch(kp + static_cast<size_t>(4) * head_dim, 0, 0);
                    }
#endif
                    const float k_scale_d = ks_base[lj] * inv_sqrt_d;
                    for (int g = 0; g < group_size; ++g) {
                        const int8_t* qg = q_i8[g];
                        int32_t dot_i = 0;
                        int i = 0;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
                        int32x4_t acc0 = vdupq_n_s32(0);
                        int32x4_t acc1 = vdupq_n_s32(0);
                        for (; i + 32 <= head_dim; i += 32) {
                            acc0 = vdotq_s32(acc0, vld1q_s8(kp + i), vld1q_s8(qg + i));
                            acc1 = vdotq_s32(acc1, vld1q_s8(kp + i + 16), vld1q_s8(qg + i + 16));
                        }
                        for (; i + 16 <= head_dim; i += 16) {
                            acc0 = vdotq_s32(acc0, vld1q_s8(kp + i), vld1q_s8(qg + i));
                        }
                        dot_i = vaddvq_s32(vaddq_s32(acc0, acc1));
#elif defined(__aarch64__)
                        int32x4_t acc32 = vdupq_n_s32(0);
                        for (; i + 16 <= head_dim; i += 16) {
                            const int8x16_t kv16 = vld1q_s8(kp + i);
                            const int8x16_t qv16 = vld1q_s8(qg + i);
                            const int16x8_t p0 = vmull_s8(vget_low_s8(kv16), vget_low_s8(qv16));
                            const int16x8_t p1 = vmull_s8(vget_high_s8(kv16), vget_high_s8(qv16));
                            acc32 = vpadalq_s16(acc32, p0);
                            acc32 = vpadalq_s16(acc32, p1);
                        }
                        dot_i = vaddvq_s32(acc32);
#endif
                        for (; i < head_dim; ++i) {
                            dot_i += static_cast<int32_t>(kp[i]) * static_cast<int32_t>(qg[i]);
                        }
                        const float sc = static_cast<float>(dot_i) * (q_sc[g] * k_scale_d);
                        task_scores[static_cast<size_t>(g) * len + j] = sc;
                        if (sc > part.m_max[g]) part.m_max[g] = sc;
                    }
                }
                j_off += chunk;
                pos += chunk;
            }

            // --- PASS 2A: Softmax probabilities ---
            for (int g = 0; g < group_size; ++g) {
                const float mg = part.m_max[g];
                float* srow = task_scores + static_cast<size_t>(g) * len;
                float lsum = 0.0f;
                for (int j = 0; j < len; ++j) {
                    const float p = fast_exp_neg(srow[j] - mg);
                    srow[j] = p;
                    lsum += p;
                }
                part.l_sum[g] = lsum;
            }

            // --- PASS 2B: Sparse-Skip Zero-Rescale V Accumulation (Paged Q8 KV) ---
            float v_f32[ATTN_MAX_HDIM];
            j_off = 0;
            for (int pos = t_start; pos < t_end;) {
                const int p_idx = pos / KV_PAGE_SIZE;
                const int in_pg = pos % KV_PAGE_SIZE;
                const int chunk = std::min(t_end - pos, KV_PAGE_SIZE - in_pg);
                const Q8KVPage* pg = (p_idx < kv.num_pages) ? kv.pages[static_cast<size_t>(p_idx)].get() : nullptr;
                if (!pg) {
                    j_off += chunk;
                    pos += chunk;
                    continue;
                }
                const int8_t* v_base = pg->v_ptr(kv_h, in_pg);
                const float* vs_base = pg->v_scale_ptr(kv_h, in_pg);
                for (int lj = 0; lj < chunk; ++lj) {
                    const int j = j_off + lj;
                    bool any_active = false;
                    for (int g = 0; g < group_size; ++g) {
                        if (task_scores[static_cast<size_t>(g) * len + j] > 1e-7f) {
                            any_active = true;
                            break;
                        }
                    }
                    if (!any_active) continue;

                    const int8_t* vp = v_base + static_cast<size_t>(lj) * head_dim;
#if defined(__GNUC__) || defined(__clang__)
                    if (lj + 4 < chunk) {
                        __builtin_prefetch(vp + static_cast<size_t>(4) * head_dim, 0, 0);
                    }
#endif
                    dequantize_q8_head(vp, vs_base[lj], v_f32, head_dim);

                    for (int g = 0; g < group_size; ++g) {
                        const float p = task_scores[static_cast<size_t>(g) * len + j];
                        if (p <= 1e-7f) continue;
                        float* ag = part.acc[g];
#if defined(__aarch64__)
                        const float32x4_t vp_vec = vdupq_n_f32(p);
                        int i = 0;
                        for (; i + 8 <= head_dim; i += 8) {
                            vst1q_f32(ag + i + 0, vfmaq_f32(vld1q_f32(ag + i + 0), vld1q_f32(v_f32 + i + 0), vp_vec));
                            vst1q_f32(ag + i + 4, vfmaq_f32(vld1q_f32(ag + i + 4), vld1q_f32(v_f32 + i + 4), vp_vec));
                        }
                        for (; i < head_dim; ++i) ag[i] += v_f32[i] * p;
#else
                        for (int i = 0; i < head_dim; ++i) ag[i] += v_f32[i] * p;
#endif
                    }
                }
                j_off += chunk;
                pos += chunk;
            }
        }
    });

    merge_split_partials(head_dim, group_size, splits, cfg, out, scratch);
}

// Convenience overload with internal thread-safe scratch (for simple callers)
inline void gqa_attention_decode(
    const float* q,
    const FP16KVCache& kv,
    int seq_len,
    const AttentionConfig& cfg,
    float* out,
    PersistentThreadPool& pool) {
    static thread_local AttentionScratch tl_scratch;
    gqa_attention_decode(q, kv, seq_len, cfg, out, pool, tl_scratch);
}

inline void gqa_attention_decode(
    const float* q,
    const Q8KVCache& kv,
    int seq_len,
    const AttentionConfig& cfg,
    float* out,
    PersistentThreadPool& pool) {
    static thread_local AttentionScratch tl_scratch;
    gqa_attention_decode(q, kv, seq_len, cfg, out, pool, tl_scratch);
}

// Tiled FlashAttention-2 Batch Prefill over Paged Q8_0 KV Cache.
// Processes TILE_Q=4 consecutive query tokens per (kv_h, tile) task so each K/V page
// is streamed ONCE from RAM for all 4 queries instead of once per token (cuts KV traffic 4x).
inline void gqa_attention_prefill_batch(
    const float* q_batch,  // [batch * num_heads * head_dim], already RoPE-rotated
    const Q8KVCache& kv,
    int start_pos,
    int batch,
    const AttentionConfig& cfg,
    float* out_batch,      // [batch * num_heads * head_dim]
    PersistentThreadPool& pool,
    AttentionScratch& scratch) {
    if (batch <= 0) return;
    if (batch == 1) {
        gqa_attention_decode(q_batch, kv, start_pos + 1, cfg, out_batch, pool, scratch);
        return;
    }
    const int head_dim = cfg.head_dim;
    const int group_size = cfg.num_heads / cfg.num_kv_heads;
    const int q_dim = cfg.num_heads * head_dim;
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(head_dim));
    constexpr int kTileQ = 4;
    const int num_tiles = (batch + kTileQ - 1) / kTileQ;
    const int total_tasks = cfg.num_kv_heads * num_tiles;
    const int max_kv_len = start_pos + batch;
    scratch.ensure_prefill(total_tasks, group_size, head_dim, max_kv_len);

    const size_t task_score_stride = static_cast<size_t>(kTileQ) * static_cast<size_t>(group_size) *
                                     static_cast<size_t>(max_kv_len);
    const size_t task_acc_stride = static_cast<size_t>(kTileQ) * static_cast<size_t>(group_size) *
                                   static_cast<size_t>(head_dim);

    pool.parallel_for(0, total_tasks, [&](int task_start, int task_end) {
        for (int task = task_start; task < task_end; ++task) {
            const int kv_h = task / num_tiles;
            const int tile = task % num_tiles;
            const int t0 = tile * kTileQ;
            const int t1 = std::min(batch, t0 + kTileQ);
            const int t_cnt = t1 - t0;
            const int kv_len = start_pos + t1;
            const int q_base = kv_h * group_size;

            float* task_scores = scratch.scores.data() + static_cast<size_t>(task) * task_score_stride;
            float* task_acc = scratch.prefill_acc.data() + static_cast<size_t>(task) * task_acc_stride;
            std::memset(task_acc, 0, static_cast<size_t>(t_cnt) * static_cast<size_t>(group_size) *
                                       static_cast<size_t>(head_dim) * sizeof(float));

            int8_t q_i8[kTileQ][ATTN_MAX_GROUP][ATTN_MAX_HDIM];
            float q_sc[kTileQ][ATTN_MAX_GROUP];
            float m_max[kTileQ][ATTN_MAX_GROUP];
            float l_sum[kTileQ][ATTN_MAX_GROUP];
            for (int ti = 0; ti < t_cnt; ++ti) {
                const float* q_t = q_batch + static_cast<size_t>(t0 + ti) * q_dim;
                for (int g = 0; g < group_size; ++g) {
                    quantize_q8_head(q_t + static_cast<size_t>(q_base + g) * head_dim, head_dim,
                                     q_i8[ti][g], q_sc[ti][g]);
                    m_max[ti][g] = -std::numeric_limits<float>::infinity();
                    l_sum[ti][g] = 0.0f;
                }
            }

            // --- PASS 1: Single paged K pass shared across t_cnt queries ---
            for (int pos = 0; pos < kv_len;) {
                const int p_idx = pos / KV_PAGE_SIZE;
                const int in_pg = pos % KV_PAGE_SIZE;
                const int chunk = std::min(kv_len - pos, KV_PAGE_SIZE - in_pg);
                const Q8KVPage* pg = (p_idx < kv.num_pages) ? kv.pages[static_cast<size_t>(p_idx)].get() : nullptr;
                if (!pg) {
                    for (int ti = 0; ti < t_cnt; ++ti) {
                        const int limit = start_pos + t0 + ti + 1;
                        for (int lj = 0; lj < chunk && pos + lj < limit; ++lj) {
                            for (int g = 0; g < group_size; ++g) {
                                task_scores[(static_cast<size_t>(ti) * group_size + g) * kv_len + (pos + lj)] = -1e30f;
                            }
                        }
                    }
                    pos += chunk;
                    continue;
                }
                const int8_t* k_base = pg->k_ptr(kv_h, in_pg);
                const float* ks_base = pg->k_scale_ptr(kv_h, in_pg);
                for (int lj = 0; lj < chunk; ++lj) {
                    const int abs_pos = pos + lj;
                    const int ti_begin = std::max(0, abs_pos - (start_pos + t0));
                    if (ti_begin >= t_cnt) continue;
                    const int8_t* kp = k_base + static_cast<size_t>(lj) * head_dim;
#if defined(__GNUC__) || defined(__clang__)
                    if (lj + 4 < chunk) {
                        __builtin_prefetch(kp + static_cast<size_t>(4) * head_dim, 0, 0);
                    }
#endif
                    const float k_scale_d = ks_base[lj] * inv_sqrt_d;
                    for (int ti = ti_begin; ti < t_cnt; ++ti) {
                        for (int g = 0; g < group_size; ++g) {
                            const int8_t* qg = q_i8[ti][g];
                            int32_t dot_i = 0;
                            int i = 0;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
                            int32x4_t acc0 = vdupq_n_s32(0);
                            int32x4_t acc1 = vdupq_n_s32(0);
                            for (; i + 32 <= head_dim; i += 32) {
                                acc0 = vdotq_s32(acc0, vld1q_s8(kp + i), vld1q_s8(qg + i));
                                acc1 = vdotq_s32(acc1, vld1q_s8(kp + i + 16), vld1q_s8(qg + i + 16));
                            }
                            for (; i + 16 <= head_dim; i += 16) {
                                acc0 = vdotq_s32(acc0, vld1q_s8(kp + i), vld1q_s8(qg + i));
                            }
                            dot_i = vaddvq_s32(vaddq_s32(acc0, acc1));
#elif defined(__aarch64__)
                            int32x4_t acc32 = vdupq_n_s32(0);
                            for (; i + 16 <= head_dim; i += 16) {
                                const int8x16_t kv16 = vld1q_s8(kp + i);
                                const int8x16_t qv16 = vld1q_s8(qg + i);
                                const int16x8_t p0 = vmull_s8(vget_low_s8(kv16), vget_low_s8(qv16));
                                const int16x8_t p1 = vmull_s8(vget_high_s8(kv16), vget_high_s8(qv16));
                                acc32 = vpadalq_s16(acc32, p0);
                                acc32 = vpadalq_s16(acc32, p1);
                            }
                            dot_i = vaddvq_s32(acc32);
#endif
                            for (; i < head_dim; ++i) {
                                dot_i += static_cast<int32_t>(kp[i]) * static_cast<int32_t>(qg[i]);
                            }
                            const float sc = static_cast<float>(dot_i) * (q_sc[ti][g] * k_scale_d);
                            task_scores[(static_cast<size_t>(ti) * group_size + g) * kv_len + abs_pos] = sc;
                            if (sc > m_max[ti][g]) m_max[ti][g] = sc;
                        }
                    }
                }
                pos += chunk;
            }

            // --- PASS 2A: Vectorized Causal Softmax ---
            for (int ti = 0; ti < t_cnt; ++ti) {
                const int q_len = start_pos + t0 + ti + 1;
                for (int g = 0; g < group_size; ++g) {
                    const float mg = m_max[ti][g];
                    float* srow = task_scores + (static_cast<size_t>(ti) * group_size + g) * kv_len;
                    float lsum = 0.0f;
                    for (int p = 0; p < q_len; ++p) {
                        const float pr = fast_exp_neg(srow[p] - mg);
                        srow[p] = pr;
                        lsum += pr;
                    }
                    l_sum[ti][g] = lsum;
                }
            }

            // --- PASS 2B: Single paged V pass shared across t_cnt queries ---
            float v_f32[ATTN_MAX_HDIM];
            for (int pos = 0; pos < kv_len;) {
                const int p_idx = pos / KV_PAGE_SIZE;
                const int in_pg = pos % KV_PAGE_SIZE;
                const int chunk = std::min(kv_len - pos, KV_PAGE_SIZE - in_pg);
                const Q8KVPage* pg = (p_idx < kv.num_pages) ? kv.pages[static_cast<size_t>(p_idx)].get() : nullptr;
                if (!pg) {
                    pos += chunk;
                    continue;
                }
                const int8_t* v_base = pg->v_ptr(kv_h, in_pg);
                const float* vs_base = pg->v_scale_ptr(kv_h, in_pg);
                for (int lj = 0; lj < chunk; ++lj) {
                    const int abs_pos = pos + lj;
                    const int ti_begin = std::max(0, abs_pos - (start_pos + t0));
                    if (ti_begin >= t_cnt) continue;
                    bool any_active = false;
                    for (int ti = ti_begin; ti < t_cnt && !any_active; ++ti) {
                        for (int g = 0; g < group_size; ++g) {
                            if (task_scores[(static_cast<size_t>(ti) * group_size + g) * kv_len + abs_pos] > 1e-7f) {
                                any_active = true;
                                break;
                            }
                        }
                    }
                    if (!any_active) continue;

                    const int8_t* vp = v_base + static_cast<size_t>(lj) * head_dim;
#if defined(__GNUC__) || defined(__clang__)
                    if (lj + 4 < chunk) {
                        __builtin_prefetch(vp + static_cast<size_t>(4) * head_dim, 0, 0);
                    }
#endif
                    dequantize_q8_head(vp, vs_base[lj], v_f32, head_dim);

                    for (int ti = ti_begin; ti < t_cnt; ++ti) {
                        for (int g = 0; g < group_size; ++g) {
                            const float pr = task_scores[(static_cast<size_t>(ti) * group_size + g) * kv_len + abs_pos];
                            if (pr <= 1e-7f) continue;
                            float* ag = task_acc + (static_cast<size_t>(ti) * group_size + g) * head_dim;
#if defined(__aarch64__)
                            const float32x4_t vp_vec = vdupq_n_f32(pr);
                            int i = 0;
                            for (; i + 8 <= head_dim; i += 8) {
                                vst1q_f32(ag + i + 0, vfmaq_f32(vld1q_f32(ag + i + 0), vld1q_f32(v_f32 + i + 0), vp_vec));
                                vst1q_f32(ag + i + 4, vfmaq_f32(vld1q_f32(ag + i + 4), vld1q_f32(v_f32 + i + 4), vp_vec));
                            }
                            for (; i < head_dim; ++i) ag[i] += v_f32[i] * pr;
#else
                            for (int i = 0; i < head_dim; ++i) ag[i] += v_f32[i] * pr;
#endif
                        }
                    }
                }
                pos += chunk;
            }

            // --- Final Normalize -> out_batch ---
            for (int ti = 0; ti < t_cnt; ++ti) {
                float* out_t = out_batch + static_cast<size_t>(t0 + ti) * q_dim;
                for (int g = 0; g < group_size; ++g) {
                    const float inv_l = (l_sum[ti][g] > 0.0f) ? (1.0f / l_sum[ti][g]) : 0.0f;
                    const float* ag = task_acc + (static_cast<size_t>(ti) * group_size + g) * head_dim;
                    float* dst = out_t + static_cast<size_t>(q_base + g) * head_dim;
                    for (int i = 0; i < head_dim; ++i) {
                        dst[i] = ag[i] * inv_l;
                    }
                }
            }
        }
    });
}

struct AttnTestIO {
    int num_heads = 0;
    int num_kv_heads = 0;
    int head_dim = 0;
    int seq_len = 0;
    std::vector<float> q_raw;
    std::vector<float> k_seq_raw;
    std::vector<float> v_seq_raw;
    std::vector<float> expected_out;
};

inline AttnTestIO load_attn_test_io(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        throw std::runtime_error("Cannot open attention test IO file: " + path);
    }
    char magic[4] = {};
    ifs.read(magic, 4);
    if (!ifs || std::memcmp(magic, "QATN", 4) != 0) {
        throw std::runtime_error("Invalid QATN magic header in: " + path);
    }
    AttnTestIO io;
    io.num_heads = static_cast<int>(detail::read_le<uint32_t>(ifs));
    io.num_kv_heads = static_cast<int>(detail::read_le<uint32_t>(ifs));
    io.head_dim = static_cast<int>(detail::read_le<uint32_t>(ifs));
    io.seq_len = static_cast<int>(detail::read_le<uint32_t>(ifs));

    const size_t q_sz = static_cast<size_t>(io.num_heads) * io.head_dim;
    const size_t kv_sz = static_cast<size_t>(io.seq_len) * io.num_kv_heads * io.head_dim;
    io.q_raw.resize(q_sz);
    io.k_seq_raw.resize(kv_sz);
    io.v_seq_raw.resize(kv_sz);
    io.expected_out.resize(q_sz);

    ifs.read(reinterpret_cast<char*>(io.q_raw.data()), static_cast<std::streamsize>(q_sz * sizeof(float)));
    ifs.read(reinterpret_cast<char*>(io.k_seq_raw.data()), static_cast<std::streamsize>(kv_sz * sizeof(float)));
    ifs.read(reinterpret_cast<char*>(io.v_seq_raw.data()), static_cast<std::streamsize>(kv_sz * sizeof(float)));
    ifs.read(reinterpret_cast<char*>(io.expected_out.data()), static_cast<std::streamsize>(q_sz * sizeof(float)));
    if (!ifs) {
        throw std::runtime_error("Truncated QATN payload in: " + path);
    }
    return io;
}

// -----------------------------------------------------------------------------
// Singularity Engine v2: TurboQuant Hadamard-Rotated 4-bit KV Cache
// Spins outlier channels across coordinates via orthonormal FWHT (O(d log d))
// BEFORE 4-bit symmetric quantization, cutting KV RAM ~3.8-4.0x vs FP16 while
// computing QK^T and P*V directly in the rotated domain (1 FWHT per head).
// -----------------------------------------------------------------------------
inline void fwht_inplace(float* x, int n) {
    if (!x || n <= 1 || (n & (n - 1)) != 0) return;
    for (int len = 1; len < n; len <<= 1) {
        const int step = len << 1;
        for (int i = 0; i < n; i += step) {
            for (int j = 0; j < len; ++j) {
                const float u = x[i + j];
                const float v = x[i + j + len];
                x[i + j] = u + v;
                x[i + j + len] = u - v;
            }
        }
    }
    const float inv_sqrt_n = 1.0f / std::sqrt(static_cast<float>(n));
    for (int i = 0; i < n; ++i) x[i] *= inv_sqrt_n;
}

inline void quantize_q4_head_hadamard(const float* src, int dim, uint8_t* dst_packed, uint16_t* dst_scales) {
    float buf[256];
    std::vector<float> heap_buf;
    float* work = (dim <= 256) ? buf : (heap_buf.resize(static_cast<size_t>(dim)), heap_buf.data());
    std::copy(src, src + dim, work);
    fwht_inplace(work, dim);

    const int nblocks = dim / 32;
    for (int b = 0; b < nblocks; ++b) {
        const float* blk = work + static_cast<size_t>(b) * 32;
        uint8_t* out_b = dst_packed + static_cast<size_t>(b) * 16;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            amax = std::max(amax, std::fabs(blk[i]));
        }
        const float sc = (amax > 1e-12f) ? (amax / 7.0f) : 1.0f;
        const uint16_t hs = f32_to_f16(sc);
        dst_scales[b] = hs;
        const float sc_eff = f16_to_f32(hs);
        const float inv = (amax > 1e-12f && sc_eff > 0.0f) ? (1.0f / sc_eff) : 0.0f;
        for (int j = 0; j < 16; ++j) {
            const int q0 = std::clamp(static_cast<int>(std::lrint(blk[j] * inv)), -8, 7) + 8;
            const int q1 = std::clamp(static_cast<int>(std::lrint(blk[j + 16] * inv)), -8, 7) + 8;
            out_b[j] = static_cast<uint8_t>(q0 | (q1 << 4));
        }
    }
}

inline void dequantize_q4_head_hadamard(const uint8_t* src_packed, const uint16_t* src_scales, float* dst, int dim) {
    const int nblocks = dim / 32;
    for (int b = 0; b < nblocks; ++b) {
        const uint8_t* inp = src_packed + static_cast<size_t>(b) * 16;
        const float sc = f16_to_f32(src_scales[b]);
        float* out_b = dst + static_cast<size_t>(b) * 32;
        for (int j = 0; j < 16; ++j) {
            const uint8_t bv = inp[j];
            out_b[j]      = static_cast<float>(static_cast<int>(bv & 0x0F) - 8) * sc;
            out_b[j + 16] = static_cast<float>(static_cast<int>(bv >> 4)   - 8) * sc;
        }
    }
    fwht_inplace(dst, dim);
}

struct Q4HadamardKVCache {
    int num_kv_heads = 0;
    int head_dim = 0;
    int num_blocks = 0;
    int max_seq_len = 0;
    std::vector<uint8_t> k_data;
    std::vector<uint8_t> v_data;
    std::vector<uint16_t> k_scale;
    std::vector<uint16_t> v_scale;

    void init(int kv_heads, int h_dim, int max_seq) {
        num_kv_heads = kv_heads;
        head_dim = h_dim;
        num_blocks = h_dim / 32;
        max_seq_len = max_seq;
        const size_t total_packed = static_cast<size_t>(kv_heads) * static_cast<size_t>(max_seq) * static_cast<size_t>(h_dim / 2);
        const size_t total_scales = static_cast<size_t>(kv_heads) * static_cast<size_t>(max_seq) * static_cast<size_t>(num_blocks);
        k_data.assign(total_packed, 0);
        v_data.assign(total_packed, 0);
        k_scale.assign(total_scales, 0);
        v_scale.assign(total_scales, 0);
    }

    size_t memory_bytes() const {
        return k_data.size() + v_data.size() + (k_scale.size() + v_scale.size()) * sizeof(uint16_t);
    }

    const uint8_t* k_ptr(int kv_head, int pos) const {
        return k_data.data() + (static_cast<size_t>(kv_head) * max_seq_len + pos) * (head_dim / 2);
    }
    uint8_t* k_mut(int kv_head, int pos) {
        return k_data.data() + (static_cast<size_t>(kv_head) * max_seq_len + pos) * (head_dim / 2);
    }
    const uint8_t* v_ptr(int kv_head, int pos) const {
        return v_data.data() + (static_cast<size_t>(kv_head) * max_seq_len + pos) * (head_dim / 2);
    }
    uint8_t* v_mut(int kv_head, int pos) {
        return v_data.data() + (static_cast<size_t>(kv_head) * max_seq_len + pos) * (head_dim / 2);
    }
    const uint16_t* k_sc_ptr(int kv_head, int pos) const {
        return k_scale.data() + (static_cast<size_t>(kv_head) * max_seq_len + pos) * num_blocks;
    }
    uint16_t* k_sc_mut(int kv_head, int pos) {
        return k_scale.data() + (static_cast<size_t>(kv_head) * max_seq_len + pos) * num_blocks;
    }
    const uint16_t* v_sc_ptr(int kv_head, int pos) const {
        return v_scale.data() + (static_cast<size_t>(kv_head) * max_seq_len + pos) * num_blocks;
    }
    uint16_t* v_sc_mut(int kv_head, int pos) {
        return v_scale.data() + (static_cast<size_t>(kv_head) * max_seq_len + pos) * num_blocks;
    }

    void append(int pos, const float* k_in, const float* v_in) {
        for (int kv_h = 0; kv_h < num_kv_heads; ++kv_h) {
            quantize_q4_head_hadamard(k_in + static_cast<size_t>(kv_h) * head_dim, head_dim,
                                      k_mut(kv_h, pos), k_sc_mut(kv_h, pos));
            quantize_q4_head_hadamard(v_in + static_cast<size_t>(kv_h) * head_dim, head_dim,
                                      v_mut(kv_h, pos), v_sc_mut(kv_h, pos));
        }
    }
};

inline void gqa_attention_decode_q4_hadamard(
    const float* q,
    const Q4HadamardKVCache& kv,
    int seq_len,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    float* out) {
    const int gqa_ratio = std::max(1, num_heads / std::max(1, num_kv_heads));
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const int nblocks = head_dim / 32;
    std::vector<float> scores(static_cast<size_t>(seq_len));
    std::vector<float> q_rot(static_cast<size_t>(head_dim));
    std::vector<float> acc(static_cast<size_t>(head_dim));

    for (int h = 0; h < num_heads; ++h) {
        const int kv_h = h / gqa_ratio;
        const float* qh = q + static_cast<size_t>(h) * head_dim;
        std::copy(qh, qh + head_dim, q_rot.data());
        fwht_inplace(q_rot.data(), head_dim);

        float max_s = -1e30f;
        for (int t = 0; t < seq_len; ++t) {
            const uint8_t* kp = kv.k_ptr(kv_h, t);
            const uint16_t* ksc = kv.k_sc_ptr(kv_h, t);
            float dot = 0.0f;
            for (int b = 0; b < nblocks; ++b) {
                const uint8_t* kb = kp + static_cast<size_t>(b) * 16;
                const float* qb = q_rot.data() + static_cast<size_t>(b) * 32;
                float bdot = 0.0f;
                for (int j = 0; j < 16; ++j) {
                    const uint8_t bv = kb[j];
                    bdot += qb[j]      * static_cast<float>(static_cast<int>(bv & 0x0F) - 8)
                          + qb[j + 16] * static_cast<float>(static_cast<int>(bv >> 4)   - 8);
                }
                dot += bdot * f16_to_f32(ksc[b]);
            }
            const float s = dot * inv_sqrt_d;
            scores[static_cast<size_t>(t)] = s;
            if (s > max_s) max_s = s;
        }

        double sum_exp = 0.0;
        for (int t = 0; t < seq_len; ++t) {
            const float e = std::exp(scores[static_cast<size_t>(t)] - max_s);
            scores[static_cast<size_t>(t)] = e;
            sum_exp += static_cast<double>(e);
        }
        const float inv_sum = (sum_exp > 0.0) ? static_cast<float>(1.0 / sum_exp) : 1.0f;

        std::fill(acc.begin(), acc.end(), 0.0f);
        for (int t = 0; t < seq_len; ++t) {
            const float p = scores[static_cast<size_t>(t)] * inv_sum;
            if (p <= 1e-7f) continue;
            const uint8_t* vp = kv.v_ptr(kv_h, t);
            const uint16_t* vsc = kv.v_sc_ptr(kv_h, t);
            for (int b = 0; b < nblocks; ++b) {
                const float p_v = p * f16_to_f32(vsc[b]);
                const uint8_t* vb = vp + static_cast<size_t>(b) * 16;
                float* ab = acc.data() + static_cast<size_t>(b) * 32;
                for (int j = 0; j < 16; ++j) {
                    const uint8_t bv = vb[j];
                    ab[j]      += p_v * static_cast<float>(static_cast<int>(bv & 0x0F) - 8);
                    ab[j + 16] += p_v * static_cast<float>(static_cast<int>(bv >> 4)   - 8);
                }
            }
        }
        fwht_inplace(acc.data(), head_dim);
        std::copy(acc.begin(), acc.end(), out + static_cast<size_t>(h) * head_dim);
    }
}

}  // namespace qtensor::attn
