#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <memory>
#include <numeric>
#include <regex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "../core/hybrid_scheduler.hpp"

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace qtensor::nlp {

struct NlpEntity {
    std::string label;
    std::string text;
    int start_byte = 0;
    int end_byte = 0;
};

struct NlpLineResult {
    std::vector<float> lower;       // [L * 3]
    std::vector<float> states;      // [L * 384]
    std::vector<float> u;           // [W * 1024]
    std::vector<float> ner_logits;  // [W * 33]
    std::vector<float> upos_logits; // [W * 17]
    std::vector<std::string> words;
    std::vector<std::pair<int, int>> word_byte_spans;
    std::vector<NlpEntity> entities;
    int num_chars = 0;
    int num_words = 0;
};

struct NlpDocResult {
    std::vector<NlpEntity> entities;
    std::string masked_markdown;
    std::string suggested_name;
    double nlp_ms = 0.0;
};

namespace detail {

constexpr uint64_t kHashMul = 0x9E3779B97F4A7C15ULL;
constexpr int kLenBucket[17] = {0, 0, 0, 1, 2, 3, 3, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5};

inline uint32_t crc32_ieee(const uint8_t* data, size_t len) {
    uint32_t crc = 0xFFFFFFFFU;
    for (size_t i = 0; i < len; ++i) {
        crc ^= data[i];
        for (int b = 0; b < 8; ++b) {
            crc = (crc >> 1) ^ (0xEDB88320U & static_cast<uint32_t>(-static_cast<int32_t>(crc & 1U)));
        }
    }
    return ~crc;
}

inline int64_t word_bucket(const std::string& utf8_word, uint32_t buckets) {
    if (buckets <= 1) return 0;
    uint32_t c = crc32_ieee(reinterpret_cast<const uint8_t*>(utf8_word.data()), utf8_word.size());
    return 1 + static_cast<int64_t>(c % (buckets - 1));
}

inline bool is_unicode_space(uint32_t cp) {
    if (cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\f' || cp == '\v') return true;
    if (cp == 0x0085 || cp == 0x00A0 || cp == 0x1680 || cp == 0x2028 || cp == 0x2029 ||
        cp == 0x202F || cp == 0x205F || cp == 0x3000) return true;
    return (cp >= 0x2000 && cp <= 0x200A);
}

inline bool is_no_start_thai(uint32_t cp) {
    if (cp == 0x0E30 || cp == 0x0E31 || cp == 0x0E32 || cp == 0x0E33 || cp == 0x0E45) return true;
    if (cp >= 0x0E34 && cp <= 0x0E3A) return true;
    if (cp >= 0x0E47 && cp <= 0x0E4E) return true;
    return false;
}

inline bool is_leading_thai(uint32_t cp) {
    return (cp >= 0x0E40 && cp <= 0x0E44);
}

inline bool is_decimal_cp(uint32_t cp) {
    if (cp >= '0' && cp <= '9') return true;
    if (cp >= 0x0E50 && cp <= 0x0E59) return true;  // Thai digits
    if (cp >= 0xFF10 && cp <= 0xFF19) return true;  // Fullwidth digits
    return false;
}

inline bool is_latin_cut_cp(uint32_t cp) {
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
    if (cp >= 0x0300 && cp <= 0x036F) return true;  // Combining diacritical marks
    if (cp >= 0x00C0 && cp <= 0x024F && cp != 0x00D7 && cp != 0x00F7) return true;
    if (cp >= 0x1E00 && cp <= 0x1EFF) return true;
    if (cp >= 0xFF21 && cp <= 0xFF3A) return true;
    if (cp >= 0xFF41 && cp <= 0xFF5A) return true;
    return false;
}

inline void decode_utf8_with_offsets(
        const std::string& s,
        std::vector<uint32_t>& cps,
        std::vector<int>& byte_starts,
        std::vector<int>& byte_ends) {
    cps.clear();
    byte_starts.clear();
    byte_ends.clear();
    const unsigned char* p = reinterpret_cast<const unsigned char*>(s.data());
    size_t i = 0;
    const size_t n = s.size();
    while (i < n) {
        size_t st = i;
        uint32_t cp = 0;
        unsigned char b0 = p[i];
        if (b0 < 0x80) {
            cp = b0;
            i += 1;
        } else if ((b0 & 0xE0) == 0xC0 && i + 1 < n) {
            cp = ((b0 & 0x1F) << 6) | (p[i + 1] & 0x3F);
            i += 2;
        } else if ((b0 & 0xF0) == 0xE0 && i + 2 < n) {
            cp = ((b0 & 0x0F) << 12) | ((p[i + 1] & 0x3F) << 6) | (p[i + 2] & 0x3F);
            i += 3;
        } else if ((b0 & 0xF8) == 0xF0 && i + 3 < n) {
            cp = ((b0 & 0x07) << 18) | ((p[i + 1] & 0x3F) << 12) | ((p[i + 2] & 0x3F) << 6) | (p[i + 3] & 0x3F);
            i += 4;
        } else {
            cp = 0xFFFD;
            i += 1;
        }
        cps.push_back(cp);
        byte_starts.push_back(static_cast<int>(st));
        byte_ends.push_back(static_cast<int>(i));
    }
}

inline float sigmoid_fast(float x) {
    if (x >= 20.0f) return 1.0f;
    if (x <= -20.0f) return 0.0f;
    return 1.0f / (1.0f + std::exp(-x));
}

inline void quantize_sym_i8(const float* x, int K, std::vector<int8_t>& x_q, float& scale) {
    x_q.resize(K);
    float amax = 0.0f;
#if defined(__aarch64__)
    float32x4_t vmax = vdupq_n_f32(0.0f);
    int k = 0;
    for (; k + 4 <= K; k += 4) {
        vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(x + k)));
    }
    amax = vmaxvq_f32(vmax);
    for (; k < K; ++k) amax = std::max(amax, std::fabs(x[k]));
#else
    for (int k = 0; k < K; ++k) amax = std::max(amax, std::fabs(x[k]));
#endif
    if (amax < 1e-12f) {
        scale = 1.0f;
        std::memset(x_q.data(), 0, K);
        return;
    }
    scale = amax / 127.0f;
    const float inv = 127.0f / amax;
    for (int k = 0; k < K; ++k) {
        int v = static_cast<int>(std::lrintf(x[k] * inv));
        x_q[k] = static_cast<int8_t>(std::clamp(v, -127, 127));
    }
}

inline int32_t dot_i8_i8(const int8_t* a, const int8_t* b, int K) {
    int32_t acc = 0;
    int k = 0;
#if defined(__ARM_FEATURE_DOTPROD)
    int32x4_t vsum0 = vdupq_n_s32(0);
    int32x4_t vsum1 = vdupq_n_s32(0);
    for (; k + 32 <= K; k += 32) {
        vsum0 = vdotq_s32(vsum0, vld1q_s8(a + k), vld1q_s8(b + k));
        vsum1 = vdotq_s32(vsum1, vld1q_s8(a + k + 16), vld1q_s8(b + k + 16));
    }
    for (; k + 16 <= K; k += 16) {
        vsum0 = vdotq_s32(vsum0, vld1q_s8(a + k), vld1q_s8(b + k));
    }
    acc = vaddvq_s32(vaddq_s32(vsum0, vsum1));
#elif defined(__aarch64__)
    int32x4_t vsum0 = vdupq_n_s32(0);
    int32x4_t vsum1 = vdupq_n_s32(0);
    for (; k + 16 <= K; k += 16) {
        int8x16_t va = vld1q_s8(a + k);
        int8x16_t vb = vld1q_s8(b + k);
        int16x8_t p_lo = vmull_s8(vget_low_s8(va), vget_low_s8(vb));
        int16x8_t p_hi = vmull_s8(vget_high_s8(va), vget_high_s8(vb));
        vsum0 = vpadalq_s16(vsum0, p_lo);
        vsum1 = vpadalq_s16(vsum1, p_hi);
    }
    acc = vaddvq_s32(vaddq_s32(vsum0, vsum1));
#endif
    for (; k < K; ++k) {
        acc += static_cast<int32_t>(a[k]) * static_cast<int32_t>(b[k]);
    }
    return acc;
}

// Compute y = x @ W_T^T * (x_scale * w_scale) + bias, where W_T is [N, K] row-major
inline void matvec_i8_add(
        const int8_t* x_q, float x_scale,
        const int8_t* W_T, float w_scale,
        const float* bias,
        int K, int N,
        float* out, bool overwrite) {
    const float comb = x_scale * w_scale;
    int j = 0;
#if defined(__ARM_FEATURE_DOTPROD)
    for (; j + 4 <= N; j += 4) {
        const int8_t* r0 = W_T + static_cast<size_t>(j + 0) * K;
        const int8_t* r1 = W_T + static_cast<size_t>(j + 1) * K;
        const int8_t* r2 = W_T + static_cast<size_t>(j + 2) * K;
        const int8_t* r3 = W_T + static_cast<size_t>(j + 3) * K;
        int32x4_t a0 = vdupq_n_s32(0);
        int32x4_t a1 = vdupq_n_s32(0);
        int32x4_t a2 = vdupq_n_s32(0);
        int32x4_t a3 = vdupq_n_s32(0);
        int k = 0;
        for (; k + 16 <= K; k += 16) {
            int8x16_t vx = vld1q_s8(x_q + k);
            a0 = vdotq_s32(a0, vx, vld1q_s8(r0 + k));
            a1 = vdotq_s32(a1, vx, vld1q_s8(r1 + k));
            a2 = vdotq_s32(a2, vx, vld1q_s8(r2 + k));
            a3 = vdotq_s32(a3, vx, vld1q_s8(r3 + k));
        }
        int32_t s0 = vaddvq_s32(a0), s1 = vaddvq_s32(a1), s2 = vaddvq_s32(a2), s3 = vaddvq_s32(a3);
        for (; k < K; ++k) {
            int32_t xv = x_q[k];
            s0 += xv * r0[k];
            s1 += xv * r1[k];
            s2 += xv * r2[k];
            s3 += xv * r3[k];
        }
        float v0 = static_cast<float>(s0) * comb + (bias ? bias[j + 0] : 0.0f);
        float v1 = static_cast<float>(s1) * comb + (bias ? bias[j + 1] : 0.0f);
        float v2 = static_cast<float>(s2) * comb + (bias ? bias[j + 2] : 0.0f);
        float v3 = static_cast<float>(s3) * comb + (bias ? bias[j + 3] : 0.0f);
        if (overwrite) {
            out[j + 0] = v0; out[j + 1] = v1; out[j + 2] = v2; out[j + 3] = v3;
        } else {
            out[j + 0] += v0; out[j + 1] += v1; out[j + 2] += v2; out[j + 3] += v3;
        }
    }
#endif
    for (; j < N; ++j) {
        int32_t acc = dot_i8_i8(x_q, W_T + static_cast<size_t>(j) * K, K);
        float val = static_cast<float>(acc) * comb + (bias ? bias[j] : 0.0f);
        if (overwrite) out[j] = val;
        else out[j] += val;
    }
}

}  // namespace detail

class QNlpEngine {
public:
    struct TensorBlob {
        uint8_t dtype = 0;  // 0=f32, 1=i8, 2=u8
        std::vector<uint32_t> dims;
        float scale = 1.0f;
        int32_t zp = 0;
        std::vector<float> f32;
        std::vector<int8_t> i8;
        std::vector<uint8_t> u8;
    };

    struct LstmWeights {
        int input_size = 0;
        int hidden_size = 0;
        // Transposed to [4*H, in] and [4*H, H] for contiguous SIMD dot products
        std::vector<int8_t> W_T;
        std::vector<int8_t> R_T;
        std::vector<float> B_sum;  // [4*H] = Wb[0..4H-1] + Rb[4H..8H-1]
        float W_scale = 1.0f;
        float R_scale = 1.0f;
    };

    struct LinearWeights {
        int in_dim = 0;
        int out_dim = 0;
        std::vector<int8_t> W_T;  // [out_dim, in_dim]
        std::vector<float> bias;  // [out_dim]
        float scale = 1.0f;
    };

    void load(const std::string& qnlp_path) {
        std::ifstream f(qnlp_path, std::ios::binary);
        if (!f) throw std::runtime_error("Cannot open QNLP model: " + qnlp_path);

        char magic[4]{};
        f.read(magic, 4);
        if (std::memcmp(magic, "QNLP", 4) != 0) {
            throw std::runtime_error("Invalid QNLP magic in: " + qnlp_path);
        }
        uint32_t version = 0, num_lex = 0, num_tensors = 0;
        f.read(reinterpret_cast<char*>(&version), 4);
        f.read(reinterpret_cast<char*>(&num_lex), 4);
        f.read(reinterpret_cast<char*>(&num_tensors), 4);
        if (version != 1) throw std::runtime_error("Unsupported QNLP version");

        uint32_t cc_len = 0;
        f.read(reinterpret_cast<char*>(&word_buckets_), 4);
        f.read(reinterpret_cast<char*>(&cc_len), 4);
        charclass_.resize(cc_len);
        f.read(reinterpret_cast<char*>(charclass_.data()), cc_len * sizeof(uint16_t));

        auto read_labels = [&](std::vector<std::string>& out) {
            uint32_t cnt = 0;
            f.read(reinterpret_cast<char*>(&cnt), 4);
            out.resize(cnt);
            for (uint32_t i = 0; i < cnt; ++i) {
                uint16_t slen = 0;
                f.read(reinterpret_cast<char*>(&slen), 2);
                out[i].resize(slen);
                if (slen > 0) f.read(&out[i][0], slen);
            }
        };
        read_labels(ner_labels_);
        read_labels(upos_labels_);

        lex_tables_.resize(num_lex);
        for (uint32_t i = 0; i < num_lex; ++i) {
            uint32_t n_len = 0, cnt = 0;
            f.read(reinterpret_cast<char*>(&n_len), 4);
            f.read(reinterpret_cast<char*>(&cnt), 4);
            lex_tables_[i].word_len = static_cast<int>(n_len);
            lex_tables_[i].hashes.resize(cnt);
            if (cnt > 0) {
                f.read(reinterpret_cast<char*>(lex_tables_[i].hashes.data()), cnt * sizeof(uint64_t));
            }
        }

        std::unordered_map<std::string, TensorBlob> raw_tensors;
        for (uint32_t i = 0; i < num_tensors; ++i) {
            uint16_t name_len = 0;
            uint8_t dt = 0, ndim = 0;
            f.read(reinterpret_cast<char*>(&name_len), 2);
            f.read(reinterpret_cast<char*>(&dt), 1);
            f.read(reinterpret_cast<char*>(&ndim), 1);
            std::string name(name_len, '\0');
            if (name_len > 0) f.read(&name[0], name_len);
            TensorBlob tb;
            tb.dtype = dt;
            tb.dims.resize(ndim);
            if (ndim > 0) f.read(reinterpret_cast<char*>(tb.dims.data()), ndim * sizeof(uint32_t));
            uint64_t data_bytes = 0;
            f.read(reinterpret_cast<char*>(&tb.scale), 4);
            f.read(reinterpret_cast<char*>(&tb.zp), 4);
            f.read(reinterpret_cast<char*>(&data_bytes), 8);
            if (dt == 0) {
                tb.f32.resize(data_bytes / sizeof(float));
                if (data_bytes > 0) f.read(reinterpret_cast<char*>(tb.f32.data()), data_bytes);
            } else if (dt == 1) {
                tb.i8.resize(data_bytes);
                if (data_bytes > 0) f.read(reinterpret_cast<char*>(tb.i8.data()), data_bytes);
            } else if (dt == 2) {
                tb.u8.resize(data_bytes);
                if (data_bytes > 0) f.read(reinterpret_cast<char*>(tb.u8.data()), data_bytes);
            }
            raw_tensors.emplace(std::move(name), std::move(tb));
        }

        auto get_t = [&](const std::string& k) -> TensorBlob& {
            auto it = raw_tensors.find(k);
            if (it == raw_tensors.end()) throw std::runtime_error("Missing QNLP tensor: " + k);
            return it->second;
        };

        auto transpose_i8 = [](const TensorBlob& tb) -> std::vector<int8_t> {
            // [rows, cols] -> [cols, rows]
            int rows = static_cast<int>(tb.dims[0]);
            int cols = static_cast<int>(tb.dims[1]);
            std::vector<int8_t> out(rows * cols);
            for (int r = 0; r < rows; ++r) {
                for (int c = 0; c < cols; ++c) {
                    out[static_cast<size_t>(c) * rows + r] = tb.i8[static_cast<size_t>(r) * cols + c];
                }
            }
            return out;
        };

        auto load_lstm = [&](const std::string& pfx) -> LstmWeights {
            const auto& tw = get_t(pfx + ".W");
            const auto& tr = get_t(pfx + ".R");
            const auto& tb = get_t(pfx + ".B");
            LstmWeights lw;
            lw.input_size = static_cast<int>(tw.dims[0]);
            lw.hidden_size = static_cast<int>(tr.dims[0]);
            lw.W_scale = tw.scale;
            lw.R_scale = tr.scale;
            lw.W_T = transpose_i8(tw);
            lw.R_T = transpose_i8(tr);
            int g4 = 4 * lw.hidden_size;
            lw.B_sum.resize(g4);
            for (int i = 0; i < g4; ++i) {
                lw.B_sum[i] = tb.f32[i] + tb.f32[g4 + i];
            }
            return lw;
        };

        auto load_linear = [&](const std::string& w_key, const std::string& b_key) -> LinearWeights {
            const auto& tw = get_t(w_key);
            const auto& tb = get_t(b_key);
            LinearWeights lin;
            lin.in_dim = static_cast<int>(tw.dims[0]);
            lin.out_dim = static_cast<int>(tw.dims[1]);
            lin.scale = tw.scale;
            lin.W_T = transpose_i8(tw);
            lin.bias = tb.f32;
            return lin;
        };

        chars_emb_ = std::move(get_t("chars.emb").f32);
        chars_lex_ = std::move(get_t("chars.lex_table").f32);
        chars_space_ = std::move(get_t("chars.space_emb").f32);

        for (int k = 0; k < 3; ++k) {
            const auto& cw = get_t("chars.conv" + std::to_string(k) + "_w");
            const auto& cb = get_t("chars.conv" + std::to_string(k) + "_b");
            // cw dims: [out_c=128, in_c=104, K] -> reorder to [out_c, K, in_c]
            int oc = static_cast<int>(cw.dims[0]);
            int ic = static_cast<int>(cw.dims[1]);
            int ks = static_cast<int>(cw.dims[2]);
            convs_[k].out_c = oc;
            convs_[k].in_c = ic;
            convs_[k].k_size = ks;
            convs_[k].pad = ks / 2;
            convs_[k].w_okc.resize(static_cast<size_t>(oc) * ks * ic);
            for (int o = 0; o < oc; ++o) {
                for (int c = 0; c < ic; ++c) {
                    for (int t = 0; t < ks; ++t) {
                        convs_[k].w_okc[(static_cast<size_t>(o) * ks + t) * ic + c] =
                                cw.f32[(static_cast<size_t>(o) * ic + c) * ks + t];
                    }
                }
            }
            convs_[k].b = cb.f32;
        }

        chars_lstm0_f_ = load_lstm("chars.lstm0.f");
        chars_lstm0_b_ = load_lstm("chars.lstm0.b");
        chars_lstm1_f_ = load_lstm("chars.lstm1.f");
        chars_lstm1_b_ = load_lstm("chars.lstm1.b");
        chars_out_ = load_linear("chars.out_w", "chars.out_b");

        tower_wemb_ = std::move(get_t("tower.wemb"));
        tower_wspace_ = std::move(get_t("tower.wspace"));
        tower_lstm0_f_ = load_lstm("tower.lstm0.f");
        tower_lstm0_b_ = load_lstm("tower.lstm0.b");
        tower_lstm1_f_ = load_lstm("tower.lstm1.f");
        tower_lstm1_b_ = load_lstm("tower.lstm1.b");

        ner_own_ = std::move(get_t("ner.own"));
        ner_inp_ = load_linear("ner.inp_w", "ner.inp_b");
        ner_lstm_f_ = load_lstm("ner.lstm.f");
        ner_lstm_b_ = load_lstm("ner.lstm.b");
        ner_out_ = load_linear("ner.out_w", "ner.out_b");

        upos_lin_ = load_linear("upos.w", "upos.b");
        loaded_ = true;
    }

    bool is_loaded() const { return loaded_; }

    NlpLineResult analyze_line(const std::string& line_utf8) const {
        if (!loaded_) throw std::runtime_error("QNlpEngine not loaded");
        NlpLineResult res;

        std::vector<uint32_t> raw_cps;
        std::vector<int> raw_bs, raw_be;
        detail::decode_utf8_with_offsets(line_utf8, raw_cps, raw_bs, raw_be);

        std::vector<uint32_t> flat_cps;
        std::vector<int> flat_idx;
        std::vector<uint8_t> sp_char;
        flat_cps.reserve(raw_cps.size());
        flat_idx.reserve(raw_cps.size());
        sp_char.reserve(raw_cps.size());
        for (size_t j = 0; j < raw_cps.size(); ++j) {
            if (!detail::is_unicode_space(raw_cps[j])) {
                uint8_t had_gap = 0;
                if (!flat_idx.empty() && static_cast<int>(j) != flat_idx.back() + 1) {
                    had_gap = 1;
                }
                flat_cps.push_back(raw_cps[j]);
                flat_idx.push_back(static_cast<int>(j));
                sp_char.push_back(had_gap);
            }
        }

        const int L = static_cast<int>(flat_cps.size());
        res.num_chars = L;
        if (L == 0) return res;

        // 1. Lexicon rolling-hash bits
        std::vector<int64_t> bits(L, 0);
        std::vector<int32_t> cover(L + 1, 0);
        std::vector<uint64_t> roll_h(L);
        for (int i = 0; i < L; ++i) roll_h[i] = static_cast<uint64_t>(flat_cps[i]);
        int cur_n = 1;
        for (const auto& lt : lex_tables_) {
            const int target = lt.word_len;
            while (cur_n < target && L - cur_n > 0) {
                const int m = L - cur_n;
                for (int i = 0; i < m; ++i) {
                    roll_h[i] = roll_h[i] * detail::kHashMul + static_cast<uint64_t>(flat_cps[i + cur_n]);
                }
                ++cur_n;
            }
            if (cur_n < target || L < target) break;
            const int m = L - target + 1;
            const int b = detail::kLenBucket[target];
            const auto& table = lt.hashes;
            for (int i = 0; i < m; ++i) {
                if (std::binary_search(table.begin(), table.end(), roll_h[i])) {
                    bits[i] |= (1LL << b);
                    bits[i + target - 1] |= (1LL << (6 + b));
                    if (target > 2) {
                        cover[i + 1] += 1;
                        cover[i + target - 1] -= 1;
                    }
                }
            }
        }
        int32_t cov_acc = 0;
        for (int i = 0; i < L; ++i) {
            cov_acc += cover[i];
            if (cov_acc > 0) bits[i] |= (1LL << 12);
        }

        // 2. Character feature embeddings [L, 104]
        std::vector<float> x_in(static_cast<size_t>(L) * 104, 0.0f);
        for (int i = 0; i < L; ++i) {
            uint32_t cp = flat_cps[i];
            uint16_t cid = (cp < charclass_.size()) ? charclass_[cp] : 0;
            if (cid >= 957) cid = 0;
            int64_t bid = bits[i];
            if (bid < 0 || bid >= 8192) bid = 0;
            int spid = sp_char[i];
            float* dst = x_in.data() + static_cast<size_t>(i) * 104;
            std::memcpy(dst, chars_emb_.data() + static_cast<size_t>(cid) * 64, 64 * sizeof(float));
            std::memcpy(dst + 64, chars_lex_.data() + static_cast<size_t>(bid) * 32, 32 * sizeof(float));
            std::memcpy(dst + 96, chars_space_.data() + static_cast<size_t>(spid) * 8, 8 * sizeof(float));
        }

        // 3. Parallel 3x Conv1D + ReLU -> seq0 [L, 384]
        std::vector<float> seq0(static_cast<size_t>(L) * 384, 0.0f);
        for (int k = 0; k < 3; ++k) {
            const auto& cv = convs_[k];
            const int ch_offset = k * 128;
            for (int t = 0; t < L; ++t) {
                float* out_t = seq0.data() + static_cast<size_t>(t) * 384 + ch_offset;
                for (int o = 0; o < cv.out_c; ++o) {
                    float acc = cv.b[o];
                    const float* w_o = cv.w_okc.data() + static_cast<size_t>(o) * cv.k_size * cv.in_c;
                    for (int kt = 0; kt < cv.k_size; ++kt) {
                        int ts = t + kt - cv.pad;
                        if (ts < 0 || ts >= L) continue;
                        const float* xt = x_in.data() + static_cast<size_t>(ts) * cv.in_c;
                        const float* wt = w_o + static_cast<size_t>(kt) * cv.in_c;
                        for (int c = 0; c < cv.in_c; ++c) acc += xt[c] * wt[c];
                    }
                    out_t[o] = (acc > 0.0f) ? acc : 0.0f;
                }
            }
        }

        // 4. 2-layer BiLSTM in chars -> states [L, 384] and lower [L, 3]
        std::vector<float> seq1(static_cast<size_t>(L) * 384);
        run_bilstm(chars_lstm0_f_, chars_lstm0_b_, seq0.data(), L, seq1.data());

        res.states.resize(static_cast<size_t>(L) * 384);
        run_bilstm(chars_lstm1_f_, chars_lstm1_b_, seq1.data(), L, res.states.data());

        res.lower.resize(static_cast<size_t>(L) * 3);
        run_linear(chars_out_, res.states.data(), L, res.lower.data(), false);

        // 5. Cut into "short" words (exact _runtime.py logic)
        std::vector<int> st_idx;
        st_idx.reserve(L);
        for (int i = 0; i < L; ++i) {
            if (i == 0 || sp_char[i] != 0) {
                st_idx.push_back(i);
                continue;
            }
            float logit = std::max(res.lower[static_cast<size_t>(i) * 3 + 0],
                                   res.lower[static_cast<size_t>(i) * 3 + 1]);
            bool allowed = !detail::is_no_start_thai(flat_cps[i]) &&
                           !detail::is_leading_thai(flat_cps[i - 1]);
            bool same = (detail::is_decimal_cp(flat_cps[i]) && detail::is_decimal_cp(flat_cps[i - 1])) ||
                        (detail::is_latin_cut_cp(flat_cps[i]) && detail::is_latin_cut_cp(flat_cps[i - 1]));
            if ((logit >= 0.0f) && allowed && !same) {
                st_idx.push_back(i);
            }
        }

        const int W = static_cast<int>(st_idx.size());
        res.num_words = W;
        if (W == 0) return res;

        std::vector<int> en_idx(W);
        for (int k = 0; k < W; ++k) {
            en_idx[k] = (k + 1 < W) ? st_idx[k + 1] : L;
        }

        res.words.reserve(W);
        res.word_byte_spans.reserve(W);
        std::vector<int64_t> wh(W);
        std::vector<int> wsp(W);
        for (int k = 0; k < W; ++k) {
            int b_start = raw_bs[flat_idx[st_idx[k]]];
            int b_end = raw_be[flat_idx[en_idx[k] - 1]];
            res.word_byte_spans.emplace_back(b_start, b_end);
            std::string word_slice = line_utf8.substr(b_start, b_end - b_start);
            res.words.push_back(word_slice);

            // word_bucket uses whitespace-free substring flat[st:en]
            std::string flat_word;
            for (int c_i = st_idx[k]; c_i < en_idx[k]; ++c_i) {
                int c_bs = raw_bs[flat_idx[c_i]];
                int c_be = raw_be[flat_idx[c_i]];
                flat_word.append(line_utf8, c_bs, c_be - c_bs);
            }
            wh[k] = detail::word_bucket(flat_word, word_buckets_);
            wsp[k] = sp_char[st_idx[k]];
        }

        // 6. Tower inputs [W, 848]: s(384), e(384), wsp(16), we(64)
        std::vector<float> tower_in(static_cast<size_t>(W) * 848, 0.0f);
        std::vector<float> we_buf(static_cast<size_t>(W) * 64, 0.0f);
        for (int k = 0; k < W; ++k) {
            float* dst = tower_in.data() + static_cast<size_t>(k) * 848;
            const float* s_ptr = res.states.data() + static_cast<size_t>(st_idx[k]) * 384;
            const float* e_ptr = res.states.data() + static_cast<size_t>(en_idx[k] - 1) * 384;
            std::memcpy(dst, s_ptr, 384 * sizeof(float));
            std::memcpy(dst + 384, e_ptr, 384 * sizeof(float));
            dequant_row_u8(tower_wspace_, wsp[k], 16, dst + 768);
            float* we_dst = we_buf.data() + static_cast<size_t>(k) * 64;
            dequant_row_u8(tower_wemb_, static_cast<int>(wh[k]), 64, we_dst);
            std::memcpy(dst + 784, we_dst, 64 * sizeof(float));
        }

        // 7. Tower 2-layer BiLSTM -> u [W, 1024]
        std::vector<float> tow0(static_cast<size_t>(W) * 1024);
        run_bilstm(tower_lstm0_f_, tower_lstm0_b_, tower_in.data(), W, tow0.data());

        res.u.resize(static_cast<size_t>(W) * 1024);
        run_bilstm(tower_lstm1_f_, tower_lstm1_b_, tow0.data(), W, res.u.data());

        // 8. head.upos -> [W, 17]
        res.upos_logits.resize(static_cast<size_t>(W) * upos_lin_.out_dim);
        run_linear(upos_lin_, res.u.data(), W, res.upos_logits.data(), false);

        // 9. head.ner -> concat [u(1024), we(64), s(384), e(384), own(8)] = 1864
        std::vector<float> ner_in(static_cast<size_t>(W) * 1864);
        for (int k = 0; k < W; ++k) {
            float* dst = ner_in.data() + static_cast<size_t>(k) * 1864;
            std::memcpy(dst, res.u.data() + static_cast<size_t>(k) * 1024, 1024 * sizeof(float));
            std::memcpy(dst + 1024, we_buf.data() + static_cast<size_t>(k) * 64, 64 * sizeof(float));
            const float* tin = tower_in.data() + static_cast<size_t>(k) * 848;
            std::memcpy(dst + 1088, tin, 768 * sizeof(float));  // s + e
            dequant_row_u8(ner_own_, static_cast<int>(wh[k]), 8, dst + 1856);
        }

        std::vector<float> ner_proj(static_cast<size_t>(W) * ner_inp_.out_dim);
        run_linear(ner_inp_, ner_in.data(), W, ner_proj.data(), true);

        std::vector<float> ner_h(static_cast<size_t>(W) * 512);
        run_bilstm(ner_lstm_f_, ner_lstm_b_, ner_proj.data(), W, ner_h.data());

        res.ner_logits.resize(static_cast<size_t>(W) * ner_out_.out_dim);
        run_linear(ner_out_, ner_h.data(), W, res.ner_logits.data(), false);

        // 10. IOB2 Viterbi decoding
        std::vector<int> tag_ids = decode_bio_viterbi(res.ner_logits.data(), W, static_cast<int>(ner_labels_.size()));
        int ent_start = -1, ent_end = -1;
        std::string ent_type;
        auto flush_ent = [&]() {
            if (ent_start >= 0 && !ent_type.empty() && ent_end > ent_start) {
                res.entities.push_back({
                    ent_type,
                    line_utf8.substr(ent_start, ent_end - ent_start),
                    ent_start,
                    ent_end
                });
            }
            ent_start = -1;
            ent_end = -1;
            ent_type.clear();
        };
        for (int k = 0; k < W; ++k) {
            const std::string& lbl = ner_labels_[tag_ids[k]];
            const int a = res.word_byte_spans[k].first;
            const int b = res.word_byte_spans[k].second;
            if (lbl == "O") {
                flush_ent();
            } else {
                const bool is_b = (lbl.rfind("B-", 0) == 0);
                std::string tname = (lbl.size() > 2 && lbl[1] == '-') ? lbl.substr(2) : lbl;
                if (is_b || ent_start < 0 || ent_type != tname) {
                    flush_ent();
                    ent_start = a;
                    ent_end = b;
                    ent_type = tname;
                } else {
                    ent_end = b;
                }
            }
        }
        flush_ent();

        return res;
    }

    // High-level document NER + regex fallback + PDPA masking + filename suggestion
    NlpDocResult analyze_document(
            const std::string& raw_markdown,
            qtensor::PersistentThreadPool* pool = nullptr) const {
        const auto t0 = std::chrono::steady_clock::now();
        NlpDocResult doc;
        if (!loaded_ || raw_markdown.empty()) return doc;

        std::vector<std::string> clean_lines = extract_clean_lines(raw_markdown);
        std::vector<std::string> work_lines;
        work_lines.reserve(clean_lines.size());
        for (const auto& ln : clean_lines) {
            if (ln.size() < 2) continue;
            bool has_alnum = false;
            for (unsigned char ch : ln) {
                if ((ch >= '0' && ch <= '9') || (ch >= 'A' && ch <= 'Z') ||
                    (ch >= 'a' && ch <= 'z') || ch >= 0x80) {
                    has_alnum = true;
                    break;
                }
            }
            if (has_alnum) {
                work_lines.push_back((ln.size() > 900) ? utf8_prefix_bytes(ln, 900) : ln);
            }
        }

        const int n_work = static_cast<int>(work_lines.size());
        std::vector<std::vector<NlpEntity>> per_line_ents(n_work);
        if (pool && n_work >= 2) {
            pool->parallel_for(0, n_work, [&](int s, int e) {
                for (int idx = s; idx < e; ++idx) {
                    per_line_ents[idx] = analyze_line(work_lines[idx]).entities;
                }
            });
        } else {
            for (int idx = 0; idx < n_work; ++idx) {
                per_line_ents[idx] = analyze_line(work_lines[idx]).entities;
            }
        }

        auto is_valid_thai_phone = [](const std::string& s) -> bool {
            std::string digits;
            digits.reserve(16);
            for (unsigned char c : s) {
                if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')) return false;
                if (c >= '0' && c <= '9') digits.push_back(static_cast<char>(c));
            }
            if (digits.size() >= 10 && digits.rfind("66", 0) == 0) {
                digits = "0" + digits.substr(2);
            }
            if (digits.size() < 9 || digits.size() > 10) return false;
            if (digits[0] != '0' || digits[1] < '2' || digits[1] > '9') return false;
            return true;
        };

        auto is_valid_entity = [&](const std::string& label, const std::string& val, const std::string& line) -> bool {
            if (label == "PHONE") return is_valid_thai_phone(val);
            if (label == "URL") {
                bool has_alpha = false;
                for (unsigned char c : val) {
                    if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')) { has_alpha = true; break; }
                }
                return has_alpha && (val.find('.') != std::string::npos || val.find("://") != std::string::npos);
            }
            if (label == "TIME") return val.find('.') == std::string::npos || val.find(':') != std::string::npos;
            if (label == "FACILITY") {
                bool all_digits = true;
                for (unsigned char c : val) {
                    if (c < '0' || c > '9') { all_digits = false; break; }
                }
                if (all_digits || val.size() < 3) return false;
            }
            if (label == "PERSON") {
                if (line.find("Co.,") != std::string::npos || line.find("CO.,") != std::string::npos ||
                    line.find("Ltd.") != std::string::npos || line.find("Itd.") != std::string::npos ||
                    line.find("จำกัด") != std::string::npos) {
                    if (line.find("นาย") == std::string::npos && line.find("นาง") == std::string::npos &&
                        line.find("น.ส.") == std::string::npos) {
                        return false;
                    }
                }
            }
            return true;
        };

        auto trim_entity_val = [](std::string s) -> std::string {
            s = trim_ws(s);
            auto is_junk = [](unsigned char c) {
                return c == '*' || c == ':' || c == ';' || c == ',' || c == '|' || c == ' ';
            };
            while (!s.empty() && is_junk(static_cast<unsigned char>(s.front()))) s.erase(s.begin());
            while (!s.empty()) {
                if (s.size() >= 2 && static_cast<unsigned char>(s[s.size() - 2]) == 0xC3 &&
                    static_cast<unsigned char>(s[s.size() - 1]) == 0xB7) {  // '÷' U+00F7
                    s.resize(s.size() - 2);
                    continue;
                }
                if (is_junk(static_cast<unsigned char>(s.back()))) {
                    s.pop_back();
                    continue;
                }
                break;
            }
            return trim_ws(s);
        };

        std::vector<NlpEntity> raw_ents;
        std::unordered_set<std::string> seen;
        auto add_unique = [&](const std::string& label, const std::string& text) {
            std::string clean = trim_entity_val(text);
            if (clean.size() < 2) return;
            std::string key = label + "\x1F" + clean;
            if (seen.insert(key).second) {
                raw_ents.push_back({label, clean, 0, 0});
            }
        };

        for (int idx = 0; idx < n_work; ++idx) {
            for (const auto& e : per_line_ents[idx]) {
                std::string clean = trim_entity_val(e.text);
                if (is_valid_entity(e.label, clean, work_lines[idx])) {
                    add_unique(e.label, clean);
                }
            }
        }

        // Deterministic regex rules for Thai ID/Tax ID, Bank Account Numbers, Phone, Email
        const std::string joined_clean = join_lines(clean_lines);
        std::unordered_set<std::string> id13_set;
        try {
            static const std::regex re_id13(R"((?:^|[^0-9])([0-9]{13}|[0-9]-[0-9]{4}-[0-9]{5}-[0-9]{2}-[0-9])(?=[^0-9]|$))");
            static const std::regex re_acct(R"((?:^|[^0-9A-Za-z])([xX*]{2,4}[-\s][xX0-9*]{1,2}[-\s][xX0-9*]{4,5}[-\s][xX0-9*]{1,2})(?![0-9A-Za-z]))");
            static const std::regex re_email(R"([A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,})");
            static const std::regex re_phone(R"((?:^|[^0-9A-Za-z])((?:\+?66|0[2-9])[0-9]{1,2}[-\s]?[0-9]{3}[-\s]?[0-9]{3,4})(?![0-9A-Za-z]))");

            for (std::sregex_iterator it(joined_clean.begin(), joined_clean.end(), re_id13), end; it != end; ++it) {
                std::string id_val = (*it)[1].str();
                id13_set.insert(id_val);
                add_unique("ID_NUMBER", id_val);
            }
            for (std::sregex_iterator it(joined_clean.begin(), joined_clean.end(), re_acct), end; it != end; ++it) {
                add_unique("ACCOUNT_NO", (*it)[1].str());
            }
            for (std::sregex_iterator it(joined_clean.begin(), joined_clean.end(), re_email), end; it != end; ++it) {
                add_unique("EMAIL", (*it)[0].str());
            }
            for (std::sregex_iterator it(joined_clean.begin(), joined_clean.end(), re_phone), end; it != end; ++it) {
                std::string ph = (*it)[1].str();
                if (!id13_set.count(ph) && is_valid_thai_phone(ph)) {
                    add_unique("PHONE", ph);
                }
            }
        } catch (...) {}

        if (!id13_set.empty()) {
            raw_ents.erase(std::remove_if(raw_ents.begin(), raw_ents.end(), [&](const NlpEntity& e) {
                return e.label == "PHONE" && id13_set.count(e.text) > 0;
            }), raw_ents.end());
        }

        doc.entities = std::move(raw_ents);
        doc.masked_markdown = mask_pdpa(raw_markdown, doc.entities);
        doc.suggested_name = suggest_filename(doc.entities);
        const auto t1 = std::chrono::steady_clock::now();
        doc.nlp_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return doc;
    }

    static std::string mask_pdpa(const std::string& raw_markdown, const std::vector<NlpEntity>& entities) {
        static const std::unordered_set<std::string> kPdpaLabels = {
            "PERSON", "LOCATION", "PHONE", "EMAIL", "ID_NUMBER", "ACCOUNT_NO"
        };
        std::vector<std::string> needles;
        needles.reserve(entities.size());
        for (const auto& e : entities) {
            if (kPdpaLabels.count(e.label) && e.text.size() >= 3) {
                needles.push_back(e.text);
            }
        }
        if (needles.empty()) return raw_markdown;
        std::sort(needles.begin(), needles.end(), [](const std::string& a, const std::string& b) {
            if (a.size() != b.size()) return a.size() > b.size();
            return a < b;
        });
        needles.erase(std::unique(needles.begin(), needles.end()), needles.end());

        // Mask line-by-line, skipping <!-- BBOX:... --> lines and HTML <tags>
        std::string out;
        out.reserve(raw_markdown.size() + 64);
        size_t pos = 0;
        while (pos < raw_markdown.size()) {
            size_t nl = raw_markdown.find('\n', pos);
            size_t end_pos = (nl == std::string::npos) ? raw_markdown.size() : nl;
            std::string line = raw_markdown.substr(pos, end_pos - pos);
            std::string trimmed = trim_ws(line);

            if (trimmed.rfind("<!-- BBOX:", 0) == 0) {
                out += line;
            } else {
                out += mask_line_preserving_markup(line, needles);
            }
            if (nl != std::string::npos) out.push_back('\n');
            pos = (nl == std::string::npos) ? raw_markdown.size() : (nl + 1);
        }
        return out;
    }

    static std::string suggest_filename(const std::vector<NlpEntity>& entities) {
        std::string org, dt;
        for (const auto& e : entities) {
            if (org.empty() && e.label == "ORGANIZATION") {
                org = sanitize_filename_token(e.text, 32);
            } else if (dt.empty() && e.label == "DATE") {
                dt = sanitize_filename_token(e.text, 20);
            }
        }
        if (org.empty() && dt.empty()) return "";
        if (!org.empty() && !dt.empty()) return org + "_" + dt;
        return !org.empty() ? org : dt;
    }

private:
    struct LexTable {
        int word_len = 0;
        std::vector<uint64_t> hashes;
    };
    struct Conv1DWeights {
        int out_c = 0;
        int in_c = 0;
        int k_size = 0;
        int pad = 0;
        std::vector<float> w_okc;  // [out_c, k_size, in_c]
        std::vector<float> b;
    };

    bool loaded_ = false;
    uint32_t word_buckets_ = 131072;
    std::vector<uint16_t> charclass_;
    std::vector<std::string> ner_labels_;
    std::vector<std::string> upos_labels_;
    std::vector<LexTable> lex_tables_;

    std::vector<float> chars_emb_;
    std::vector<float> chars_lex_;
    std::vector<float> chars_space_;
    Conv1DWeights convs_[3];
    LstmWeights chars_lstm0_f_, chars_lstm0_b_;
    LstmWeights chars_lstm1_f_, chars_lstm1_b_;
    LinearWeights chars_out_;

    TensorBlob tower_wemb_, tower_wspace_;
    LstmWeights tower_lstm0_f_, tower_lstm0_b_;
    LstmWeights tower_lstm1_f_, tower_lstm1_b_;

    TensorBlob ner_own_;
    LinearWeights ner_inp_, ner_out_;
    LstmWeights ner_lstm_f_, ner_lstm_b_;

    LinearWeights upos_lin_;

    static void dequant_row_u8(const TensorBlob& tb, int row_idx, int cols, float* dst) {
        if (row_idx < 0 || tb.dims.empty() || row_idx >= static_cast<int>(tb.dims[0])) {
            std::memset(dst, 0, static_cast<size_t>(cols) * sizeof(float));
            return;
        }
        const uint8_t* src = tb.u8.data() + static_cast<size_t>(row_idx) * cols;
        const float sc = tb.scale;
        const float zp = static_cast<float>(tb.zp);
        for (int c = 0; c < cols; ++c) {
            dst[c] = (static_cast<float>(src[c]) - zp) * sc;
        }
    }

    static void run_linear(const LinearWeights& lin, const float* x, int T, float* out, bool relu) {
        std::vector<int8_t> x_q;
        for (int t = 0; t < T; ++t) {
            float x_sc = 1.0f;
            detail::quantize_sym_i8(x + static_cast<size_t>(t) * lin.in_dim, lin.in_dim, x_q, x_sc);
            float* o = out + static_cast<size_t>(t) * lin.out_dim;
            detail::matvec_i8_add(x_q.data(), x_sc, lin.W_T.data(), lin.scale, lin.bias.data(),
                                  lin.in_dim, lin.out_dim, o, true);
            if (relu) {
                for (int j = 0; j < lin.out_dim; ++j) {
                    if (o[j] < 0.0f) o[j] = 0.0f;
                }
            }
        }
    }

    static void run_lstm_dir(
            const LstmWeights& lw,
            const float* x,
            int T,
            bool reverse,
            float* out,
            int out_stride,
            int out_offset) {
        const int I = lw.input_size;
        const int H = lw.hidden_size;
        const int G4 = 4 * H;
        std::vector<float> h(H, 0.0f), c(H, 0.0f);
        std::vector<float> gates(G4);
        std::vector<int8_t> x_q(I), h_q(H);

        for (int step = 0; step < T; ++step) {
            const int t = reverse ? (T - 1 - step) : step;
            float x_sc = 1.0f, h_sc = 1.0f;
            detail::quantize_sym_i8(x + static_cast<size_t>(t) * I, I, x_q, x_sc);
            detail::matvec_i8_add(x_q.data(), x_sc, lw.W_T.data(), lw.W_scale, lw.B_sum.data(),
                                  I, G4, gates.data(), true);
            if (step > 0) {
                detail::quantize_sym_i8(h.data(), H, h_q, h_sc);
                detail::matvec_i8_add(h_q.data(), h_sc, lw.R_T.data(), lw.R_scale, nullptr,
                                      H, G4, gates.data(), false);
            }
            const float* gi = gates.data();
            const float* go = gates.data() + H;
            const float* gf = gates.data() + 2 * H;
            const float* gc = gates.data() + 3 * H;
            float* dst = out + static_cast<size_t>(t) * out_stride + out_offset;
            for (int j = 0; j < H; ++j) {
                float it = detail::sigmoid_fast(gi[j]);
                float ot = detail::sigmoid_fast(go[j]);
                float ft = detail::sigmoid_fast(gf[j]);
                float ct_cand = std::tanh(gc[j]);
                float c_new = ft * c[j] + it * ct_cand;
                float h_new = ot * std::tanh(c_new);
                c[j] = c_new;
                h[j] = h_new;
                dst[j] = h_new;
            }
        }
    }

    static void run_bilstm(const LstmWeights& fw, const LstmWeights& bw,
                           const float* x, int T, float* out) {
        const int H = fw.hidden_size;
        run_lstm_dir(fw, x, T, false, out, 2 * H, 0);
        run_lstm_dir(bw, x, T, true, out, 2 * H, H);
    }

    std::vector<int> decode_bio_viterbi(const float* logits, int W, int C) const {
        if (W <= 0) return {};
        std::vector<float> lp(static_cast<size_t>(W) * C);
        for (int t = 0; t < W; ++t) {
            const float* row = logits + static_cast<size_t>(t) * C;
            float mx = row[0];
            for (int c = 1; c < C; ++c) mx = std::max(mx, row[c]);
            double s = 0.0;
            for (int c = 0; c < C; ++c) s += std::exp(static_cast<double>(row[c] - mx));
            float lse = mx + static_cast<float>(std::log(s));
            for (int c = 0; c < C; ++c) lp[static_cast<size_t>(t) * C + c] = row[c] - lse;
        }

        std::vector<bool> is_i(C, false);
        std::vector<std::string> typ(C);
        for (int c = 0; c < C; ++c) {
            const auto& lab = ner_labels_[c];
            is_i[c] = (lab.rfind("I-", 0) == 0);
            size_t dash = lab.find('-');
            if (dash != std::string::npos) typ[c] = lab.substr(dash + 1);
        }

        std::vector<float> trans(static_cast<size_t>(C) * C, 0.0f);
        for (int b = 0; b < C; ++b) {
            if (!is_i[b]) continue;
            for (int a = 0; a < C; ++a) {
                if (typ[a].empty() || typ[a] != typ[b]) {
                    trans[static_cast<size_t>(a) * C + b] = -1e9f;
                }
            }
        }

        std::vector<float> score(C);
        for (int c = 0; c < C; ++c) {
            score[c] = (is_i[c] ? -1e9f : 0.0f) + lp[c];
        }
        std::vector<int> back(static_cast<size_t>(W) * C, 0);
        std::vector<float> next_score(C);
        for (int t = 1; t < W; ++t) {
            for (int b = 0; b < C; ++b) {
                float best_v = -1e30f;
                int best_a = 0;
                for (int a = 0; a < C; ++a) {
                    float v = score[a] + trans[static_cast<size_t>(a) * C + b];
                    if (v > best_v) {
                        best_v = v;
                        best_a = a;
                    }
                }
                back[static_cast<size_t>(t) * C + b] = best_a;
                next_score[b] = best_v + lp[static_cast<size_t>(t) * C + b];
            }
            score.swap(next_score);
        }

        std::vector<int> path(W, 0);
        int best_last = 0;
        for (int c = 1; c < C; ++c) {
            if (score[c] > score[best_last]) best_last = c;
        }
        path[W - 1] = best_last;
        for (int t = W - 1; t > 0; --t) {
            path[t - 1] = back[static_cast<size_t>(t) * C + path[t]];
        }
        return path;
    }

    static std::string trim_ws(const std::string& s) {
        size_t a = 0;
        while (a < s.size() && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
        size_t b = s.size();
        while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
        return s.substr(a, b - a);
    }

    static std::string utf8_prefix_bytes(const std::string& s, size_t max_bytes) {
        if (s.size() <= max_bytes) return s;
        size_t p = max_bytes;
        while (p > 0 && (static_cast<unsigned char>(s[p]) & 0xC0) == 0x80) --p;
        return s.substr(0, p);
    }

    static std::string sanitize_filename_token(const std::string& s, size_t max_bytes) {
        std::string out;
        out.reserve(s.size());
        bool prev_us = false;
        size_t i = 0;
        while (i < s.size()) {
            unsigned char c = static_cast<unsigned char>(s[i]);
            if (c < 0x80) {
                if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '-') {
                    out.push_back(static_cast<char>(c));
                    prev_us = false;
                } else if (c == '/' || c == '\\' || c == ' ' || c == '.' || c == '_') {
                    char rep = (c == '/') ? '-' : '_';
                    if (!out.empty() && !prev_us) {
                        out.push_back(rep);
                        prev_us = (rep == '_');
                    }
                }
                ++i;
            } else {
                size_t clen = 1;
                if ((c & 0xE0) == 0xC0) clen = 2;
                else if ((c & 0xF0) == 0xE0) clen = 3;
                else if ((c & 0xF8) == 0xF0) clen = 4;
                if (i + clen > s.size()) break;
                if (out.size() + clen > max_bytes) break;
                out.append(s, i, clen);
                prev_us = false;
                i += clen;
            }
        }
        while (!out.empty() && (out.back() == '_' || out.back() == '-')) out.pop_back();
        return out;
    }

    static std::vector<std::string> extract_clean_lines(const std::string& md) {
        std::vector<std::string> out;
        std::string cur;
        auto flush = [&]() {
            std::string t = trim_ws(cur);
            if (!t.empty()) out.push_back(std::move(t));
            cur.clear();
        };
        size_t i = 0;
        while (i < md.size()) {
            if (md.compare(i, 4, "<!--") == 0) {
                size_t close = md.find("-->", i + 4);
                i = (close == std::string::npos) ? md.size() : (close + 3);
                flush();
                continue;
            }
            if (md[i] == '<') {
                size_t gt = md.find('>', i + 1);
                if (gt != std::string::npos && gt - i < 80) {
                    i = gt + 1;
                    flush();
                    continue;
                }
            }
            if (md.compare(i, 15, "\\begin{tabular}") == 0) {
                i += 15;
                while (i < md.size() && (md[i] == ' ' || md[i] == '\t')) ++i;
                if (i < md.size() && md[i] == '{') {
                    size_t rb = md.find('}', i);
                    if (rb != std::string::npos) i = rb + 1;
                }
                flush();
                continue;
            }
            if (md.compare(i, 13, "\\end{tabular}") == 0) {
                i += 13;
                flush();
                continue;
            }
            if (md.compare(i, 13, "\\multicolumn{") == 0) {
                size_t p = md.find('}', i + 13);
                if (p != std::string::npos) p = md.find('}', p + 1);
                if (p != std::string::npos) {
                    size_t ob = md.find('{', p + 1);
                    if (ob != std::string::npos) {
                        i = ob + 1;
                        continue;
                    }
                }
            }
            if (md.compare(i, 6, "\\hline") == 0 || md.compare(i, 8, "\\midrule") == 0 ||
                md.compare(i, 8, "\\toprule") == 0 || md.compare(i, 11, "\\bottomrule") == 0) {
                while (i < md.size() && md[i] != '\n' && md[i] != ' ' && md[i] != '&') ++i;
                continue;
            }
            if (md[i] == '\n' || md[i] == '\r' || md[i] == '|' || md[i] == '&') {
                flush();
                ++i;
                continue;
            }
            if (md[i] == '\\' && i + 1 < md.size() && (md[i + 1] == '\\' || md[i + 1] == '\n' || md[i + 1] == '\r')) {
                flush();
                i += (md[i + 1] == '\\') ? 2 : 1;
                continue;
            }
            if (md[i] == '#' && cur.empty()) {
                while (i < md.size() && (md[i] == '#' || md[i] == ' ')) ++i;
                continue;
            }
            cur.push_back(md[i]);
            ++i;
        }
        flush();
        return out;
    }

    static std::string join_lines(const std::vector<std::string>& lines) {
        std::string s;
        for (size_t i = 0; i < lines.size(); ++i) {
            if (i > 0) s.push_back('\n');
            s += lines[i];
        }
        return s;
    }

    static std::string mask_line_preserving_markup(const std::string& line, const std::vector<std::string>& needles) {
        std::string out;
        out.reserve(line.size() + 32);
        size_t i = 0;
        while (i < line.size()) {
            // Preserve HTML tags verbatim
            if (line[i] == '<') {
                size_t gt = line.find('>', i + 1);
                if (gt != std::string::npos && gt - i < 80) {
                    out.append(line, i, gt + 1 - i);
                    i = gt + 1;
                    continue;
                }
            }
            // Preserve LaTeX control commands (\begin{...}, \end{...}, \hline, \multicolumn{...}{...}{)
            if (line[i] == '\\' && i + 1 < line.size() &&
                ((line[i + 1] >= 'A' && line[i + 1] <= 'Z') || (line[i + 1] >= 'a' && line[i + 1] <= 'z'))) {
                size_t p = i + 1;
                while (p < line.size() && ((line[p] >= 'A' && line[p] <= 'Z') || (line[p] >= 'a' && line[p] <= 'z'))) ++p;
                out.append(line, i, p - i);
                i = p;
                continue;
            }
            bool matched = false;
            for (const auto& nd : needles) {
                if (i + nd.size() <= line.size() && line.compare(i, nd.size(), nd) == 0) {
                    out += "\xE2\x96\x88\xE2\x96\x88\xE2\x96\x88\xE2\x96\x88\xE2\x96\x88\xE2\x96\x88";  // ██████
                    i += nd.size();
                    matched = true;
                    break;
                }
            }
            if (!matched) {
                out.push_back(line[i]);
                ++i;
            }
        }
        return out;
    }
};

}  // namespace qtensor::nlp
