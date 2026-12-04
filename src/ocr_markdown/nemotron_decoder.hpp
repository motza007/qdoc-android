#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "../core/hybrid_scheduler.hpp"
#include "../core/neon_kernels.hpp"
#include "../core/qtensor_format.hpp"
#include "radio_vision.hpp"

namespace qtensor::ocr::md {

struct DecLayerWeights {
    const float* sa_ln_w = nullptr;
    const float* sa_ln_b = nullptr;
    const uint8_t* q_w = nullptr;
    const float* q_b = nullptr;
    const uint8_t* k_w = nullptr;
    const float* k_b = nullptr;
    const uint8_t* v_w = nullptr;
    const float* v_b = nullptr;
    const uint8_t* o_w = nullptr;
    const float* o_b = nullptr;
    const float* fn_ln_w = nullptr;
    const float* fn_ln_b = nullptr;
    const uint8_t* fc1_w = nullptr;
    const float* fc1_b = nullptr;
    const uint8_t* fc2_w = nullptr;
    const float* fc2_b = nullptr;
};

class NemotronParseDecoderModel {
public:
    int dec_layers = 10;
    int dec_dim = 1024;
    int dec_ffn = 4096;
    int q_heads = 16;
    int kv_heads = 8;
    int head_dim = 64;
    int vocab_size = 72512;
    int eos_id = 2;
    int pad_id = 1;

    const uint8_t* embed_w = nullptr;  // Q4_0_4x [72512, 1024]
    const float* ln_emb_w = nullptr;
    const float* ln_emb_b = nullptr;
    const float* ln_final_w = nullptr;
    const float* ln_final_b = nullptr;
    std::vector<DecLayerWeights> layers;

    void load_from_store(const QmdFileStore& store, size_t& cursor) {
        const auto& h = store.hdr;
        dec_layers = static_cast<int>(h.dec_layers);
        dec_dim = static_cast<int>(h.dec_dim);
        dec_ffn = static_cast<int>(h.dec_ffn);
        q_heads = static_cast<int>(h.dec_q_heads);
        kv_heads = static_cast<int>(h.dec_kv_heads);
        head_dim = dec_dim / q_heads;
        vocab_size = static_cast<int>(h.vocab_size);
        eos_id = static_cast<int>(h.eos_id);
        pad_id = static_cast<int>(h.pad_id);

        embed_w = store.next_blob(cursor);
        ln_emb_w = store.next_typed<float>(cursor, dec_dim);
        ln_emb_b = store.next_typed<float>(cursor, dec_dim);
        ln_final_w = store.next_typed<float>(cursor, dec_dim);
        ln_final_b = store.next_typed<float>(cursor, dec_dim);

        const int kv_dim = kv_heads * head_dim;
        layers.resize(dec_layers);
        for (int i = 0; i < dec_layers; ++i) {
            auto& l = layers[i];
            l.sa_ln_w = store.next_typed<float>(cursor, dec_dim);
            l.sa_ln_b = store.next_typed<float>(cursor, dec_dim);
            l.q_w = store.next_blob(cursor);
            l.q_b = store.next_typed<float>(cursor, dec_dim);
            l.k_w = store.next_blob(cursor);
            l.k_b = store.next_typed<float>(cursor, kv_dim);
            l.v_w = store.next_blob(cursor);
            l.v_b = store.next_typed<float>(cursor, kv_dim);
            l.o_w = store.next_blob(cursor);
            l.o_b = store.next_typed<float>(cursor, dec_dim);
            l.fn_ln_w = store.next_typed<float>(cursor, dec_dim);
            l.fn_ln_b = store.next_typed<float>(cursor, dec_dim);
            l.fc1_w = store.next_blob(cursor);
            l.fc1_b = store.next_typed<float>(cursor, dec_ffn);
            l.fc2_w = store.next_blob(cursor);
            l.fc2_b = store.next_typed<float>(cursor, dec_dim);
        }
    }

    void embed_token_scaled(int32_t token_id, float* out) const {
        if (token_id < 0 || token_id >= vocab_size) {
            std::memset(out, 0, static_cast<size_t>(dec_dim) * sizeof(float));
            return;
        }
        const int num_blocks = dec_dim / qtensor::QK;
        const size_t group_stride = static_cast<size_t>(num_blocks) * qtensor::Q4_4X_BLOCK_BYTES;
        const int g = token_id / 4;
        const int r = token_id % 4;
        const uint8_t* gp = embed_w + static_cast<size_t>(g) * group_stride;
        const float scale_emb = std::sqrt(static_cast<float>(dec_dim));

        for (int b = 0; b < num_blocks; ++b) {
            const uint8_t* blk = gp + static_cast<size_t>(b) * qtensor::Q4_4X_BLOCK_BYTES;
            uint16_t hs[4]{};
            std::memcpy(hs, blk, 8);
            const float sw = qtensor::f16_to_f32(hs[r]) * scale_emb;
            const uint8_t* nibs = blk + 8 + r * 16;
            float* dst = out + b * qtensor::QK;
            for (int j = 0; j < 16; ++j) {
                const uint8_t bv = nibs[j];
                dst[j] = static_cast<float>(static_cast<int>(bv & 0x0F) - 8) * sw;
                dst[j + 16] = static_cast<float>(static_cast<int>(bv >> 4) - 8) * sw;
            }
        }
    }

    struct KVCache {
        int max_seq = 0;
        int kv_dim = 512;
        int cur_len = 0;
        std::vector<std::vector<float>> k;
        std::vector<std::vector<float>> v;

        void init(int layers, int max_s, int kdim) {
            max_seq = max_s;
            kv_dim = kdim;
            cur_len = 0;
            k.assign(layers, std::vector<float>(static_cast<size_t>(max_s) * kdim, 0.0f));
            v.assign(layers, std::vector<float>(static_cast<size_t>(max_s) * kdim, 0.0f));
        }
    };

    std::vector<float> prefill_and_logits(const float* vision_prefix, int vtokens,
                                          const std::vector<int32_t>& prompt_ids,
                                          KVCache& cache, qtensor::PersistentThreadPool& pool) const {
        const int seq = vtokens + static_cast<int>(prompt_ids.size());
        const int kv_dim = kv_heads * head_dim;
        const int repeat = q_heads / kv_heads;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

        std::vector<float> hidden(static_cast<size_t>(seq) * dec_dim);
        std::memcpy(hidden.data(), vision_prefix, static_cast<size_t>(vtokens) * dec_dim * sizeof(float));
        for (size_t i = 0; i < prompt_ids.size(); ++i) {
            embed_token_scaled(prompt_ids[i], hidden.data() + static_cast<size_t>(vtokens + i) * dec_dim);
        }
        md_ops::layer_norm(hidden.data(), ln_emb_w, ln_emb_b, hidden.data(), seq, dec_dim, 1e-5f);

        std::vector<float> norm_buf(static_cast<size_t>(seq) * dec_dim);
        std::vector<float> q_buf(static_cast<size_t>(seq) * dec_dim);
        std::vector<float> attn_out(static_cast<size_t>(seq) * dec_dim);
        std::vector<float> proj_out(static_cast<size_t>(seq) * dec_dim);
        std::vector<float> mlp_mid(static_cast<size_t>(seq) * dec_ffn);
        std::vector<qtensor::kernels::Q8Block> x_q8;

        for (int li = 0; li < dec_layers; ++li) {
            const auto& l = layers[li];
            md_ops::layer_norm(hidden.data(), l.sa_ln_w, l.sa_ln_b, norm_buf.data(), seq, dec_dim, 1e-5f);
            qtensor::kernels::prequantize_rows_to_q8(norm_buf.data(), seq, dec_dim, x_q8);

            md_ops::linear_q4_batch(l.q_w, l.q_b, x_q8, dec_dim, dec_dim, seq, q_buf.data(), pool);
            md_ops::linear_q4_batch(l.k_w, l.k_b, x_q8, dec_dim, kv_dim, seq, cache.k[li].data(), pool);
            md_ops::linear_q4_batch(l.v_w, l.v_b, x_q8, dec_dim, kv_dim, seq, cache.v[li].data(), pool);

            const int total_hq = q_heads * seq;
            auto run_attn = [&](int t0, int t1) {
                std::vector<float> scores(seq);
                for (int ht = t0; ht < t1; ++ht) {
                    const int h = ht / seq;
                    const int qi = ht % seq;
                    const int kvh = h / repeat;
                    const float* q = q_buf.data() + static_cast<size_t>(qi) * dec_dim + h * head_dim;
                    float mx = -1e30f;
                    for (int ki = 0; ki <= qi; ++ki) {
                        const float* k = cache.k[li].data() + static_cast<size_t>(ki) * kv_dim + kvh * head_dim;
                        float dot = 0.0f;
                        for (int d = 0; d < head_dim; ++d) dot += q[d] * k[d];
                        const float sc = dot * attn_scale;
                        scores[ki] = sc;
                        if (sc > mx) mx = sc;
                    }
                    double sum = 0.0;
                    for (int ki = 0; ki <= qi; ++ki) {
                        const float e = std::exp(scores[ki] - mx);
                        scores[ki] = e;
                        sum += e;
                    }
                    const float inv_s = static_cast<float>(1.0 / sum);
                    float* out_h = attn_out.data() + static_cast<size_t>(qi) * dec_dim + h * head_dim;
                    std::memset(out_h, 0, static_cast<size_t>(head_dim) * sizeof(float));
                    for (int ki = 0; ki <= qi; ++ki) {
                        const float w = scores[ki] * inv_s;
                        const float* v = cache.v[li].data() + static_cast<size_t>(ki) * kv_dim + kvh * head_dim;
                        for (int d = 0; d < head_dim; ++d) out_h[d] += w * v[d];
                    }
                }
            };
            if (total_hq >= 16 && pool.size() > 1) pool.parallel_for(0, total_hq, run_attn);
            else run_attn(0, total_hq);

            qtensor::kernels::prequantize_rows_to_q8(attn_out.data(), seq, dec_dim, x_q8);
            md_ops::linear_q4_batch(l.o_w, l.o_b, x_q8, dec_dim, dec_dim, seq, proj_out.data(), pool);
            for (size_t i = 0; i < hidden.size(); ++i) hidden[i] += proj_out[i];

            md_ops::layer_norm(hidden.data(), l.fn_ln_w, l.fn_ln_b, norm_buf.data(), seq, dec_dim, 1e-5f);
            qtensor::kernels::prequantize_rows_to_q8(norm_buf.data(), seq, dec_dim, x_q8);
            md_ops::linear_q4_batch(l.fc1_w, l.fc1_b, x_q8, dec_dim, dec_ffn, seq, mlp_mid.data(), pool);
            md_ops::gelu_inplace(mlp_mid.data(), mlp_mid.size());
            qtensor::kernels::prequantize_rows_to_q8(mlp_mid.data(), seq, dec_ffn, x_q8);
            md_ops::linear_q4_batch(l.fc2_w, l.fc2_b, x_q8, dec_ffn, dec_dim, seq, proj_out.data(), pool);
            for (size_t i = 0; i < hidden.size(); ++i) hidden[i] += proj_out[i];
        }

        cache.cur_len = seq;
        std::vector<float> last_h(dec_dim);
        md_ops::layer_norm(hidden.data() + static_cast<size_t>(seq - 1) * dec_dim,
                           ln_final_w, ln_final_b, last_h.data(), 1, dec_dim, 1e-5f);

        std::vector<float> logits(vocab_size);
        qtensor::kernels::prequantize_rows_to_q8(last_h.data(), 1, dec_dim, x_q8);
        md_ops::linear_q4_batch(embed_w, nullptr, x_q8, dec_dim, vocab_size, 1, logits.data(), pool);
        return logits;
    }

    std::vector<float> step_logits(int32_t token_id, KVCache& cache,
                                   qtensor::PersistentThreadPool& pool) const {
        if (cache.cur_len >= cache.max_seq) {
            throw std::runtime_error("Decoder KV cache exceeded max_seq");
        }
        const int pos = cache.cur_len;
        const int kv_dim = kv_heads * head_dim;
        const int repeat = q_heads / kv_heads;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

        std::vector<float> hidden(dec_dim);
        embed_token_scaled(token_id, hidden.data());
        md_ops::layer_norm(hidden.data(), ln_emb_w, ln_emb_b, hidden.data(), 1, dec_dim, 1e-5f);

        std::vector<float> norm_buf(dec_dim);
        std::vector<float> q_buf(dec_dim);
        std::vector<float> attn_out(dec_dim);
        std::vector<float> proj_out(dec_dim);
        std::vector<float> mlp_mid(dec_ffn);
        std::vector<qtensor::kernels::Q8Block> x_q8;

        for (int li = 0; li < dec_layers; ++li) {
            const auto& l = layers[li];
            md_ops::layer_norm(hidden.data(), l.sa_ln_w, l.sa_ln_b, norm_buf.data(), 1, dec_dim, 1e-5f);
            qtensor::kernels::prequantize_rows_to_q8(norm_buf.data(), 1, dec_dim, x_q8);

            float* k_dst = cache.k[li].data() + static_cast<size_t>(pos) * kv_dim;
            float* v_dst = cache.v[li].data() + static_cast<size_t>(pos) * kv_dim;
            md_ops::linear_q4_batch(l.q_w, l.q_b, x_q8, dec_dim, dec_dim, 1, q_buf.data(), pool);
            md_ops::linear_q4_batch(l.k_w, l.k_b, x_q8, dec_dim, kv_dim, 1, k_dst, pool);
            md_ops::linear_q4_batch(l.v_w, l.v_b, x_q8, dec_dim, kv_dim, 1, v_dst, pool);

            const int kv_len = pos + 1;
            auto run_heads = [&](int h0, int h1) {
                std::vector<float> scores(kv_len);
                for (int h = h0; h < h1; ++h) {
                    const int kvh = h / repeat;
                    const float* q = q_buf.data() + h * head_dim;
                    float mx = -1e30f;
                    for (int ki = 0; ki < kv_len; ++ki) {
                        const float* k = cache.k[li].data() + static_cast<size_t>(ki) * kv_dim + kvh * head_dim;
                        float dot = 0.0f;
                        for (int d = 0; d < head_dim; ++d) dot += q[d] * k[d];
                        const float sc = dot * attn_scale;
                        scores[ki] = sc;
                        if (sc > mx) mx = sc;
                    }
                    double sum = 0.0;
                    for (int ki = 0; ki < kv_len; ++ki) {
                        const float e = std::exp(scores[ki] - mx);
                        scores[ki] = e;
                        sum += e;
                    }
                    const float inv_s = static_cast<float>(1.0 / sum);
                    float* out_h = attn_out.data() + h * head_dim;
                    std::memset(out_h, 0, static_cast<size_t>(head_dim) * sizeof(float));
                    for (int ki = 0; ki < kv_len; ++ki) {
                        const float w = scores[ki] * inv_s;
                        const float* v = cache.v[li].data() + static_cast<size_t>(ki) * kv_dim + kvh * head_dim;
                        for (int d = 0; d < head_dim; ++d) out_h[d] += w * v[d];
                    }
                }
            };
            if (pool.size() > 1) pool.parallel_for(0, q_heads, run_heads);
            else run_heads(0, q_heads);

            qtensor::kernels::prequantize_rows_to_q8(attn_out.data(), 1, dec_dim, x_q8);
            md_ops::linear_q4_batch(l.o_w, l.o_b, x_q8, dec_dim, dec_dim, 1, proj_out.data(), pool);
            for (int i = 0; i < dec_dim; ++i) hidden[i] += proj_out[i];

            md_ops::layer_norm(hidden.data(), l.fn_ln_w, l.fn_ln_b, norm_buf.data(), 1, dec_dim, 1e-5f);
            qtensor::kernels::prequantize_rows_to_q8(norm_buf.data(), 1, dec_dim, x_q8);
            md_ops::linear_q4_batch(l.fc1_w, l.fc1_b, x_q8, dec_dim, dec_ffn, 1, mlp_mid.data(), pool);
            md_ops::gelu_inplace(mlp_mid.data(), dec_ffn);
            qtensor::kernels::prequantize_rows_to_q8(mlp_mid.data(), 1, dec_ffn, x_q8);
            md_ops::linear_q4_batch(l.fc2_w, l.fc2_b, x_q8, dec_ffn, dec_dim, 1, proj_out.data(), pool);
            for (int i = 0; i < dec_dim; ++i) hidden[i] += proj_out[i];
        }

        cache.cur_len = pos + 1;
        md_ops::layer_norm(hidden.data(), ln_final_w, ln_final_b, hidden.data(), 1, dec_dim, 1e-5f);

        std::vector<float> logits(vocab_size);
        qtensor::kernels::prequantize_rows_to_q8(hidden.data(), 1, dec_dim, x_q8);
        md_ops::linear_q4_batch(embed_w, nullptr, x_q8, dec_dim, vocab_size, 1, logits.data(), pool);
        return logits;
    }
};

}  // namespace qtensor::ocr::md
