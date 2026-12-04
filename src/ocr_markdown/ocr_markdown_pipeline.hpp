#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include "../core/hybrid_scheduler.hpp"
#include "../image/image_io.hpp"
#include "nemotron_decoder.hpp"
#include "qtok_lite.hpp"
#include "radio_vision.hpp"

namespace qtensor::ocr::md {

struct MarkdownPageResult {
    std::string markdown;
    std::string raw_text;
    std::vector<ParsedBlock> blocks;
    int vtokens = 0;
    int generated_tokens = 0;
    double vision_ms = 0.0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    double total_ms = 0.0;
    bool cancelled = false;
};

class MarkdownOcrEngine {
public:
    QmdFileStore store;
    RadioVisionModel vision;
    NemotronParseDecoderModel decoder;
    QTokLite tokenizer;

    void load(const std::string& qocrmd_path, const std::string& qtok_path) {
        size_t cursor = store.open_and_read_header(qocrmd_path);
        vision.load_from_store(store, cursor);
        decoder.load_from_store(store, cursor);
        tokenizer.load(qtok_path);
        loaded_ = true;
    }

    bool is_loaded() const { return loaded_; }

    MarkdownPageResult run(const img::ImageRGB& orig, qtensor::PersistentThreadPool& pool,
                           int max_h = 1024, int max_w = 832, int max_new_tokens = 2048,
                           float rep_penalty = 1.1f,
                           const std::function<void(int, const char*)>& progress_cb = nullptr,
                           const std::function<void(int, const std::string&)>& partial_cb = nullptr,
                           const std::atomic<bool>* cancel_flag = nullptr) const {
        if (!loaded_) throw std::runtime_error("MarkdownOcrEngine not loaded");
        const auto t_start = std::chrono::steady_clock::now();

        MarkdownPageResult res;
        auto pp = RadioVisionModel::preprocess_image(orig, max_h, max_w);
        int vtokens = 0;
        auto vprefix = vision.encode(pp, pool, &vtokens, progress_cb, cancel_flag);
        res.vtokens = vtokens;
        const auto t_vis = std::chrono::steady_clock::now();
        res.vision_ms = std::chrono::duration<double, std::milli>(t_vis - t_start).count();
        if (vprefix.empty() || (cancel_flag && cancel_flag->load(std::memory_order_relaxed))) {
            res.cancelled = true;
            res.total_ms = res.vision_ms;
            return res;
        }

        if (progress_cb) {
            const std::string msg = "Prefill (" + std::to_string(vtokens) + " vtok)...";
            progress_cb(68, msg.c_str());
        }

        NemotronParseDecoderModel::KVCache cache;
        cache.init(decoder.dec_layers, vtokens + static_cast<int>(tokenizer.prompt_ids.size()) + max_new_tokens + 4,
                   decoder.kv_heads * decoder.head_dim);

        auto logits = decoder.prefill_and_logits(vprefix.data(), vtokens, tokenizer.prompt_ids, cache, pool);
        const auto t_pre = std::chrono::steady_clock::now();
        res.prefill_ms = std::chrono::duration<double, std::milli>(t_pre - t_vis).count();

        if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
            res.cancelled = true;
            res.total_ms = std::chrono::duration<double, std::milli>(t_pre - t_start).count();
            return res;
        }
        if (progress_cb) progress_cb(72, "Decoding...");

        std::vector<int32_t> generated;
        std::vector<uint8_t> seen(decoder.vocab_size, 0);
        for (int32_t pid : tokenizer.prompt_ids) {
            if (pid >= 0 && pid < decoder.vocab_size) seen[pid] = 1;
        }

        auto pick_next = [&](std::vector<float>& lg) -> int32_t {
            if (rep_penalty > 1.0f) {
                for (int v = 0; v < decoder.vocab_size; ++v) {
                    if (seen[v]) {
                        lg[v] = (lg[v] < 0.0f) ? (lg[v] * rep_penalty) : (lg[v] / rep_penalty);
                    }
                }
            }
            int32_t best = 0;
            float best_v = lg[0];
            for (int v = 1; v < decoder.vocab_size; ++v) {
                if (lg[v] > best_v) {
                    best_v = lg[v];
                    best = v;
                }
            }
            return best;
        };

        int32_t next_tok = pick_next(logits);
        for (int step = 0; step < max_new_tokens; ++step) {
            if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
                res.cancelled = true;
                break;
            }
            if (next_tok == decoder.eos_id) break;
            generated.push_back(next_tok);
            if (next_tok >= 0 && next_tok < decoder.vocab_size) seen[next_tok] = 1;

            // Break genuine infinite n-gram repetition loops without false-triggering on financial 0.00 tables
            if (generated.size() >= 64) {
                bool loop_found = false;
                static constexpr int kPeriods[] = {16, 20, 24, 32, 48};
                for (int p : kPeriods) {
                    const size_t need = static_cast<size_t>(p) * 4;
                    if (generated.size() < need) continue;
                    const size_t base = generated.size() - need;
                    bool match = true;
                    for (int k = 0; k < p; ++k) {
                        const int32_t t0 = generated[base + k];
                        if (generated[base + p + k] != t0 ||
                            generated[base + 2 * p + k] != t0 ||
                            generated[base + 3 * p + k] != t0) {
                            match = false;
                            break;
                        }
                    }
                    if (match) {
                        generated.resize(base + p);
                        loop_found = true;
                        break;
                    }
                }
                if (loop_found) break;
            }

            if (partial_cb && (step == 0 || ((step + 1) % 3 == 0))) {
                std::string partial_md = postproc::render_markdown(
                    tokenizer.decode_ids(generated, /*skip_special=*/false));
                partial_cb(static_cast<int>(generated.size()), partial_md);
            }
            if (step + 1 >= max_new_tokens) break;
            if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
                res.cancelled = true;
                break;
            }
            logits = decoder.step_logits(next_tok, cache, pool);
            next_tok = pick_next(logits);
        }

        const auto t_end = std::chrono::steady_clock::now();
        res.decode_ms = std::chrono::duration<double, std::milli>(t_end - t_pre).count();
        res.total_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
        res.generated_tokens = static_cast<int>(generated.size());
        res.raw_text = tokenizer.decode_ids(generated, /*skip_special=*/false);
        res.markdown = postproc::render_markdown(res.raw_text, &res.blocks);
        return res;
    }

    static img::ImageRGB crop_vertical(const img::ImageRGB& src, int y0, int y1) {
        y0 = std::clamp(y0, 0, src.height);
        y1 = std::clamp(y1, y0, src.height);
        img::ImageRGB out;
        out.width = src.width;
        out.height = std::max(1, y1 - y0);
        const size_t row_bytes = static_cast<size_t>(src.width) * 3;
        out.data.resize(static_cast<size_t>(out.height) * row_bytes, 255);
        for (int y = y0; y < y1; ++y) {
            std::memcpy(out.data.data() + static_cast<size_t>(y - y0) * row_bytes,
                        src.data.data() + static_cast<size_t>(y) * row_bytes,
                        row_bytes);
        }
        return out;
    }

    // 2-Strip Vertical A4 Tiling: doubles effective character resolution (~1420px equiv)
    // by encoding overlapping 54% top and 54% bottom strips at strip_max_side.
    MarkdownPageResult run_tiled_a4(const img::ImageRGB& orig, qtensor::PersistentThreadPool& pool,
                                    int strip_max_side = 768, int max_tokens_per_strip = 1536,
                                    float rep_penalty = 1.1f,
                                    const std::function<void(int, const char*)>& progress_cb = nullptr,
                                    const std::function<void(int, const std::string&)>& partial_cb = nullptr,
                                    const std::atomic<bool>* cancel_flag = nullptr) const {
        if (!loaded_) throw std::runtime_error("MarkdownOcrEngine not loaded");
        if (orig.height < static_cast<int>(orig.width * 1.15f)) {
            const int mw = std::max(256, (strip_max_side * 1664) / 2048);
            return run(orig, pool, strip_max_side, mw, max_tokens_per_strip,
                       rep_penalty, progress_cb, partial_cb, cancel_flag);
        }

        const auto t_start = std::chrono::steady_clock::now();
        const int H = std::max(1, orig.height);
        const int y0_a = 0;
        const int y1_a = std::clamp(static_cast<int>(H * 0.54f), 1, H);
        const int y0_b = std::clamp(static_cast<int>(H * 0.46f), 0, H - 1);
        const int y1_b = H;

        const img::ImageRGB top_img = crop_vertical(orig, y0_a, y1_a);
        const img::ImageRGB bot_img = crop_vertical(orig, y0_b, y1_b);
        const int strip_mw = std::max(256, strip_max_side);

        auto top_prog = [&](int pct, const char* phase) {
            if (!progress_cb) return;
            const int mapped = (std::clamp(pct, 0, 100) * 48) / 100;
            const std::string msg = std::string("Top ") + (phase ? phase : "");
            progress_cb(mapped, msg.c_str());
        };
        auto top_res = run(top_img, pool, strip_max_side, strip_mw,
                           max_tokens_per_strip, rep_penalty, top_prog, partial_cb, cancel_flag);

        auto remap_blocks = [&](std::vector<ParsedBlock>& blks, int sy0, int sy1) {
            const float h_strip = static_cast<float>(std::max(1, sy1 - sy0));
            const float inv_H = 1.0f / static_cast<float>(H);
            for (auto& b : blks) {
                const bool thousand = (b.bbox[2] > 1.5f || b.bbox[3] > 1.5f);
                const float inv = thousand ? 0.001f : 1.0f;
                b.bbox[0] = std::clamp(b.bbox[0] * inv, 0.0f, 1.0f);
                b.bbox[2] = std::clamp(b.bbox[2] * inv, 0.0f, 1.0f);
                b.bbox[1] = std::clamp((sy0 + b.bbox[1] * inv * h_strip) * inv_H, 0.0f, 1.0f);
                b.bbox[3] = std::clamp((sy0 + b.bbox[3] * inv * h_strip) * inv_H, 0.0f, 1.0f);
            }
        };
        remap_blocks(top_res.blocks, y0_a, y1_a);

        MarkdownPageResult combined;
        combined.blocks = top_res.blocks;
        combined.vtokens = top_res.vtokens;
        combined.generated_tokens = top_res.generated_tokens;
        combined.vision_ms = top_res.vision_ms;
        combined.prefill_ms = top_res.prefill_ms;
        combined.decode_ms = top_res.decode_ms;

        if (top_res.cancelled || (cancel_flag && cancel_flag->load(std::memory_order_relaxed))) {
            combined.cancelled = true;
            combined.markdown = postproc::format_blocks_markdown(combined.blocks);
            if (combined.markdown.empty()) combined.markdown = top_res.markdown;
            combined.total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
            return combined;
        }

        const std::string top_md_prefix = postproc::format_blocks_markdown(combined.blocks);
        auto bot_prog = [&](int pct, const char* phase) {
            if (!progress_cb) return;
            const int mapped = 50 + (std::clamp(pct, 0, 100) * 48) / 100;
            const std::string msg = std::string("Bottom ") + (phase ? phase : "");
            progress_cb(mapped, msg.c_str());
        };
        auto bot_part = [&](int toks, const std::string& bot_md) {
            if (!partial_cb) return;
            std::string merged = top_md_prefix;
            if (!bot_md.empty()) {
                if (!merged.empty()) merged += "\n\n";
                merged += bot_md;
            }
            partial_cb(top_res.generated_tokens + toks, merged);
        };
        auto bot_res = run(bot_img, pool, strip_max_side, strip_mw,
                           max_tokens_per_strip, rep_penalty, bot_prog, bot_part, cancel_flag);
        remap_blocks(bot_res.blocks, y0_b, y1_b);

        // Deduplicate overlap seam (0.45..0.55)
        auto iou_1d = [](float a1, float a2, float b1, float b2) -> float {
            const float inter = std::max(0.0f, std::min(a2, b2) - std::max(a1, b1));
            const float uni = std::max(1e-6f, std::max(a2, b2) - std::min(a1, b1));
            return inter / uni;
        };
        for (const auto& bb : bot_res.blocks) {
            if (bb.body.empty()) continue;
            const float cy = 0.5f * (bb.bbox[1] + bb.bbox[3]);
            bool dup = false;
            if (cy <= 0.54f) {
                for (const auto& tb : top_res.blocks) {
                    const float iy = iou_1d(bb.bbox[1], bb.bbox[3], tb.bbox[1], tb.bbox[3]);
                    const float ix = iou_1d(bb.bbox[0], bb.bbox[2], tb.bbox[0], tb.bbox[2]);
                    if (iy >= 0.45f && ix >= 0.45f) {
                        dup = true;
                        break;
                    }
                }
            }
            if (!dup) combined.blocks.push_back(bb);
        }

        combined.vtokens += bot_res.vtokens;
        combined.generated_tokens += bot_res.generated_tokens;
        combined.vision_ms += bot_res.vision_ms;
        combined.prefill_ms += bot_res.prefill_ms;
        combined.decode_ms += bot_res.decode_ms;
        combined.cancelled = bot_res.cancelled;
        combined.raw_text = top_res.raw_text + "\n" + bot_res.raw_text;
        combined.markdown = combined.blocks.empty()
                ? (top_res.markdown + (top_res.markdown.empty() || bot_res.markdown.empty() ? "" : "\n\n") + bot_res.markdown)
                : postproc::format_blocks_markdown(combined.blocks);
        combined.total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
        return combined;
    }

private:
    bool loaded_ = false;
};

}  // namespace qtensor::ocr::md
