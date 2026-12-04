#include "../include/qtensor_ocr.h"

#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "core/device_caps.hpp"
#include "core/hybrid_scheduler.hpp"
#include "image/image_io.hpp"
#include "ocr_markdown/ocr_markdown_pipeline.hpp"
#include "ocr_text/ocr_text_pipeline.hpp"

struct qtensor_ocr_ctx {
    std::unique_ptr<qtensor::PersistentThreadPool> pool;
    int32_t threads = 4;
    qtensor::ocr::text::TextOcrEngine text_engine;
    qtensor::ocr::md::MarkdownOcrEngine md_engine;
    std::string last_error;
};

namespace {

struct OwnedResult {
    qtensor_ocr_result_t pub{};
    std::string error_msg;
    std::string full_text;
    std::vector<std::string> line_strings;
    std::vector<qtensor_ocr_line_t> lines;
};

qtensor_ocr_result_t* make_error_result(const std::string& msg) {
    auto* r = new OwnedResult();
    r->error_msg = msg;
    r->pub.status = -1;
    r->pub.error_msg = r->error_msg.c_str();
    r->pub.full_text = "";
    return reinterpret_cast<qtensor_ocr_result_t*>(r);
}

qtensor_ocr_result_t* from_text_page(qtensor::ocr::text::OcrPageResult&& page) {
    auto* r = new OwnedResult();
    r->full_text = std::move(page.full_text);
    r->line_strings.reserve(page.lines.size());
    r->lines.reserve(page.lines.size());
    for (auto& ln : page.lines) {
        r->line_strings.push_back(std::move(ln.text));
        qtensor_ocr_line_t item{};
        item.text = r->line_strings.back().c_str();
        item.confidence = ln.confidence;
        item.row = ln.row;
        for (int k = 0; k < 4; ++k) {
            item.box[k][0] = ln.box[k].x;
            item.box[k][1] = ln.box[k].y;
        }
        r->lines.push_back(item);
    }
    r->pub.status = 0;
    r->pub.error_msg = "";
    r->pub.full_text = r->full_text.c_str();
    r->pub.num_lines = static_cast<int32_t>(r->lines.size());
    r->pub.lines = r->lines.empty() ? nullptr : r->lines.data();
    r->pub.pre_ms = page.pre_ms;
    r->pub.det_ms = page.det_ms;
    r->pub.rec_ms = page.rec_ms;
    r->pub.total_ms = page.total_ms;
    r->pub.rotation_deg = page.rotation_deg;
    return reinterpret_cast<qtensor_ocr_result_t*>(r);
}

qtensor_ocr_result_t* from_md_page(qtensor::ocr::md::MarkdownPageResult&& page) {
    auto* r = new OwnedResult();
    r->full_text = std::move(page.markdown);
    r->line_strings.reserve(page.blocks.size());
    r->lines.reserve(page.blocks.size());
    for (size_t i = 0; i < page.blocks.size(); ++i) {
        r->line_strings.push_back(std::move(page.blocks[i].body));
        qtensor_ocr_line_t item{};
        item.text = r->line_strings.back().c_str();
        item.confidence = 1.0f;
        item.row = static_cast<int32_t>(i);
        const float x1 = page.blocks[i].bbox[0];
        const float y1 = page.blocks[i].bbox[1];
        const float x2 = page.blocks[i].bbox[2];
        const float y2 = page.blocks[i].bbox[3];
        item.box[0][0] = x1; item.box[0][1] = y1;
        item.box[1][0] = x2; item.box[1][1] = y1;
        item.box[2][0] = x2; item.box[2][1] = y2;
        item.box[3][0] = x1; item.box[3][1] = y2;
        r->lines.push_back(item);
    }
    r->pub.status = 0;
    r->pub.error_msg = "";
    r->pub.full_text = r->full_text.c_str();
    r->pub.num_lines = static_cast<int32_t>(r->lines.size());
    r->pub.lines = r->lines.empty() ? nullptr : r->lines.data();
    r->pub.det_ms = page.vision_ms;
    r->pub.rec_ms = page.prefill_ms + page.decode_ms;
    r->pub.total_ms = page.total_ms;
    return reinterpret_cast<qtensor_ocr_result_t*>(r);
}

}  // namespace

extern "C" {

QOCR_API qtensor_ocr_ctx_t* qtensor_ocr_create(int32_t threads) {
    auto* ctx = new qtensor_ocr_ctx();
    if (threads <= 0) {
        auto fast = qtensor::detect_fastest_cpu_ids();
        threads = fast.empty() ? 4 : static_cast<int32_t>(std::min<size_t>(4, fast.size()));
    }
    ctx->threads = threads;
    ctx->pool = std::make_unique<qtensor::PersistentThreadPool>(threads);
    return ctx;
}

QOCR_API int32_t qtensor_ocr_load_text(qtensor_ocr_ctx_t* ctx, const char* qocr_model_path) {
    if (!ctx || !qocr_model_path) return -1;
    try {
        ctx->text_engine.load(qocr_model_path);
        return 0;
    } catch (const std::exception& e) {
        ctx->last_error = e.what();
        return -2;
    }
}

QOCR_API int32_t qtensor_ocr_load_markdown(qtensor_ocr_ctx_t* ctx, const char* qocrmd_model_path, const char* qtok_path) {
    if (!ctx || !qocrmd_model_path || !qtok_path) return -1;
    try {
        ctx->md_engine.load(qocrmd_model_path, qtok_path);
        return 0;
    } catch (const std::exception& e) {
        ctx->last_error = e.what();
        return -2;
    }
}

QOCR_API qtensor_ocr_result_t* qtensor_ocr_run_text_file(qtensor_ocr_ctx_t* ctx, const char* image_path) {
    if (!ctx || !image_path) return make_error_result("Invalid argument");
    if (!ctx->text_engine.is_loaded()) return make_error_result("OCR-Text model not loaded");
    try {
        auto img = qtensor::ocr::img::load_image_file(image_path);
        return from_text_page(ctx->text_engine.run(img, *ctx->pool));
    } catch (const std::exception& e) {
        return make_error_result(e.what());
    }
}

QOCR_API qtensor_ocr_result_t* qtensor_ocr_run_text_mem(qtensor_ocr_ctx_t* ctx, const uint8_t* bytes, size_t len) {
    if (!ctx || !bytes || len == 0) return make_error_result("Invalid argument");
    if (!ctx->text_engine.is_loaded()) return make_error_result("OCR-Text model not loaded");
    try {
        auto img = qtensor::ocr::img::load_image_memory(bytes, len);
        return from_text_page(ctx->text_engine.run(img, *ctx->pool));
    } catch (const std::exception& e) {
        return make_error_result(e.what());
    }
}

QOCR_API qtensor_ocr_result_t* qtensor_ocr_run_markdown_file(qtensor_ocr_ctx_t* ctx, const char* image_path) {
    if (!ctx || !image_path) return make_error_result("Invalid argument");
    if (!ctx->md_engine.is_loaded()) return make_error_result("OCR-Markdown model not loaded");
    try {
        auto img = qtensor::ocr::img::load_image_file(image_path);
        return from_md_page(ctx->md_engine.run(img, *ctx->pool));
    } catch (const std::exception& e) {
        return make_error_result(e.what());
    }
}

QOCR_API qtensor_ocr_result_t* qtensor_ocr_run_markdown_mem(qtensor_ocr_ctx_t* ctx, const uint8_t* bytes, size_t len) {
    if (!ctx || !bytes || len == 0) return make_error_result("Invalid argument");
    if (!ctx->md_engine.is_loaded()) return make_error_result("OCR-Markdown model not loaded");
    try {
        auto img = qtensor::ocr::img::load_image_memory(bytes, len);
        return from_md_page(ctx->md_engine.run(img, *ctx->pool));
    } catch (const std::exception& e) {
        return make_error_result(e.what());
    }
}

QOCR_API void qtensor_ocr_free_result(qtensor_ocr_result_t* res) {
    if (!res) return;
    delete reinterpret_cast<OwnedResult*>(res);
}

QOCR_API void qtensor_ocr_free(qtensor_ocr_ctx_t* ctx) {
    delete ctx;
}

}  // extern "C"
