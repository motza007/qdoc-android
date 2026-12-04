#include <jni.h>
#include <android/log.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <iomanip>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "core/device_caps.hpp"
#include "core/hybrid_scheduler.hpp"
#include "image/image_io.hpp"
#include "nlp_thai/qnlp_engine.hpp"
#include "ocr_hybrid/doc_layout_engine.hpp"
#include "ocr_hybrid/hybrid_ocr_pipeline.hpp"
#include "ocr_hybrid/table_structure_engine.hpp"
#include "ocr_markdown/ocr_markdown_pipeline.hpp"
#include "ocr_text/ocr_text_pipeline.hpp"

#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "QTensorOCR", __VA_ARGS__)

namespace {

struct NativeOcrContext {
    std::unique_ptr<qtensor::PersistentThreadPool> pool;
    qtensor::ocr::text::TextOcrEngine text_engine;
    qtensor::ocr::md::MarkdownOcrEngine md_engine;
    qtensor::ocr::hybrid::DocLayoutEngine layout_engine;
    qtensor::ocr::hybrid::TableStructureEngine table_engine;
    qtensor::nlp::QNlpEngine nlp_engine;
    std::atomic<bool> cancel_flag{false};
};

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (c < 0x20) {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "\\u%04x", c);
            out += buf;
        } else {
            out.push_back(static_cast<char>(c));
        }
    }
    return out;
}

std::string make_error_json(const std::string& msg) {
    return "{\"ok\":false,\"error\":\"" + json_escape(msg) + "\"}";
}

jstring to_jstring(JNIEnv* env, const std::string& utf8) {
    std::vector<jchar> u16;
    u16.reserve(utf8.size());
    const unsigned char* p = reinterpret_cast<const unsigned char*>(utf8.data());
    size_t i = 0;
    const size_t n = utf8.size();
    while (i < n) {
        uint32_t cp = 0xFFFD;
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
            i += 1;
        }
        if (cp <= 0xFFFF) {
            u16.push_back(static_cast<jchar>(cp));
        } else if (cp <= 0x10FFFF) {
            cp -= 0x10000;
            u16.push_back(static_cast<jchar>(0xD800 + (cp >> 10)));
            u16.push_back(static_cast<jchar>(0xDC00 + (cp & 0x3FF)));
        }
    }
    return env->NewString(u16.data(), static_cast<jsize>(u16.size()));
}

}  // namespace

extern "C" {

JNIEXPORT jlong JNICALL
Java_com_qtensor_ocr_QTensorOcrNative_nativeCreate(JNIEnv*, jclass, jint threads) {
    try {
        auto* ctx = new NativeOcrContext();
        int t = threads;
        if (t <= 0) {
            auto fast = qtensor::detect_fastest_cpu_ids();
            t = fast.empty() ? 4 : static_cast<int>(std::min<size_t>(4, fast.size()));
        }
        ctx->pool = std::make_unique<qtensor::PersistentThreadPool>(t);
        return reinterpret_cast<jlong>(ctx);
    } catch (const std::exception& e) {
        LOGE("nativeCreate failed: %s", e.what());
        return 0;
    }
}

JNIEXPORT jint JNICALL
Java_com_qtensor_ocr_QTensorOcrNative_nativeLoadText(JNIEnv* env, jclass, jlong handle, jstring jpath) {
    auto* ctx = reinterpret_cast<NativeOcrContext*>(handle);
    if (!ctx || !jpath) return -1;
    const char* path = env->GetStringUTFChars(jpath, nullptr);
    int rc = 0;
    try {
        ctx->text_engine.load(path);
    } catch (const std::exception& e) {
        LOGE("nativeLoadText failed: %s", e.what());
        rc = -2;
    }
    env->ReleaseStringUTFChars(jpath, path);
    return rc;
}

JNIEXPORT jint JNICALL
Java_com_qtensor_ocr_QTensorOcrNative_nativeLoadMarkdown(JNIEnv* env, jclass, jlong handle,
                                                       jstring jqocrmd, jstring jqtok) {
    auto* ctx = reinterpret_cast<NativeOcrContext*>(handle);
    if (!ctx || !jqocrmd || !jqtok) return -1;
    const char* p_md = env->GetStringUTFChars(jqocrmd, nullptr);
    const char* p_tok = env->GetStringUTFChars(jqtok, nullptr);
    int rc = 0;
    try {
        ctx->md_engine.load(p_md, p_tok);
    } catch (const std::exception& e) {
        LOGE("nativeLoadMarkdown failed: %s", e.what());
        rc = -2;
    }
    env->ReleaseStringUTFChars(jqocrmd, p_md);
    env->ReleaseStringUTFChars(jqtok, p_tok);
    return rc;
}

JNIEXPORT jstring JNICALL
Java_com_qtensor_ocr_QTensorOcrNative_nativeRunTextFile(JNIEnv* env, jclass, jlong handle, jstring jimg) {
    auto* ctx = reinterpret_cast<NativeOcrContext*>(handle);
    if (!ctx || !jimg) return to_jstring(env, make_error_json("Invalid handle or path"));
    if (!ctx->text_engine.is_loaded()) return to_jstring(env, make_error_json("OCR-Text model not loaded"));

    const char* path = env->GetStringUTFChars(jimg, nullptr);
    std::string json;
    try {
        auto img = qtensor::ocr::img::load_image_file(path);
        auto res = ctx->text_engine.run(img, *ctx->pool);
        if (!res.lines.empty()) {
            const auto t_lay0 = std::chrono::steady_clock::now();
            res.markdown = qtensor::ocr::hybrid::FastLayoutEngine::format_from_text_result(
                    img, res, nullptr,
                    ctx->layout_engine.is_loaded() ? &ctx->layout_engine : nullptr,
                    ctx->pool.get(),
                    ctx->table_engine.is_loaded() ? &ctx->table_engine : nullptr);
            const auto t_lay1 = std::chrono::steady_clock::now();
            res.total_ms += std::chrono::duration<double, std::milli>(t_lay1 - t_lay0).count();
        }
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(1);
        oss << "{\"ok\":true"
            << ",\"text\":\"" << json_escape(res.full_text) << "\""
            << ",\"markdown\":\"" << json_escape(res.markdown) << "\""
            << ",\"lines\":" << res.lines.size()
            << ",\"rotation\":" << res.rotation_deg
            << ",\"det_ms\":" << res.det_ms
            << ",\"rec_ms\":" << res.rec_ms
            << ",\"total_ms\":" << res.total_ms
            << "}";
        json = oss.str();
    } catch (const std::exception& e) {
        LOGE("nativeRunTextFile failed: %s", e.what());
        json = make_error_json(e.what());
    }
    env->ReleaseStringUTFChars(jimg, path);
    return to_jstring(env, json);
}

JNIEXPORT jstring JNICALL
Java_com_qtensor_ocr_QTensorOcrNative_nativeRunMarkdownFile(JNIEnv* env, jclass, jlong handle,
                                                          jstring jimg, jint maxSide, jint maxTokens) {
    auto* ctx = reinterpret_cast<NativeOcrContext*>(handle);
    if (!ctx || !jimg) return to_jstring(env, make_error_json("Invalid handle or path"));
    if (!ctx->md_engine.is_loaded()) return to_jstring(env, make_error_json("OCR-Markdown model not loaded"));

    const char* path = env->GetStringUTFChars(jimg, nullptr);
    std::string json;
    try {
        auto img = qtensor::ocr::img::load_image_file(path);
        const int mh = std::max(256, static_cast<int>(maxSide));
        const int mw = std::max(256, (mh * 1664) / 2048);
        auto res = ctx->md_engine.run(img, *ctx->pool, mh, mw, std::max(64, static_cast<int>(maxTokens)));
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(1);
        oss << "{\"ok\":true"
            << ",\"text\":\"" << json_escape(res.markdown) << "\""
            << ",\"vtokens\":" << res.vtokens
            << ",\"tokens\":" << res.generated_tokens
            << ",\"vision_ms\":" << res.vision_ms
            << ",\"prefill_ms\":" << res.prefill_ms
            << ",\"decode_ms\":" << res.decode_ms
            << ",\"total_ms\":" << res.total_ms
            << "}";
        json = oss.str();
    } catch (const std::exception& e) {
        LOGE("nativeRunMarkdownFile failed: %s", e.what());
        json = make_error_json(e.what());
    }
    env->ReleaseStringUTFChars(jimg, path);
    return to_jstring(env, json);
}

JNIEXPORT void JNICALL
Java_com_qtensor_ocr_QTensorOcrNative_nativeCancel(JNIEnv*, jclass, jlong handle) {
    auto* ctx = reinterpret_cast<NativeOcrContext*>(handle);
    if (ctx) ctx->cancel_flag.store(true, std::memory_order_relaxed);
}

JNIEXPORT jstring JNICALL
Java_com_qtensor_ocr_QTensorOcrNative_nativeRunMarkdownStream(JNIEnv* env, jclass, jlong handle,
                                                             jstring jimg, jint maxSide, jint maxTokens,
                                                             jobject jcallback) {
    auto* ctx = reinterpret_cast<NativeOcrContext*>(handle);
    if (!ctx || !jimg) return to_jstring(env, make_error_json("Invalid handle or path"));
    if (!ctx->md_engine.is_loaded()) return to_jstring(env, make_error_json("OCR-Markdown model not loaded"));

    ctx->cancel_flag.store(false, std::memory_order_relaxed);

    jmethodID mid_prog = nullptr;
    jmethodID mid_part = nullptr;
    if (jcallback) {
        jclass cls = env->GetObjectClass(jcallback);
        if (cls) {
            mid_prog = env->GetMethodID(cls, "onProgress", "(ILjava/lang/String;)V");
            mid_part = env->GetMethodID(cls, "onPartialMarkdown", "(ILjava/lang/String;)V");
            env->DeleteLocalRef(cls);
        }
    }

    auto progress_cb = [&](int pct, const char* phase) {
        if (!jcallback || !mid_prog) return;
        jstring jph = to_jstring(env, phase ? phase : "");
        env->CallVoidMethod(jcallback, mid_prog, static_cast<jint>(pct), jph);
        if (env->ExceptionCheck()) env->ExceptionClear();
        if (jph) env->DeleteLocalRef(jph);
    };

    auto partial_cb = [&](int tokens, const std::string& partial_md) {
        if (!jcallback || !mid_part) return;
        jstring jmd = to_jstring(env, partial_md);
        env->CallVoidMethod(jcallback, mid_part, static_cast<jint>(tokens), jmd);
        if (env->ExceptionCheck()) env->ExceptionClear();
        if (jmd) env->DeleteLocalRef(jmd);
    };

    const char* path = env->GetStringUTFChars(jimg, nullptr);
    std::string json;
    try {
        auto img = qtensor::ocr::img::load_image_file(path);
        const bool tiled_a4 = (static_cast<int>(maxSide) < 0);
        const int abs_side = std::abs(static_cast<int>(maxSide));
        const int mh = std::max(256, abs_side);
        const int mw = std::max(256, (mh * 1664) / 2048);
        auto res = tiled_a4
                ? ctx->md_engine.run_tiled_a4(img, *ctx->pool, mh, std::max(64, static_cast<int>(maxTokens)),
                                              1.1f, progress_cb, partial_cb, &ctx->cancel_flag)
                : ctx->md_engine.run(img, *ctx->pool, mh, mw, std::max(64, static_cast<int>(maxTokens)),
                                      1.1f, progress_cb, partial_cb, &ctx->cancel_flag);
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(1);
        oss << "{\"ok\":true"
            << ",\"text\":\"" << json_escape(res.markdown) << "\""
            << ",\"vtokens\":" << res.vtokens
            << ",\"tokens\":" << res.generated_tokens
            << ",\"vision_ms\":" << res.vision_ms
            << ",\"prefill_ms\":" << res.prefill_ms
            << ",\"decode_ms\":" << res.decode_ms
            << ",\"total_ms\":" << res.total_ms
            << ",\"cancelled\":" << (res.cancelled ? "true" : "false")
            << "}";
        json = oss.str();
    } catch (const std::exception& e) {
        LOGE("nativeRunMarkdownStream failed: %s", e.what());
        json = make_error_json(e.what());
    }
    env->ReleaseStringUTFChars(jimg, path);
    return to_jstring(env, json);
}

JNIEXPORT jstring JNICALL
Java_com_qtensor_ocr_QTensorOcrNative_nativeRunHybridStream(JNIEnv* env, jclass, jlong handle,
                                                           jstring jimg, jint layoutMaxSide, jint maxTokens,
                                                           jobject jcallback) {
    auto* ctx = reinterpret_cast<NativeOcrContext*>(handle);
    if (!ctx || !jimg) return to_jstring(env, make_error_json("Invalid handle or path"));
    const bool turbo_zero_vlm = (static_cast<int>(layoutMaxSide) == 0);
    if (!ctx->text_engine.is_loaded() || (!turbo_zero_vlm && !ctx->md_engine.is_loaded())) {
        return to_jstring(env, make_error_json("Hybrid requires OCR-Text (and OCR-Markdown when VLM resolution > 0)"));
    }

    ctx->cancel_flag.store(false, std::memory_order_relaxed);

    jmethodID mid_prog = nullptr;
    jmethodID mid_part = nullptr;
    if (jcallback) {
        jclass cls = env->GetObjectClass(jcallback);
        if (cls) {
            mid_prog = env->GetMethodID(cls, "onProgress", "(ILjava/lang/String;)V");
            mid_part = env->GetMethodID(cls, "onPartialMarkdown", "(ILjava/lang/String;)V");
            env->DeleteLocalRef(cls);
        }
    }

    auto progress_cb = [&](int pct, const char* phase) {
        if (!jcallback || !mid_prog) return;
        jstring jph = to_jstring(env, phase ? phase : "");
        env->CallVoidMethod(jcallback, mid_prog, static_cast<jint>(pct), jph);
        if (env->ExceptionCheck()) env->ExceptionClear();
        if (jph) env->DeleteLocalRef(jph);
    };

    auto partial_cb = [&](int tokens, const std::string& partial_md) {
        if (!jcallback || !mid_part) return;
        jstring jmd = to_jstring(env, partial_md);
        env->CallVoidMethod(jcallback, mid_part, static_cast<jint>(tokens), jmd);
        if (env->ExceptionCheck()) env->ExceptionClear();
        if (jmd) env->DeleteLocalRef(jmd);
    };

    const char* path = env->GetStringUTFChars(jimg, nullptr);
    std::string json;
    try {
        auto img = qtensor::ocr::img::load_image_file(path);
        const bool tiled_a4 = (static_cast<int>(layoutMaxSide) < 0);
        const int abs_side = std::abs(static_cast<int>(layoutMaxSide));
        const int layout_arg = (abs_side == 0) ? 0 : std::max(256, abs_side);
        auto res = qtensor::ocr::hybrid::HybridOcrEngine::run(
                img, ctx->text_engine, ctx->md_engine, *ctx->pool,
                layout_arg,
                std::max(64, static_cast<int>(maxTokens)),
                progress_cb, partial_cb, &ctx->cancel_flag, tiled_a4,
                ctx->layout_engine.is_loaded() ? &ctx->layout_engine : nullptr,
                ctx->table_engine.is_loaded() ? &ctx->table_engine : nullptr);
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(1);
        oss << "{\"ok\":true"
            << ",\"text\":\"" << json_escape(res.markdown) << "\""
            << ",\"lines\":" << res.text_lines
            << ",\"blocks\":" << res.layout_blocks
            << ",\"tokens\":" << res.layout_tokens
            << ",\"text_ms\":" << res.text_ms
            << ",\"layout_vision_ms\":" << res.layout_vision_ms
            << ",\"layout_total_ms\":" << res.layout_total_ms
            << ",\"total_ms\":" << res.total_ms
            << ",\"cancelled\":" << (res.cancelled ? "true" : "false")
            << "}";
        json = oss.str();
    } catch (const std::exception& e) {
        LOGE("nativeRunHybridStream failed: %s", e.what());
        json = make_error_json(e.what());
    }
    env->ReleaseStringUTFChars(jimg, path);
    return to_jstring(env, json);
}

JNIEXPORT jint JNICALL
Java_com_qtensor_ocr_QTensorOcrNative_nativeLoadNlp(JNIEnv* env, jclass, jlong handle, jstring jqnlp) {
    auto* ctx = reinterpret_cast<NativeOcrContext*>(handle);
    if (!ctx || !jqnlp) return -1;
    const char* path = env->GetStringUTFChars(jqnlp, nullptr);
    int rc = 0;
    try {
        ctx->nlp_engine.load(path);
    } catch (const std::exception& e) {
        LOGE("nativeLoadNlp failed: %s", e.what());
        rc = -2;
    }
    env->ReleaseStringUTFChars(jqnlp, path);
    return rc;
}

JNIEXPORT jstring JNICALL
Java_com_qtensor_ocr_QTensorOcrNative_nativeAnalyzeNlpJson(JNIEnv* env, jclass, jlong handle, jstring jraw) {
    auto* ctx = reinterpret_cast<NativeOcrContext*>(handle);
    if (!ctx || !jraw) return to_jstring(env, make_error_json("Invalid handle or text"));
    if (!ctx->nlp_engine.is_loaded()) {
        return to_jstring(env, make_error_json("NLP Core not loaded"));
    }
    const char* raw_utf8 = env->GetStringUTFChars(jraw, nullptr);
    std::string json;
    try {
        auto doc = ctx->nlp_engine.analyze_document(raw_utf8 ? raw_utf8 : "", ctx->pool.get());
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(1);
        oss << "{\"ok\":true,\"entities\":[";
        for (size_t i = 0; i < doc.entities.size(); ++i) {
            if (i > 0) oss << ",";
            oss << "{\"label\":\"" << json_escape(doc.entities[i].label)
                << "\",\"text\":\"" << json_escape(doc.entities[i].text) << "\"}";
        }
        oss << "],\"masked_markdown\":\"" << json_escape(doc.masked_markdown)
            << "\",\"suggested_name\":\"" << json_escape(doc.suggested_name)
            << "\",\"nlp_ms\":" << doc.nlp_ms << "}";
        json = oss.str();
    } catch (const std::exception& e) {
        LOGE("nativeAnalyzeNlpJson failed: %s", e.what());
        json = make_error_json(e.what());
    }
    if (raw_utf8) env->ReleaseStringUTFChars(jraw, raw_utf8);
    return to_jstring(env, json);
}

JNIEXPORT jint JNICALL
Java_com_qtensor_ocr_QTensorOcrNative_nativeLoadLayout(JNIEnv* env, jclass, jlong handle, jstring jpath) {
    auto* ctx = reinterpret_cast<NativeOcrContext*>(handle);
    if (!ctx || !jpath) return -1;
    const char* path = env->GetStringUTFChars(jpath, nullptr);
    int rc = 0;
    try {
        ctx->layout_engine.load(path);
    } catch (const std::exception& e) {
        LOGE("nativeLoadLayout failed: %s", e.what());
        rc = -2;
    }
    env->ReleaseStringUTFChars(jpath, path);
    return rc;
}

JNIEXPORT void JNICALL
Java_com_qtensor_ocr_QTensorOcrNative_nativeUnloadLayout(JNIEnv*, jclass, jlong handle) {
    auto* ctx = reinterpret_cast<NativeOcrContext*>(handle);
    if (ctx) ctx->layout_engine.unload();
}

JNIEXPORT jint JNICALL
Java_com_qtensor_ocr_QTensorOcrNative_nativeLoadTable(JNIEnv* env, jclass, jlong handle, jstring jpath) {
    auto* ctx = reinterpret_cast<NativeOcrContext*>(handle);
    if (!ctx || !jpath) return -1;
    const char* path = env->GetStringUTFChars(jpath, nullptr);
    int rc = 0;
    try {
        ctx->table_engine.load(path);
    } catch (const std::exception& e) {
        LOGE("nativeLoadTable failed: %s", e.what());
        rc = -2;
    }
    env->ReleaseStringUTFChars(jpath, path);
    return rc;
}

JNIEXPORT void JNICALL
Java_com_qtensor_ocr_QTensorOcrNative_nativeUnloadTable(JNIEnv*, jclass, jlong handle) {
    auto* ctx = reinterpret_cast<NativeOcrContext*>(handle);
    if (ctx) ctx->table_engine.unload();
}

JNIEXPORT void JNICALL
Java_com_qtensor_ocr_QTensorOcrNative_nativeSetQualityMode(JNIEnv*, jclass, jlong handle, jboolean detailed) {
    auto* ctx = reinterpret_cast<NativeOcrContext*>(handle);
    if (!ctx) return;
    if (detailed) {
        ctx->text_engine.set_quality_profile(2048.0f, true);
    } else {
        ctx->text_engine.set_quality_profile(1280.0f, false);
    }
}

JNIEXPORT void JNICALL
Java_com_qtensor_ocr_QTensorOcrNative_nativeDestroy(JNIEnv*, jclass, jlong handle) {
    auto* ctx = reinterpret_cast<NativeOcrContext*>(handle);
    delete ctx;
}

JNIEXPORT jstring JNICALL
Java_com_qtensor_ocr_QTensorOcrNative_nativeDetectTextBoxesJson(JNIEnv* env, jclass, jlong handle, jstring jimg) {
    auto* ctx = reinterpret_cast<NativeOcrContext*>(handle);
    if (!ctx || !jimg) return to_jstring(env, make_error_json("Invalid handle or path"));
    if (!ctx->text_engine.is_loaded()) return to_jstring(env, make_error_json("OCR-Text model not loaded"));

    const char* path = env->GetStringUTFChars(jimg, nullptr);
    std::string json;
    try {
        auto img = qtensor::ocr::img::load_image_file(path);
        auto res = ctx->text_engine.run(img, *ctx->pool);
        float iw = static_cast<float>(std::max(1, img.width));
        float ih = static_cast<float>(std::max(1, img.height));

        std::ostringstream oss;
        oss << std::fixed << std::setprecision(4);
        oss << "{\"ok\":true,\"imgW\":" << img.width << ",\"imgH\":" << img.height << ",\"boxes\":[";
        for (size_t i = 0; i < res.lines.size(); ++i) {
            const auto& line = res.lines[i];
            float minX = 1e9f, minY = 1e9f, maxX = -1e9f, maxY = -1e9f;
            for (int k = 0; k < 4; ++k) {
                minX = std::min(minX, line.box[k].x);
                minY = std::min(minY, line.box[k].y);
                maxX = std::max(maxX, line.box[k].x);
                maxY = std::max(maxY, line.box[k].y);
            }
            float x1 = std::clamp(minX / iw, 0.0f, 1.0f);
            float y1 = std::clamp(minY / ih, 0.0f, 1.0f);
            float x2 = std::clamp(maxX / iw, 0.0f, 1.0f);
            float y2 = std::clamp(maxY / ih, 0.0f, 1.0f);
            if (i > 0) oss << ",";
            oss << "{\"x1\":" << x1
                << ",\"y1\":" << y1
                << ",\"x2\":" << x2
                << ",\"y2\":" << y2
                << ",\"text\":\"" << json_escape(line.text) << "\"}";
        }
        oss << "],\"entities\":[";
        if (ctx->nlp_engine.is_loaded() && !res.full_text.empty()) {
            auto doc = ctx->nlp_engine.analyze_document(res.full_text, ctx->pool.get());
            for (size_t i = 0; i < doc.entities.size(); ++i) {
                if (i > 0) oss << ",";
                oss << "{\"label\":\"" << json_escape(doc.entities[i].label)
                    << "\",\"text\":\"" << json_escape(doc.entities[i].text) << "\"}";
            }
        }
        oss << "]}";
        json = oss.str();
    } catch (const std::exception& e) {
        LOGE("nativeDetectTextBoxesJson failed: %s", e.what());
        json = make_error_json(e.what());
    }
    env->ReleaseStringUTFChars(jimg, path);
    return to_jstring(env, json);
}

}  // extern "C"
