#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../core/hybrid_scheduler.hpp"
#include "../image/image_io.hpp"
#include "../ocr_text/qocr_graph.hpp"

namespace qtensor::ocr::hybrid {

struct LayoutDet {
    int cls_id = 0;
    float score = 0.0f;
    float x1 = 0.0f;
    float y1 = 0.0f;
    float x2 = 0.0f;
    float y2 = 0.0f;
};

namespace doc_cls {
constexpr int PARAGRAPH_TITLE = 0;
constexpr int IMAGE = 1;
constexpr int TEXT = 2;
constexpr int NUMBER = 3;
constexpr int ABSTRACT = 4;
constexpr int CONTENT = 5;
constexpr int FIGURE_TITLE = 6;
constexpr int FORMULA = 7;
constexpr int TABLE = 8;
constexpr int TABLE_TITLE = 9;
constexpr int REFERENCE = 10;
constexpr int DOC_TITLE = 11;
constexpr int FOOTNOTE = 12;
constexpr int HEADER = 13;
constexpr int ALGORITHM = 14;
constexpr int FOOTER = 15;
constexpr int SEAL = 16;
constexpr int CHART_TITLE = 17;
constexpr int CHART = 18;
constexpr int FORMULA_NUMBER = 19;
constexpr int HEADER_IMAGE = 20;
constexpr int FOOTER_IMAGE = 21;
constexpr int ASIDE_TEXT = 22;
}  // namespace doc_cls

class DocLayoutEngine {
public:
    void load(const std::string& qlayout_path) {
        std::lock_guard<std::mutex> lk(mu_);
        bundle_.load(qlayout_path);
        if (!bundle_.graphs.count("layout")) {
            throw std::runtime_error("Missing 'layout' graph in " + qlayout_path);
        }
        loaded_ = true;
    }

    void unload() {
        std::lock_guard<std::mutex> lk(mu_);
        bundle_.graphs.clear();
        loaded_ = false;
    }

    bool is_loaded() const {
        std::lock_guard<std::mutex> lk(mu_);
        return loaded_;
    }

    std::vector<text::RuntimeTensor> run_raw(const text::RuntimeTensor& inp,
                                             qtensor::PersistentThreadPool& pool) const {
        std::lock_guard<std::mutex> lk(mu_);
        if (!loaded_) throw std::runtime_error("DocLayoutEngine not loaded");
        text::QOcrExecutor exec;
        return exec.run(bundle_.graph("layout"), {inp}, pool);
    }

    std::vector<LayoutDet> detect(const img::ImageRGB& upright,
                                  qtensor::PersistentThreadPool& pool,
                                  float score_thresh = 0.30f,
                                  float nms_thresh = 0.50f,
                                  int keep_top_k = 100) const {
        if (upright.width < 16 || upright.height < 16 || upright.data.empty()) return {};

        constexpr int kSize = 640;
        img::ImageRGB resized = img::resize_bilinear(upright, kSize, kSize);
        const float mean[3] = {0.485f, 0.456f, 0.406f};
        const float std_v[3] = {0.229f, 0.224f, 0.225f};
        text::RuntimeTensor inp;
        inp.dtype = 1;
        inp.dims = {1, 3, kSize, kSize};
        inp.f32 = img::to_chw_norm(resized, /*bgr=*/false, mean, std_v);

        auto outs = run_raw(inp, pool);
        if (outs.size() < 2) return {};
        const auto& boxes_t = outs[0];   // [1, N, 4] in 640x640 pixels
        const auto& scores_t = outs[1];  // [1, C, N]
        if (boxes_t.dims.size() < 3 || scores_t.dims.size() < 3) return {};

        const int N = static_cast<int>(boxes_t.dims[1]);
        const int C = static_cast<int>(scores_t.dims[1]);
        if (N <= 0 || C <= 0) return {};

        auto iou = [](const LayoutDet& a, const LayoutDet& b) {
            const float ix1 = std::max(a.x1, b.x1);
            const float iy1 = std::max(a.y1, b.y1);
            const float ix2 = std::min(a.x2, b.x2);
            const float iy2 = std::min(a.y2, b.y2);
            const float iw = std::max(0.0f, ix2 - ix1);
            const float ih = std::max(0.0f, iy2 - iy1);
            const float inter = iw * ih;
            const float area_a = std::max(0.0f, a.x2 - a.x1) * std::max(0.0f, a.y2 - a.y1);
            const float area_b = std::max(0.0f, b.x2 - b.x1) * std::max(0.0f, b.y2 - b.y1);
            const float uni = area_a + area_b - inter;
            return (uni > 1e-9f) ? (inter / uni) : 0.0f;
        };

        std::vector<LayoutDet> all_kept;
        all_kept.reserve(128);
        std::vector<LayoutDet> cls_cands;

        const float inv_s = 1.0f / static_cast<float>(kSize);
        for (int c = 0; c < C; ++c) {
            cls_cands.clear();
            const float* sc_row = scores_t.f32.data() + static_cast<size_t>(c) * N;
            for (int n = 0; n < N; ++n) {
                const float sc = sc_row[n];
                if (sc < score_thresh) continue;
                const float* bp = boxes_t.f32.data() + static_cast<size_t>(n) * 4;
                const float x1 = std::clamp(bp[0] * inv_s, 0.0f, 1.0f);
                const float y1 = std::clamp(bp[1] * inv_s, 0.0f, 1.0f);
                const float x2 = std::clamp(bp[2] * inv_s, 0.0f, 1.0f);
                const float y2 = std::clamp(bp[3] * inv_s, 0.0f, 1.0f);
                if (x2 > x1 && y2 > y1) {
                    cls_cands.push_back({c, sc, x1, y1, x2, y2});
                }
            }
            if (cls_cands.empty()) continue;
            std::sort(cls_cands.begin(), cls_cands.end(), [](const LayoutDet& a, const LayoutDet& b) {
                return a.score > b.score;
            });
            for (size_t i = 0; i < cls_cands.size(); ++i) {
                bool suppressed = false;
                for (size_t j = 0; j < all_kept.size(); ++j) {
                    if (all_kept[j].cls_id == c && iou(cls_cands[i], all_kept[j]) >= nms_thresh) {
                        suppressed = true;
                        break;
                    }
                }
                if (!suppressed) {
                    all_kept.push_back(cls_cands[i]);
                }
            }
        }

        std::sort(all_kept.begin(), all_kept.end(), [](const LayoutDet& a, const LayoutDet& b) {
            auto prio_score = [](const LayoutDet& d) {
                float s = d.score;
                if (d.score >= 0.45f &&
                    (d.cls_id == doc_cls::TABLE || d.cls_id == doc_cls::DOC_TITLE ||
                     d.cls_id == doc_cls::PARAGRAPH_TITLE || d.cls_id == doc_cls::SEAL)) {
                    s += 0.15f;
                }
                return s;
            };
            return prio_score(a) > prio_score(b);
        });

        // Cross-class NMS & containment pruning (resolves TABLE vs TEXT and SEAL/IMAGE vs TEXT)
        std::vector<LayoutDet> resolved;
        resolved.reserve(all_kept.size());
        for (const auto& d : all_kept) {
            bool drop = false;
            const float d_area = std::max(1e-6f, (d.x2 - d.x1) * (d.y2 - d.y1));
            for (const auto& k : resolved) {
                if (k.cls_id != d.cls_id && iou(d, k) >= 0.65f) {
                    drop = true;
                    break;
                }
                if (d.cls_id == doc_cls::TEXT) {
                    const bool k_suppresses_text =
                        (k.cls_id == doc_cls::SEAL && k.score >= 0.50f) ||
                        ((k.cls_id == doc_cls::IMAGE || k.cls_id == doc_cls::CHART) && k.score >= 0.60f);
                    if (k_suppresses_text && d_area <= 0.10f) {
                        const float ix = std::max(0.0f, std::min(d.x2, k.x2) - std::max(d.x1, k.x1));
                        const float iy = std::max(0.0f, std::min(d.y2, k.y2) - std::max(d.y1, k.y1));
                        if ((ix * iy) / d_area >= 0.85f) {
                            drop = true;
                            break;
                        }
                    }
                }
            }
            if (!drop) resolved.push_back(d);
        }

        std::sort(resolved.begin(), resolved.end(), [](const LayoutDet& a, const LayoutDet& b) {
            return a.score > b.score;
        });
        if (static_cast<int>(resolved.size()) > keep_top_k) {
            resolved.resize(static_cast<size_t>(keep_top_k));
        }
        return resolved;
    }

private:
    mutable std::mutex mu_;
    text::QOcrBundle bundle_;
    bool loaded_ = false;
};

}  // namespace qtensor::ocr::hybrid
