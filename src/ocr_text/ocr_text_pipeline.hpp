#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <string>
#include <vector>

#include "../core/hybrid_scheduler.hpp"
#include "../image/image_io.hpp"
#include "ctc_thai.hpp"
#include "db_postprocess.hpp"
#include "qocr_graph.hpp"

namespace qtensor::ocr::text {

struct OcrLineResult {
    std::string text;
    float confidence = 0.0f;
    int row = 0;
    QuadBox box{};
};

struct OcrPageResult {
    std::string full_text;
    std::string markdown;
    std::vector<OcrLineResult> lines;
    double pre_ms = 0.0;
    double det_ms = 0.0;
    double rec_ms = 0.0;
    double total_ms = 0.0;
    int rotation_deg = 0;
};

class TextOcrEngine {
public:
    void load(const std::string& qocr_path) {
        bundle_.load(qocr_path);
        // Apply OpenThai 2.2 defaults + det.yml + config.json settings
        det_cfg_.limit = 1280.0f;
        det_cfg_.thresh = 0.2f;
        det_cfg_.box_thresh = 0.4f;
        det_cfg_.unclip = 1.4f;
        det_cfg_.min_size = 3;
        det_cfg_.max_candidates = 3000;
        det_cfg_.split_gap = 1.2f;
        loaded_ = true;
    }

    bool is_loaded() const { return loaded_; }

    void set_quality_profile(float det_limit, bool enable_wide_chunking) {
        det_cfg_.limit = std::clamp(det_limit, 640.0f, 2048.0f);
        enable_wide_chunking_ = enable_wide_chunking;
    }

    static img::ImageRGB preprocess_for_layout(const img::ImageRGB& src,
                                               qtensor::PersistentThreadPool& pool) {
        return normalize_aged_document_bg(src, pool, nullptr);
    }

    static QuadBox unrotate_box(const QuadBox& b, int rotation, int orig_w, int orig_h) {
        QuadBox out = b;
        if (rotation == 0) return out;
        for (int k = 0; k < 4; ++k) {
            float x = b[k].x, y = b[k].y;
            if (rotation == 90) {
                out[k] = {y, static_cast<float>(orig_h - 1) - x};
            } else if (rotation == 180) {
                out[k] = {static_cast<float>(orig_w - 1) - x, static_cast<float>(orig_h - 1) - y};
            } else if (rotation == 270) {
                out[k] = {static_cast<float>(orig_w - 1) - y, x};
            }
        }
        return out;
    }

    OcrPageResult run(const img::ImageRGB& orig_img, qtensor::PersistentThreadPool& pool) {
        if (!loaded_) throw std::runtime_error("TextOcrEngine not loaded");
        const auto t_start = std::chrono::steady_clock::now();

        OcrPageResult res;
        img::ImageRGB rec_work;
        img::ImageRGB det_work = normalize_aged_document_bg(orig_img, pool, &rec_work);
        if (rec_work.data.empty()) rec_work = det_work;
        int rotation = 0;

        const auto t_det0 = std::chrono::steady_clock::now();
        auto boxes = detect_page(det_work, pool);
        if (boxes.empty() && det_work.height <= 200 && det_work.width >= 1.5f * det_work.height) {
            boxes.push_back({
                Point2f{0.0f, 0.0f},
                Point2f{static_cast<float>(det_work.width - 1), 0.0f},
                Point2f{static_cast<float>(det_work.width - 1), static_cast<float>(det_work.height - 1)},
                Point2f{0.0f, static_cast<float>(det_work.height - 1)},
            });
        }

        // Check sideways (90 / 270)
        int sw = check_sideways(rec_work, boxes, pool);
        if (sw != 0) {
            rotation = (sw == -1) ? 90 : 270;
            det_work = img::rotate_cw(det_work, rotation);
            rec_work = img::rotate_cw(rec_work, rotation);
            boxes = detect_page(det_work, pool);
        }
        const auto t_det1 = std::chrono::steady_clock::now();
        res.det_ms = std::chrono::duration<double, std::milli>(t_det1 - t_det0).count();

        auto page = recognize_page(rec_work, det_work, boxes, pool);

        // Check upside-down (180)
        if (rotation == 0 && check_upside_down(rec_work, page.boxes, page.recs, pool)) {
            rotation = 180;
            det_work = img::rotate_cw(det_work, 180);
            rec_work = img::rotate_cw(rec_work, 180);
            boxes = detect_page(det_work, pool);
            page = recognize_page(rec_work, det_work, boxes, pool);
        }

        // Judge9 pass for ๕ vs ๙
        run_judge9(rec_work, page, pool);

        const auto t_rec1 = std::chrono::steady_clock::now();
        res.rec_ms = std::chrono::duration<double, std::milli>(t_rec1 - t_det1).count();
        res.rotation_deg = rotation;

        const float hmed = std::max(1.0f, median_line_height(page.boxes));
        struct BoxTextItem {
            std::string txt;
            float x0 = 0.0f;
            float x1 = 0.0f;
            float y0 = 0.0f;
            float y1 = 0.0f;
            float h = 0.0f;
        };
        struct RowLayout {
            std::vector<std::string> cells;
            std::string joined;
            float y0 = 0.0f;
            float y1 = 0.0f;
            float avg_h = 0.0f;
        };
        std::vector<std::string> row_texts;
        std::vector<RowLayout> row_layouts;

        for (int ri = 0; ri < static_cast<int>(page.rows.size()); ++ri) {
            std::string row_joined;
            std::vector<BoxTextItem> items;
            for (int idx : page.rows[ri]) {
                std::string txt = thai_norm::fix_scripts(thai_norm::canonical(page.recs[idx].text));
                txt = apply_decimal_comma(txt);
                const float conf = page.recs[idx].confidence;
                const float bh = db_detail::dist2(page.boxes[idx][0], page.boxes[idx][3]);
                const float hratio = bh / hmed;
                if (thai_norm::should_drop(txt, conf, hratio)) continue;

                QuadBox orig_box = unrotate_box(page.boxes[idx], rotation, orig_img.width, orig_img.height);
                res.lines.push_back({txt, conf, ri, orig_box});
                if (!row_joined.empty()) row_joined += " ";
                row_joined += txt;

                const auto& b = page.boxes[idx];
                BoxTextItem bt;
                bt.txt = std::move(txt);
                bt.x0 = std::min({b[0].x, b[1].x, b[2].x, b[3].x});
                bt.x1 = std::max({b[0].x, b[1].x, b[2].x, b[3].x});
                bt.y0 = std::min({b[0].y, b[1].y, b[2].y, b[3].y});
                bt.y1 = std::max({b[0].y, b[1].y, b[2].y, b[3].y});
                bt.h = std::max(1.0f, bh);
                items.push_back(std::move(bt));
            }
            if (!row_joined.empty()) {
                row_texts.push_back(std::move(row_joined));

                std::sort(items.begin(), items.end(), [](const BoxTextItem& a, const BoxTextItem& b) {
                    return a.x0 < b.x0;
                });
                RowLayout rl;
                rl.y0 = items[0].y0;
                rl.y1 = items[0].y1;
                float h_sum = 0.0f;
                std::string cur_cell = items[0].txt;
                float prev_x1 = items[0].x1;
                h_sum += items[0].h;
                rl.joined = items[0].txt;
                for (size_t k = 1; k < items.size(); ++k) {
                    rl.y0 = std::min(rl.y0, items[k].y0);
                    rl.y1 = std::max(rl.y1, items[k].y1);
                    h_sum += items[k].h;
                    rl.joined += " ";
                    rl.joined += items[k].txt;
                    if (items[k].x0 - prev_x1 >= 2.0f * hmed) {
                        rl.cells.push_back(std::move(cur_cell));
                        cur_cell = items[k].txt;
                    } else {
                        cur_cell += " ";
                        cur_cell += items[k].txt;
                    }
                    prev_x1 = std::max(prev_x1, items[k].x1);
                }
                rl.cells.push_back(std::move(cur_cell));
                rl.avg_h = h_sum / static_cast<float>(items.size());
                row_layouts.push_back(std::move(rl));
            }
        }

        for (size_t i = 0; i < row_texts.size(); ++i) {
            if (i > 0) res.full_text += "\n";
            res.full_text += row_texts[i];
        }

        // Build structured Markdown (headings, paragraph gaps, pipe tables) from row geometry
        std::string md;
        float prev_y1 = -1e9f;
        size_t ri = 0;
        while (ri < row_layouts.size()) {
            const size_t n_cols = row_layouts[ri].cells.size();
            if (n_cols >= 2 && n_cols <= 8) {
                size_t rj = ri + 1;
                while (rj < row_layouts.size() && row_layouts[rj].cells.size() == n_cols) {
                    ++rj;
                }
                if (rj - ri >= 2) {
                    if (!md.empty()) md += "\n\n";
                    for (size_t rr = ri; rr < rj; ++rr) {
                        md += "|";
                        for (size_t c = 0; c < n_cols; ++c) {
                            std::string cell = row_layouts[rr].cells[c];
                            for (char& ch : cell) {
                                if (ch == '|') ch = '/';
                            }
                            md += " " + cell + " |";
                        }
                        md += "\n";
                        if (rr == ri) {
                            md += "|";
                            for (size_t c = 0; c < n_cols; ++c) md += " --- |";
                            md += "\n";
                        }
                    }
                    prev_y1 = row_layouts[rj - 1].y1;
                    ri = rj;
                    continue;
                }
            }

            const auto& rl = row_layouts[ri];
            const bool big_gap = (prev_y1 > -1e8f) && ((rl.y0 - prev_y1) > 0.72f * hmed);
            if (!md.empty()) {
                if (md.back() == '\n') {
                    md += "\n";
                } else {
                    md += big_gap ? "\n\n" : "\n";
                }
            }
            if (rl.avg_h >= 1.45f * hmed && rl.joined.size() <= 240) {
                md += "# " + rl.joined;
            } else if (rl.avg_h >= 1.28f * hmed && rl.joined.size() <= 240) {
                md += "## " + rl.joined;
            } else {
                md += rl.joined;
            }
            prev_y1 = rl.y1;
            ++ri;
        }
        res.markdown = std::move(md);

        const auto t_end = std::chrono::steady_clock::now();
        res.total_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
        return res;
    }

    OcrPageResult run_crop(const img::ImageRGB& upright_crop,
                           qtensor::PersistentThreadPool& pool,
                           int det_limit_override = 1024) {
        if (!loaded_) throw std::runtime_error("TextOcrEngine not loaded");
        const auto t_start = std::chrono::steady_clock::now();
        OcrPageResult res;
        if (upright_crop.width < 16 || upright_crop.height < 16 || upright_crop.data.empty()) {
            return res;
        }

        img::ImageRGB rec_work;
        img::ImageRGB det_work = normalize_aged_document_bg(upright_crop, pool, &rec_work);
        if (rec_work.data.empty()) rec_work = det_work;

        const auto t_det0 = std::chrono::steady_clock::now();
        auto boxes = detect_page(det_work, pool, static_cast<float>(std::clamp(det_limit_override, 640, 2048)));
        const auto t_det1 = std::chrono::steady_clock::now();
        res.det_ms = std::chrono::duration<double, std::milli>(t_det1 - t_det0).count();
        if (boxes.empty()) {
            res.total_ms = res.det_ms;
            return res;
        }

        auto page = recognize_page(rec_work, det_work, boxes, pool);
        run_judge9(rec_work, page, pool);
        const auto t_rec1 = std::chrono::steady_clock::now();
        res.rec_ms = std::chrono::duration<double, std::milli>(t_rec1 - t_det1).count();

        const float hmed = std::max(1.0f, median_line_height(page.boxes));
        for (int ri = 0; ri < static_cast<int>(page.rows.size()); ++ri) {
            std::string row_joined;
            for (int idx : page.rows[ri]) {
                std::string txt = thai_norm::fix_scripts(thai_norm::canonical(page.recs[idx].text));
                txt = apply_decimal_comma(txt);
                const float conf = page.recs[idx].confidence;
                const float bh = db_detail::dist2(page.boxes[idx][0], page.boxes[idx][3]);
                const float hratio = bh / hmed;
                if (thai_norm::should_drop(txt, conf, hratio)) continue;
                res.lines.push_back({txt, conf, ri, page.boxes[idx]});
                if (!row_joined.empty()) row_joined += " ";
                row_joined += txt;
            }
            if (!row_joined.empty()) {
                if (!res.full_text.empty()) res.full_text += "\n";
                res.full_text += row_joined;
            }
        }
        res.total_ms = std::chrono::duration<double, std::milli>(t_rec1 - t_start).count();
        return res;
    }

private:
    struct PageData {
        std::vector<QuadBox> boxes;
        std::vector<RecOutput> recs;
        std::vector<std::vector<int>> rows;
        float angle_deg = 0.0f;
    };

    QOcrBundle bundle_;
    QOcrExecutor exec_;
    DetConfig det_cfg_;
    bool enable_wide_chunking_ = true;
    bool loaded_ = false;

    static img::ImageRGB pad_white(const img::ImageRGB& src, int pad) {
        img::ImageRGB out;
        out.width = src.width + 2 * pad;
        out.height = src.height + 2 * pad;
        out.data.assign(static_cast<size_t>(out.width) * out.height * 3, 255);
        for (int y = 0; y < src.height; ++y) {
            std::memcpy(
                out.data.data() + (static_cast<size_t>(y + pad) * out.width + pad) * 3,
                src.data.data() + static_cast<size_t>(y) * src.width * 3,
                static_cast<size_t>(src.width) * 3);
        }
        return out;
    }

    std::vector<QuadBox> detect_page(const img::ImageRGB& img, qtensor::PersistentThreadPool& pool,
                                     float limit_override = 0.0f) {
        const int H0 = img.height, W0 = img.width;
        const int pad = std::max(8, static_cast<int>(0.05f * std::min(H0, W0)));
        img::ImageRGB padded = pad_white(img, pad);
        const int h = padded.height, w = padded.width;
        const float eff_limit = (limit_override > 0.0f) ? limit_override : det_cfg_.limit;
        const float s = std::min(eff_limit / static_cast<float>(std::max(h, w)), 4.0f);
        const int rh = std::max(32, static_cast<int>(std::lround(h * s / 32.0f)) * 32);
        const int rw = std::max(32, static_cast<int>(std::lround(w * s / 32.0f)) * 32);

        img::ImageRGB resized = img::resize_bilinear(padded, rw, rh);
        const float mean[3] = {0.485f, 0.456f, 0.406f};
        const float std_v[3] = {0.229f, 0.224f, 0.225f};
        RuntimeTensor inp;
        inp.dtype = 1;
        inp.dims = {1, 3, rh, rw};
        // Note: det.yml specifies BGR input; DET_MEAN/STD in line_engine are [0.485,0.456,0.406] applied to BGR channels
        inp.f32 = img::to_chw_norm(resized, /*bgr=*/true, mean, std_v);

        auto outs = exec_.run(bundle_.graph("det"), {inp}, pool);
        const auto& prob = outs[0];
        const int prob_h = static_cast<int>(prob.dims[2]);
        const int prob_w = static_cast<int>(prob.dims[3]);
        return db_extract_boxes(prob.f32.data(), prob_w, prob_h, w, h, W0, H0, pad, det_cfg_);
    }

    std::vector<RecOutput> recognize_crops(const std::vector<img::ImageRGB>& crops,
                                           const std::string& graph_name,
                                           qtensor::PersistentThreadPool& pool) {
        if (crops.empty()) return {};
        const int H = 48;
        const int max_w = 3200;
        const int bs = 16;

        // Flatten each crop at recognizer height H=48 in parallel
        std::vector<std::vector<uint8_t>> flat_crops(crops.size());
        std::vector<int> flat_w(crops.size());
        std::vector<float> ratios(crops.size());
        auto prep_crop = [&](int c0, int c1) {
            for (int i = c0; i < c1; ++i) {
                const float r = static_cast<float>(crops[i].width) / static_cast<float>(std::max(1, crops[i].height));
                ratios[i] = r;
                const int rw = std::min(max_w, std::max(1, static_cast<int>(std::ceil(H * r))));
                flat_w[i] = rw;
                img::ImageRGB resz = img::resize_bilinear(crops[i], rw, H);
                flat_crops[i] = flatten_gray(resz, /*is_bgr=*/false);
            }
        };
        if (crops.size() >= 8 && pool.size() > 1) {
            pool.parallel_for(0, static_cast<int>(crops.size()), prep_crop);
        } else {
            prep_crop(0, static_cast<int>(crops.size()));
        }

        std::vector<int> order(crops.size());
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int b) { return ratios[a] < ratios[b]; });
        std::vector<int> crop_w(crops.size());
        for (size_t b = 0; b < order.size(); b += bs) {
            const size_t bend = std::min(order.size(), b + bs);
            float max_r = 0.0f;
            for (size_t k = b; k < bend; ++k) max_r = std::max(max_r, ratios[order[k]]);
            const int W = std::min(max_w, std::max(16, static_cast<int>(std::ceil(H * max_r))));
            for (size_t k = b; k < bend; ++k) crop_w[order[k]] = W;
        }
        std::vector<RecOutput> out(crops.size());
        const auto& g = bundle_.graph(graph_name);

        auto run_one_crop = [&](QOcrExecutor* local_exec, qtensor::PersistentThreadPool* p_opt,
                                RuntimeTensor& single, int idx) {
            const int fw = flat_w[idx];
            const int W = crop_w[idx];
            const int rw = std::min(W, fw);
            const size_t plane = static_cast<size_t>(H) * W;
            single.dtype = 1;
            single.dims = {1, 3, H, W};
            if (W > rw) {
                single.f32.assign(static_cast<size_t>(3) * plane, 0.0f);
            } else {
                single.f32.resize(static_cast<size_t>(3) * plane);
            }
            const uint8_t* fg = flat_crops[idx].data();
            float* dst0 = single.f32.data();
            float* dst1 = dst0 + plane;
            float* dst2 = dst1 + plane;
            for (int y = 0; y < H; ++y) {
                const uint8_t* fg_row = fg + static_cast<size_t>(y) * fw;
                const size_t row_off = static_cast<size_t>(y) * W;
                for (int x = 0; x < rw; ++x) {
                    const float v = (static_cast<float>(fg_row[x]) / 255.0f - 0.5f) / 0.5f;
                    const size_t off = row_off + x;
                    dst0[off] = v;
                    dst1[off] = v;
                    dst2[off] = v;
                }
            }

            auto outs = p_opt ? local_exec->run(g, {single}, *p_opt) : local_exec->run_serial(g, {single});
            const auto& probs = outs[0];  // [1, T, V]
            const int T = static_cast<int>(probs.dims[1]);
            const int V = static_cast<int>(probs.dims[2]);
            const float stride = static_cast<float>(W) / static_cast<float>(std::max(1, T));
            out[idx] = ctc_decode_detail(probs.f32.data(), T, V, bundle_.dict_chars, stride, fw);
        };

        if (pool.size() > 1 && crops.size() >= 2) {
            // Longest-processing-time-first work-stealing across threads: eliminates padding waste and per-layer barriers
            std::sort(order.begin(), order.end(), [&](int a, int b) { return crop_w[a] > crop_w[b]; });
            std::atomic<size_t> next_idx{0};
            const int n_workers = std::min(pool.size(), static_cast<int>(crops.size()));
            pool.parallel_for(0, n_workers, [&](int, int) {
                QOcrExecutor worker_exec;
                RuntimeTensor single;
                while (true) {
                    const size_t k = next_idx.fetch_add(1, std::memory_order_relaxed);
                    if (k >= order.size()) break;
                    run_one_crop(&worker_exec, nullptr, single, order[k]);
                }
            });
        } else {
            RuntimeTensor single;
            for (int idx : order) {
                run_one_crop(&exec_, &pool, single, idx);
            }
        }
        return out;
    }

    std::vector<RecOutput> read_boxes(const img::ImageRGB& img, const std::vector<QuadBox>& boxes,
                                      qtensor::PersistentThreadPool& pool) {
        std::vector<img::ImageRGB> raw(boxes.size());
        auto do_crop = [&](int b0, int b1) {
            const float max_x = static_cast<float>(std::max(0, img.width - 1));
            const float max_y = static_cast<float>(std::max(0, img.height - 1));
            for (int i = b0; i < b1; ++i) {
                QuadBox qb = boxes[i];
                const float bw = db_detail::dist2(qb[0], qb[1]);
                const float bh = db_detail::dist2(qb[0], qb[3]);
                if (bw > 1.5f * bh && bh > 2.0f) {
                    const float pad_y = std::clamp(0.10f * bh, 1.0f, 6.0f);
                    float dx = qb[3].x - qb[0].x;
                    float dy = qb[3].y - qb[0].y;
                    const float len = std::max(1.0f, std::hypot(dx, dy));
                    dx = (dx / len) * pad_y;
                    dy = (dy / len) * pad_y;
                    qb[0].x = std::clamp(qb[0].x - dx, 0.0f, max_x);
                    qb[0].y = std::clamp(qb[0].y - dy, 0.0f, max_y);
                    qb[1].x = std::clamp(qb[1].x - dx, 0.0f, max_x);
                    qb[1].y = std::clamp(qb[1].y - dy, 0.0f, max_y);
                    qb[2].x = std::clamp(qb[2].x + dx, 0.0f, max_x);
                    qb[2].y = std::clamp(qb[2].y + dy, 0.0f, max_y);
                    qb[3].x = std::clamp(qb[3].x + dx, 0.0f, max_x);
                    qb[3].y = std::clamp(qb[3].y + dy, 0.0f, max_y);
                }
                raw[i] = crop_quad(img, qb);
            }
        };
        if (boxes.size() >= 8 && pool.size() > 1) {
            pool.parallel_for(0, static_cast<int>(boxes.size()), do_crop);
        } else {
            do_crop(0, static_cast<int>(boxes.size()));
        }
        std::vector<int> tall;
        for (size_t i = 0; i < raw.size(); ++i) {
            if (raw[i].height >= 1.5f * raw[i].width) {
                tall.push_back(static_cast<int>(i));
            }
        }
        std::vector<img::ImageRGB> all_crops = raw;
        for (int n : tall) all_crops.push_back(img::rotate_cw(raw[n], 270));  // rot90 k=1 CCW
        for (int n : tall) all_crops.push_back(img::rotate_cw(raw[n], 90));   // rot90 k=-1 CW

        auto res = recognize_crops(all_crops, "rec", pool);
        std::vector<RecOutput> out(res.begin(), res.begin() + raw.size());
        std::vector<bool> turned(raw.size(), false);
        for (size_t j = 0; j < tall.size(); ++j) {
            const int n = tall[j];
            const auto& alt1 = res[raw.size() + j];
            const auto& alt2 = res[raw.size() + tall.size() + j];
            if (alt1.confidence > out[n].confidence) {
                out[n] = alt1;
                out[n].chars.clear();
                turned[n] = true;
            }
            if (alt2.confidence > out[n].confidence) {
                out[n] = alt2;
                out[n].chars.clear();
                turned[n] = true;
            }
        }

        // Recognition-time wide-line sub-crop chunking in an isolated batch (keeps raw batching
        // bit-for-bit identical while giving w/h >= 18 lines crisp prefix recognition).
        if (enable_wide_chunking_) {
            struct WideChunkGroup {
                size_t box_idx;
                size_t crop_start;
                size_t crop_cnt;
            };
            std::vector<WideChunkGroup> wide_groups;
            std::vector<img::ImageRGB> chunk_crops;
            for (size_t i = 0; i < raw.size(); ++i) {
                const int rw = raw[i].width;
                const int rh = raw[i].height;
                if (rh < 8 || rw < 18 * rh || raw[i].data.empty()) continue;

                auto flat = flatten_gray(raw[i], false);
                std::vector<uint8_t> ink(static_cast<size_t>(rw), 0);
                for (int x = 0; x < rw; ++x) {
                    for (int y = 0; y < rh; ++y) {
                        if (flat[static_cast<size_t>(y) * rw + x] < 150) {
                            ink[x] = 1;
                            break;
                        }
                    }
                }
                struct GapSpan { int g0; int g1; };
                std::vector<GapSpan> gaps;
                int gx = 0;
                while (gx < rw) {
                    if (ink[gx]) { ++gx; continue; }
                    int g0 = gx;
                    while (gx < rw && !ink[gx]) ++gx;
                    if (g0 > 0 && gx < rw) gaps.push_back({g0, gx});
                }

                const int pad = std::max(2, static_cast<int>(std::lround(0.15f * rh)));
                int pfx_idx = -1, pfx_w = -1;
                for (size_t gi = 0; gi < gaps.size(); ++gi) {
                    const int gw = gaps[gi].g1 - gaps[gi].g0;
                    const float mid = 0.5f * (gaps[gi].g0 + gaps[gi].g1);
                    if (gw >= 0.52f * rh && mid >= 2.2f * rh && mid <= 0.35f * rw && gw > pfx_w) {
                        pfx_w = gw;
                        pfx_idx = static_cast<int>(gi);
                    }
                }
                // If prefix split landed right before a short token (e.g. standalone digit ๑..๙), advance past it
                if (pfx_idx >= 0 && static_cast<size_t>(pfx_idx + 1) < gaps.size()) {
                    const auto& g0 = gaps[static_cast<size_t>(pfx_idx)];
                    const auto& g1 = gaps[static_cast<size_t>(pfx_idx + 1)];
                    const int tok_w = g1.g0 - g0.g1;
                    const int nxt_gw = g1.g1 - g1.g0;
                    const float nxt_mid = 0.5f * (g1.g0 + g1.g1);
                    if (tok_w > 0 && tok_w < 1.8f * rh && nxt_gw >= 0.42f * rh && nxt_mid <= 0.40f * rw) {
                        pfx_idx += 1;
                    }
                }
                const int pfx_mid = (pfx_idx >= 0)
                        ? static_cast<int>(std::lround(0.5f * (gaps[pfx_idx].g0 + gaps[pfx_idx].g1)))
                        : -1;

                std::vector<std::pair<int, int>> initial_ranges;
                if (pfx_mid > 0) {
                    initial_ranges.emplace_back(0, std::min(rw, pfx_mid + pad));
                    initial_ranges.emplace_back(std::max(0, pfx_mid - pad), rw);
                } else {
                    initial_ranges.emplace_back(0, rw);
                }

                std::vector<std::pair<int, int>> sub_ranges;
                for (const auto& r0 : initial_ranges) {
                    const int rlen = r0.second - r0.first;
                    if (rlen >= 18 * rh) {
                        int cap_mid = -1, cap_w = -1;
                        const float lo_x = r0.first + 0.35f * rlen;
                        const float hi_x = r0.first + 0.65f * rlen;
                        for (const auto& g : gaps) {
                            const int gw = g.g1 - g.g0;
                            const float mid = 0.5f * (g.g0 + g.g1);
                            if (gw >= 0.22f * rh && mid >= lo_x && mid <= hi_x && gw > cap_w) {
                                cap_w = gw;
                                cap_mid = static_cast<int>(std::lround(mid));
                            }
                        }
                        if (cap_mid > r0.first && cap_mid < r0.second) {
                            sub_ranges.emplace_back(r0.first, std::min(r0.second, cap_mid + pad));
                            sub_ranges.emplace_back(std::max(r0.first, cap_mid - pad), r0.second);
                            continue;
                        }
                    }
                    sub_ranges.push_back(r0);
                }

                if (sub_ranges.size() > 1) {
                    const size_t cstart = chunk_crops.size();
                    for (const auto& sr : sub_ranges) {
                        const int sw = std::max(1, sr.second - sr.first);
                        img::ImageRGB sub;
                        sub.width = sw;
                        sub.height = rh;
                        sub.data.resize(static_cast<size_t>(sw) * rh * 3);
                        for (int y = 0; y < rh; ++y) {
                            std::memcpy(
                                sub.data.data() + static_cast<size_t>(y) * sw * 3,
                                raw[i].data.data() + (static_cast<size_t>(y) * rw + sr.first) * 3,
                                static_cast<size_t>(sw) * 3);
                        }
                        chunk_crops.push_back(std::move(sub));
                    }
                    wide_groups.push_back({i, cstart, sub_ranges.size()});
                }
            }

            if (!chunk_crops.empty()) {
                auto wres = recognize_crops(chunk_crops, "rec", pool);
                auto count_nonspace = [](const std::string& s) {
                    size_t cnt = 0;
                    for (char ch : s) if (ch != ' ') ++cnt;
                    return cnt;
                };
                for (const auto& wg : wide_groups) {
                    std::string joined;
                    float min_sub_conf = 1.0f;
                    double weighted_sum = 0.0;
                    size_t total_chars = 0;
                    for (size_t k = 0; k < wg.crop_cnt; ++k) {
                        const auto& rsub = wres[wg.crop_start + k];
                        min_sub_conf = std::min(min_sub_conf, rsub.confidence);
                        std::string t = rsub.text;
                        while (!t.empty() && t.front() == ' ') t.erase(t.begin());
                        while (!t.empty() && t.back() == ' ') t.pop_back();
                        const size_t nc = count_nonspace(t);
                        weighted_sum += static_cast<double>(rsub.confidence) * static_cast<double>(nc);
                        total_chars += nc;
                        if (!t.empty()) {
                            if (!joined.empty()) joined.push_back(' ');
                            joined += t;
                        }
                    }
                    const float avg_sub_conf = (total_chars > 0) ? static_cast<float>(weighted_sum / total_chars) : 0.0f;
                    const size_t n_whole = count_nonspace(out[wg.box_idx].text);
                    const size_t n_joined = count_nonspace(joined);
                    if (!joined.empty() && min_sub_conf >= 0.78f &&
                        (n_joined >= n_whole || (n_joined * 100 >= n_whole * 92 && avg_sub_conf > out[wg.box_idx].confidence))) {
                        out[wg.box_idx].text = std::move(joined);
                        out[wg.box_idx].confidence = avg_sub_conf;
                        out[wg.box_idx].chars.clear();
                    }
                }
            }
        }

        // rec2 fallback for loopless Thai fonts
        if (bundle_.graphs.count("rec2")) {
            std::vector<int> sus;
            std::vector<img::ImageRGB> sus_crops;
            for (size_t n = 0; n < out.size(); ++n) {
                if (!turned[n] && thai_norm::count_mixed_latin_in_thai(out[n].text) >= 1) {
                    sus.push_back(static_cast<int>(n));
                    sus_crops.push_back(raw[n]);
                }
            }
            if (!sus.empty()) {
                auto alts = recognize_crops(sus_crops, "rec2", pool);
                for (size_t k = 0; k < sus.size(); ++k) {
                    const int n = sus[k];
                    if (thai_norm::count_mixed_latin_in_thai(alts[k].text) <
                        thai_norm::count_mixed_latin_in_thai(out[n].text)) {
                        out[n] = std::move(alts[k]);
                    }
                }
            }
        }
        return out;
    }

    PageData recognize_page(const img::ImageRGB& rec_img,
                            const img::ImageRGB& split_img,
                            const std::vector<QuadBox>& boxes,
                            qtensor::PersistentThreadPool& pool) {
        std::vector<std::vector<QuadBox>> groups(boxes.size());
        std::vector<bool> changed(boxes.size(), false);
        std::vector<QuadBox> pieces;
        std::vector<QuadBox> whole;
        for (size_t i = 0; i < boxes.size(); ++i) {
            groups[i] = split_one_box(split_img, boxes[i], det_cfg_.split_gap);
            if (groups[i].size() > 1 ||
                std::memcmp(&groups[i][0], &boxes[i], sizeof(QuadBox)) != 0) {
                changed[i] = true;
                whole.push_back(boxes[i]);
            }
            for (const auto& p : groups[i]) pieces.push_back(p);
        }

        std::vector<QuadBox> combined = pieces;
        combined.insert(combined.end(), whole.begin(), whole.end());
        auto res = read_boxes(rec_img, combined, pool);

        PageData pd;
        size_t k = 0, e = pieces.size();
        for (size_t i = 0; i < boxes.size(); ++i) {
            const size_t glen = groups[i].size();
            if (changed[i]) {
                const auto& alt = res[e++];
                float min_conf = 1.0f;
                size_t n_pieces_chars = 0;
                for (size_t j = 0; j < glen; ++j) {
                    min_conf = std::min(min_conf, res[k + j].confidence);
                    for (char c : res[k + j].text) if (c != ' ') ++n_pieces_chars;
                }
                size_t alt_chars = 0;
                for (char c : alt.text) if (c != ' ') ++alt_chars;
                if (min_conf < 0.8f || n_pieces_chars < static_cast<size_t>(0.9 * alt_chars)) {
                    pd.boxes.push_back(boxes[i]);
                    pd.recs.push_back(alt);
                    k += glen;
                    continue;
                }
            }
            for (size_t j = 0; j < glen; ++j) {
                pd.boxes.push_back(groups[i][j]);
                pd.recs.push_back(std::move(res[k + j]));
            }
            k += glen;
        }
        pd.angle_deg = page_skew_deg(pd.boxes);
        pd.rows = compute_reading_order(pd.boxes, pd.angle_deg);
        return pd;
    }

    int check_sideways(const img::ImageRGB& img, const std::vector<QuadBox>& boxes,
                       qtensor::PersistentThreadPool& pool) {
        std::vector<QuadBox> vert;
        int horiz = 0;
        for (const auto& b : boxes) {
            float w = db_detail::dist2(b[0], b[1]);
            float h = db_detail::dist2(b[0], b[3]);
            if (h >= 2.0f * std::max(w, 1.0f)) vert.push_back(b);
            else if (w >= 2.0f * std::max(h, 1.0f)) ++horiz;
        }
        if (vert.size() < 3 || static_cast<int>(vert.size()) <= horiz) return 0;
        std::sort(vert.begin(), vert.end(), [](const QuadBox& a, const QuadBox& b) {
            return db_detail::dist2(a[0], a[3]) > db_detail::dist2(b[0], b[3]);
        });
        if (vert.size() > 8) vert.resize(8);

        std::vector<img::ImageRGB> crops;
        crops.reserve(vert.size() * 2);
        for (const auto& b : vert) crops.push_back(img::rotate_cw(crop_quad(img, b), 270));
        for (const auto& b : vert) crops.push_back(img::rotate_cw(crop_quad(img, b), 90));
        auto res = recognize_crops(crops, "rec", pool);
        double ccw = 0.0, cw = 0.0;
        for (size_t i = 0; i < vert.size(); ++i) ccw += res[i].confidence;
        for (size_t i = vert.size(); i < res.size(); ++i) cw += res[i].confidence;
        return (ccw > cw) ? 1 : -1;
    }

    bool check_upside_down(const img::ImageRGB& img, const std::vector<QuadBox>& boxes,
                           const std::vector<RecOutput>& recs, qtensor::PersistentThreadPool& pool) {
        std::vector<float> confs;
        std::vector<int> horiz_idx;
        for (int i = 0; i < static_cast<int>(recs.size()); ++i) {
            if (utf8::decode(recs[i].text).size() >= 2) confs.push_back(recs[i].confidence);
            float w = db_detail::dist2(boxes[i][0], boxes[i][1]);
            float h = db_detail::dist2(boxes[i][0], boxes[i][3]);
            if (w >= 2.0f * std::max(h, 1.0f)) horiz_idx.push_back(i);
        }
        if (confs.size() < 3 || median_vec(confs) >= 0.8f || horiz_idx.size() < 3) return false;

        std::sort(horiz_idx.begin(), horiz_idx.end(), [&](int a, int b) {
            return db_detail::dist2(boxes[a][0], boxes[a][1]) > db_detail::dist2(boxes[b][0], boxes[b][1]);
        });
        if (horiz_idx.size() > 8) horiz_idx.resize(8);

        double up = 0.0;
        std::vector<img::ImageRGB> flipped;
        for (int i : horiz_idx) {
            up += recs[i].confidence;
            flipped.push_back(img::rotate_cw(crop_quad(img, boxes[i]), 180));
        }
        up /= horiz_idx.size();
        auto res = recognize_crops(flipped, "rec", pool);
        double down = 0.0;
        for (const auto& r : res) down += r.confidence;
        down /= res.size();
        return down > up + 0.15;
    }

    void run_judge9(const img::ImageRGB& img, PageData& page, qtensor::PersistentThreadPool& pool) {
        if (!bundle_.graphs.count("judge9")) return;
        const std::string thai5 = "\xE0\xB9\x95";  // ๕
        const std::string thai9 = "\xE0\xB9\x99";  // ๙

        struct WinRef { int line_idx; size_t char_idx; };
        std::vector<WinRef> refs;
        std::vector<float> win_buf;

        for (int i = 0; i < static_cast<int>(page.recs.size()); ++i) {
            const auto& r = page.recs[i];
            if (r.text.find(thai5) == std::string::npos || r.chars.empty()) continue;
            img::ImageRGB line = crop_quad(img, page.boxes[i]);
            if (line.height >= 1.5f * line.width) continue;

            // Grayscale
            std::vector<uint8_t> g(static_cast<size_t>(line.width) * line.height);
            for (int p = 0; p < line.width * line.height; ++p) {
                g[p] = static_cast<uint8_t>(std::clamp(std::lround(
                    0.299f * line.data[p * 3] + 0.587f * line.data[p * 3 + 1] + 0.114f * line.data[p * 3 + 2]), 0L, 255L));
            }

            for (size_t k = 0; k < r.chars.size(); ++k) {
                if (r.chars[k].ch != thai5) continue;
                const float cx = 0.5f * (r.chars[k].x0 + r.chars[k].x1) * line.width;
                const float half = static_cast<float>(line.height);
                const int a = static_cast<int>(std::lround(cx - half));
                const int b = static_cast<int>(std::lround(cx + half));
                const int cw = std::max(1, b - a);
                // Replicate-border slice [0..line.height) x [a..b) -> resize to (96, 48) -> crop [:, 8:88]
                img::ImageRGB win_rgb;
                win_rgb.width = cw;
                win_rgb.height = line.height;
                win_rgb.data.resize(static_cast<size_t>(cw) * line.height * 3);
                for (int y = 0; y < line.height; ++y) {
                    for (int x = 0; x < cw; ++x) {
                        const int sx = std::clamp(a + x, 0, line.width - 1);
                        const uint8_t gv = g[static_cast<size_t>(y) * line.width + sx];
                        const size_t di = (static_cast<size_t>(y) * cw + x) * 3;
                        win_rgb.data[di] = win_rgb.data[di + 1] = win_rgb.data[di + 2] = gv;
                    }
                }
                img::ImageRGB win96 = img::resize_bilinear(win_rgb, 96, 48);
                for (int y = 0; y < 48; ++y) {
                    for (int x = 8; x < 88; ++x) {
                        const uint8_t gv = win96.data[(static_cast<size_t>(y) * 96 + x) * 3];
                        win_buf.push_back(static_cast<float>(gv) / 127.5f - 1.0f);
                    }
                }
                refs.push_back({i, k});
            }
        }

        if (refs.empty()) return;
        const auto& jg = bundle_.graph("judge9");
        for (size_t b = 0; b < refs.size(); b += 64) {
            const int B = static_cast<int>(std::min<size_t>(64, refs.size() - b));
            RuntimeTensor inp;
            inp.dtype = 1;
            inp.dims = {B, 1, 48, 80};
            inp.f32.assign(win_buf.begin() + static_cast<ptrdiff_t>(b) * 48 * 80,
                           win_buf.begin() + static_cast<ptrdiff_t>(b + B) * 48 * 80);
            auto outs = exec_.run(jg, {inp}, pool);
            for (int n = 0; n < B; ++n) {
                if (outs[0].f32[n] >= 0.95f) {
                    auto& rec = page.recs[refs[b + n].line_idx];
                    rec.chars[refs[b + n].char_idx].ch = thai9;
                    rec.text.clear();
                    for (const auto& c : rec.chars) rec.text += c.ch;
                }
            }
        }
    }

    static img::ImageRGB normalize_aged_document_bg(const img::ImageRGB& src,
                                                    qtensor::PersistentThreadPool& pool,
                                                    img::ImageRGB* out_rec_work = nullptr) {
        if (out_rec_work) *out_rec_work = img::ImageRGB{};
        const int w = src.width;
        const int h = src.height;
        if (w < 64 || h < 64 || src.data.empty()) return src;

        // 1) Sparse global check to detect whether background is yellowed/aged/low-contrast or shadowed
        const int sx_step = std::max(1, w / 48);
        const int sy_step = std::max(1, h / 48);
        std::vector<int> lumas;
        std::vector<int> warmths;
        lumas.reserve(2500);
        warmths.reserve(2500);
        for (int y = sy_step / 2; y < h; y += sy_step) {
            const uint8_t* row = src.data.data() + static_cast<size_t>(y) * w * 3;
            for (int x = sx_step / 2; x < w; x += sx_step) {
                const int r = row[x * 3 + 0];
                const int g = row[x * 3 + 1];
                const int b = row[x * 3 + 2];
                lumas.push_back((299 * r + 587 * g + 114 * b) / 1000);
                warmths.push_back(r - b);
            }
        }
        if (lumas.empty()) return src;
        const size_t q25 = lumas.size() / 4;
        const size_t q75 = (lumas.size() * 3) / 4;
        std::nth_element(lumas.begin(), lumas.begin() + q75, lumas.end());
        const int bg_luma = lumas[q75];
        std::nth_element(lumas.begin(), lumas.begin() + q25, lumas.begin() + q75);
        const int q25_luma = lumas[q25];
        std::nth_element(warmths.begin(), warmths.begin() + q75, warmths.end());
        const int bg_warmth = warmths[q75];

        // Activate Retinex background normalization for det on aged paper, dim/indoor photos, or shadowed photos;
        // rec uses stretched image on aged paper, shadow-blended image ONLY when a real shadow exists, and raw RGB otherwise.
        const bool is_aged = (bg_warmth >= 20);
        const bool has_shadow = (bg_luma >= 115 && bg_luma <= 238 && (bg_luma - q25_luma) >= 36);
        if (bg_luma < 95 || (!has_shadow && (bg_luma > 228 || (bg_luma > 218 && bg_warmth < 22)))) {
            return src;
        }

        // 2) Coarse local 88th-percentile illumination field (ignores dark ink strokes)
        const int block = std::max(16, std::min(w, h) / 48);
        const int gw = std::max(1, (w + block - 1) / block);
        const int gh = std::max(1, (h + block - 1) / block);
        std::vector<float> grid(static_cast<size_t>(gw) * gh, static_cast<float>(bg_luma));
        std::vector<uint8_t> local_samples;
        local_samples.reserve(400);
        for (int gy = 0; gy < gh; ++gy) {
            const int y0 = gy * block;
            const int y1 = std::min(h, y0 + block);
            for (int gx = 0; gx < gw; ++gx) {
                const int x0 = gx * block;
                const int x1 = std::min(w, x0 + block);
                local_samples.clear();
                for (int y = y0; y < y1; y += 2) {
                    const uint8_t* row = src.data.data() + static_cast<size_t>(y) * w * 3;
                    for (int x = x0; x < x1; x += 2) {
                        const int r = row[x * 3 + 0];
                        const int g = row[x * 3 + 1];
                        const int b = row[x * 3 + 2];
                        local_samples.push_back(static_cast<uint8_t>((299 * r + 587 * g + 114 * b) / 1000));
                    }
                }
                if (!local_samples.empty()) {
                    const size_t idx90 = std::min(local_samples.size() - 1, (local_samples.size() * 90) / 100);
                    std::nth_element(local_samples.begin(), local_samples.begin() + idx90, local_samples.end());
                    grid[static_cast<size_t>(gy) * gw + gx] = static_cast<float>(local_samples[idx90]);
                }
            }
        }

        // 2 passes of range-aware bilateral 3x3 smoothing (preserves sharp shadow boundaries with zero halo)
        std::vector<float> smooth(grid.size());
        constexpr float inv_2sr2 = 1.0f / (2.0f * 18.0f * 18.0f);
        for (int pass = 0; pass < 2; ++pass) {
            for (int gy = 0; gy < gh; ++gy) {
                for (int gx = 0; gx < gw; ++gx) {
                    const float c = grid[static_cast<size_t>(gy) * gw + gx];
                    float wsum = 0.0f;
                    float vsum = 0.0f;
                    for (int dy = -1; dy <= 1; ++dy) {
                        const int ny = std::clamp(gy + dy, 0, gh - 1);
                        for (int dx = -1; dx <= 1; ++dx) {
                            const int nx = std::clamp(gx + dx, 0, gw - 1);
                            const float v = grid[static_cast<size_t>(ny) * gw + nx];
                            const float diff = v - c;
                            const float wt = std::exp(-(diff * diff) * inv_2sr2);
                            wsum += wt;
                            vsum += wt * v;
                        }
                    }
                    smooth[static_cast<size_t>(gy) * gw + gx] = (wsum > 1e-6f) ? (vsum / wsum) : c;
                }
            }
            grid.swap(smooth);
        }

        // 3) Dual-Path bilateral Retinex illumination division:
        //    - out (det_work): high-contrast non-clipping bilateral grayscale [20..242] -> [0..255] for crisp DBNet detection
        //    - out_rec_work (rec_work): zero-clip bilateral RGB + gamma 1.25 LUT for clean unclipped recognition
        uint8_t gamma_lut[256];
        for (int i = 0; i < 256; ++i) {
            const float gf = 255.0f * std::pow(static_cast<float>(i) / 255.0f, 1.25f);
            gamma_lut[i] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(gf)), 0, 255));
        }
        constexpr float stretch_lo = 20.0f;
        constexpr float stretch_span = 222.0f;
        img::ImageRGB out;
        out.width = w;
        out.height = h;
        out.data.resize(src.data.size());
        const bool build_rgb_rec = (out_rec_work != nullptr && !is_aged);
        if (build_rgb_rec) {
            out_rec_work->width = w;
            out_rec_work->height = h;
            out_rec_work->data.resize(src.data.size());
        }
        const float inv_block = 1.0f / static_cast<float>(block);
        auto norm_rows = [&](int y0, int y1) {
            for (int y = y0; y < y1; ++y) {
                const float fy = std::clamp((static_cast<float>(y) + 0.5f) * inv_block - 0.5f, 0.0f, static_cast<float>(gh - 1));
                const int gy0 = static_cast<int>(fy);
                const int gy1 = std::min(gh - 1, gy0 + 1);
                const float wy = fy - static_cast<float>(gy0);
                const float* row_g0 = grid.data() + static_cast<size_t>(gy0) * gw;
                const float* row_g1 = grid.data() + static_cast<size_t>(gy1) * gw;
                const uint8_t* srow = src.data.data() + static_cast<size_t>(y) * w * 3;
                uint8_t* drow = out.data.data() + static_cast<size_t>(y) * w * 3;
                uint8_t* rrow = build_rgb_rec ? (out_rec_work->data.data() + static_cast<size_t>(y) * w * 3) : nullptr;
                for (int x = 0; x < w; ++x) {
                    const float fx = std::clamp((static_cast<float>(x) + 0.5f) * inv_block - 0.5f, 0.0f, static_cast<float>(gw - 1));
                    const int gx0 = static_cast<int>(fx);
                    const int gx1 = std::min(gw - 1, gx0 + 1);
                    const float wx = fx - static_cast<float>(gx0);
                    const float b0 = row_g0[gx0] * (1.0f - wx) + row_g0[gx1] * wx;
                    const float b1 = row_g1[gx0] * (1.0f - wx) + row_g1[gx1] * wx;
                    const float bg = std::max(32.0f, b0 * (1.0f - wy) + b1 * wy);
                    const int r = srow[x * 3 + 0];
                    const int g = srow[x * 3 + 1];
                    const int b = srow[x * 3 + 2];
                    const float luma = 0.299f * r + 0.587f * g + 0.114f * b;
                    const float norm = std::min(255.0f, luma * (250.0f / bg));
                    const float stretched = (norm - stretch_lo) * (255.0f / stretch_span);
                    const uint8_t v = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(stretched)), 0, 255));
                    drow[x * 3 + 0] = v;
                    drow[x * 3 + 1] = v;
                    drow[x * 3 + 2] = v;
                    if (rrow) {
                        const float scale = 248.0f / bg;
                        const int sr = std::clamp(static_cast<int>(std::lround(r * scale)), 0, 255);
                        const int sg = std::clamp(static_cast<int>(std::lround(g * scale)), 0, 255);
                        const int sb = std::clamp(static_cast<int>(std::lround(b * scale)), 0, 255);
                        rrow[x * 3 + 0] = gamma_lut[sr];
                        rrow[x * 3 + 1] = gamma_lut[sg];
                        rrow[x * 3 + 2] = gamma_lut[sb];
                    }
                }
            }
        };
        if (pool.size() > 1 && h >= 128) {
            pool.parallel_for(0, h, norm_rows);
        } else {
            norm_rows(0, h);
        }
        if (out_rec_work && is_aged) *out_rec_work = out;
        return out;
    }

    static std::string apply_decimal_comma(const std::string& s) {
        std::string out = s;
        // Convert 1,234,56 or 280,00 -> 1,234.56 / 280.00
        for (size_t i = 0; i + 2 < out.size(); ++i) {
            if (out[i] == ',' &&
                i >= 1 && std::isdigit(static_cast<unsigned char>(out[i - 1])) &&
                std::isdigit(static_cast<unsigned char>(out[i + 1])) &&
                std::isdigit(static_cast<unsigned char>(out[i + 2])) &&
                (i + 3 == out.size() || (!std::isdigit(static_cast<unsigned char>(out[i + 3])) && out[i + 3] != '.' && out[i + 3] != ','))) {
                out[i] = '.';
            }
        }
        return out;
    }
};

}  // namespace qtensor::ocr::text
