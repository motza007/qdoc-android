#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "../core/hybrid_scheduler.hpp"
#include "../image/image_io.hpp"
#include "../ocr_text/qocr_graph.hpp"

namespace qtensor::ocr::hybrid {

struct TableCellPred {
    int r0 = 0;
    int c0 = 0;
    int rowspan = 1;
    int colspan = 1;
    bool in_thead = false;
    float x1 = 0.0f;  // normalized [0, 1] inside the table crop
    float y1 = 0.0f;
    float x2 = 1.0f;
    float y2 = 1.0f;
};

struct TableStructureResult {
    bool valid = false;
    int num_rows = 0;
    int num_cols = 0;
    int num_steps = 0;
    double total_ms = 0.0;
    std::vector<int> token_ids;
    std::vector<TableCellPred> cells;
};

struct TableOcrLineRef {
    float x1 = 0.0f;
    float y1 = 0.0f;
    float x2 = 1.0f;
    float y2 = 1.0f;
    float cx = 0.5f;
    float cy = 0.5f;
    float h = 0.01f;
    std::string text;
};

class TableStructureEngine {
public:
    static const std::array<const char*, 50>& vocab() {
        static const std::array<const char*, 50> kVocab = {
            "<sos>", "<thead>", "</thead>", "<tbody>", "</tbody>",
            "<tr>", "</tr>", "<td", ">", "</td>",
            " colspan=\"2\"", " colspan=\"3\"", " colspan=\"4\"", " colspan=\"5\"", " colspan=\"6\"",
            " colspan=\"7\"", " colspan=\"8\"", " colspan=\"9\"", " colspan=\"10\"", " colspan=\"11\"",
            " colspan=\"12\"", " colspan=\"13\"", " colspan=\"14\"", " colspan=\"15\"", " colspan=\"16\"",
            " colspan=\"17\"", " colspan=\"18\"", " colspan=\"19\"", " colspan=\"20\"",
            " rowspan=\"2\"", " rowspan=\"3\"", " rowspan=\"4\"", " rowspan=\"5\"", " rowspan=\"6\"",
            " rowspan=\"7\"", " rowspan=\"8\"", " rowspan=\"9\"", " rowspan=\"10\"", " rowspan=\"11\"",
            " rowspan=\"12\"", " rowspan=\"13\"", " rowspan=\"14\"", " rowspan=\"15\"", " rowspan=\"16\"",
            " rowspan=\"17\"", " rowspan=\"18\"", " rowspan=\"19\"", " rowspan=\"20\"",
            "<td></td>", "<eos>"
        };
        return kVocab;
    }

    void load(const std::string& qtable_path) {
        std::lock_guard<std::mutex> lk(mu_);
        bundle_.load(qtable_path);
        if (!bundle_.graphs.count("encoder") || !bundle_.graphs.count("decoder_weights")) {
            throw std::runtime_error("Missing encoder/decoder_weights graphs in " + qtable_path);
        }
        const auto& dw = bundle_.graph("decoder_weights");
        if (dw.output_ids.size() < 16) {
            throw std::runtime_error("Incomplete decoder_weights in " + qtable_path);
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

    static text::RuntimeTensor preprocess(const img::ImageRGB& crop, int& out_rw, int& out_rh) {
        constexpr int kSize = 488;
        const int cw = std::max(1, crop.width);
        const int ch = std::max(1, crop.height);
        const float scale = static_cast<float>(kSize) / static_cast<float>(std::max(cw, ch));
        out_rw = std::clamp(static_cast<int>(std::lround(cw * scale)), 1, kSize);
        out_rh = std::clamp(static_cast<int>(std::lround(ch * scale)), 1, kSize);

        img::ImageRGB resized = img::resize_bilinear(crop, out_rw, out_rh);

        text::RuntimeTensor inp;
        inp.dtype = 1;
        inp.dims = {1, 3, kSize, kSize};
        const size_t plane = static_cast<size_t>(kSize) * kSize;
        inp.f32.assign(3 * plane, 0.0f);

        // Inference.yml specifies BGR order with mean [0.485, 0.456, 0.406], std [0.229, 0.224, 0.225]
        constexpr float inv255 = 1.0f / 255.0f;
        constexpr float mean_b = 0.485f, inv_b = 1.0f / 0.229f;
        constexpr float mean_g = 0.456f, inv_g = 1.0f / 0.224f;
        constexpr float mean_r = 0.406f, inv_r = 1.0f / 0.225f;

        float* dst_b = inp.f32.data();
        float* dst_g = inp.f32.data() + plane;
        float* dst_r = inp.f32.data() + 2 * plane;
        for (int y = 0; y < out_rh; ++y) {
            const uint8_t* src_row = resized.data.data() + static_cast<size_t>(y) * out_rw * 3;
            const size_t row_off = static_cast<size_t>(y) * kSize;
            for (int x = 0; x < out_rw; ++x) {
                const float r = src_row[x * 3 + 0] * inv255;
                const float g = src_row[x * 3 + 1] * inv255;
                const float b = src_row[x * 3 + 2] * inv255;
                dst_b[row_off + x] = (b - mean_b) * inv_b;
                dst_g[row_off + x] = (g - mean_g) * inv_g;
                dst_r[row_off + x] = (r - mean_r) * inv_r;
            }
        }
        return inp;
    }

    void run_raw(const text::RuntimeTensor& inp,
                 qtensor::PersistentThreadPool& pool,
                 std::vector<float>& out_enc_fea,
                 std::vector<float>& out_struct_probs,
                 std::vector<float>& out_loc_preds,
                 int& out_steps,
                 int max_steps = 500) const {
        std::lock_guard<std::mutex> lk(mu_);
        if (!loaded_) throw std::runtime_error("TableStructureEngine not loaded");

        text::QOcrExecutor exec;
        auto enc_outs = exec.run(bundle_.graph("encoder"), {inp}, pool);
        if (enc_outs.empty() || enc_outs[0].dims.size() < 3) {
            throw std::runtime_error("Invalid SLANet_plus encoder output");
        }
        const auto& fea_t = enc_outs[0];  // [1, L(=256), C(=96)]
        const int L = static_cast<int>(fea_t.dims[1]);
        const int C = static_cast<int>(fea_t.dims[2]);
        const float* fea = fea_t.f32.data();
        out_enc_fea = fea_t.f32;

        const auto& dw = bundle_.graph("decoder_weights");
        auto wt = [&](int idx) -> const float* {
            return dw.tensors[dw.output_ids[idx]].f32.data();
        };
        const float* w0  = wt(0);   // [C(=96), H(=256)]
        const float* w1  = wt(1);   // [256, 256]
        const float* b1  = wt(2);   // [256]
        const float* w2  = wt(3);   // [256, 1]
        const float* gw0 = wt(4);   // [C+50(=146), 768]
        const float* gb0 = wt(5);   // [768]
        const float* gw1 = wt(6);   // [256, 768]
        const float* gb1 = wt(7);   // [768]
        const float* w3  = wt(8);   // [256, 256]
        const float* b3  = wt(9);   // [256]
        const float* w4  = wt(10);  // [256, 50]
        const float* b4  = wt(11);  // [50]
        const float* w5  = wt(12);  // [256, 256]
        const float* b5  = wt(13);  // [256]
        const float* w6  = wt(14);  // [256, 8]
        const float* b6  = wt(15);  // [8]

        constexpr int H = 256;
        constexpr int V = 50;
        constexpr int kEos = 49;

        // Precompute fea_proj[L, H] = fea[L, C] @ w0[C, H]
        std::vector<float> fea_proj(static_cast<size_t>(L) * H, 0.0f);
        text::detail::sgemm_nn(L, H, C, fea, C, w0, H, fea_proj.data(), H, nullptr, pool);

        auto vec_mat_bias = [](int K, int M, const float* x, const float* w, const float* b, float* y) {
            for (int m = 0; m < M; ++m) y[m] = b ? b[m] : 0.0f;
            for (int k = 0; k < K; ++k) {
                const float xk = x[k];
                if (xk == 0.0f) continue;
                const float* wk = w + static_cast<size_t>(k) * M;
                for (int m = 0; m < M; ++m) {
                    y[m] += xk * wk[m];
                }
            }
        };

        std::array<float, H> h{};
        std::array<float, H> hw1{};
        std::array<float, 3 * H> xp{};
        std::array<float, 3 * H> hp{};
        std::array<float, V> slog{};
        std::array<float, H> h_struct{};
        std::array<float, H> h_loc{};
        std::vector<float> alpha(static_cast<size_t>(L));
        std::vector<float> gru_in(static_cast<size_t>(C + V), 0.0f);

        out_struct_probs.clear();
        out_loc_preds.clear();
        out_struct_probs.reserve(static_cast<size_t>(max_steps) * V);
        out_loc_preds.reserve(static_cast<size_t>(max_steps) * 8);
        out_steps = 0;

        int tok = 0;  // <sos>
        for (int t = 0; t < max_steps; ++t) {
            // 1. Attention: hw1 = h @ w1 + b1
            vec_mat_bias(H, H, h.data(), w1, b1, hw1.data());
            float max_att = -1e30f;
            for (int l = 0; l < L; ++l) {
                const float* fp = fea_proj.data() + static_cast<size_t>(l) * H;
                float sum = 0.0f;
                for (int d = 0; d < H; ++d) {
                    sum += std::tanh(fp[d] + hw1[d]) * w2[d];
                }
                alpha[l] = sum;
                if (sum > max_att) max_att = sum;
            }
            double e_sum = 0.0;
            for (int l = 0; l < L; ++l) {
                const float ev = std::exp(alpha[l] - max_att);
                alpha[l] = ev;
                e_sum += ev;
            }
            const float inv_e = static_cast<float>(1.0 / std::max(1e-12, e_sum));
            for (int d = 0; d < C + V; ++d) gru_in[d] = 0.0f;
            for (int l = 0; l < L; ++l) {
                const float aw = alpha[l] * inv_e;
                const float* fl = fea + static_cast<size_t>(l) * C;
                for (int c = 0; c < C; ++c) gru_in[c] += aw * fl[c];
            }
            if (tok >= 0 && tok < V) gru_in[C + tok] = 1.0f;

            // 2. GRUCell
            vec_mat_bias(C + V, 3 * H, gru_in.data(), gw0, gb0, xp.data());
            vec_mat_bias(H, 3 * H, h.data(), gw1, gb1, hp.data());
            for (int d = 0; d < H; ++d) {
                const float r = 1.0f / (1.0f + std::exp(-(xp[d] + hp[d])));
                const float z = 1.0f / (1.0f + std::exp(-(xp[H + d] + hp[H + d])));
                const float n = std::tanh(xp[2 * H + d] + r * hp[2 * H + d]);
                h[d] = (h[d] - n) * z + n;
            }

            // 3. Structure logits -> softmax -> argmax
            vec_mat_bias(H, H, h.data(), w3, b3, h_struct.data());
            vec_mat_bias(H, V, h_struct.data(), w4, b4, slog.data());
            float max_s = slog[0];
            int best_tok = 0;
            for (int v = 1; v < V; ++v) {
                if (slog[v] > max_s) {
                    max_s = slog[v];
                    best_tok = v;
                }
            }
            double s_sum = 0.0;
            const size_t s_off = out_struct_probs.size();
            out_struct_probs.resize(s_off + V);
            for (int v = 0; v < V; ++v) {
                const float ev = std::exp(slog[v] - max_s);
                out_struct_probs[s_off + v] = ev;
                s_sum += ev;
            }
            const float inv_s = static_cast<float>(1.0 / std::max(1e-12, s_sum));
            for (int v = 0; v < V; ++v) out_struct_probs[s_off + v] *= inv_s;

            // 4. Bbox regression -> sigmoid
            vec_mat_bias(H, H, h.data(), w5, b5, h_loc.data());
            std::array<float, 8> loc_raw{};
            vec_mat_bias(H, 8, h_loc.data(), w6, b6, loc_raw.data());
            const size_t l_off = out_loc_preds.size();
            out_loc_preds.resize(l_off + 8);
            for (int k = 0; k < 8; ++k) {
                out_loc_preds[l_off + k] = 1.0f / (1.0f + std::exp(-loc_raw[k]));
            }

            ++out_steps;
            tok = best_tok;
            if (best_tok == kEos) break;
        }
    }

    TableStructureResult predict_table(const img::ImageRGB& table_crop,
                                       qtensor::PersistentThreadPool& pool) const {
        TableStructureResult res;
        if (!is_loaded() || table_crop.width < 16 || table_crop.height < 16 || table_crop.data.empty()) {
            return res;
        }
        const auto t0 = std::chrono::steady_clock::now();

        int rw = 488, rh = 488;
        text::RuntimeTensor inp = preprocess(table_crop, rw, rh);
        std::vector<float> enc_fea, struct_probs, loc_preds;
        int steps = 0;
        run_raw(inp, pool, enc_fea, struct_probs, loc_preds, steps);

        constexpr int V = 50;
        const float sx = 488.0f / static_cast<float>(std::max(1, rw));
        const float sy = 488.0f / static_cast<float>(std::max(1, rh));

        res.token_ids.reserve(static_cast<size_t>(steps));
        for (int t = 0; t < steps; ++t) {
            const float* sp = struct_probs.data() + static_cast<size_t>(t) * V;
            int best = 0;
            for (int v = 1; v < V; ++v) {
                if (sp[v] > sp[best]) best = v;
            }
            if (best == 49) break;  // <eos>
            res.token_ids.push_back(best);
        }
        res.num_steps = static_cast<int>(res.token_ids.size());

        // Grid occupancy tracking for exact row/col indexing with colspan/rowspan
        std::vector<std::vector<bool>> occ;
        auto mark_occ = [&](int r, int c, int rs, int cs) {
            while (static_cast<int>(occ.size()) < r + rs) {
                occ.emplace_back(64, false);
            }
            for (int rr = r; rr < r + rs; ++rr) {
                if (static_cast<int>(occ[rr].size()) < c + cs) {
                    occ[rr].resize(static_cast<size_t>(c + cs + 8), false);
                }
                for (int cc = c; cc < c + cs; ++cc) occ[rr][cc] = true;
            }
        };

        auto box_from_step = [&](int step_idx, float& x1, float& y1, float& x2, float& y2) {
            const float* lp = loc_preds.data() + static_cast<size_t>(step_idx) * 8;
            float min_x = lp[0], max_x = lp[0];
            float min_y = lp[1], max_y = lp[1];
            for (int k = 1; k < 4; ++k) {
                min_x = std::min(min_x, lp[k * 2]);
                max_x = std::max(max_x, lp[k * 2]);
                min_y = std::min(min_y, lp[k * 2 + 1]);
                max_y = std::max(max_y, lp[k * 2 + 1]);
            }
            x1 = std::clamp(min_x * sx, 0.0f, 1.0f);
            y1 = std::clamp(min_y * sy, 0.0f, 1.0f);
            x2 = std::clamp(max_x * sx, 0.0f, 1.0f);
            y2 = std::clamp(max_y * sy, 0.0f, 1.0f);
            if (x2 < x1) std::swap(x1, x2);
            if (y2 < y1) std::swap(y1, y2);
        };

        const auto& vdict = vocab();
        int cur_row = 0;
        bool in_row = false;
        bool in_thead = false;
        int max_col = 0;

        for (size_t i = 0; i < res.token_ids.size(); ++i) {
            const int tid = res.token_ids[i];
            if (tid == 1) {
                in_thead = true;
            } else if (tid == 2) {
                in_thead = false;
            } else if (tid == 5) {  // <tr>
                if (in_row) ++cur_row;
                in_row = true;
            } else if (tid == 6) {  // </tr>
                if (in_row) {
                    ++cur_row;
                    in_row = false;
                }
            } else if (tid == 48 || tid == 7) {  // <td></td> or <td
                if (!in_row) in_row = true;
                const size_t td_step = i;
                int cs = 1, rs = 1;
                if (tid == 7) {
                    size_t j = i + 1;
                    while (j < res.token_ids.size()) {
                        const int nt = res.token_ids[j];
                        if (nt == 8 || nt == 9 || nt == 6 || nt == 5 || nt == 48) break;  // '>'
                        if (nt >= 10 && nt <= 28) {
                            cs = 2 + (nt - 10);
                        } else if (nt >= 29 && nt <= 47) {
                            rs = 2 + (nt - 29);
                        } else {
                            const char* s = vdict[nt];
                            if (std::strstr(s, "colspan=\"")) {
                                cs = std::clamp(std::atoi(s + 9), 1, 20);
                            } else if (std::strstr(s, "rowspan=\"")) {
                                rs = std::clamp(std::atoi(s + 9), 1, 20);
                            }
                        }
                        ++j;
                    }
                    if (j < res.token_ids.size() && res.token_ids[j] == 8) i = j;  // consume '>'
                }

                while (static_cast<int>(occ.size()) <= cur_row) occ.emplace_back(64, false);
                int c0 = 0;
                while (c0 < static_cast<int>(occ[cur_row].size()) && occ[cur_row][c0]) ++c0;
                mark_occ(cur_row, c0, rs, cs);
                max_col = std::max(max_col, c0 + cs);

                TableCellPred cell;
                cell.r0 = cur_row;
                cell.c0 = c0;
                cell.rowspan = rs;
                cell.colspan = cs;
                cell.in_thead = in_thead;
                box_from_step(static_cast<int>(td_step), cell.x1, cell.y1, cell.x2, cell.y2);
                res.cells.push_back(cell);
                res.num_rows = std::max(res.num_rows, cur_row + rs);
            }
        }
        res.num_cols = max_col;
        res.valid = (res.num_rows >= 2 && res.num_cols >= 2 && res.cells.size() >= 4);

        const auto t1 = std::chrono::steady_clock::now();
        res.total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return res;
    }

    static std::string html_escape(const std::string& s) {
        std::string out;
        out.reserve(s.size() + 8);
        for (char c : s) {
            if (c == '&') out += "&amp;";
            else if (c == '<') out += "&lt;";
            else if (c == '>') out += "&gt;";
            else out.push_back(c);
        }
        return out;
    }

    static std::string build_html_from_structure(const TableStructureResult& tbl,
                                                 const float tbl_bbox[4],
                                                 const std::vector<TableOcrLineRef>& lines_in_table) {
        if (!tbl.valid || tbl.cells.empty()) return "";

        const float tw = std::max(1e-4f, tbl_bbox[2] - tbl_bbox[0]);
        const float th = std::max(1e-4f, tbl_bbox[3] - tbl_bbox[1]);

        // Precompute page-normalized boxes for every predicted cell
        struct PageCellBox {
            float x1, y1, x2, y2, cx, cy, w, h;
        };
        std::vector<PageCellBox> pboxes(tbl.cells.size());
        for (size_t ci = 0; ci < tbl.cells.size(); ++ci) {
            const auto& c = tbl.cells[ci];
            PageCellBox pb;
            pb.x1 = tbl_bbox[0] + c.x1 * tw;
            pb.x2 = tbl_bbox[0] + c.x2 * tw;
            pb.y1 = tbl_bbox[1] + c.y1 * th;
            pb.y2 = tbl_bbox[1] + c.y2 * th;
            pb.cx = 0.5f * (pb.x1 + pb.x2);
            pb.cy = 0.5f * (pb.y1 + pb.y2);
            pb.w = std::max(1e-4f, pb.x2 - pb.x1);
            pb.h = std::max(1e-4f, pb.y2 - pb.y1);
            pboxes[ci] = pb;
        }

        std::vector<std::vector<size_t>> cell_lines(tbl.cells.size());
        for (size_t li = 0; li < lines_in_table.size(); ++li) {
            const auto& ln = lines_in_table[li];
            const float larea = std::max(1e-6f, (ln.x2 - ln.x1) * (ln.y2 - ln.y1));

            int best_ci = -1;
            float best_score = -1e9f;
            for (size_t ci = 0; ci < tbl.cells.size(); ++ci) {
                const auto& pb = pboxes[ci];
                const float ix = std::max(0.0f, std::min(ln.x2, pb.x2) - std::max(ln.x1, pb.x1));
                const float iy = std::max(0.0f, std::min(ln.y2, pb.y2) - std::max(ln.y1, pb.y1));
                const float ov_ratio = (ix * iy) / larea;
                const bool center_in = (ln.cx >= pb.x1 - 0.008f && ln.cx <= pb.x2 + 0.008f &&
                                        ln.cy >= pb.y1 - 0.006f && ln.cy <= pb.y2 + 0.006f);
                float score = ov_ratio * 10.0f + (center_in ? 2.0f : 0.0f);
                const float dy = std::fabs(ln.cy - pb.cy) / pb.h;
                const float dx = std::fabs(ln.cx - pb.cx) / pb.w;
                score -= (dy * 0.6f + dx * 0.3f);
                if (score > best_score) {
                    best_score = score;
                    best_ci = static_cast<int>(ci);
                }
            }
            if (best_ci >= 0) {
                cell_lines[best_ci].push_back(li);
            }
        }

        // Group cells by row and render clean <table>
        std::vector<std::vector<size_t>> rows(static_cast<size_t>(tbl.num_rows));
        for (size_t ci = 0; ci < tbl.cells.size(); ++ci) {
            const int r = tbl.cells[ci].r0;
            if (r >= 0 && r < tbl.num_rows) rows[r].push_back(ci);
        }
        for (auto& rcells : rows) {
            std::sort(rcells.begin(), rcells.end(), [&](size_t a, size_t b) {
                return tbl.cells[a].c0 < tbl.cells[b].c0;
            });
        }

        std::string html = "<table>";
        bool opened_thead = false;
        bool opened_tbody = false;
        for (int r = 0; r < tbl.num_rows; ++r) {
            if (rows[r].empty()) continue;
            const bool row_is_head = tbl.cells[rows[r][0]].in_thead;
            if (row_is_head && !opened_thead) {
                html += "<thead>";
                opened_thead = true;
            } else if (!row_is_head && !opened_tbody) {
                if (opened_thead) {
                    html += "</thead>";
                    opened_thead = false;
                }
                html += "<tbody>";
                opened_tbody = true;
            }

            html += "<tr>";
            for (size_t ci : rows[r]) {
                const auto& cell = tbl.cells[ci];
                auto& idxs = cell_lines[ci];
                std::sort(idxs.begin(), idxs.end(), [&](size_t a, size_t b) {
                    const float hmed = std::max(0.006f, 0.5f * (lines_in_table[a].h + lines_in_table[b].h));
                    if (std::fabs(lines_in_table[a].cy - lines_in_table[b].cy) > 0.55f * hmed) {
                        return lines_in_table[a].cy < lines_in_table[b].cy;
                    }
                    return lines_in_table[a].x1 < lines_in_table[b].x1;
                });

                std::string cell_txt;
                for (size_t k = 0; k < idxs.size(); ++k) {
                    if (k > 0) cell_txt += " ";
                    cell_txt += lines_in_table[idxs[k]].text;
                }

                const char* tag = row_is_head ? "th" : "td";
                html += "<";
                html += tag;
                if (cell.colspan > 1) {
                    html += " colspan=\"" + std::to_string(cell.colspan) + "\"";
                }
                if (cell.rowspan > 1) {
                    html += " rowspan=\"" + std::to_string(cell.rowspan) + "\"";
                }
                html += ">";
                html += html_escape(cell_txt);
                html += "</";
                html += tag;
                html += ">";
            }
            html += "</tr>";
        }
        if (opened_thead) html += "</thead>";
        if (opened_tbody) html += "</tbody>";
        html += "</table>";
        return html;
    }

private:
    mutable std::mutex mu_;
    text::QOcrBundle bundle_;
    bool loaded_ = false;
};

}  // namespace qtensor::ocr::hybrid
