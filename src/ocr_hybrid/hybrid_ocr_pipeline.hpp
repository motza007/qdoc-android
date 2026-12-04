#pragma once

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

#include "../core/hybrid_scheduler.hpp"
#include "../image/image_io.hpp"
#include "../ocr_markdown/ocr_markdown_pipeline.hpp"
#include "../ocr_text/ocr_text_pipeline.hpp"
#include "fast_layout_engine.hpp"

namespace qtensor::ocr::hybrid {

struct HybridPageResult {
    std::string markdown;
    std::string text_only;
    int text_lines = 0;
    int layout_blocks = 0;
    int layout_tokens = 0;
    double text_ms = 0.0;
    double layout_vision_ms = 0.0;
    double layout_total_ms = 0.0;
    double total_ms = 0.0;
    bool cancelled = false;
};

class HybridOcrEngine {
public:
    static bool has_thai_utf8(const std::string& s) {
        const unsigned char* p = reinterpret_cast<const unsigned char*>(s.data());
        for (size_t i = 0; i + 1 < s.size(); ++i) {
            if (p[i] == 0xE0 && (p[i + 1] == 0xB8 || p[i + 1] == 0xB9)) return true;
        }
        return false;
    }

    static bool is_graphic_logo_garbage(const std::string& s) {
        const unsigned char* p = reinterpret_cast<const unsigned char*>(s.data());
        size_t i = 0;
        const size_t n = s.size();
        int non_space_cps = 0;
        bool has_mixed_token = false;
        bool tok_thai = false;
        bool tok_latin = false;
        std::vector<uint32_t> distinct_thai;
        while (i < n) {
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
                i += 1;
                continue;
            }
            if (cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r') {
                if (tok_thai && tok_latin) has_mixed_token = true;
                tok_thai = false;
                tok_latin = false;
                continue;
            }
            ++non_space_cps;
            if (cp >= 0x0E01 && cp <= 0x0E4E) {
                tok_thai = true;
                if (std::find(distinct_thai.begin(), distinct_thai.end(), cp) == distinct_thai.end()) {
                    distinct_thai.push_back(cp);
                }
            } else if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) {
                tok_latin = true;
            }
        }
        if (tok_thai && tok_latin) has_mixed_token = true;
        return non_space_cps <= 14 && has_mixed_token && distinct_thai.size() < 4;
    }

    static std::vector<uint32_t> utf8_cps_compact(const std::string& s) {
        std::vector<uint32_t> cps;
        const unsigned char* p = reinterpret_cast<const unsigned char*>(s.data());
        size_t i = 0;
        const size_t n = s.size();
        while (i < n) {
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
                i += 1;
                continue;
            }
            if (cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r') continue;
            if (cp >= 'A' && cp <= 'Z') cp += ('a' - 'A');
            cps.push_back(cp);
        }
        return cps;
    }

    static float utf8_dice_sim(const std::string& a, const std::string& b) {
        auto va = utf8_cps_compact(a);
        auto vb = utf8_cps_compact(b);
        if (va.empty() || vb.empty()) return 0.0f;
        if (va.size() == 1 || vb.size() == 1) {
            return (va == vb) ? 1.0f : 0.0f;
        }
        std::vector<uint64_t> ba, bb;
        ba.reserve(va.size() - 1);
        bb.reserve(vb.size() - 1);
        for (size_t i = 0; i + 1 < va.size(); ++i) {
            ba.push_back((static_cast<uint64_t>(va[i]) << 21) | va[i + 1]);
        }
        for (size_t i = 0; i + 1 < vb.size(); ++i) {
            bb.push_back((static_cast<uint64_t>(vb[i]) << 21) | vb[i + 1]);
        }
        std::sort(ba.begin(), ba.end());
        std::sort(bb.begin(), bb.end());
        size_t ia = 0, ib = 0, inter = 0;
        while (ia < ba.size() && ib < bb.size()) {
            if (ba[ia] == bb[ib]) {
                ++inter;
                ++ia;
                ++ib;
            } else if (ba[ia] < bb[ib]) {
                ++ia;
            } else {
                ++ib;
            }
        }
        return static_cast<float>(2.0 * inter) / static_cast<float>(ba.size() + bb.size());
    }

    static std::string extract_digits(const std::string& s) {
        std::string out;
        auto cps = utf8_cps_compact(s);
        for (uint32_t cp : cps) {
            if (cp >= '0' && cp <= '9') out.push_back(static_cast<char>(cp));
            else if (cp >= 0x0E50 && cp <= 0x0E59) out.push_back(static_cast<char>('0' + (cp - 0x0E50)));
        }
        return out;
    }

    static bool digits_compatible(const std::string& vlm_cell, const std::string& cand) {
        std::string dv = extract_digits(vlm_cell);
        if (dv.size() < 2) return true;
        return dv == extract_digits(cand);
    }

    struct TableCand {
        std::string text;
        float cx = 0.5f;
        float x1 = 0.0f;
        float x2 = 1.0f;
        float cy = 0.5f;
    };

    static std::vector<std::pair<float, float>> compute_voronoi_bands(
            const std::vector<std::vector<TableCand>>& row_segs,
            int num_cols,
            float tbl_x1,
            float tbl_x2) {
        std::vector<std::pair<float, float>> bands;
        if (num_cols <= 0) return bands;

        // Prefer OCR rows whose segment count matches the target column count
        int best_row = -1;
        for (int r = 0; r < static_cast<int>(row_segs.size()); ++r) {
            if (static_cast<int>(row_segs[r].size()) == num_cols) {
                best_row = r;
                break;
            }
        }
        if (best_row >= 0) {
            const auto& segs = row_segs[best_row];
            bands.resize(num_cols);
            for (int c = 0; c < num_cols; ++c) {
                float left = (c == 0) ? tbl_x1 : 0.5f * (segs[c - 1].x2 + segs[c].x1);
                float right = (c + 1 == num_cols) ? tbl_x2 : 0.5f * (segs[c].x2 + segs[c + 1].x1);
                left = std::min(left, segs[c].x1) - 0.02f;
                right = std::max(right, segs[c].x2) + 0.02f;
                bands[c] = {left, right};
            }
            return bands;
        }

        // Uniform fallback across table width
        const float w = std::max(0.05f, tbl_x2 - tbl_x1);
        const float col_w = w / static_cast<float>(num_cols);
        const float margin = std::max(0.045f, 0.55f * col_w);
        bands.resize(num_cols);
        for (int c = 0; c < num_cols; ++c) {
            bands[c] = {tbl_x1 + c * col_w - margin, tbl_x1 + (c + 1) * col_w + margin};
        }
        return bands;
    }

    static std::string best_candidate_for_cell(
            const std::string& cell,
            const std::vector<TableCand>& cands,
            std::vector<uint8_t>& used,
            float col_x1,
            float col_x2,
            bool gate_x,
            int row_cols,
            float& prev_matched_cx) {
        const bool cell_has_thai = has_thai_utf8(cell);
        const std::string cell_digits = extract_digits(cell);
        const bool is_long_id = (!cell_has_thai && cell_digits.size() >= 6);
        if ((!cell_has_thai && !is_long_id) || cands.empty()) return cell;
        const size_t cell_cps = utf8_cps_compact(cell).size();
        if (cell_has_thai && cell_cps < 3) return cell;
        if (is_long_id && !gate_x) return cell;

        size_t min_ratio_pct = 72;
        size_t max_ratio_pct = 140;
        float min_sim = 0.58f;
        if (is_long_id) {
            min_sim = 0.55f;
        } else if (gate_x && row_cols <= 3) {
            min_ratio_pct = 65;
            max_ratio_pct = 175;
            min_sim = 0.40f;
        } else if (gate_x && row_cols >= 4) {
            min_ratio_pct = 70;
            max_ratio_pct = 185;
            min_sim = 0.50f;
        }

        float best_sim = 0.0f;
        int best_idx = -1;
        for (int i = 0; i < static_cast<int>(cands.size()); ++i) {
            if (used[i]) continue;
            if (gate_x) {
                if (cands[i].cx < prev_matched_cx - 0.015f) continue;
                const bool cx_ok = (cands[i].cx >= col_x1 && cands[i].cx <= col_x2);
                const float ov = std::min(cands[i].x2, col_x2) - std::max(cands[i].x1, col_x1);
                const float cw = std::max(1e-4f, cands[i].x2 - cands[i].x1);
                if (!cx_ok && ov < 0.40f * cw) continue;
            }
            if (is_long_id) {
                const std::string cand_digits = extract_digits(cands[i].text);
                if (cand_digits.size() < 6) continue;
                if (std::abs(static_cast<int>(cell_digits.size()) - static_cast<int>(cand_digits.size())) > 2) continue;
            } else {
                const size_t cand_cps = utf8_cps_compact(cands[i].text).size();
                if (cand_cps * 100 < cell_cps * min_ratio_pct) continue;
                if (cand_cps * 100 > cell_cps * max_ratio_pct) continue;
                if (!digits_compatible(cell, cands[i].text)) continue;
            }
            float sim = utf8_dice_sim(cell, cands[i].text);
            if (sim > best_sim) {
                best_sim = sim;
                best_idx = i;
            }
        }
        if (best_idx >= 0 && best_sim >= min_sim) {
            used[best_idx] = 1;
            if (gate_x) prev_matched_cx = std::max(prev_matched_cx, cands[best_idx].cx);
            return cands[best_idx].text;
        }
        return cell;
    }

    static std::string inject_highres_table_cells(
            const std::string& table_body,
            const std::vector<TableCand>& cands,
            const std::vector<std::vector<TableCand>>& row_segs,
            const float tbl_bb[4]) {
        if (cands.empty()) return table_body;
        std::vector<uint8_t> used(cands.size(), 0);

        auto parse_colspan = [](const std::string& tag_attrs) -> int {
            size_t p = tag_attrs.find("colspan");
            if (p == std::string::npos) return 1;
            p += 7;
            while (p < tag_attrs.size() && (tag_attrs[p] == ' ' || tag_attrs[p] == '=' || tag_attrs[p] == '"' || tag_attrs[p] == '\'')) ++p;
            int val = 0;
            while (p < tag_attrs.size() && std::isdigit(static_cast<unsigned char>(tag_attrs[p]))) {
                val = val * 10 + (tag_attrs[p] - '0');
                ++p;
            }
            return std::max(1, val);
        };

        // Case 1: HTML <table>
        if (table_body.find("<td") != std::string::npos || table_body.find("<TD") != std::string::npos ||
            table_body.find("<th") != std::string::npos || table_body.find("<TH") != std::string::npos) {
            std::string out;
            out.reserve(table_body.size() + 128);
            size_t pos = 0;
            int row_cols = 1;
            int cur_col = 0;
            float prev_matched_cx = -1.0f;
            std::vector<std::pair<float, float>> cur_bands;

            auto count_tr_cols = [&](size_t tr_start, size_t tr_end) -> int {
                int cols = 0;
                size_t p = tr_start;
                while (p < tr_end) {
                    size_t td_p = table_body.find("<td", p);
                    size_t th_p = table_body.find("<th", p);
                    size_t tp = std::min(td_p, th_p);
                    if (tp >= tr_end) break;
                    size_t gt = table_body.find('>', tp);
                    if (gt >= tr_end) break;
                    if (gt > tp && table_body[gt - 1] == '/') {
                        p = gt + 1;
                        continue;
                    }
                    cols += parse_colspan(table_body.substr(tp, gt - tp));
                    p = gt + 1;
                }
                return std::max(1, cols);
            };

            while (pos < table_body.size()) {
                size_t tr_pos = table_body.find("<tr", pos);
                size_t td_pos = table_body.find("<td", pos);
                size_t th_pos = table_body.find("<th", pos);
                size_t tag_pos = std::min(td_pos, th_pos);
                if (tr_pos != std::string::npos && tr_pos < tag_pos) {
                    size_t tr_gt = table_body.find('>', tr_pos);
                    size_t tr_end = table_body.find("</tr>", tr_pos);
                    if (tr_gt != std::string::npos) {
                        size_t scan_end = (tr_end != std::string::npos) ? tr_end : table_body.size();
                        row_cols = count_tr_cols(tr_gt + 1, scan_end);
                        cur_bands = compute_voronoi_bands(row_segs, row_cols, tbl_bb[0], tbl_bb[2]);
                        cur_col = 0;
                        prev_matched_cx = -1.0f;
                        out.append(table_body, pos, tr_gt + 1 - pos);
                        pos = tr_gt + 1;
                        continue;
                    }
                }
                if (tag_pos == std::string::npos) {
                    out.append(table_body, pos, table_body.size() - pos);
                    break;
                }
                size_t gt = table_body.find('>', tag_pos);
                if (gt == std::string::npos) {
                    out.append(table_body, pos, table_body.size() - pos);
                    break;
                }
                if (gt > tag_pos && table_body[gt - 1] == '/') {
                    out.append(table_body, pos, gt + 1 - pos);
                    pos = gt + 1;
                    continue;
                }
                bool is_td = (tag_pos == td_pos);
                const char* close_tag = is_td ? "</td>" : "</th>";
                size_t end_tag = table_body.find(close_tag, gt + 1);
                if (end_tag == std::string::npos) {
                    out.append(table_body, pos, table_body.size() - pos);
                    break;
                }
                const int span = parse_colspan(table_body.substr(tag_pos, gt - tag_pos));
                const bool gate_x = (!cur_bands.empty() && cur_col < static_cast<int>(cur_bands.size()) && row_cols >= 2);
                float cx1 = tbl_bb[0], cx2 = tbl_bb[2];
                if (gate_x) {
                    const int end_col = std::min(static_cast<int>(cur_bands.size()) - 1, cur_col + span - 1);
                    cx1 = cur_bands[cur_col].first;
                    cx2 = cur_bands[end_col].second;
                }
                out.append(table_body, pos, gt + 1 - pos);
                std::string inner = table_body.substr(gt + 1, end_tag - (gt + 1));
                out += best_candidate_for_cell(inner, cands, used, cx1, cx2, gate_x, row_cols, prev_matched_cx);
                out += close_tag;
                cur_col += span;
                pos = end_tag + 5;
            }
            return out;
        }

        // Case 2: LaTeX \begin{tabular}{...}...\end{tabular}
        size_t beg = table_body.find("\\begin{tabular}");
        size_t end_tbl = table_body.rfind("\\end{tabular}");
        if (beg == std::string::npos || end_tbl == std::string::npos || end_tbl <= beg) {
            return table_body;
        }
        // Skip optional [...] and mandatory {cols}
        size_t hdr_cur = beg + 15;
        while (hdr_cur < end_tbl && (table_body[hdr_cur] == ' ' || table_body[hdr_cur] == '\t')) ++hdr_cur;
        if (hdr_cur < end_tbl && table_body[hdr_cur] == '[') {
            size_t rbrk = table_body.find(']', hdr_cur);
            if (rbrk != std::string::npos && rbrk < end_tbl) hdr_cur = rbrk + 1;
        }
        size_t lb = table_body.find('{', hdr_cur);
        size_t rb = (lb != std::string::npos) ? table_body.find('}', lb) : std::string::npos;
        if (rb == std::string::npos || rb >= end_tbl) return table_body;

        std::string out = table_body.substr(0, rb + 1);
        std::string inner = table_body.substr(rb + 1, end_tbl - (rb + 1));

        struct LatexRow {
            std::vector<std::string> cells;
            std::string row_break;  // "\\\\", "\\", or ""
        };
        std::vector<LatexRow> rows;
        {
            LatexRow cur_row;
            std::string cur_cell;
            for (size_t i = 0; i < inner.size(); ++i) {
                char ch = inner[i];
                if (ch == '&' && (i == 0 || inner[i - 1] != '\\')) {
                    cur_row.cells.push_back(std::move(cur_cell));
                    cur_cell.clear();
                } else if (ch == '\\' && i + 1 < inner.size() && inner[i + 1] == '\\') {
                    cur_row.cells.push_back(std::move(cur_cell));
                    cur_cell.clear();
                    cur_row.row_break = "\\\\";
                    rows.push_back(std::move(cur_row));
                    cur_row = LatexRow{};
                    ++i;
                } else if (ch == '\\' && (i + 1 == inner.size() || inner[i + 1] == '\n' || inner[i + 1] == '\r')) {
                    cur_row.cells.push_back(std::move(cur_cell));
                    cur_cell.clear();
                    cur_row.row_break = "\\";
                    rows.push_back(std::move(cur_row));
                    cur_row = LatexRow{};
                } else {
                    cur_cell.push_back(ch);
                }
            }
            cur_row.cells.push_back(std::move(cur_cell));
            rows.push_back(std::move(cur_row));
        }

        auto parse_mc_span = [](const std::string& trimmed, int& out_span) -> bool {
            if (trimmed.rfind("\\multicolumn{", 0) != 0 || trimmed.back() != '}') return false;
            size_t p = 13;
            int sp = 0;
            while (p < trimmed.size() && std::isdigit(static_cast<unsigned char>(trimmed[p]))) {
                sp = sp * 10 + (trimmed[p] - '0');
                ++p;
            }
            if (p < trimmed.size() && trimmed[p] == '}' && sp > 0) {
                out_span = sp;
                return true;
            }
            return false;
        };

        auto flush_cell = [&](const std::string& raw_c,
                              int cur_col,
                              int span,
                              int row_cols,
                              const std::vector<std::pair<float, float>>& bands,
                              float& prev_matched_cx) -> std::string {
            size_t a = 0;
            while (a < raw_c.size() && (raw_c[a] == ' ' || raw_c[a] == '\t' || raw_c[a] == '\r' || raw_c[a] == '\n')) ++a;
            size_t b = raw_c.size();
            while (b > a && (raw_c[b - 1] == ' ' || raw_c[b - 1] == '\t' || raw_c[b - 1] == '\r' || raw_c[b - 1] == '\n')) --b;
            if (a >= b) return raw_c;
            std::string trimmed = raw_c.substr(a, b - a);
            if (trimmed.rfind("\\hline", 0) == 0 || trimmed.rfind("\\midrule", 0) == 0 ||
                trimmed.rfind("\\toprule", 0) == 0 || trimmed.rfind("\\bottomrule", 0) == 0) {
                return raw_c;
            }
            const bool gate_x = (!bands.empty() && cur_col < static_cast<int>(bands.size()) && row_cols >= 2);
            float cx1 = tbl_bb[0], cx2 = tbl_bb[2];
            if (gate_x) {
                const int end_col = std::min(static_cast<int>(bands.size()) - 1, cur_col + span - 1);
                cx1 = bands[cur_col].first;
                cx2 = bands[end_col].second;
            }
            int mc_span = 1;
            if (parse_mc_span(trimmed, mc_span)) {
                size_t lbrace = trimmed.rfind('{');
                if (lbrace != std::string::npos && lbrace > 0) {
                    std::string prefix = trimmed.substr(0, lbrace + 1);
                    std::string mc_inner = trimmed.substr(lbrace + 1, trimmed.size() - lbrace - 2);
                    std::string rep = best_candidate_for_cell(mc_inner, cands, used, cx1, cx2, gate_x, row_cols, prev_matched_cx);
                    return raw_c.substr(0, a) + prefix + rep + "}" + raw_c.substr(b);
                }
            }
            std::string replaced = best_candidate_for_cell(trimmed, cands, used, cx1, cx2, gate_x, row_cols, prev_matched_cx);
            return raw_c.substr(0, a) + replaced + raw_c.substr(b);
        };

        for (const auto& row : rows) {
            int row_cols = 0;
            std::vector<int> spans(row.cells.size(), 1);
            for (size_t ci = 0; ci < row.cells.size(); ++ci) {
                const std::string& rc = row.cells[ci];
                size_t a = 0;
                while (a < rc.size() && (rc[a] == ' ' || rc[a] == '\t' || rc[a] == '\r' || rc[a] == '\n')) ++a;
                size_t b = rc.size();
                while (b > a && (rc[b - 1] == ' ' || rc[b - 1] == '\t' || rc[b - 1] == '\r' || rc[b - 1] == '\n')) --b;
                if (a < b) {
                    int sp = 1;
                    if (parse_mc_span(rc.substr(a, b - a), sp)) spans[ci] = sp;
                }
                row_cols += spans[ci];
            }
            const auto bands = compute_voronoi_bands(row_segs, row_cols, tbl_bb[0], tbl_bb[2]);
            int cur_col = 0;
            float prev_matched_cx = -1.0f;
            for (size_t ci = 0; ci < row.cells.size(); ++ci) {
                if (ci > 0) out.push_back('&');
                out += flush_cell(row.cells[ci], cur_col, spans[ci], row_cols, bands, prev_matched_cx);
                cur_col += spans[ci];
            }
            out += row.row_break;
        }
        out += table_body.substr(end_tbl);
        return out;
    }

    static HybridPageResult run(
            const img::ImageRGB& orig_img,
            text::TextOcrEngine& text_engine,
            const md::MarkdownOcrEngine& md_engine,
            qtensor::PersistentThreadPool& pool,
            int layout_max_side = 768,
            int layout_max_tokens = 2048,
            const std::function<void(int, const char*)>& progress_cb = nullptr,
            const std::function<void(int, const std::string&)>& partial_cb = nullptr,
            const std::atomic<bool>* cancel_flag = nullptr,
            bool tiled_a4 = false,
            const DocLayoutEngine* layout_engine = nullptr,
            const TableStructureEngine* table_engine = nullptr) {
        const auto t_start = std::chrono::steady_clock::now();
        if (layout_max_side == 0 && !tiled_a4) {
            return FastLayoutEngine::run<HybridPageResult>(
                    orig_img, text_engine, pool, progress_cb, partial_cb, cancel_flag, layout_engine, table_engine);
        }
        HybridPageResult res;

        // Stage 1: High-res crisp Thai + English text recognition + geometry
        if (progress_cb) progress_cb(5, "OCR-Text (High-Res)...");
        auto text_res = text_engine.run(orig_img, pool);
        const auto t_text = std::chrono::steady_clock::now();
        res.text_ms = std::chrono::duration<double, std::milli>(t_text - t_start).count();
        res.text_only = text_res.full_text;
        res.text_lines = static_cast<int>(text_res.lines.size());

        if (partial_cb && !text_res.markdown.empty()) {
            partial_cb(0, text_res.markdown);
        }

        if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
            res.markdown = text_res.markdown;
            res.cancelled = true;
            res.total_ms = res.text_ms;
            return res;
        }

        // Stage 2: Low-res fast VLM layout / reading-order skeleton
        img::ImageRGB upright_img = (text_res.rotation_deg != 0)
                ? img::rotate_cw(orig_img, text_res.rotation_deg)
                : orig_img;

        auto layout_progress_cb = [&](int pct, const char* phase) {
            if (!progress_cb) return;
            const int mapped = 40 + (std::clamp(pct, 0, 100) * 55) / 100;
            const std::string msg = std::string("Layout ") + (phase ? phase : "");
            progress_cb(mapped, msg.c_str());
        };

        const int mh = std::max(256, layout_max_side);
        const int mw = std::max(256, (mh * 1664) / 2048);
        auto md_res = tiled_a4
                ? md_engine.run_tiled_a4(
                        upright_img, pool, mh, std::max(64, layout_max_tokens),
                        1.1f, layout_progress_cb, nullptr, cancel_flag)
                : md_engine.run(
                        upright_img, pool, mh, mw, std::max(64, layout_max_tokens),
                        1.1f, layout_progress_cb, nullptr, cancel_flag);

        const auto t_layout = std::chrono::steady_clock::now();
        res.layout_vision_ms = md_res.vision_ms;
        res.layout_total_ms = md_res.total_ms;
        res.layout_tokens = md_res.generated_tokens;
        res.layout_blocks = static_cast<int>(md_res.blocks.size());

        if (md_res.cancelled || (cancel_flag && cancel_flag->load(std::memory_order_relaxed))) {
            res.markdown = text_res.markdown;
            res.cancelled = true;
            res.total_ms = std::chrono::duration<double, std::milli>(t_layout - t_start).count();
            return res;
        }

        // Fallback if VLM emitted no layout blocks
        if (md_res.blocks.empty() || text_res.lines.empty()) {
            res.markdown = !text_res.markdown.empty() ? text_res.markdown : md_res.markdown;
            res.total_ms = std::chrono::duration<double, std::milli>(t_layout - t_start).count();
            return res;
        }

        // Stage 3: Dual-Stream Spatial Fusion
        // Normalize OCR-Text QuadBoxes into upright [0, 1] space
        struct NormLine {
            size_t idx;
            float x1, y1, x2, y2;
            float cx, cy, h;
            int row;
            float conf = 1.0f;
            std::string text;
            bool used = false;
            bool suppressed = false;
        };

        const float up_w = static_cast<float>(std::max(1, upright_img.width));
        const float up_h = static_cast<float>(std::max(1, upright_img.height));
        const float orig_w = static_cast<float>(std::max(1, orig_img.width));
        const float orig_h = static_cast<float>(std::max(1, orig_img.height));

        std::vector<NormLine> nlines;
        nlines.reserve(text_res.lines.size());
        std::vector<float> heights;
        heights.reserve(text_res.lines.size());

        for (size_t i = 0; i < text_res.lines.size(); ++i) {
            const auto& ln = text_res.lines[i];
            float min_x = 1e9f, min_y = 1e9f, max_x = -1e9f, max_y = -1e9f;
            for (int k = 0; k < 4; ++k) {
                float ox = ln.box[k].x;
                float oy = ln.box[k].y;
                float ux = ox, uy = oy;
                if (text_res.rotation_deg == 90) {
                    ux = (orig_h - 1.0f) - oy;
                    uy = ox;
                } else if (text_res.rotation_deg == 180) {
                    ux = (orig_w - 1.0f) - ox;
                    uy = (orig_h - 1.0f) - oy;
                } else if (text_res.rotation_deg == 270) {
                    ux = oy;
                    uy = (orig_w - 1.0f) - ox;
                }
                min_x = std::min(min_x, ux / up_w);
                max_x = std::max(max_x, ux / up_w);
                min_y = std::min(min_y, uy / up_h);
                max_y = std::max(max_y, uy / up_h);
            }
            NormLine nl;
            nl.idx = i;
            nl.x1 = std::clamp(min_x, 0.0f, 1.0f);
            nl.y1 = std::clamp(min_y, 0.0f, 1.0f);
            nl.x2 = std::clamp(max_x, 0.0f, 1.0f);
            nl.y2 = std::clamp(max_y, 0.0f, 1.0f);
            nl.cx = 0.5f * (nl.x1 + nl.x2);
            nl.cy = 0.5f * (nl.y1 + nl.y2);
            nl.h = std::max(0.004f, nl.y2 - nl.y1);
            nl.row = ln.row;
            nl.conf = ln.confidence;
            nl.text = ln.text;
            if (is_graphic_logo_garbage(nl.text)) nl.suppressed = true;
            heights.push_back(nl.h);
            nlines.push_back(std::move(nl));
        }

        std::sort(heights.begin(), heights.end());
        const float hmed_norm = heights.empty() ? 0.02f : heights[heights.size() / 2];

        auto norm_bbox = [](const float raw_b[4], float out_b[4]) {
            const bool thousand = (raw_b[2] > 1.5f || raw_b[3] > 1.5f);
            const float inv = thousand ? 0.001f : 1.0f;
            out_b[0] = std::min(raw_b[0], raw_b[2]) * inv;
            out_b[1] = std::min(raw_b[1], raw_b[3]) * inv;
            out_b[2] = std::max(raw_b[0], raw_b[2]) * inv;
            out_b[3] = std::max(raw_b[1], raw_b[3]) * inv;
        };

        auto line_in_bbox = [](const NormLine& nl, const float bb[4]) -> bool {
            constexpr float tol = 0.015f;
            if (nl.cx >= bb[0] - tol && nl.cx <= bb[2] + tol &&
                nl.cy >= bb[1] - tol && nl.cy <= bb[3] + tol) {
                return true;
            }
            const float ix1 = std::max(nl.x1, bb[0]);
            const float iy1 = std::max(nl.y1, bb[1]);
            const float ix2 = std::min(nl.x2, bb[2]);
            const float iy2 = std::min(nl.y2, bb[3]);
            if (ix2 <= ix1 || iy2 <= iy1) return false;
            const float inter = (ix2 - ix1) * (iy2 - iy1);
            const float larea = std::max(1e-6f, (nl.x2 - nl.x1) * (nl.y2 - nl.y1));
            return inter >= 0.45f * larea;
        };

        // First pass: always suppress Picture noise; suppress Page-header/Page-footer if body blocks exist
        bool has_body_blocks = false;
        for (const auto& b : md_res.blocks) {
            if (b.cls != "Page-header" && b.cls != "Page-footer" && b.cls != "Picture") {
                has_body_blocks = true;
                break;
            }
        }
        for (const auto& b : md_res.blocks) {
            const bool is_pic = (b.cls == "Picture");
            const bool is_hf = has_body_blocks && (b.cls == "Page-header" || b.cls == "Page-footer");
            if (!is_pic && !is_hf) continue;
            float bb[4]{};
            norm_bbox(b.bbox, bb);
            for (auto& nl : nlines) {
                if (line_in_bbox(nl, bb)) nl.suppressed = true;
            }
        }

        struct RenderedChunk {
            float cy = 0.0f;
            float bbox[4] = {0.0f, 0.0f, 1.0f, 1.0f};
            std::string cls = "Text";
            std::string md;
        };
        std::vector<RenderedChunk> chunks;

        auto starts_with_list_marker = [](const std::string& s) -> bool {
            if (s.rfind("- ", 0) == 0 || s.rfind("* ", 0) == 0 || s.rfind("\xE2\x80\xA2 ", 0) == 0) {
                return true;
            }
            size_t i = 0;
            while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) ++i;
            if (i > 0 && i < s.size() && (s[i] == '.' || s[i] == ')')) return true;
            return false;
        };

        auto join_lines_by_row = [](const std::vector<size_t>& sel_indices,
                                    const std::vector<NormLine>& lines) -> std::string {
            std::vector<size_t> sorted = sel_indices;
            std::sort(sorted.begin(), sorted.end(), [&](size_t a, size_t b) {
                if (lines[a].row != lines[b].row) return lines[a].row < lines[b].row;
                return lines[a].x1 < lines[b].x1;
            });
            std::string out;
            int cur_row = -1;
            for (size_t idx : sorted) {
                if (lines[idx].row != cur_row) {
                    if (!out.empty()) out += "\n";
                    cur_row = lines[idx].row;
                } else {
                    out += " ";
                }
                out += lines[idx].text;
            }
            return out;
        };

        // Second pass: map VLM blocks -> high-res OCR-Text lines
        for (const auto& b : md_res.blocks) {
            if (b.cls == "Picture") continue;
            if (has_body_blocks && (b.cls == "Page-header" || b.cls == "Page-footer")) continue;
            float bb[4]{};
            norm_bbox(b.bbox, bb);
            const float block_cy = 0.5f * (bb[1] + bb[3]);

            if (b.cls == "Formula" && !b.body.empty()) {
                for (auto& nl : nlines) {
                    if (!nl.used && line_in_bbox(nl, bb)) nl.used = true;
                }
                std::string f = b.body;
                if (f.rfind("$$", 0) != 0) f = "$$\n" + f + "\n$$";
                chunks.push_back({block_cy, {bb[0], bb[1], bb[2], bb[3]}, b.cls, std::move(f)});
                continue;
            }

            std::vector<size_t> matched;
            for (size_t i = 0; i < nlines.size(); ++i) {
                if (!nlines[i].used && !nlines[i].suppressed && line_in_bbox(nlines[i], bb)) {
                    matched.push_back(i);
                }
            }
            const bool has_structured_table = (b.cls == "Table") &&
                    (b.body.find("\\begin{tabular") != std::string::npos ||
                     b.body.find("<table") != std::string::npos ||
                     b.body.find("<TABLE") != std::string::npos);
            if (matched.empty() && !has_structured_table) continue;

            for (size_t i : matched) nlines[i].used = true;

            if (b.cls == "Table") {
                if (has_structured_table) {
                    // Preserve exact VLM table skeleton while injecting 2048px crisp Thai text into cells
                    std::vector<TableCand> cands;
                    std::sort(matched.begin(), matched.end(), [&](size_t a, size_t c) {
                        if (nlines[a].row != nlines[c].row) return nlines[a].row < nlines[c].row;
                        return nlines[a].x1 < nlines[c].x1;
                    });
                    struct CellSeg {
                        std::string text;
                        int row;
                        float x1, x2, cx, cy;
                    };
                    std::vector<CellSeg> segs;
                    std::vector<std::vector<TableCand>> row_segs;
                    size_t sk = 0;
                    while (sk < matched.size()) {
                        const int r = nlines[matched[sk]].row;
                        std::string cur = nlines[matched[sk]].text;
                        float sx1 = nlines[matched[sk]].x1;
                        float sx2 = nlines[matched[sk]].x2;
                        float scy = nlines[matched[sk]].cy;
                        std::vector<TableCand> cur_row_segs;
                        cands.push_back({nlines[matched[sk]].text, nlines[matched[sk]].cx, sx1, sx2, scy});
                        ++sk;
                        while (sk < matched.size() && nlines[matched[sk]].row == r) {
                            const auto& nl = nlines[matched[sk]];
                            cands.push_back({nl.text, nl.cx, nl.x1, nl.x2, nl.cy});
                            if (nl.x1 - sx2 >= 1.5f * hmed_norm) {
                                const float scx = 0.5f * (sx1 + sx2);
                                segs.push_back({cur, r, sx1, sx2, scx, scy});
                                cur_row_segs.push_back({cur, scx, sx1, sx2, scy});
                                cands.push_back({cur, scx, sx1, sx2, scy});
                                cur = nl.text;
                                sx1 = nl.x1;
                                sx2 = nl.x2;
                                scy = nl.cy;
                            } else {
                                cur += " ";
                                cur += nl.text;
                                sx2 = std::max(sx2, nl.x2);
                                scy = 0.5f * (scy + nl.cy);
                            }
                            ++sk;
                        }
                        const float scx = 0.5f * (sx1 + sx2);
                        segs.push_back({cur, r, sx1, sx2, scx, scy});
                        cur_row_segs.push_back({cur, scx, sx1, sx2, scy});
                        cands.push_back({cur, scx, sx1, sx2, scy});
                        row_segs.push_back(std::move(cur_row_segs));
                    }
                    // Also add vertically wrapped column segments (consecutive rows with >=45% X overlap)
                    for (size_t s0 = 0; s0 < segs.size(); ++s0) {
                        std::string acc = segs[s0].text;
                        float ux1 = segs[s0].x1;
                        float ux2 = segs[s0].x2;
                        float ucy = segs[s0].cy;
                        int last_r = segs[s0].row;
                        for (size_t s1 = s0 + 1; s1 < segs.size() && segs[s1].row - last_r <= 2 && acc.size() < 400; ++s1) {
                            if (segs[s1].row == last_r) continue;
                            const float ov = std::min(ux2, segs[s1].x2) - std::max(ux1, segs[s1].x1);
                            const float mw2 = std::max(1e-4f, std::min(ux2 - ux1, segs[s1].x2 - segs[s1].x1));
                            const float uw = std::max(ux2, segs[s1].x2) - std::min(ux1, segs[s1].x1);
                            if (ov >= 0.50f * mw2 && uw <= 0.36f) {
                                acc += " ";
                                acc += segs[s1].text;
                                ux1 = std::min(ux1, segs[s1].x1);
                                ux2 = std::max(ux2, segs[s1].x2);
                                ucy = 0.5f * (ucy + segs[s1].cy);
                                last_r = segs[s1].row;
                                cands.push_back({acc, 0.5f * (ux1 + ux2), ux1, ux2, ucy});
                            }
                        }
                    }

                    std::string injected = inject_highres_table_cells(b.body, cands, row_segs, bb);
                    chunks.push_back({block_cy, {bb[0], bb[1], bb[2], bb[3]}, b.cls, std::move(injected)});
                    continue;
                }

                std::sort(matched.begin(), matched.end(), [&](size_t a, size_t c) {
                    if (nlines[a].row != nlines[c].row) return nlines[a].row < nlines[c].row;
                    return nlines[a].x1 < nlines[c].x1;
                });
                std::vector<std::vector<std::string>> rows_cells;
                size_t k = 0;
                while (k < matched.size()) {
                    const int r = nlines[matched[k]].row;
                    std::vector<std::string> cells;
                    std::string cell = nlines[matched[k]].text;
                    float prev_x2 = nlines[matched[k]].x2;
                    ++k;
                    while (k < matched.size() && nlines[matched[k]].row == r) {
                        const auto& nl = nlines[matched[k]];
                        if (nl.x1 - prev_x2 >= 1.8f * hmed_norm) {
                            cells.push_back(std::move(cell));
                            cell = nl.text;
                        } else {
                            cell += " ";
                            cell += nl.text;
                        }
                        prev_x2 = std::max(prev_x2, nl.x2);
                        ++k;
                    }
                    cells.push_back(std::move(cell));
                    rows_cells.push_back(std::move(cells));
                }

                size_t max_cols = 0;
                for (const auto& rc : rows_cells) max_cols = std::max(max_cols, rc.size());
                if (rows_cells.size() >= 2 && max_cols >= 2 && max_cols <= 10) {
                    std::string tbl;
                    for (size_t ri = 0; ri < rows_cells.size(); ++ri) {
                        tbl += "|";
                        for (size_t ci = 0; ci < max_cols; ++ci) {
                            std::string val = (ci < rows_cells[ri].size()) ? rows_cells[ri][ci] : "";
                            for (char& ch : val) if (ch == '|') ch = '/';
                            tbl += " " + val + " |";
                        }
                        tbl += "\n";
                        if (ri == 0) {
                            tbl += "|";
                            for (size_t ci = 0; ci < max_cols; ++ci) tbl += " --- |";
                            tbl += "\n";
                        }
                    }
                    if (!tbl.empty() && tbl.back() == '\n') tbl.pop_back();
                    chunks.push_back({block_cy, {bb[0], bb[1], bb[2], bb[3]}, b.cls, std::move(tbl)});
                } else {
                    chunks.push_back({block_cy, {bb[0], bb[1], bb[2], bb[3]}, "Text", join_lines_by_row(matched, nlines)});
                }
                continue;
            }

            std::string body = join_lines_by_row(matched, nlines);
            if (b.cls == "Title") {
                // Keep heading single-line
                for (char& ch : body) if (ch == '\n') ch = ' ';
                body = "# " + body;
            } else if (b.cls == "Section-header") {
                for (char& ch : body) if (ch == '\n') ch = ' ';
                body = "## " + body;
            } else if (b.cls == "List-item") {
                if (!starts_with_list_marker(body)) body = "- " + body;
            }
            chunks.push_back({block_cy, {bb[0], bb[1], bb[2], bb[3]}, b.cls, std::move(body)});
        }

        // Third pass: Zero Lost Text guarantee for any unmatched OCR-Text lines (drop low-conf logo noise)
        std::vector<size_t> leftover;
        for (size_t i = 0; i < nlines.size(); ++i) {
            if (!nlines[i].used && !nlines[i].suppressed && nlines[i].conf >= 0.72f) {
                leftover.push_back(i);
            }
        }
        if (!leftover.empty()) {
            std::sort(leftover.begin(), leftover.end(), [&](size_t a, size_t b) {
                if (nlines[a].row != nlines[b].row) return nlines[a].row < nlines[b].row;
                return nlines[a].x1 < nlines[b].x1;
            });
            size_t k = 0;
            while (k < leftover.size()) {
                const int r = nlines[leftover[k]].row;
                float lx1 = nlines[leftover[k]].x1;
                float ly1 = nlines[leftover[k]].y1;
                float lx2 = nlines[leftover[k]].x2;
                float ly2 = nlines[leftover[k]].y2;
                std::string row_s = nlines[leftover[k]].text;
                const float cy = nlines[leftover[k]].cy;
                ++k;
                while (k < leftover.size() && nlines[leftover[k]].row == r) {
                    lx1 = std::min(lx1, nlines[leftover[k]].x1);
                    ly1 = std::min(ly1, nlines[leftover[k]].y1);
                    lx2 = std::max(lx2, nlines[leftover[k]].x2);
                    ly2 = std::max(ly2, nlines[leftover[k]].y2);
                    row_s += " ";
                    row_s += nlines[leftover[k]].text;
                    ++k;
                }
                RenderedChunk rc{cy, {lx1, ly1, lx2, ly2}, "Text", std::move(row_s)};
                if (chunks.empty()) {
                    chunks.push_back(std::move(rc));
                } else {
                    auto it = chunks.begin();
                    while (it != chunks.end() && it->cy <= cy) ++it;
                    chunks.insert(it, std::move(rc));
                }
            }
        }

        std::string fused;
        for (size_t i = 0; i < chunks.size(); ++i) {
            if (chunks[i].md.empty()) continue;
            char bbox_buf[128];
            std::snprintf(bbox_buf, sizeof(bbox_buf), "<!-- BBOX:%.3f,%.3f,%.3f,%.3f,%s -->\n",
                          chunks[i].bbox[0], chunks[i].bbox[1], chunks[i].bbox[2], chunks[i].bbox[3],
                          chunks[i].cls.c_str());
            if (!fused.empty()) fused += "\n\n";
            fused += bbox_buf;
            fused += chunks[i].md;
        }

        const auto t_end = std::chrono::steady_clock::now();
        res.markdown = fused.empty() ? text_res.markdown : std::move(fused);
        res.total_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();

        if (partial_cb) {
            partial_cb(res.layout_tokens, res.markdown);
        }
        if (progress_cb) {
            progress_cb(100, "Hybrid Fusion Done");
        }
        return res;
    }
};

}  // namespace qtensor::ocr::hybrid
