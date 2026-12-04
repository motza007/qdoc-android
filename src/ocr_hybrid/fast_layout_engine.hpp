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
#include "../ocr_text/ocr_text_pipeline.hpp"
#include "doc_layout_engine.hpp"
#include "table_structure_engine.hpp"

namespace qtensor::ocr::hybrid {

struct FastTableCell {
    int r0 = 0;
    int c0 = 0;
    int rowspan = 1;
    int colspan = 1;
    float x1 = 0.0f, y1 = 0.0f, x2 = 1.0f, y2 = 1.0f;
};

struct FastDetectedTable {
    float bbox[4] = {0.0f, 0.0f, 1.0f, 1.0f};
    int num_rows = 0;
    int num_cols = 0;
    bool is_callout = false;
    std::vector<FastTableCell> cells;
};

struct FastLayoutNormLine {
    size_t idx = 0;
    float x1 = 0.0f, y1 = 0.0f, x2 = 1.0f, y2 = 1.0f;
    float raw_x1 = 0.0f, raw_y1 = 0.0f, raw_x2 = 1.0f, raw_y2 = 1.0f;
    float cx = 0.5f, cy = 0.5f, d_cy = 0.5f, h = 0.01f;
    int row = 0;
    int ai_col_id = -1;
    float conf = 1.0f;
    std::string text;
    bool used = false;
    bool suppressed = false;
    bool is_frac = false;
};

namespace fast_detail {

inline bool is_logo_junk(const std::string& s) {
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

inline img::ImageRGB crop_rgb_subimage(const img::ImageRGB& src, int x1, int y1, int x2, int y2) {
    img::ImageRGB out;
    if (src.width <= 0 || src.height <= 0 || src.data.empty()) return out;
    const int cx1 = std::clamp(x1, 0, src.width - 1);
    const int cy1 = std::clamp(y1, 0, src.height - 1);
    const int cx2 = std::clamp(x2, cx1 + 1, src.width);
    const int cy2 = std::clamp(y2, cy1 + 1, src.height);
    out.width = cx2 - cx1;
    out.height = cy2 - cy1;
    out.data.resize(static_cast<size_t>(out.width) * out.height * 3);
    for (int y = 0; y < out.height; ++y) {
        std::memcpy(
            out.data.data() + static_cast<size_t>(y) * out.width * 3,
            src.data.data() + (static_cast<size_t>(cy1 + y) * src.width + cx1) * 3,
            static_cast<size_t>(out.width) * 3);
    }
    return out;
}

inline std::string html_escape(const std::string& s) {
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

inline bool starts_list_marker(const std::string& s) {
    if (s.rfind("- ", 0) == 0 || s.rfind("* ", 0) == 0 || s.rfind("\xE2\x80\xA2 ", 0) == 0) {
        return true;
    }
    size_t i = 0;
    while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) ++i;
    if (i > 0 && i + 1 < s.size() && (s[i] == '.' || s[i] == ')') &&
        (s[i + 1] == ' ' || s[i + 1] == '\t')) {
        return true;
    }
    return false;
}

inline bool is_short_non_integer_text(const std::string& s, int max_cps) {
    int cps = 0;
    bool has_digit = false;
    bool all_digit = true;
    const unsigned char* p = reinterpret_cast<const unsigned char*>(s.data());
    size_t i = 0, n = s.size();
    while (i < n) {
        uint32_t cp = 0;
        unsigned char b0 = p[i];
        if (b0 < 0x80) { cp = b0; i += 1; }
        else if ((b0 & 0xE0) == 0xC0 && i + 1 < n) { cp = ((b0 & 0x1F) << 6) | (p[i + 1] & 0x3F); i += 2; }
        else if ((b0 & 0xF0) == 0xE0 && i + 2 < n) { cp = ((b0 & 0x0F) << 12) | ((p[i + 1] & 0x3F) << 6) | (p[i + 2] & 0x3F); i += 3; }
        else if ((b0 & 0xF8) == 0xF0 && i + 3 < n) { cp = ((b0 & 0x07) << 18) | ((p[i + 1] & 0x3F) << 12) | ((p[i + 2] & 0x3F) << 6) | (p[i + 3] & 0x3F); i += 4; }
        else { i += 1; continue; }
        if (cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r') continue;
        ++cps;
        if (cp >= '0' && cp <= '9') has_digit = true;
        else all_digit = false;
        if (cps > max_cps) return false;
    }
    if (cps == 0) return true;
    if (has_digit && all_digit) return false;
    return true;
}

struct LineSeg {
    int coord = 0;  // y for HLine, x for VLine
    int a = 0;      // x1 for HLine, y1 for VLine
    int b = 0;      // x2 for HLine, y2 for VLine
    int comp = -1;
};

inline std::vector<float> cluster_coords(const std::vector<int>& raw, int tol_px, float denom) {
    if (raw.empty()) return {};
    std::vector<int> s = raw;
    std::sort(s.begin(), s.end());
    std::vector<float> out;
    int sum = s[0], cnt = 1, last = s[0];
    for (size_t i = 1; i < s.size(); ++i) {
        if (s[i] - last <= tol_px) {
            sum += s[i];
            cnt += 1;
            last = s[i];
        } else {
            out.push_back((static_cast<float>(sum) / cnt) / denom);
            sum = s[i];
            cnt = 1;
            last = s[i];
        }
    }
    out.push_back((static_cast<float>(sum) / cnt) / denom);
    return out;
}

inline int pixel_luma(const img::ImageRGB& im, int x, int y) {
    const int cx = std::clamp(x, 0, im.width - 1);
    const int cy = std::clamp(y, 0, im.height - 1);
    const uint8_t* p = im.data.data() + (static_cast<size_t>(cy) * im.width + cx) * 3;
    return (77 * p[0] + 150 * p[1] + 29 * p[2]) >> 8;
}

inline std::string fix_math_inequality_context(const std::string& s) {
    if (s.empty()) return s;
    std::vector<uint32_t> cps;
    const unsigned char* p = reinterpret_cast<const unsigned char*>(s.data());
    size_t i = 0, n = s.size();
    bool has_latin = false;
    while (i < n) {
        uint32_t cp = 0;
        unsigned char b0 = p[i];
        if (b0 < 0x80) { cp = b0; i += 1; }
        else if ((b0 & 0xE0) == 0xC0 && i + 1 < n) { cp = ((b0 & 0x1F) << 6) | (p[i + 1] & 0x3F); i += 2; }
        else if ((b0 & 0xF0) == 0xE0 && i + 2 < n) { cp = ((b0 & 0x0F) << 12) | ((p[i + 1] & 0x3F) << 6) | (p[i + 2] & 0x3F); i += 3; }
        else if ((b0 & 0xF8) == 0xF0 && i + 3 < n) { cp = ((b0 & 0x07) << 18) | ((p[i + 1] & 0x3F) << 12) | ((p[i + 2] & 0x3F) << 6) | (p[i + 3] & 0x3F); i += 4; }
        else { i += 1; continue; }
        if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) has_latin = true;
        cps.push_back(cp);
    }
    if (!has_latin) return s;

    auto is_ascii_tok = [](uint32_t c) {
        return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') ||
               c == '(' || c == ')' || c == '[' || c == ']';
    };
    auto is_latin_tok = [](uint32_t c) {
        return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '(' || c == ')';
    };
    auto neighbor_left = [&](size_t idx) -> uint32_t {
        size_t k = idx;
        while (k > 0) { --k; if (cps[k] != ' ' && cps[k] != '\t') return cps[k]; }
        return 0;
    };
    auto neighbor_right = [&](size_t idx) -> uint32_t {
        for (size_t k = idx + 1; k < cps.size(); ++k) { if (cps[k] != ' ' && cps[k] != '\t') return cps[k]; }
        return 0;
    };

    bool changed = false;
    for (size_t k = 0; k < cps.size(); ++k) {
        const uint32_t c = cps[k];
        if (c == 0x0E56 || c == 0x0E54) {
            const uint32_t nl = neighbor_left(k);
            const uint32_t nr = neighbor_right(k);
            if (is_ascii_tok(nl) && is_ascii_tok(nr) && (is_latin_tok(nl) || is_latin_tok(nr))) {
                cps[k] = (c == 0x0E56) ? U'>' : U'<';
                changed = true;
            }
        } else if (c == 's') {
            const bool sp_l = (k == 0 || cps[k - 1] == ' ');
            const bool sp_r = (k + 1 == cps.size() || cps[k + 1] == ' ');
            if (sp_l && sp_r) {
                const uint32_t nl = neighbor_left(k);
                const uint32_t nr = neighbor_right(k);
                const bool upper_or_paren_l = (nl >= 'A' && nl <= 'Z') || nl == ')';
                const bool math_r = (nr >= 'A' && nr <= 'Z') || (nr >= '0' && nr <= '9') || nr == '(';
                if (upper_or_paren_l && math_r) {
                    cps[k] = 0x2264;  // ≤
                    changed = true;
                }
            }
        }
    }
    if (!changed) return s;

    std::string out;
    out.reserve(s.size() + 8);
    for (uint32_t cp : cps) {
        if (cp < 0x80) {
            out.push_back(static_cast<char>(cp));
        } else if (cp < 0x800) {
            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }
    return out;
}

inline bool is_fraction_expr(const std::string& s) {
    if (s.empty() || s.size() > 96) return false;
    if (s.find("<table>") != std::string::npos || s.find("<frac>") != std::string::npos) return false;
    if (s.find('>') != std::string::npos || s.find('<') != std::string::npos ||
        s.find('=') != std::string::npos || s.find(':') != std::string::npos ||
        s.find('$') != std::string::npos ||
        s.find("\xE2\x89\xA4") != std::string::npos) {
        return false;
    }
    if (s.find("แต่") != std::string::npos || s.find("ดังนั้น") != std::string::npos ||
        s.find("หมวด") != std::string::npos || s.find("พิจารณา") != std::string::npos ||
        s.find("ลดรูป") != std::string::npos || s.find("เงื่อนไข") != std::string::npos ||
        s.find("ปลูกเรือน") != std::string::npos || s.find("บ้านเมือง") != std::string::npos ||
        s.find("ปล่อย") != std::string::npos || s.find("ผูก") != std::string::npos) {
        return false;
    }
    int spaces = 0;
    int digits = 0;
    int ascii_alnum = 0;
    int thai_cons = 0;
    int cps = 0;
    const unsigned char* p = reinterpret_cast<const unsigned char*>(s.data());
    size_t i = 0, n = s.size();
    while (i < n) {
        uint32_t cp = 0;
        unsigned char b0 = p[i];
        if (b0 < 0x80) { cp = b0; i += 1; }
        else if ((b0 & 0xE0) == 0xC0 && i + 1 < n) { cp = ((b0 & 0x1F) << 6) | (p[i + 1] & 0x3F); i += 2; }
        else if ((b0 & 0xF0) == 0xE0 && i + 2 < n) { cp = ((b0 & 0x0F) << 12) | ((p[i + 1] & 0x3F) << 6) | (p[i + 2] & 0x3F); i += 3; }
        else { i += 1; continue; }
        if (cp == ' ') { ++spaces; continue; }
        ++cps;
        if (cp >= '0' && cp <= '9') { ++digits; ++ascii_alnum; }
        else if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) { ++ascii_alnum; }
        else if (cp >= 0x0E01 && cp <= 0x0E2E) { ++thai_cons; }
    }
    if (cps < 1 || (ascii_alnum + thai_cons) == 0) return false;
    if (digits == 0 && spaces >= 1) return false;
    return true;
}

inline bool starts_choice_marker(const std::string& t) {
    size_t i = 0;
    while (i < t.size() && (t[i] == ' ' || t[i] == '\t')) ++i;
    if (i >= t.size()) return false;
    const unsigned char c0 = static_cast<unsigned char>(t[i]);
    if (((c0 >= 'a' && c0 <= 'd') || (c0 >= 'A' && c0 <= 'D')) && i + 1 < t.size() && t[i + 1] == '.') {
        return true;
    }
    // Thai choices ก. ข. ค. ง. (UTF-8: E0 B8 81, 82, 84, 87)
    if (c0 == 0xE0 && i + 3 < t.size() && static_cast<unsigned char>(t[i + 1]) == 0xB8 && t[i + 3] == '.') {
        const unsigned char c2 = static_cast<unsigned char>(t[i + 2]);
        if (c2 == 0x81 || c2 == 0x82 || c2 == 0x84 || c2 == 0x87) return true;
    }
    return false;
}

inline bool has_math_formula_context(const std::string& t) {
    if (t.find('=') != std::string::npos || t.find('+') != std::string::npos ||
        t.find('*') != std::string::npos || t.find("\xC3\x97") != std::string::npos ||
        t.find("\xC3\xB7") != std::string::npos || t.find("x 100") != std::string::npos ||
        t.find("X 100") != std::string::npos || t.find("สูตร") != std::string::npos ||
        t.find("ร้อยละ") != std::string::npos || t.find("อัตราส่วน") != std::string::npos) {
        return true;
    }
    return false;
}

inline bool has_vinculum_bar(const img::ImageRGB& upright,
                             float x1_n, float x2_n, float y_top_n, float y_bot_n) {
    if (upright.width < 32 || upright.height < 32 || upright.data.empty()) return false;
    const int x0 = std::clamp(static_cast<int>(std::lround(x1_n * upright.width)) + 2, 0, upright.width - 2);
    const int x1 = std::clamp(static_cast<int>(std::lround(x2_n * upright.width)) - 2, x0 + 4, upright.width - 1);
    const int span = x1 - x0 + 1;
    if (span < 6) return false;

    const int ya = std::clamp(static_cast<int>(std::lround(y_top_n * upright.height)), 3, upright.height - 4);
    const int yb = std::clamp(static_cast<int>(std::lround(y_bot_n * upright.height)), ya + 1, upright.height - 4);
    if (yb - ya > 40) return false;

    const int y_bg_lo = std::max(0, ya - 3);
    const int y_bg_hi = std::min(upright.height - 1, yb + 3);
    int above_bg = 0, below_bg = 0, bg_cnt = 0;
    const int step_x = std::max(1, span / 28);
    for (int x = x0; x <= x1; x += step_x) {
        above_bg += pixel_luma(upright, x, y_bg_lo);
        below_bg += pixel_luma(upright, x, y_bg_hi);
        ++bg_cnt;
    }
    if (bg_cnt == 0) return false;
    const int above_mean = above_bg / bg_cnt;
    const int below_mean = below_bg / bg_cnt;
    if (above_mean < 85 || below_mean < 85 || std::abs(above_mean - below_mean) > 24) return false;
    const int local_bg = std::min(above_mean, below_mean);

    int best_y = -1;
    int best_row_min = 255;
    float best_dark_frac = 0.0f;
    for (int y = ya; y <= yb; ++y) {
        int sum = 0, dark = 0, cnt = 0;
        for (int x = x0; x <= x1; x += step_x) {
            const int l = pixel_luma(upright, x, y);
            sum += l;
            if (l + 16 <= local_bg) ++dark;
            ++cnt;
        }
        const int mean = sum / std::max(1, cnt);
        const float df = static_cast<float>(dark) / static_cast<float>(std::max(1, cnt));
        if (df > best_dark_frac || (df == best_dark_frac && mean < best_row_min)) {
            best_dark_frac = df;
            best_row_min = mean;
            best_y = y;
        }
    }
    if (best_y < 3 || best_y + 3 >= upright.height || best_dark_frac < 0.65f ||
        best_row_min + 16 > above_mean || best_row_min + 16 > below_mean) {
        return false;
    }

    // Immediate crisp white zone 3px above & 3px below the bar (vinculum is 1-5px thin line, not thick text)
    int adj_above_dark = 0, adj_below_dark = 0, adj_cnt = 0;
    for (int x = x0; x <= x1; x += step_x) {
        if (pixel_luma(upright, x, best_y - 3) + 16 <= local_bg) ++adj_above_dark;
        if (pixel_luma(upright, x, best_y + 3) + 16 <= local_bg) ++adj_below_dark;
        ++adj_cnt;
    }
    if (adj_cnt > 0 && (static_cast<float>(adj_above_dark) / adj_cnt > 0.28f ||
                        static_cast<float>(adj_below_dark) / adj_cnt > 0.28f)) {
        return false;
    }

    // Isolated-span check on BOTH sides (keeps ±1px tolerance so adjacent glyphs don't false-trigger)
    const int ext_w = std::max(24, static_cast<int>(std::lround(0.08f * upright.width)));
    const int lx0 = std::max(0, x0 - ext_w);
    const int lx1 = std::max(lx0, x0 - 10);
    const int rx0 = std::min(upright.width - 1, x1 + 10);
    const int rx1 = std::min(upright.width - 1, x1 + ext_w);
    auto ext_dark_frac = [&](int ex0, int ex1) {
        if (ex1 - ex0 < 10) return 0.0f;
        const int sy0 = std::max(0, best_y - 1);
        const int sy1 = std::min(upright.height - 1, best_y + 1);
        int d = 0, c = 0;
        for (int x = ex0; x <= ex1; x += 2) {
            bool hit = false;
            for (int sy = sy0; sy <= sy1; ++sy) {
                if (pixel_luma(upright, x, sy) + 14 <= local_bg) { hit = true; break; }
            }
            if (hit) ++d;
            ++c;
        }
        return (c > 0) ? (static_cast<float>(d) / static_cast<float>(c)) : 0.0f;
    };
    if (ext_dark_frac(lx0, lx1) >= 0.70f || ext_dark_frac(rx0, rx1) >= 0.70f) {
        return false;
    }
    return true;
}

inline bool detect_gap_underline(const img::ImageRGB& upright,
                                 float x1_n, float x2_n, float y1_n, float y2_n,
                                 bool is_leading = false) {
    if (upright.width < 32 || upright.height < 32 || upright.data.empty()) return false;
    const float w_n = x2_n - x1_n;
    if (w_n < 0.032f || w_n > 0.24f) return false;
    const int x0 = std::clamp(static_cast<int>(std::lround((x1_n + 0.005f) * upright.width)), 0, upright.width - 2);
    const int x1 = std::clamp(static_cast<int>(std::lround((x2_n - 0.005f) * upright.width)), x0 + 6, upright.width - 1);
    const int span = x1 - x0 + 1;
    if (span < 10) return false;

    const int top_y0 = std::clamp(static_cast<int>(std::lround(y1_n * upright.height)), 0, upright.height - 2);
    const int scan_y0 = std::clamp(static_cast<int>(std::lround((y1_n + 0.35f * (y2_n - y1_n)) * upright.height)), top_y0 + 3, upright.height - 2);
    const int bot_y1 = std::clamp(static_cast<int>(std::lround((y2_n + 0.25f * (y2_n - y1_n)) * upright.height)), scan_y0 + 2, upright.height - 1);

    // Measure paper luma in upper portion of gap
    std::vector<int> up_samp;
    const int step_x = std::max(1, span / 28);
    const int step_uy = std::max(1, (scan_y0 - top_y0) / 4);
    for (int y = top_y0; y < scan_y0; y += step_uy) {
        for (int x = x0; x <= x1; x += step_x) up_samp.push_back(pixel_luma(upright, x, y));
    }
    if (up_samp.size() < 6) return false;
    std::vector<int> sorted = up_samp;
    const size_t q75 = (sorted.size() * 3) / 4;
    std::nth_element(sorted.begin(), sorted.begin() + q75, sorted.end());
    const int local_bg = sorted[q75];
    if (local_bg < 85) return false;

    // Look for isolated horizontal underline in [scan_y0 .. bot_y1] (using ±1px vertical tolerance for slight page curvature)
    int best_y = -1;
    float best_df = 0.0f;
    for (int y = scan_y0; y <= bot_y1; ++y) {
        const int sy0 = std::max(scan_y0, y - 1);
        const int sy1 = std::min(bot_y1, y + 1);
        int dark = 0, cnt = 0;
        for (int x = x0; x <= x1; x += step_x) {
            bool hit = false;
            for (int sy = sy0; sy <= sy1; ++sy) {
                if (pixel_luma(upright, x, sy) + 14 <= local_bg) { hit = true; break; }
            }
            if (hit) ++dark;
            ++cnt;
        }
        float df = (cnt > 0) ? (static_cast<float>(dark) / static_cast<float>(cnt)) : 0.0f;
        if (df > best_df) { best_df = df; best_y = y; }
    }
    if (best_y < 0 || best_df < 0.58f) return false;

    // Ensure gap above best_y is blank paper (no un-OCR'd or underlined letters above the baseline)
    const int chk_y1 = std::max(top_y0 + 2, best_y - 2);
    const int step_cy = std::max(1, (chk_y1 - top_y0) / 5);
    int chk_dark = 0, chk_cnt = 0;
    for (int y = top_y0; y < chk_y1; y += step_cy) {
        for (int x = x0; x <= x1; x += step_x) {
            if (pixel_luma(upright, x, y) + 18 <= local_bg) ++chk_dark;
            ++chk_cnt;
        }
    }
    if (chk_cnt < 6 || static_cast<float>(chk_dark) / static_cast<float>(chk_cnt) > 0.14f) return false;

    // For leading gaps, reject if a vertical box wall passes through [x0..x1]
    if (is_leading) {
        const int v_y0 = std::max(0, top_y0 - 4);
        const int v_y1 = std::min(upright.height - 1, bot_y1 + 4);
        const int step_vy = std::max(1, (v_y1 - v_y0) / 16);
        for (int x = x0; x <= x1; x += std::max(1, span / 24)) {
            int vd = 0, vc = 0;
            for (int y = v_y0; y <= v_y1; y += step_vy) {
                if (pixel_luma(upright, x, y) + 14 <= local_bg) ++vd;
                ++vc;
            }
            if (vc >= 4 && static_cast<float>(vd) / static_cast<float>(vc) >= 0.72f) {
                return false;
            }
        }
    }

    // Verify underline does NOT span continuously outside the gap (rejects table horizontal borders)
    const int ext_w = std::max(24, static_cast<int>(std::lround(0.08f * upright.width)));
    const int lx0 = std::max(0, x0 - ext_w);
    const int lx1 = std::max(lx0, x0 - 10);
    const int rx0 = std::min(upright.width - 1, x1 + 10);
    const int rx1 = std::min(upright.width - 1, x1 + ext_w);
    auto ext_dark_frac = [&](int ex0, int ex1) {
        if (ex1 - ex0 < 10) return 0.0f;
        const int sy0 = std::max(0, best_y - 1);
        const int sy1 = std::min(upright.height - 1, best_y + 1);
        int d = 0, c = 0;
        for (int x = ex0; x <= ex1; x += 2) {
            bool hit = false;
            for (int sy = sy0; sy <= sy1; ++sy) {
                if (pixel_luma(upright, x, sy) + 14 <= local_bg) { hit = true; break; }
            }
            if (hit) ++d;
            ++c;
        }
        return (c > 0) ? (static_cast<float>(d) / static_cast<float>(c)) : 0.0f;
    };
    if (ext_dark_frac(lx0, lx1) >= (is_leading ? 0.65f : 0.70f) ||
        ext_dark_frac(rx0, rx1) >= (is_leading ? 0.65f : 0.70f)) {
        return false;
    }
    return true;
}

}  // namespace fast_detail

class FastLayoutEngine {
public:
    static std::vector<FastDetectedTable> detect_bordered_tables(const img::ImageRGB& upright) {
        std::vector<FastDetectedTable> tables;
        if (upright.width < 64 || upright.height < 64 || upright.data.empty()) return tables;

        // Downscale by step=2 when max side > 1200 so line-scanning runs in ~8-15 ms
        const int max_side = std::max(upright.width, upright.height);
        const int step = (max_side > 1200) ? 2 : 1;
        const int W = upright.width / step;
        const int H = upright.height / step;
        if (W < 48 || H < 48) return tables;

        std::vector<uint8_t> lum(static_cast<size_t>(W) * H);
        if (step == 1) {
            for (int y = 0; y < H; ++y) {
                const uint8_t* src_row = upright.data.data() + static_cast<size_t>(y) * upright.width * 3;
                uint8_t* dst_row = lum.data() + static_cast<size_t>(y) * W;
                for (int x = 0; x < W; ++x) {
                    const uint8_t* px = src_row + static_cast<size_t>(x) * 3;
                    dst_row[x] = static_cast<uint8_t>((77 * px[0] + 150 * px[1] + 29 * px[2]) >> 8);
                }
            }
        } else {
            // 2x2 min-pooling preserves every 1px border line on odd/even coordinates
            for (int y = 0; y < H; ++y) {
                const uint8_t* r0 = upright.data.data() + static_cast<size_t>(y * 2) * upright.width * 3;
                const uint8_t* r1 = upright.data.data() + static_cast<size_t>(y * 2 + 1) * upright.width * 3;
                uint8_t* dst_row = lum.data() + static_cast<size_t>(y) * W;
                for (int x = 0; x < W; ++x) {
                    const size_t x0 = static_cast<size_t>(x * 2) * 3;
                    const size_t x1 = x0 + 3;
                    uint8_t l00 = static_cast<uint8_t>((77 * r0[x0] + 150 * r0[x0 + 1] + 29 * r0[x0 + 2]) >> 8);
                    uint8_t l01 = static_cast<uint8_t>((77 * r0[x1] + 150 * r0[x1 + 1] + 29 * r0[x1 + 2]) >> 8);
                    uint8_t l10 = static_cast<uint8_t>((77 * r1[x0] + 150 * r1[x0 + 1] + 29 * r1[x0 + 2]) >> 8);
                    uint8_t l11 = static_cast<uint8_t>((77 * r1[x1] + 150 * r1[x1 + 1] + 29 * r1[x1 + 2]) >> 8);
                    dst_row[x] = std::min(std::min(l00, l01), std::min(l10, l11));
                }
            }
        }

        // Estimate 75th-percentile background luma so dimly-lit camera photos work like white PDFs
        std::vector<uint8_t> lum_samp;
        lum_samp.reserve(1024);
        const int sy = std::max(1, H / 16);
        const int sx = std::max(1, W / 16);
        for (int y = 0; y < H; y += sy) {
            const uint8_t* r = lum.data() + static_cast<size_t>(y) * W;
            for (int x = 0; x < W; x += sx) lum_samp.push_back(r[x]);
        }
        int bg_lum = 250;
        if (!lum_samp.empty()) {
            const size_t q75 = (lum_samp.size() * 3) / 4;
            std::nth_element(lum_samp.begin(), lum_samp.begin() + q75, lum_samp.end());
            bg_lum = lum_samp[q75];
        }
        const int upper_lim = std::max(40, std::min(224, bg_lum - 4));
        const int bg_margin = (bg_lum >= 230) ? 7 : 8;

        // Edge-only rule mask: require orthogonal contrast against local neighbor so
        // solid gray/dark shaded header bars do not turn into 20 phantom columns.
        std::vector<uint8_t> h_mask(static_cast<size_t>(W) * H, 0);
        std::vector<uint8_t> v_mask(static_cast<size_t>(W) * H, 0);
        for (int y = 0; y < H; ++y) {
            const int y_up = std::max(0, y - 4);
            const int y_dn = std::min(H - 1, y + 4);
            const uint8_t* r = lum.data() + static_cast<size_t>(y) * W;
            const uint8_t* rup = lum.data() + static_cast<size_t>(y_up) * W;
            const uint8_t* rdn = lum.data() + static_cast<size_t>(y_dn) * W;
            for (int x = 0; x < W; ++x) {
                const uint8_t v = r[x];
                if (v >= upper_lim) continue;
                const int x_l = std::max(0, x - 4);
                const int x_r = std::min(W - 1, x + 4);
                const int v_bg = (static_cast<int>(rup[x]) + static_cast<int>(rdn[x])) >> 1;
                const int h_bg = (static_cast<int>(r[x_l]) + static_cast<int>(r[x_r])) >> 1;
                if (v + bg_margin <= v_bg) h_mask[static_cast<size_t>(y) * W + x] = 1;
                if (v + bg_margin <= h_bg) v_mask[static_cast<size_t>(y) * W + x] = 1;
            }
        }

        const int min_hlen = std::max(40, static_cast<int>(0.11f * W));
        const int min_tbl_vlen = std::max(18, static_cast<int>(0.025f * H));
        const int min_vlen = std::max(10, static_cast<int>(0.015f * H));
        constexpr int max_gap = 2;

        std::vector<fast_detail::LineSeg> raw_h, raw_v;
        // Scan horizontal runs
        for (int y = 0; y < H; ++y) {
            const uint8_t* rm = h_mask.data() + static_cast<size_t>(y) * W;
            int x = 0;
            while (x < W) {
                if (!rm[x]) { ++x; continue; }
                int x1 = x, last_on = x, gap = 0;
                ++x;
                while (x < W) {
                    if (rm[x]) {
                        last_on = x;
                        gap = 0;
                    } else if (++gap > max_gap) {
                        break;
                    }
                    ++x;
                }
                if (last_on - x1 + 1 >= min_hlen) {
                    raw_h.push_back({y, x1, last_on, -1});
                }
            }
        }
        // Scan vertical runs
        for (int x = 0; x < W; ++x) {
            int y = 0;
            while (y < H) {
                if (!v_mask[static_cast<size_t>(y) * W + x]) { ++y; continue; }
                int y1 = y, last_on = y, gap = 0;
                ++y;
                while (y < H) {
                    if (v_mask[static_cast<size_t>(y) * W + x]) {
                        last_on = y;
                        gap = 0;
                    } else if (++gap > max_gap) {
                        break;
                    }
                    ++y;
                }
                if (last_on - y1 + 1 >= min_vlen) {
                    raw_v.push_back({x, y1, last_on, -1});
                }
            }
        }

        auto merge_parallel = [](std::vector<fast_detail::LineSeg>& segs, int coord_tol, int span_tol) -> std::vector<fast_detail::LineSeg> {
            if (segs.empty()) return {};
            std::sort(segs.begin(), segs.end(), [](const auto& p, const auto& q) {
                if (p.coord != q.coord) return p.coord < q.coord;
                return p.a < q.a;
            });
            std::vector<bool> used(segs.size(), false);
            std::vector<fast_detail::LineSeg> merged;
            for (size_t i = 0; i < segs.size(); ++i) {
                if (used[i]) continue;
                int c_sum = segs[i].coord, c_cnt = 1;
                int a_min = segs[i].a, b_max = segs[i].b;
                used[i] = true;
                for (size_t j = i + 1; j < segs.size(); ++j) {
                    if (used[j]) continue;
                    if (segs[j].coord - segs[i].coord > coord_tol) break;
                    if (std::max(a_min, segs[j].a) <= std::min(b_max, segs[j].b) + span_tol) {
                        c_sum += segs[j].coord;
                        ++c_cnt;
                        a_min = std::min(a_min, segs[j].a);
                        b_max = std::max(b_max, segs[j].b);
                        used[j] = true;
                    }
                }
                merged.push_back({c_sum / c_cnt, a_min, b_max, -1});
            }
            return merged;
        };

        auto h_lines = merge_parallel(raw_h, 3, 4);
        auto v_lines_all = merge_parallel(raw_v, 3, 4);
        if (h_lines.size() < 2 || v_lines_all.size() < 2) return tables;

        const float fw = static_cast<float>(W);
        const float fh = static_cast<float>(H);
        std::vector<bool> used_h(h_lines.size(), false);
        std::vector<bool> used_v(v_lines_all.size(), false);

        auto run_component_pass = [&](bool callout_pass, int min_vl, int corner_tol) {
            const int nh = static_cast<int>(h_lines.size());
            const int nv = static_cast<int>(v_lines_all.size());
            std::vector<int> parent(nh + nv);
            std::iota(parent.begin(), parent.end(), 0);
            auto find_p = [&](int x) {
                while (parent[x] != x) {
                    parent[x] = parent[parent[x]];
                    x = parent[x];
                }
                return x;
            };
            auto unite = [&](int x, int y) {
                int px = find_p(x), py = find_p(y);
                if (px != py) parent[py] = px;
            };

            for (int hi = 0; hi < nh; ++hi) {
                if (callout_pass && used_h[hi]) continue;
                const auto& hl = h_lines[hi];
                for (int vi = 0; vi < nv; ++vi) {
                    if (callout_pass && used_v[vi]) continue;
                    const auto& vl = v_lines_all[vi];
                    if ((vl.b - vl.a + 1) < min_vl) continue;
                    if (vl.coord >= hl.a - corner_tol && vl.coord <= hl.b + corner_tol &&
                        hl.coord >= vl.a - corner_tol && hl.coord <= vl.b + corner_tol) {
                        unite(hi, nh + vi);
                    }
                }
            }

            std::vector<int> comp_ids;
            for (int i = 0; i < nh + nv; ++i) comp_ids.push_back(find_p(i));
            std::sort(comp_ids.begin(), comp_ids.end());
            comp_ids.erase(std::unique(comp_ids.begin(), comp_ids.end()), comp_ids.end());

            for (int cid : comp_ids) {
                std::vector<fast_detail::LineSeg> ch, cv;
                std::vector<int> ch_idx, cv_idx;
                for (int hi = 0; hi < nh; ++hi) {
                    if (find_p(hi) == cid && !(callout_pass && used_h[hi])) {
                        ch.push_back(h_lines[hi]);
                        ch_idx.push_back(hi);
                    }
                }
                for (int vi = 0; vi < nv; ++vi) {
                    if (find_p(nh + vi) == cid && !(callout_pass && used_v[vi]) &&
                        (v_lines_all[vi].b - v_lines_all[vi].a + 1) >= min_vl) {
                        cv.push_back(v_lines_all[vi]);
                        cv_idx.push_back(vi);
                    }
                }
                if (ch.size() < 2 || cv.size() < 2) continue;

                int bx1 = W, by1 = H, bx2 = 0, by2 = 0;
                std::vector<int> raw_ys, raw_xs;
                for (const auto& hl : ch) {
                    raw_ys.push_back(hl.coord);
                    bx1 = std::min(bx1, hl.a);
                    bx2 = std::max(bx2, hl.b);
                    by1 = std::min(by1, hl.coord);
                    by2 = std::max(by2, hl.coord);
                }
                for (const auto& vl : cv) {
                    raw_xs.push_back(vl.coord);
                    bx1 = std::min(bx1, vl.coord);
                    bx2 = std::max(bx2, vl.coord);
                    by1 = std::min(by1, vl.a);
                    by2 = std::max(by2, vl.b);
                }

                const float box_w = static_cast<float>(bx2 - bx1) / fw;
                const float box_h = static_cast<float>(by2 - by1) / fh;
                const float area_norm = box_w * box_h;
                if (area_norm < 0.004f) continue;

                auto ys = fast_detail::cluster_coords(raw_ys, 6, fh);
                auto xs_raw = fast_detail::cluster_coords(raw_xs, 6, fw);
                if (ys.size() < 2 || xs_raw.size() < 2) continue;

                std::vector<float> xs;
                const float tbl_h_norm = std::max(1e-4f, ys.back() - ys.front());
                const float xt_prune = 7.0f / fw;
                for (size_t xi = 0; xi < xs_raw.size(); ++xi) {
                    if (xi == 0 || xi + 1 == xs_raw.size()) {
                        xs.push_back(xs_raw[xi]);
                        continue;
                    }
                    float total_v_cov = 0.0f;
                    for (const auto& vl : cv) {
                        if (std::fabs(static_cast<float>(vl.coord) / fw - xs_raw[xi]) <= xt_prune) {
                            const float ov = std::min(ys.back(), static_cast<float>(vl.b) / fh)
                                           - std::max(ys.front(), static_cast<float>(vl.a) / fh);
                            if (ov > 0.0f) total_v_cov += ov;
                        }
                    }
                    if (total_v_cov >= 0.30f * tbl_h_norm) xs.push_back(xs_raw[xi]);
                }
                if (xs.size() < 2) continue;

                const int R = static_cast<int>(ys.size()) - 1;
                const int C = static_cast<int>(xs.size()) - 1;
                if (R > 64 || C > 24) continue;
                const bool is_callout = (R == 1 && C == 1);
                if (!callout_pass && is_callout) continue;
                if (callout_pass && !is_callout) continue;
                if (is_callout) {
                    if (box_w < 0.16f || box_w > 0.94f || box_h < 0.018f || box_h > 0.38f) continue;
                    if (box_w > 0.55f && box_h < 0.032f) continue;
                    // Reject if inside any already detected multi-cell table
                    const float cx_m = 0.5f * (xs.front() + xs.back());
                    const float cy_m = 0.5f * (ys.front() + ys.back());
                    bool inside_tbl = false;
                    for (const auto& existing : tables) {
                        if (!existing.is_callout &&
                            cx_m >= existing.bbox[0] && cx_m <= existing.bbox[2] &&
                            cy_m >= existing.bbox[1] && cy_m <= existing.bbox[3]) {
                            inside_tbl = true;
                            break;
                        }
                    }
                    if (inside_tbl) continue;
                } else {
                    if (area_norm < 0.01f) continue;
                }

                std::vector<std::vector<bool>> has_vsep(R, std::vector<bool>(C + 1, false));
                std::vector<std::vector<bool>> has_hsep(R + 1, std::vector<bool>(C, false));
                const float xt = 7.0f / fw;
                const float yt = 7.0f / fh;

                for (int r = 0; r < R; ++r) {
                    const float y_top = ys[r], y_bot = ys[r + 1];
                    const float span_y = std::max(1e-4f, y_bot - y_top);
                    for (int c = 0; c <= C; ++c) {
                        const float x_pos = xs[c];
                        float max_cov = 0.0f;
                        for (const auto& vl : cv) {
                            if (std::fabs(static_cast<float>(vl.coord) / fw - x_pos) <= xt) {
                                const float ov = std::min(y_bot, static_cast<float>(vl.b) / fh)
                                               - std::max(y_top, static_cast<float>(vl.a) / fh);
                                max_cov = std::max(max_cov, ov);
                            }
                        }
                        if (max_cov >= 0.45f * span_y) has_vsep[r][c] = true;
                    }
                }
                for (int r = 0; r <= R; ++r) {
                    const float y_pos = ys[r];
                    for (int c = 0; c < C; ++c) {
                        const float x_l = xs[c], x_r = xs[c + 1];
                        const float span_x = std::max(1e-4f, x_r - x_l);
                        float max_cov = 0.0f;
                        for (const auto& hl : ch) {
                            if (std::fabs(static_cast<float>(hl.coord) / fh - y_pos) <= yt) {
                                const float ov = std::min(x_r, static_cast<float>(hl.b) / fw)
                                               - std::max(x_l, static_cast<float>(hl.a) / fw);
                                max_cov = std::max(max_cov, ov);
                            }
                        }
                        if (max_cov >= 0.45f * span_x) has_hsep[r][c] = true;
                    }
                }

                FastDetectedTable dt;
                dt.bbox[0] = xs.front();
                dt.bbox[1] = ys.front();
                dt.bbox[2] = xs.back();
                dt.bbox[3] = ys.back();
                dt.num_rows = R;
                dt.num_cols = C;
                dt.is_callout = is_callout;

                std::vector<std::vector<bool>> vis(R, std::vector<bool>(C, false));
                for (int r = 0; r < R; ++r) {
                    for (int c = 0; c < C; ++c) {
                        if (vis[r][c]) continue;
                        int cs = 1;
                        while (c + cs < C && !has_vsep[r][c + cs] && !vis[r][c + cs]) ++cs;
                        int rs = 1;
                        while (r + rs < R) {
                            bool ok_down = true;
                            for (int k = 0; k < cs; ++k) {
                                if (has_hsep[r + rs][c + k] || vis[r + rs][c + k]) {
                                    ok_down = false;
                                    break;
                                }
                            }
                            if (!ok_down) break;
                            ++rs;
                        }
                        for (int rr = r; rr < r + rs; ++rr) {
                            for (int cc = c; cc < c + cs; ++cc) vis[rr][cc] = true;
                        }
                        dt.cells.push_back({r, c, rs, cs, xs[c], ys[r], xs[c + cs], ys[r + rs]});
                    }
                }
                if (!is_callout && C == 2 && R >= 6) {
                    int multi_rs = 0;
                    for (const auto& cell : dt.cells) {
                        if (cell.rowspan >= 2) ++multi_rs;
                    }
                    if (multi_rs >= 3 && multi_rs * 3 >= static_cast<int>(dt.cells.size())) continue;
                }
                for (int hi : ch_idx) used_h[hi] = true;
                for (int vi : cv_idx) used_v[vi] = true;
                tables.push_back(std::move(dt));
            }
        };

        // Pass 1: Strict multi-cell bordered tables (stable corner_tol=6, min_tbl_vlen)
        run_component_pass(false, min_tbl_vlen, 6);
        // Pass 2: Standalone rounded/rectangular 1x1 Callout boxes (relaxed corner_tol=9, shorter min_vlen)
        run_component_pass(true, min_vlen, 9);

        std::sort(tables.begin(), tables.end(), [](const auto& a, const auto& b) {
            if (std::fabs(a.bbox[1] - b.bbox[1]) > 0.03f) return a.bbox[1] < b.bbox[1];
            return a.bbox[0] < b.bbox[0];
        });
        return tables;
    }

    static std::string format_from_text_result(
            const img::ImageRGB& orig_img,
            const text::OcrPageResult& text_res,
            int* out_blocks = nullptr,
            const DocLayoutEngine* layout_engine = nullptr,
            qtensor::PersistentThreadPool* pool = nullptr,
            const TableStructureEngine* table_engine = nullptr,
            const std::vector<LayoutDet>* precomputed_ai_dets = nullptr) {
        if (out_blocks) *out_blocks = 0;
        if (text_res.lines.empty()) return text_res.markdown;

        img::ImageRGB upright_img = (text_res.rotation_deg != 0)
                ? img::rotate_cw(orig_img, text_res.rotation_deg)
                : orig_img;

        std::vector<LayoutDet> ai_dets;
        if (precomputed_ai_dets) {
            ai_dets = *precomputed_ai_dets;
        } else if (layout_engine && layout_engine->is_loaded()) {
            if (pool) {
                img::ImageRGB ai_img = text::TextOcrEngine::preprocess_for_layout(upright_img, *pool);
                ai_dets = layout_engine->detect(ai_img, *pool);
            } else {
                qtensor::PersistentThreadPool local_pool(2);
                img::ImageRGB ai_img = text::TextOcrEngine::preprocess_for_layout(upright_img, local_pool);
                ai_dets = layout_engine->detect(ai_img, local_pool);
            }
        }
        auto ai_cov_of_box = [](float ax1, float ay1, float ax2, float ay2, const LayoutDet& d) {
            const float ix = std::max(0.0f, std::min(ax2, d.x2) - std::max(ax1, d.x1));
            const float iy = std::max(0.0f, std::min(ay2, d.y2) - std::max(ay1, d.y1));
            const float area = std::max(1e-6f, (ax2 - ax1) * (ay2 - ay1));
            return (ix * iy) / area;
        };

        // Identify true side-by-side AI column regions so cross-column lines never fuse
        bool has_ai_gutter = false;
        float ai_gutter_x = 0.5f, ai_col_y1 = 1.0f, ai_col_y2 = 0.0f;
        if (!ai_dets.empty()) {
            std::vector<const LayoutDet*> col_cands;
            for (const auto& d : ai_dets) {
                const bool is_col_cls = (d.cls_id == doc_cls::TEXT || d.cls_id == doc_cls::ABSTRACT ||
                                         d.cls_id == doc_cls::REFERENCE || d.cls_id == doc_cls::ASIDE_TEXT ||
                                         d.cls_id == doc_cls::CONTENT || d.cls_id == doc_cls::PARAGRAPH_TITLE ||
                                         d.cls_id == doc_cls::TABLE_TITLE || d.cls_id == doc_cls::FORMULA);
                const float w = d.x2 - d.x1;
                if (is_col_cls && d.score >= 0.35f && w >= 0.18f && w <= 0.54f) {
                    col_cands.push_back(&d);
                }
            }
            std::vector<float> left_max_x, right_min_x;
            for (size_t i = 0; i < col_cands.size(); ++i) {
                for (size_t j = i + 1; j < col_cands.size(); ++j) {
                    const LayoutDet* a = col_cands[i];
                    const LayoutDet* b = col_cands[j];
                    if (a->x1 > b->x1) std::swap(a, b);
                    const float ov_x = std::min(a->x2, b->x2) - std::max(a->x1, b->x1);
                    const float ov_y = std::min(a->y2, b->y2) - std::max(a->y1, b->y1);
                    const float min_h = std::max(0.01f, std::min(a->y2 - a->y1, b->y2 - b->y1));
                    if (ov_x < 0.02f && ov_y >= 0.25f * min_h && (b->x1 - a->x2) >= 0.015f) {
                        left_max_x.push_back(a->x2);
                        right_min_x.push_back(b->x1);
                        ai_col_y1 = std::min(ai_col_y1, std::min(a->y1, b->y1));
                        ai_col_y2 = std::max(ai_col_y2, std::max(a->y2, b->y2));
                    }
                }
            }
            if (!left_max_x.empty()) {
                std::sort(left_max_x.begin(), left_max_x.end());
                std::sort(right_min_x.begin(), right_min_x.end());
                const float lx = left_max_x[left_max_x.size() / 2];
                const float rx = right_min_x[right_min_x.size() / 2];
                if (rx - lx >= 0.01f) {
                    has_ai_gutter = true;
                    ai_gutter_x = 0.5f * (lx + rx);
                }
            }
        }

        const float up_w = static_cast<float>(std::max(1, upright_img.width));
        const float up_h = static_cast<float>(std::max(1, upright_img.height));
        const float orig_w = static_cast<float>(std::max(1, orig_img.width));
        const float orig_h = static_cast<float>(std::max(1, orig_img.height));

        std::vector<FastLayoutNormLine> nlines;
        nlines.reserve(text_res.lines.size());
        std::vector<float> heights;
        heights.reserve(text_res.lines.size());
        std::vector<float> angles;
        angles.reserve(text_res.lines.size());

        auto xform_pt = [&](float ox, float oy, float& ux, float& uy) {
            ux = ox; uy = oy;
            if (text_res.rotation_deg == 90) { ux = (orig_h - 1.0f) - oy; uy = ox; }
            else if (text_res.rotation_deg == 180) { ux = (orig_w - 1.0f) - ox; uy = (orig_h - 1.0f) - oy; }
            else if (text_res.rotation_deg == 270) { ux = oy; uy = (orig_w - 1.0f) - ox; }
        };

        for (size_t i = 0; i < text_res.lines.size(); ++i) {
            const auto& ln = text_res.lines[i];
            float min_x = 1e9f, min_y = 1e9f, max_x = -1e9f, max_y = -1e9f;
            for (int k = 0; k < 4; ++k) {
                float ux, uy;
                xform_pt(ln.box[k].x, ln.box[k].y, ux, uy);
                min_x = std::min(min_x, ux / up_w);
                max_x = std::max(max_x, ux / up_w);
                min_y = std::min(min_y, uy / up_h);
                max_y = std::max(max_y, uy / up_h);
            }
            float ux0, uy0, ux1, uy1;
            xform_pt(ln.box[0].x, ln.box[0].y, ux0, uy0);
            xform_pt(ln.box[1].x, ln.box[1].y, ux1, uy1);
            const float dx_px = ux1 - ux0;
            const float dy_px = uy1 - uy0;

            FastLayoutNormLine nl;
            nl.idx = i;
            nl.raw_x1 = std::clamp(min_x, 0.0f, 1.0f);
            nl.raw_y1 = std::clamp(min_y, 0.0f, 1.0f);
            nl.raw_x2 = std::clamp(max_x, 0.0f, 1.0f);
            nl.raw_y2 = std::clamp(max_y, 0.0f, 1.0f);
            nl.x1 = nl.raw_x1;
            nl.y1 = nl.raw_y1;
            nl.x2 = nl.raw_x2;
            nl.y2 = nl.raw_y2;
            nl.cx = 0.5f * (nl.x1 + nl.x2);
            nl.cy = 0.5f * (nl.y1 + nl.y2);
            nl.d_cy = nl.cy;
            nl.h = std::max(0.004f, nl.y2 - nl.y1);
            if (dx_px >= 0.08f * up_w && dx_px >= 2.5f * (nl.h * up_h)) {
                const float th = std::atan2(dy_px, dx_px);
                if (std::fabs(th) <= 0.22f) angles.push_back(th);
            }
            nl.row = ln.row;
            if (has_ai_gutter && nl.cy >= ai_col_y1 - 0.01f && nl.cy <= ai_col_y2 + 0.01f) {
                const bool crosses = (nl.x1 < ai_gutter_x - 0.03f && nl.x2 > ai_gutter_x + 0.03f);
                if (!crosses) {
                    nl.ai_col_id = (nl.cx < ai_gutter_x) ? 0 : 1;
                }
            }
            nl.conf = ln.confidence;
            nl.text = fast_detail::fix_math_inequality_context(ln.text);
            if (fast_detail::is_logo_junk(nl.text)) nl.suppressed = true;
            if (!nl.suppressed && !ai_dets.empty()) {
                for (const auto& d : ai_dets) {
                    const float da = std::max(0.0f, d.x2 - d.x1) * std::max(0.0f, d.y2 - d.y1);
                    const bool is_seal_hf = (d.cls_id == doc_cls::SEAL && d.score >= 0.45f) ||
                                            ((d.cls_id == doc_cls::HEADER_IMAGE || d.cls_id == doc_cls::FOOTER_IMAGE) &&
                                             d.score >= 0.50f && da < 0.25f);
                    if (nl.conf < 0.86f && is_seal_hf && ai_cov_of_box(nl.x1, nl.y1, nl.x2, nl.y2, d) >= 0.70f) {
                        nl.suppressed = true;
                        break;
                    }
                    const bool is_img_chart = (d.cls_id == doc_cls::IMAGE || d.cls_id == doc_cls::CHART) &&
                                              d.score >= 0.65f && da < 0.35f;
                    if (nl.conf < 0.78f && is_img_chart && ai_cov_of_box(nl.x1, nl.y1, nl.x2, nl.y2, d) >= 0.70f) {
                        bool protected_caption = false;
                        for (const auto& d2 : ai_dets) {
                            if ((d2.cls_id == doc_cls::FIGURE_TITLE || d2.cls_id == doc_cls::CHART_TITLE ||
                                 d2.cls_id == doc_cls::TABLE) && d2.score >= 0.35f &&
                                ai_cov_of_box(nl.x1, nl.y1, nl.x2, nl.y2, d2) >= 0.35f) {
                                protected_caption = true;
                                break;
                            }
                        }
                        if (!protected_caption) {
                            nl.suppressed = true;
                            break;
                        }
                    }
                }
            }
            heights.push_back(nl.h);
            nlines.push_back(std::move(nl));
        }

        // Global baseline deskew: transform cy -> d_cy and shift y1/y2 into page-intrinsic coordinates
        if (angles.size() >= 3) {
            std::sort(angles.begin(), angles.end());
            const float page_theta = std::clamp(angles[angles.size() / 2], -0.21f, 0.21f);
            if (std::fabs(page_theta) >= 0.006f) {
                const float c_th = std::cos(page_theta);
                const float s_th = std::sin(page_theta);
                for (auto& nl : nlines) {
                    const float rx = (nl.cx - 0.5f) * up_w;
                    const float ry = (nl.cy - 0.5f) * up_h;
                    const float dcx = 0.5f + (rx * c_th + ry * s_th) / up_w;
                    const float dcy = 0.5f + (-rx * s_th + ry * c_th) / up_h;
                    const float dy = dcy - nl.cy;
                    const float half_w = 0.5f * (nl.raw_x2 - nl.raw_x1);
                    nl.d_cy = dcy;
                    nl.cy = dcy;
                    nl.cx = dcx;
                    nl.x1 = std::clamp(dcx - half_w, 0.0f, 1.0f);
                    nl.x2 = std::clamp(dcx + half_w, 0.0f, 1.0f);
                    nl.y1 = std::clamp(nl.raw_y1 + dy, 0.0f, 1.0f);
                    nl.y2 = std::clamp(nl.raw_y2 + dy, 0.0f, 1.0f);
                }
            }
        }

        std::sort(heights.begin(), heights.end());
        const float hmed = heights.empty() ? 0.018f : heights[heights.size() / 2];

        // Suppress isolated tiny stain / watermark noise boxes (never dropping table digits)
        for (auto& nl : nlines) {
            if (nl.suppressed) continue;
            if (nl.h < 0.72f * hmed && (nl.x2 - nl.x1) < 0.08f &&
                fast_detail::is_short_non_integer_text(nl.text, 4)) {
                nl.suppressed = true;
            }
        }

        struct BlockChunk {
            float y1 = 0.0f;
            float x1 = 0.0f;
            float bbox[4] = {0.0f, 0.0f, 1.0f, 1.0f};
            std::string cls = "Text";
            std::string body;
            int ai_col_id = -1;
        };
        std::vector<BlockChunk> chunks;

        // 1) Detect pixel-exact bordered tables and enclosed 1x1 Callout boxes first (zero latency, exact grid)
        auto tables = detect_bordered_tables(upright_img);
        std::vector<LayoutDet> extra_ai_tables;
        constexpr float cell_tol = 0.008f;
        for (const auto& tbl : tables) {
            if (tbl.is_callout) {
                std::vector<size_t> box_lines;
                for (size_t li = 0; li < nlines.size(); ++li) {
                    if (nlines[li].used || nlines[li].suppressed || nlines[li].conf < 0.60f) continue;
                    const float lx = 0.5f * (nlines[li].raw_x1 + nlines[li].raw_x2);
                    const float ly = 0.5f * (nlines[li].raw_y1 + nlines[li].raw_y2);
                    const float line_w = std::max(1e-4f, nlines[li].raw_x2 - nlines[li].raw_x1);
                    const float ix = std::max(0.0f, std::min(nlines[li].raw_x2, tbl.bbox[2] + 0.012f) -
                                                     std::max(nlines[li].raw_x1, tbl.bbox[0] - 0.012f));
                    if (lx >= tbl.bbox[0] - 0.008f && lx <= tbl.bbox[2] + 0.008f &&
                        ly >= tbl.bbox[1] - 0.008f && ly <= tbl.bbox[3] + 0.008f &&
                        ix / line_w >= 0.45f) {
                        box_lines.push_back(li);
                    }
                }
                if (box_lines.empty()) continue;
                for (size_t li : box_lines) nlines[li].used = true;
                std::sort(box_lines.begin(), box_lines.end(), [&](size_t a, size_t b) {
                    const float ov_y = std::min(nlines[a].y2, nlines[b].y2) - std::max(nlines[a].y1, nlines[b].y1);
                    const float min_h = std::min(nlines[a].h, nlines[b].h);
                    if (ov_y >= 0.40f * min_h || std::fabs(nlines[a].d_cy - nlines[b].d_cy) <= 0.45f * hmed) {
                        return nlines[a].x1 < nlines[b].x1;
                    }
                    return nlines[a].d_cy < nlines[b].d_cy;
                });
                std::string body;
                size_t k = 0;
                while (k < box_lines.size()) {
                    std::string row_txt = nlines[box_lines[k]].text;
                    float row_y1 = nlines[box_lines[k]].raw_y1;
                    float row_y2 = nlines[box_lines[k]].raw_y2;
                    float last_x2 = nlines[box_lines[k]].raw_x2;
                    float cur_dcy = nlines[box_lines[k]].d_cy;
                    float cur_h = nlines[box_lines[k]].h;
                    size_t row_end = k + 1;
                    {
                        float cy1 = row_y1, cy2 = row_y2, lx2 = last_x2;
                        while (row_end < box_lines.size()) {
                            const auto& nk = nlines[box_lines[row_end]];
                            const float ov_y = std::min(cy2, nk.raw_y2) - std::max(cy1, nk.raw_y1);
                            const bool same_row = (ov_y >= 0.35f * std::min(cur_h, nk.h)) ||
                                                  (std::fabs(nk.d_cy - cur_dcy) <= 0.45f * hmed && nk.x1 > lx2 - 0.01f);
                            if (!same_row) break;
                            lx2 = std::max(lx2, nk.raw_x2);
                            cy1 = std::min(cy1, nk.raw_y1);
                            cy2 = std::max(cy2, nk.raw_y2);
                            ++row_end;
                        }
                    }
                    const bool multi_col_row = ((row_end - k) >= 4);
                    ++k;
                    while (k < row_end) {
                        const auto& nk = nlines[box_lines[k]];
                        const bool choice_gap = multi_col_row ||
                                                (fast_detail::starts_choice_marker(row_txt) &&
                                                 fast_detail::starts_choice_marker(nk.text));
                        const bool has_blank = !choice_gap &&
                                               fast_detail::detect_gap_underline(
                                                       upright_img, last_x2, nk.raw_x1,
                                                       std::min(row_y1, nk.raw_y1),
                                                       std::max(row_y2, nk.raw_y2));
                        row_txt += has_blank ? " ______ " : " ";
                        row_txt += nk.text;
                        last_x2 = std::max(last_x2, nk.raw_x2);
                        row_y1 = std::min(row_y1, nk.raw_y1);
                        row_y2 = std::max(row_y2, nk.raw_y2);
                        ++k;
                    }
                    if (!body.empty()) body.push_back('\n');
                    body += row_txt;
                }
                chunks.push_back({tbl.bbox[1], tbl.bbox[0], {tbl.bbox[0], tbl.bbox[1], tbl.bbox[2], tbl.bbox[3]}, "Callout", std::move(body)});
                continue;
            }

            if (table_engine && table_engine->is_loaded()) {
                bool skip_partial_tbl = false;
                const float tbl_w = std::max(1e-4f, tbl.bbox[2] - tbl.bbox[0]);
                const float tbl_h = std::max(1e-4f, tbl.bbox[3] - tbl.bbox[1]);
                for (const auto& d : ai_dets) {
                    if (d.cls_id != doc_cls::TABLE || d.score < 0.30f) continue;
                    const float d_w = std::max(1e-4f, d.x2 - d.x1);
                    const float d_h = std::max(1e-4f, d.y2 - d.y1);
                    const float ix = std::max(0.0f, std::min(tbl.bbox[2], d.x2) - std::max(tbl.bbox[0], d.x1));
                    const float iy = std::max(0.0f, std::min(tbl.bbox[3], d.y2) - std::max(tbl.bbox[1], d.y1));
                    const float overlap_of_tbl = (ix * iy) / (tbl_w * tbl_h);
                    if (overlap_of_tbl >= 0.65f && (tbl_w < 0.72f * d_w || tbl_h < 0.72f * d_h)) {
                        int outside_in_d = 0;
                        for (size_t li = 0; li < nlines.size(); ++li) {
                            if (nlines[li].used || nlines[li].suppressed || nlines[li].conf < 0.60f) continue;
                            const float lx = 0.5f * (nlines[li].raw_x1 + nlines[li].raw_x2);
                            const float ly = 0.5f * (nlines[li].raw_y1 + nlines[li].raw_y2);
                            const bool in_d = (lx >= d.x1 - 0.012f && lx <= d.x2 + 0.012f &&
                                               ly >= d.y1 - 0.012f && ly <= d.y2 + 0.012f);
                            const bool in_tbl = (lx >= tbl.bbox[0] - 0.008f && lx <= tbl.bbox[2] + 0.008f &&
                                                 ly >= tbl.bbox[1] - 0.008f && ly <= tbl.bbox[3] + 0.008f);
                            if (in_d && !in_tbl) ++outside_in_d;
                        }
                        if (outside_in_d >= 4) {
                            skip_partial_tbl = true;
                            break;
                        }
                    }
                }
                if (!skip_partial_tbl && tbl_w < 0.65f && tbl_h >= 0.25f) {
                    int right_cnt = 0;
                    float right_min_y = 1.0f, right_max_y = 0.0f, right_max_x2 = tbl.bbox[2];
                    for (size_t li = 0; li < nlines.size(); ++li) {
                        if (nlines[li].used || nlines[li].suppressed || nlines[li].conf < 0.60f) continue;
                        const float ly = 0.5f * (nlines[li].raw_y1 + nlines[li].raw_y2);
                        if (ly >= tbl.bbox[1] - 0.01f && ly <= tbl.bbox[3] + 0.01f &&
                            nlines[li].raw_x1 >= tbl.bbox[2] - 0.01f) {
                            ++right_cnt;
                            right_min_y = std::min(right_min_y, nlines[li].raw_y1);
                            right_max_y = std::max(right_max_y, nlines[li].raw_y2);
                            right_max_x2 = std::max(right_max_x2, nlines[li].raw_x2);
                        }
                    }
                    if (right_cnt >= 6 && (right_max_y - right_min_y) >= 0.50f * tbl_h) {
                        LayoutDet syn{};
                        syn.cls_id = doc_cls::TABLE;
                        syn.score = 0.90f;
                        syn.x1 = tbl.bbox[0];
                        syn.y1 = std::min(tbl.bbox[1], right_min_y);
                        syn.x2 = std::min(1.0f, right_max_x2 + 0.01f);
                        syn.y2 = std::max(tbl.bbox[3], right_max_y);
                        extra_ai_tables.push_back(syn);
                        skip_partial_tbl = true;
                    }
                }
                if (skip_partial_tbl) continue;
            }

            std::vector<std::vector<size_t>> cell_lines(tbl.cells.size());
            std::vector<size_t> matched_lines;

            for (size_t li = 0; li < nlines.size(); ++li) {
                if (nlines[li].used || nlines[li].suppressed) continue;
                const float lx = 0.5f * (nlines[li].raw_x1 + nlines[li].raw_x2);
                const float ly = 0.5f * (nlines[li].raw_y1 + nlines[li].raw_y2);
                if (lx < tbl.bbox[0] - 0.015f || lx > tbl.bbox[2] + 0.015f ||
                    ly < tbl.bbox[1] - 0.015f || ly > tbl.bbox[3] + 0.015f) {
                    continue;
                }
                int best_c = -1;
                float best_dist = 1e9f;
                for (size_t ci = 0; ci < tbl.cells.size(); ++ci) {
                    const auto& c = tbl.cells[ci];
                    if (lx >= c.x1 - cell_tol && lx <= c.x2 + cell_tol &&
                        ly >= c.y1 - cell_tol && ly <= c.y2 + cell_tol) {
                        float d = std::fabs(lx - 0.5f * (c.x1 + c.x2)) + std::fabs(ly - 0.5f * (c.y1 + c.y2));
                        if (d < best_dist) {
                            best_dist = d;
                            best_c = static_cast<int>(ci);
                        }
                    }
                }
                if (best_c >= 0) {
                    cell_lines[best_c].push_back(li);
                    matched_lines.push_back(li);
                }
            }
            size_t non_empty_cells = 0;
            std::vector<int> row_nonempty_cnt(std::max(1, tbl.num_rows), 0);
            for (size_t ci = 0; ci < tbl.cells.size(); ++ci) {
                if (!cell_lines[ci].empty()) {
                    ++non_empty_cells;
                    if (tbl.cells[ci].r0 >= 0 && tbl.cells[ci].r0 < tbl.num_rows) {
                        ++row_nonempty_cnt[tbl.cells[ci].r0];
                    }
                }
            }
            int rows_with_multi_cells = 0;
            for (int cnt : row_nonempty_cnt) {
                if (cnt >= 2) ++rows_with_multi_cells;
            }
            if (matched_lines.empty() || non_empty_cells < 2 ||
                non_empty_cells * 2 < tbl.cells.size() || rows_with_multi_cells == 0) {
                continue;
            }
            if (tbl.num_cols >= 3) {
                std::vector<bool> col_has_text(static_cast<size_t>(tbl.num_cols), false);
                for (size_t ci = 0; ci < tbl.cells.size(); ++ci) {
                    if (cell_lines[ci].empty() || tbl.cells[ci].colspan > 1) continue;
                    const int c = tbl.cells[ci].c0;
                    if (c >= 0 && c < tbl.num_cols) col_has_text[c] = true;
                }
                int empty_cols = 0;
                for (bool ht : col_has_text) if (!ht) ++empty_cols;
                if (empty_cols >= 2) continue;
            }
            {
                int nonempty_rows = 0;
                for (int cnt : row_nonempty_cnt) {
                    if (cnt > 0) ++nonempty_rows;
                }
                int max_rowspan = 1;
                for (const auto& c : tbl.cells) {
                    if (c.rowspan > max_rowspan) max_rowspan = c.rowspan;
                }
                std::vector<size_t> ml_order = matched_lines;
                std::sort(ml_order.begin(), ml_order.end(), [&](size_t a, size_t b) {
                    return nlines[a].d_cy < nlines[b].d_cy;
                });
                std::vector<int> line_rid(nlines.size(), -1);
                std::vector<int> ocr_row_segs;
                int ocr_row_count = 0;
                if (!ml_order.empty()) {
                    float band_cy = nlines[ml_order[0]].d_cy;
                    int band_n = 1;
                    line_rid[ml_order[0]] = 0;
                    ocr_row_segs.push_back(1);
                    ocr_row_count = 1;
                    for (size_t k = 1; k < ml_order.size(); ++k) {
                        const size_t li = ml_order[k];
                        if (std::fabs(nlines[li].d_cy - band_cy) <= 0.55f * hmed) {
                            line_rid[li] = ocr_row_count - 1;
                            ++ocr_row_segs.back();
                            band_cy = (band_cy * band_n + nlines[li].d_cy) / static_cast<float>(band_n + 1);
                            ++band_n;
                        } else {
                            line_rid[li] = ocr_row_count;
                            ocr_row_segs.push_back(1);
                            ++ocr_row_count;
                            band_cy = nlines[li].d_cy;
                            band_n = 1;
                        }
                    }
                }
                int ocr_multi_seg_rows = 0;
                for (int scnt : ocr_row_segs) {
                    if (scnt >= 2) ++ocr_multi_seg_rows;
                }
                int max_multi_seg_bands_in_cell = 0;
                int multi_row_merged_cells = 0;
                for (size_t ci = 0; ci < tbl.cells.size(); ++ci) {
                    if (cell_lines[ci].empty()) continue;
                    std::vector<int> rids;
                    rids.reserve(cell_lines[ci].size());
                    for (size_t li : cell_lines[ci]) {
                        if (line_rid[li] >= 0) rids.push_back(line_rid[li]);
                    }
                    std::sort(rids.begin(), rids.end());
                    rids.erase(std::unique(rids.begin(), rids.end()), rids.end());
                    int multi_cnt = 0;
                    for (int rid : rids) {
                        if (rid >= 0 && static_cast<size_t>(rid) < ocr_row_segs.size() && ocr_row_segs[rid] >= 2) {
                            ++multi_cnt;
                        }
                    }
                    if (multi_cnt > max_multi_seg_bands_in_cell) max_multi_seg_bands_in_cell = multi_cnt;
                    if (multi_cnt >= 2) ++multi_row_merged_cells;
                }
                const bool bordered_broken =
                    (tbl.num_cols == 2 && ocr_row_count >= 8 && max_rowspan >= 3 && nonempty_rows < ocr_row_count - 1) ||
                    (tbl.num_cols == 2 && ocr_row_count >= 10 && max_multi_seg_bands_in_cell >= 4);
                if (bordered_broken) continue;
            }
            for (size_t li : matched_lines) nlines[li].used = true;

            int r0_total = 0, r0_nonempty = 0;
            for (size_t ci = 0; ci < tbl.cells.size(); ++ci) {
                if (tbl.cells[ci].r0 == 0) {
                    ++r0_total;
                    if (!cell_lines[ci].empty()) ++r0_nonempty;
                }
            }
            const bool use_th_r0 = (tbl.num_cols >= 3 && r0_total >= 3 && r0_nonempty * 2 >= r0_total);

            std::string html = "<table>\n";
            int cur_r = -1;
            for (size_t ci = 0; ci < tbl.cells.size(); ++ci) {
                const auto& c = tbl.cells[ci];
                if (c.r0 != cur_r) {
                    if (cur_r >= 0) html += "</tr>\n";
                    html += "<tr>";
                    cur_r = c.r0;
                }
                auto& ls = cell_lines[ci];
                std::sort(ls.begin(), ls.end(), [&](size_t a, size_t b) {
                    if (nlines[a].row != nlines[b].row) return nlines[a].row < nlines[b].row;
                    return nlines[a].x1 < nlines[b].x1;
                });
                std::string cell_txt;
                for (size_t k = 0; k < ls.size(); ++k) {
                    if (k > 0) cell_txt.push_back(' ');
                    cell_txt += nlines[ls[k]].text;
                }
                const char* tag = (use_th_r0 && c.r0 == 0) ? "th" : "td";
                html += "<";
                html += tag;
                if (c.colspan > 1) html += " colspan=\"" + std::to_string(c.colspan) + "\"";
                if (c.rowspan > 1) html += " rowspan=\"" + std::to_string(c.rowspan) + "\"";
                html += ">";
                html += fast_detail::html_escape(cell_txt);
                html += "</";
                html += tag;
                html += ">";
            }
            if (cur_r >= 0) html += "</tr>\n";
            html += "</table>";

            chunks.push_back({tbl.bbox[1], tbl.bbox[0], {tbl.bbox[0], tbl.bbox[1], tbl.bbox[2], tbl.bbox[3]}, "Table", std::move(html)});
        }

        // 1a) Dedicated AI Table Structure (SLANet_plus) ONLY for remaining unconsumed AI tables (borderless/complex spans)
        std::vector<LayoutDet> slanet_candidates;
        slanet_candidates.reserve(ai_dets.size() + extra_ai_tables.size());
        for (const auto& d : ai_dets) {
            if (d.cls_id == doc_cls::TABLE && d.score >= 0.30f) slanet_candidates.push_back(d);
        }
        slanet_candidates.insert(slanet_candidates.end(), extra_ai_tables.begin(), extra_ai_tables.end());
        for (const auto& d : slanet_candidates) {
            if (!table_engine || !table_engine->is_loaded()) break;

            std::vector<size_t> t_idxs;
            float ux1 = d.x1, uy1 = d.y1, ux2 = d.x2, uy2 = d.y2;
            for (size_t li = 0; li < nlines.size(); ++li) {
                if (nlines[li].used || nlines[li].suppressed || nlines[li].conf < 0.60f) continue;
                const float lx = 0.5f * (nlines[li].raw_x1 + nlines[li].raw_x2);
                const float ly = 0.5f * (nlines[li].raw_y1 + nlines[li].raw_y2);
                if (lx >= d.x1 - 0.012f && lx <= d.x2 + 0.012f &&
                    ly >= d.y1 - 0.012f && ly <= d.y2 + 0.012f) {
                    t_idxs.push_back(li);
                    ux1 = std::min(ux1, nlines[li].raw_x1);
                    uy1 = std::min(uy1, nlines[li].raw_y1);
                    ux2 = std::max(ux2, nlines[li].raw_x2);
                    uy2 = std::max(uy2, nlines[li].raw_y2);
                }
            }
            if (t_idxs.size() < 4) continue;

            const int pad_px = 8;
            const int px1 = std::max(0, static_cast<int>(std::floor(ux1 * up_w)) - pad_px);
            const int py1 = std::max(0, static_cast<int>(std::floor(uy1 * up_h)) - pad_px);
            const int px2 = std::min(upright_img.width, static_cast<int>(std::ceil(ux2 * up_w)) + pad_px);
            const int py2 = std::min(upright_img.height, static_cast<int>(std::ceil(uy2 * up_h)) + pad_px);
            if (px2 - px1 < 32 || py2 - py1 < 32) continue;

            img::ImageRGB crop = fast_detail::crop_rgb_subimage(upright_img, px1, py1, px2, py2);
            TableStructureResult tbl_res;
            if (pool) {
                tbl_res = table_engine->predict_table(crop, *pool);
            } else {
                qtensor::PersistentThreadPool local_pool(2);
                tbl_res = table_engine->predict_table(crop, local_pool);
            }
            if (!tbl_res.valid || tbl_res.num_cols > 16 || tbl_res.cells.size() < 4) continue;

            const float crop_bb[4] = {
                static_cast<float>(px1) / up_w,
                static_cast<float>(py1) / up_h,
                static_cast<float>(px2) / up_w,
                static_cast<float>(py2) / up_h
            };
            std::vector<TableOcrLineRef> line_refs;
            line_refs.reserve(t_idxs.size());
            for (size_t li : t_idxs) {
                const auto& nl = nlines[li];
                line_refs.push_back({nl.raw_x1, nl.raw_y1, nl.raw_x2, nl.raw_y2,
                                     0.5f * (nl.raw_x1 + nl.raw_x2),
                                     0.5f * (nl.raw_y1 + nl.raw_y2),
                                     nl.h, nl.text});
            }

            // Validate multi-row & multi-cell line coverage before accepting AI table
            const float cw = std::max(1e-4f, crop_bb[2] - crop_bb[0]);
            const float ch = std::max(1e-4f, crop_bb[3] - crop_bb[1]);
            std::vector<int> cell_hits(tbl_res.cells.size(), 0);
            std::vector<int> line_best_cell(line_refs.size(), -1);
            for (size_t i = 0; i < line_refs.size(); ++i) {
                const auto& lr = line_refs[i];
                int best_ci = -1;
                float best_sc = -1e9f;
                for (size_t ci = 0; ci < tbl_res.cells.size(); ++ci) {
                    const float cx1 = crop_bb[0] + tbl_res.cells[ci].x1 * cw;
                    const float cy1 = crop_bb[1] + tbl_res.cells[ci].y1 * ch;
                    const float cx2 = crop_bb[0] + tbl_res.cells[ci].x2 * cw;
                    const float cy2 = crop_bb[1] + tbl_res.cells[ci].y2 * ch;
                    const float ix = std::max(0.0f, std::min(lr.x2, cx2) - std::max(lr.x1, cx1));
                    const float iy = std::max(0.0f, std::min(lr.y2, cy2) - std::max(lr.y1, cy1));
                    const float ov = (ix * iy) / std::max(1e-6f, (lr.x2 - lr.x1) * (lr.y2 - lr.y1));
                    const bool cin = (lr.cx >= cx1 - 0.008f && lr.cx <= cx2 + 0.008f &&
                                      lr.cy >= cy1 - 0.006f && lr.cy <= cy2 + 0.006f);
                    const float sc = ov * 10.0f + (cin ? 2.0f : 0.0f) -
                                     std::fabs(lr.cy - 0.5f * (cy1 + cy2)) / std::max(1e-4f, cy2 - cy1) * 0.6f;
                    if (sc > best_sc) {
                        best_sc = sc;
                        best_ci = static_cast<int>(ci);
                    }
                }
                line_best_cell[i] = best_ci;
                if (best_ci >= 0) ++cell_hits[best_ci];
            }
            int nonempty_cells = 0;
            std::vector<int> row_nonempty_cells(static_cast<size_t>(tbl_res.num_rows), 0);
            int max_rowspan = 1;
            for (size_t ci = 0; ci < tbl_res.cells.size(); ++ci) {
                if (tbl_res.cells[ci].rowspan > max_rowspan) max_rowspan = tbl_res.cells[ci].rowspan;
                if (cell_hits[ci] > 0) {
                    ++nonempty_cells;
                    if (tbl_res.cells[ci].r0 >= 0 && tbl_res.cells[ci].r0 < tbl_res.num_rows) {
                        ++row_nonempty_cells[tbl_res.cells[ci].r0];
                    }
                }
            }
            int nonempty_rows = 0;
            int single_cell_rows = 0;
            for (int rcnt : row_nonempty_cells) {
                if (rcnt > 0) ++nonempty_rows;
                if (rcnt == 1) ++single_cell_rows;
            }
            if (nonempty_cells < 4 || nonempty_rows < 2) continue;

            // SLANet_plus structural sanity guard against collapsed/mangled dense tables
            std::vector<size_t> lr_order(line_refs.size());
            for (size_t i = 0; i < line_refs.size(); ++i) lr_order[i] = i;
            std::sort(lr_order.begin(), lr_order.end(), [&](size_t a, size_t b) {
                return line_refs[a].cy < line_refs[b].cy;
            });
            std::vector<int> ocr_row_id(line_refs.size(), 0);
            std::vector<int> ocr_row_segs;
            int ocr_row_count = 0;
            if (!lr_order.empty()) {
                float band_cy = line_refs[lr_order[0]].cy;
                int band_n = 1;
                ocr_row_id[lr_order[0]] = 0;
                ocr_row_segs.push_back(1);
                ocr_row_count = 1;
                for (size_t k = 1; k < lr_order.size(); ++k) {
                    const size_t idx = lr_order[k];
                    if (std::fabs(line_refs[idx].cy - band_cy) <= 0.55f * hmed) {
                        ocr_row_id[idx] = ocr_row_count - 1;
                        ++ocr_row_segs.back();
                        band_cy = (band_cy * band_n + line_refs[idx].cy) / static_cast<float>(band_n + 1);
                        ++band_n;
                    } else {
                        ocr_row_id[idx] = ocr_row_count;
                        ocr_row_segs.push_back(1);
                        ++ocr_row_count;
                        band_cy = line_refs[idx].cy;
                        band_n = 1;
                    }
                }
            }
            int ocr_multi_seg_rows = 0;
            for (int scnt : ocr_row_segs) {
                if (scnt >= 2) ++ocr_multi_seg_rows;
            }
            std::vector<std::vector<int>> cell_rows(tbl_res.cells.size());
            for (size_t i = 0; i < line_refs.size(); ++i) {
                const int ci = line_best_cell[i];
                if (ci >= 0) cell_rows[ci].push_back(ocr_row_id[i]);
            }
            int max_y_bands_in_cell = 0;
            int multi_row_merged_cells = 0;
            for (size_t ci = 0; ci < cell_rows.size(); ++ci) {
                auto& rids = cell_rows[ci];
                if (rids.empty()) continue;
                std::sort(rids.begin(), rids.end());
                rids.erase(std::unique(rids.begin(), rids.end()), rids.end());
                const int distinct_rows = static_cast<int>(rids.size());
                if (distinct_rows > max_y_bands_in_cell) max_y_bands_in_cell = distinct_rows;
                if (distinct_rows >= 2) {
                    int multi_cnt = 0;
                    for (int rid : rids) {
                        if (rid >= 0 && static_cast<size_t>(rid) < ocr_row_segs.size() && ocr_row_segs[rid] >= 2) {
                            ++multi_cnt;
                        }
                    }
                    if (multi_cnt >= 2) ++multi_row_merged_cells;
                }
            }
            const bool slanet_collapsed =
                (ocr_row_count >= 6 && nonempty_rows * 10 < ocr_row_count * 7) ||
                (max_y_bands_in_cell >= 4) ||
                (multi_row_merged_cells >= 2 && ocr_multi_seg_rows >= 4) ||
                (ocr_row_count >= 12 && max_rowspan >= 3 && nonempty_rows < ocr_row_count - 1) ||
                (ocr_row_count >= 18 && tbl_res.num_cols <= 3 && nonempty_rows < ocr_row_count) ||
                (ocr_multi_seg_rows >= 3 && ocr_multi_seg_rows * 2 >= ocr_row_count &&
                 nonempty_rows >= 3 && single_cell_rows * 2 >= nonempty_rows);
            if (slanet_collapsed) continue;

            std::string html = TableStructureEngine::build_html_from_structure(tbl_res, crop_bb, line_refs);
            if (html.empty()) continue;

            for (size_t li : t_idxs) nlines[li].used = true;
            chunks.push_back({d.y1, d.x1, {ux1, uy1, ux2, uy2}, "Table", std::move(html), -1});
        }

        // 1b) Assemble 2D stacked fractions verified by pixel vinculum bar before RowBand clustering
        std::vector<size_t> frac_cand;
        for (size_t i = 0; i < nlines.size(); ++i) {
            if (!nlines[i].used && !nlines[i].suppressed && nlines[i].conf >= 0.70f) {
                frac_cand.push_back(i);
            }
        }
        std::sort(frac_cand.begin(), frac_cand.end(), [&](size_t a, size_t b) {
            return nlines[a].d_cy < nlines[b].d_cy;
        });
        for (size_t fi = 0; fi < frac_cand.size(); ++fi) {
            auto& top = nlines[frac_cand[fi]];
            if (top.used || top.suppressed || top.is_frac) continue;
            const float top_w = top.raw_x2 - top.raw_x1;
            if (top_w > 0.28f || top.h > 1.8f * hmed || !fast_detail::is_fraction_expr(top.text)) continue;

            int best_fj = -1;
            float best_dy = 1e9f;
            for (size_t fj = fi + 1; fj < frac_cand.size(); ++fj) {
                const auto& bot = nlines[frac_cand[fj]];
                if (bot.used || bot.suppressed || bot.is_frac) continue;
                const float dy_d = bot.d_cy - top.d_cy;
                if (dy_d > 3.2f * hmed) break;
                const float bot_w = bot.raw_x2 - bot.raw_x1;
                if (bot_w > 0.28f || bot.h > 1.8f * hmed || !fast_detail::is_fraction_expr(bot.text)) continue;
                auto has_digit_or_thai = [](const std::string& st, bool& has_d, bool& has_t) {
                    has_d = false; has_t = false;
                    for (size_t k = 0; k < st.size(); ++k) {
                        unsigned char c = static_cast<unsigned char>(st[k]);
                        if (c >= '0' && c <= '9') has_d = true;
                        else if (c == 0xE0 && k + 2 < st.size() && static_cast<unsigned char>(st[k + 1]) == 0xB8) has_t = true;
                    }
                };
                bool td = false, tt = false, bd = false, bt = false;
                has_digit_or_thai(top.text, td, tt);
                has_digit_or_thai(bot.text, bd, bt);
                if (!td && !bd) {
                    if (!(tt && bt)) continue;
                    const float f_y1 = std::min(top.y1, bot.y1);
                    const float f_y2 = std::max(top.y2, bot.y2);
                    bool has_ctx = false;
                    const size_t idx_top = frac_cand[fi];
                    const size_t idx_bot = frac_cand[fj];
                    for (size_t k = 0; k < nlines.size(); ++k) {
                        if (k == idx_top || k == idx_bot || nlines[k].suppressed) continue;
                        if (nlines[k].y2 >= f_y1 - 0.3f * hmed && nlines[k].y1 <= f_y2 + 0.3f * hmed &&
                            fast_detail::has_math_formula_context(nlines[k].text)) {
                            has_ctx = true;
                            break;
                        }
                    }
                    if (!has_ctx) continue;
                }
                const float v_gap = bot.raw_y1 - top.raw_y2;
                if (v_gap < -0.25f * hmed || v_gap > 1.35f * hmed) continue;
                const float ov_x = std::min(top.raw_x2, bot.raw_x2) - std::max(top.raw_x1, bot.raw_x1);
                const float min_w = std::max(1e-4f, std::min(top_w, bot_w));
                if (ov_x < 0.42f * min_w) continue;
                if (std::fabs(top.cx - bot.cx) > 0.055f) continue;

                // Ensure no third line sits vertically between top & bot overlapping horizontally (Rule A)
                bool has_mid_line = false;
                for (size_t fk = fi + 1; fk < fj; ++fk) {
                    const auto& mid = nlines[frac_cand[fk]];
                    if (mid.used || mid.suppressed) continue;
                    const float m_ov_x = std::min(std::max(top.raw_x2, bot.raw_x2), mid.raw_x2) -
                                         std::max(std::min(top.raw_x1, bot.raw_x1), mid.raw_x1);
                    if (m_ov_x > 0.01f && mid.d_cy > top.d_cy + 0.25f * hmed && mid.d_cy < bot.d_cy - 0.25f * hmed) {
                        has_mid_line = true;
                        break;
                    }
                }
                if (has_mid_line) continue;

                const float bar_x1 = std::max(0.0f, std::min(top.raw_x1, bot.raw_x1) + 0.05f * std::max(top_w, bot_w));
                const float bar_x2 = std::min(1.0f, std::max(top.raw_x2, bot.raw_x2) - 0.05f * std::max(top_w, bot_w));
                const float y_scan_top = std::min(top.raw_y2, bot.raw_y1);
                const float y_scan_bot = std::max(top.raw_y2, bot.raw_y1);
                if (!fast_detail::has_vinculum_bar(upright_img, bar_x1, bar_x2, y_scan_top, y_scan_bot)) continue;
                if (v_gap < best_dy) {
                    best_dy = v_gap;
                    best_fj = static_cast<int>(fj);
                }
            }
            if (best_fj >= 0) {
                auto& bot = nlines[frac_cand[static_cast<size_t>(best_fj)]];
                top.text = "<frac>" + top.text + "|" + bot.text + "</frac>";
                top.is_frac = true;
                const float bar_cy = 0.5f * (top.y2 + bot.y1);
                top.x1 = std::min(top.x1, bot.x1);
                top.x2 = std::max(top.x2, bot.x2);
                top.y1 = std::min(top.y1, bot.y1);
                top.y2 = std::max(top.y2, bot.y2);
                top.raw_x1 = std::min(top.raw_x1, bot.raw_x1);
                top.raw_x2 = std::max(top.raw_x2, bot.raw_x2);
                top.raw_y1 = std::min(top.raw_y1, bot.raw_y1);
                top.raw_y2 = std::max(top.raw_y2, bot.raw_y2);
                top.cx = 0.5f * (top.x1 + top.x2);
                top.cy = bar_cy;
                top.d_cy = bar_cy;
                top.h = std::max(0.004f, top.y2 - top.y1);
                bot.used = true;
            }
        }

        // 2) Group remaining lines into horizontal row bands & detect borderless columnar tables
        std::vector<size_t> rem;
        for (size_t i = 0; i < nlines.size(); ++i) {
            if (!nlines[i].used && !nlines[i].suppressed && nlines[i].conf >= 0.70f) {
                rem.push_back(i);
            }
        }
        std::sort(rem.begin(), rem.end(), [&](size_t a, size_t b) {
            if (std::fabs(nlines[a].d_cy - nlines[b].d_cy) > 1e-4f) return nlines[a].d_cy < nlines[b].d_cy;
            return nlines[a].x1 < nlines[b].x1;
        });

        struct LineSegBlock {
            float x1, y1, x2, y2, raw_x1, raw_y1, raw_x2, raw_y2, cy, avg_h;
            std::string text;
            bool merged = false;
            bool is_frac = false;
            int ai_col_id = -1;
        };
        struct RowBand {
            float y1 = 0.0f, y2 = 0.0f;
            std::vector<LineSegBlock> segs;
            std::vector<size_t> line_idxs;
            bool consumed = false;
        };
        std::vector<RowBand> bands;
        const float tbl_seg_gap = std::max(1.5f * hmed, 0.022f);
        size_t rk = 0;
        while (rk < rem.size()) {
            std::vector<size_t> band_idx;
            float band_cy = nlines[rem[rk]].d_cy;
            const int band_col_id = nlines[rem[rk]].ai_col_id;
            band_idx.push_back(rem[rk]);
            ++rk;
            while (rk < rem.size()) {
                const auto& cand = nlines[rem[rk]];
                if (std::fabs(cand.d_cy - band_cy) > 0.65f * hmed) break;
                if (band_col_id >= 0 && cand.ai_col_id >= 0 && cand.ai_col_id != band_col_id) break;
                bool x_conflict = false;
                for (size_t bi : band_idx) {
                    const float ov_x = std::min(nlines[bi].x2, cand.x2) - std::max(nlines[bi].x1, cand.x1);
                    if (ov_x > -0.005f) {
                        const float ov_y = std::min(nlines[bi].y2, cand.y2) - std::max(nlines[bi].y1, cand.y1);
                        const float min_h = std::max(0.004f, std::min(nlines[bi].h, cand.h));
                        if (ov_y < 0.35f * min_h) {
                            x_conflict = true;
                            break;
                        }
                    }
                }
                if (x_conflict) break;
                band_idx.push_back(rem[rk]);
                ++rk;
            }
            std::sort(band_idx.begin(), band_idx.end(), [&](size_t a, size_t b) { return nlines[a].x1 < nlines[b].x1; });

            RowBand rb;
            rb.y1 = 1e9f;
            rb.y2 = -1e9f;
            rb.line_idxs = band_idx;
            size_t bk = 0;
            while (bk < band_idx.size()) {
                const auto& l0 = nlines[band_idx[bk]];
                LineSegBlock sb{l0.x1, l0.y1, l0.x2, l0.y2, l0.raw_x1, l0.raw_y1, l0.raw_x2, l0.raw_y2, l0.d_cy, l0.h, l0.text, false, l0.is_frac, l0.ai_col_id};
                if (bk == 0 && !sb.is_frac && l0.raw_x1 > 0.14f && !l0.text.empty()) {
                    const unsigned char fc = static_cast<unsigned char>(l0.text[0]);
                    const bool valid_after_blank = (fc >= 'a' && fc <= 'z') || fc == '(' || fc == '.' || fc == ',' || fc == '?' || fc == ')';
                    if (valid_after_blank) {
                        const float lead_x1 = std::max(0.06f, l0.raw_x1 - 0.10f);
                        const float lead_x2 = l0.raw_x1 - 0.006f;
                        if (fast_detail::detect_gap_underline(upright_img, lead_x1, lead_x2, l0.raw_y1, l0.raw_y2, true)) {
                            sb.text = "______ " + sb.text;
                            sb.x1 = std::max(0.06f, sb.x1 - 0.08f);
                            sb.raw_x1 = std::max(0.06f, sb.raw_x1 - 0.08f);
                        }
                    }
                }
                ++bk;
                while (bk < band_idx.size()) {
                    const auto& lk = nlines[band_idx[bk]];
                    const float raw_gap = lk.raw_x1 - sb.raw_x2;
                    const bool choice_gap = (band_idx.size() >= 4) ||
                                            (fast_detail::starts_choice_marker(sb.text) &&
                                             fast_detail::starts_choice_marker(lk.text));
                    bool in_ai_tbl = false;
                    const float gy = 0.5f * (std::min(sb.raw_y1, lk.raw_y1) + std::max(sb.raw_y2, lk.raw_y2));
                    const float gx = 0.5f * (sb.raw_x2 + lk.raw_x1);
                    for (const auto& d : ai_dets) {
                        if (d.cls_id == doc_cls::TABLE && d.score >= 0.45f &&
                            gx >= d.x1 - 0.01f && gx <= d.x2 + 0.01f &&
                            gy >= d.y1 - 0.01f && gy <= d.y2 + 0.01f) {
                            in_ai_tbl = true;
                            break;
                        }
                    }
                    const bool is_blank = (!in_ai_tbl && !choice_gap && !sb.is_frac && !lk.is_frac &&
                                           raw_gap >= 0.032f && raw_gap <= 0.22f &&
                                           fast_detail::detect_gap_underline(upright_img, sb.raw_x2, lk.raw_x1,
                                                                             std::min(sb.raw_y1, lk.raw_y1),
                                                                             std::max(sb.raw_y2, lk.raw_y2)));
                    if (lk.x1 - sb.x2 >= tbl_seg_gap && !is_blank) break;
                    sb.x2 = std::max(sb.x2, lk.x2);
                    sb.y1 = std::min(sb.y1, lk.y1);
                    sb.y2 = std::max(sb.y2, lk.y2);
                    sb.raw_x2 = std::max(sb.raw_x2, lk.raw_x2);
                    sb.raw_y1 = std::min(sb.raw_y1, lk.raw_y1);
                    sb.raw_y2 = std::max(sb.raw_y2, lk.raw_y2);
                    sb.avg_h = 0.5f * (sb.avg_h + lk.h);
                    sb.is_frac = sb.is_frac || lk.is_frac;
                    sb.text += (is_blank ? " ______ " : " ") + lk.text;
                    ++bk;
                }
                rb.y1 = std::min(rb.y1, sb.y1);
                rb.y2 = std::max(rb.y2, sb.y2);
                rb.segs.push_back(std::move(sb));
            }
            if (!rb.segs.empty()) bands.push_back(std::move(rb));
        }

        // 2a) Detect borderless columnar tables across vertically contiguous multi-segment bands
        struct XSpan { float x1, x2; };
        auto merge_cols_with_band = [](std::vector<XSpan> cur, const RowBand& rb) {
            for (const auto& s : rb.segs) cur.push_back({s.x1, s.x2});
            std::sort(cur.begin(), cur.end(), [](const XSpan& a, const XSpan& b) {
                return (a.x1 + a.x2) < (b.x1 + b.x2);
            });
            std::vector<XSpan> out;
            for (const auto& iv : cur) {
                if (out.empty()) {
                    out.push_back(iv);
                    continue;
                }
                const float ov = std::min(out.back().x2, iv.x2) - std::max(out.back().x1, iv.x1);
                const float w_prev = std::max(1e-4f, out.back().x2 - out.back().x1);
                const float w_cur = std::max(1e-4f, iv.x2 - iv.x1);
                const float req_ov = std::min(0.020f, 0.35f * std::min(w_prev, w_cur));
                if (ov >= req_ov) {
                    out.back().x1 = std::min(out.back().x1, iv.x1);
                    out.back().x2 = std::max(out.back().x2, iv.x2);
                } else {
                    out.push_back(iv);
                }
            }
            return out;
        };

        auto try_gutter_split = [&](RowBand& rb, const std::vector<XSpan>& cur_cols) {
            if (rb.segs.size() != 1 || rb.line_idxs.size() < 2 || cur_cols.size() < 2) return false;
            std::vector<int> assigned(cur_cols.size(), -1);
            std::vector<LineSegBlock> split_segs(cur_cols.size());
            std::vector<bool> used_col(cur_cols.size(), false);
            for (size_t li : rb.line_idxs) {
                const auto& ln = nlines[li];
                int best_c = -1;
                float best_ov = -1e9f;
                for (size_t c = 0; c < cur_cols.size(); ++c) {
                    const float ov = std::min(ln.x2, cur_cols[c].x2) - std::max(ln.x1, cur_cols[c].x1);
                    if (ov > best_ov) {
                        best_ov = ov;
                        best_c = static_cast<int>(c);
                    }
                }
                // Fall back to column center distance when disjoint
                if (best_c < 0 || best_ov < 0.0f) {
                    float best_d = 1e9f;
                    for (size_t c = 0; c < cur_cols.size(); ++c) {
                        const float cc = 0.5f * (cur_cols[c].x1 + cur_cols[c].x2);
                        const float d = std::fabs(ln.cx - cc);
                        if (d < best_d) { best_d = d; best_c = static_cast<int>(c); }
                    }
                }
                if (best_c < 0) continue;
                if (!used_col[best_c]) {
                    used_col[best_c] = true;
                    split_segs[best_c] = {ln.x1, ln.y1, ln.x2, ln.y2, ln.raw_x1, ln.raw_y1, ln.raw_x2, ln.raw_y2, ln.d_cy, ln.h, ln.text, false, ln.is_frac};
                } else {
                    auto& dst = split_segs[best_c];
                    dst.x1 = std::min(dst.x1, ln.x1);
                    dst.x2 = std::max(dst.x2, ln.x2);
                    dst.y1 = std::min(dst.y1, ln.y1);
                    dst.y2 = std::max(dst.y2, ln.y2);
                    dst.raw_x1 = std::min(dst.raw_x1, ln.raw_x1);
                    dst.raw_x2 = std::max(dst.raw_x2, ln.raw_x2);
                    dst.raw_y1 = std::min(dst.raw_y1, ln.raw_y1);
                    dst.raw_y2 = std::max(dst.raw_y2, ln.raw_y2);
                    dst.avg_h = 0.5f * (dst.avg_h + ln.h);
                    dst.is_frac = dst.is_frac || ln.is_frac;
                    dst.text += " " + ln.text;
                }
            }
            std::vector<LineSegBlock> out;
            for (size_t c = 0; c < cur_cols.size(); ++c) {
                if (used_col[c]) out.push_back(std::move(split_segs[c]));
            }
            if (out.size() >= 2) {
                rb.segs = std::move(out);
                return true;
            }
            return false;
        };

        auto cols_merged_existing = [](const std::vector<XSpan>& old_cols, const std::vector<XSpan>& new_cols) {
            if (old_cols.size() < 2) return false;
            for (const auto& nc : new_cols) {
                int absorbed = 0;
                for (const auto& oc : old_cols) {
                    const float omid = 0.5f * (oc.x1 + oc.x2);
                    if (omid >= nc.x1 && omid <= nc.x2) ++absorbed;
                }
                if (absorbed >= 2) return true;
            }
            return false;
        };

        for (size_t bi = 0; bi < bands.size(); ) {
            if (bands[bi].consumed || bands[bi].segs.size() < 2) {
                ++bi;
                continue;
            }
            std::vector<XSpan> cols = merge_cols_with_band({}, bands[bi]);
            size_t max_segs = bands[bi].segs.size();
            size_t bj = bi + 1;
            while (bj < bands.size()) {
                if (bands[bj].consumed) break;
                if (bands[bj].segs.size() < 2 && bands[bj].y1 - bands[bj - 1].y2 <= 2.4f * hmed) {
                    try_gutter_split(bands[bj], cols);
                }
                if (bands[bj].segs.size() < 2) {
                    // Bridge across a single 1-segment bilingual top row OR 1-col subheader inside multi-row table
                    if (bj + 1 < bands.size() && !bands[bj + 1].consumed &&
                        bands[bj + 1].y1 - bands[bj - 1].y2 <= 3.6f * hmed) {
                        if (bands[bj + 1].segs.size() < 2) try_gutter_split(bands[bj + 1], cols);
                        if (bands[bj + 1].segs.size() >= 2) {
                            auto cols_mid = merge_cols_with_band(cols, bands[bj]);
                            auto cols_after = merge_cols_with_band(std::move(cols_mid), bands[bj + 1]);
                            const size_t next_max_segs = std::max(max_segs, bands[bj + 1].segs.size());
                            if (cols_after.size() >= next_max_segs && cols_after.size() <= 12 &&
                                !cols_merged_existing(cols, cols_after)) {
                                cols = std::move(cols_after);
                                max_segs = next_max_segs;
                                bj += 2;
                                continue;
                            }
                        }
                    }
                    if (bj + 2 < bands.size() && !bands[bj + 1].consumed && !bands[bj + 2].consumed &&
                        bands[bj + 2].y1 - bands[bj - 1].y2 <= 5.4f * hmed) {
                        auto band_in_ai_table = [&](const RowBand& rb) {
                            if (rb.segs.empty()) return false;
                            float rx1 = 1e9f, ry1 = 1e9f, rx2 = -1e9f, ry2 = -1e9f;
                            for (const auto& s : rb.segs) {
                                rx1 = std::min(rx1, s.x1);
                                ry1 = std::min(ry1, s.y1);
                                rx2 = std::max(rx2, s.x2);
                                ry2 = std::max(ry2, s.y2);
                            }
                            const float rcy = 0.5f * (ry1 + ry2);
                            for (const auto& d : ai_dets) {
                                if (d.cls_id == doc_cls::TABLE && d.score >= 0.45f) {
                                    if (ai_cov_of_box(rx1, ry1, rx2, ry2, d) >= 0.40f ||
                                        (rcy >= d.y1 - 0.02f && rcy <= d.y2 + 0.02f &&
                                         rx2 >= d.x1 - 0.02f && rx1 <= d.x2 + 0.02f)) {
                                        return true;
                                    }
                                }
                            }
                            return false;
                        };
                        auto is_left_col_single = [&](const RowBand& rb) {
                            if (cols.size() != 2 || rb.segs.size() != 1) return false;
                            const auto& s = rb.segs[0];
                            return (s.x1 >= cols[0].x1 - 0.025f && s.x2 <= cols[1].x1 + 0.015f);
                        };
                        if ((band_in_ai_table(bands[bj]) && band_in_ai_table(bands[bj + 1])) ||
                            (is_left_col_single(bands[bj]) && is_left_col_single(bands[bj + 1]))) {
                            if (bands[bj + 2].segs.size() < 2) try_gutter_split(bands[bj + 2], cols);
                            if (bands[bj + 2].segs.size() >= 2) {
                                auto cols_m1 = merge_cols_with_band(cols, bands[bj]);
                                auto cols_m2 = merge_cols_with_band(std::move(cols_m1), bands[bj + 1]);
                                auto cols_after = merge_cols_with_band(std::move(cols_m2), bands[bj + 2]);
                                const size_t next_max_segs = std::max(max_segs, bands[bj + 2].segs.size());
                                if (cols_after.size() >= next_max_segs && cols_after.size() <= 12 &&
                                    !cols_merged_existing(cols, cols_after)) {
                                    cols = std::move(cols_after);
                                    max_segs = next_max_segs;
                                    bj += 3;
                                    continue;
                                }
                            }
                        }
                    }
                    break;
                }
                if (bands[bj].y1 - bands[bj - 1].y2 > 2.4f * hmed) break;
                auto cols_next = merge_cols_with_band(cols, bands[bj]);
                const size_t next_max_segs = std::max(max_segs, bands[bj].segs.size());
                // Gutter-crossing guard: reject extending if a segment bridges two existing columns
                if (cols_next.size() < next_max_segs || cols_next.size() > 12 ||
                    cols_merged_existing(cols, cols_next)) break;
                cols = std::move(cols_next);
                max_segs = next_max_segs;
                ++bj;
            }

            const size_t run_len = bj - bi;
            size_t rows_with_3plus = 0;
            bool has_frac = false;
            std::vector<size_t> col_hits(cols.size(), 0);
            size_t multi_seg_rows = 0;
            for (size_t k = bi; k < bj; ++k) {
                if (bands[k].segs.size() >= 3) ++rows_with_3plus;
                if (bands[k].segs.size() >= 2) ++multi_seg_rows;
                std::vector<bool> row_hit(cols.size(), false);
                for (const auto& s : bands[k].segs) {
                    if (s.is_frac || s.text.find("<frac>") != std::string::npos) has_frac = true;
                    int best_c = 0;
                    float best_ov = -1.0f;
                    for (size_t c = 0; c < cols.size(); ++c) {
                        float ov = std::min(s.x2, cols[c].x2) - std::max(s.x1, cols[c].x1);
                        if (ov > best_ov) { best_ov = ov; best_c = static_cast<int>(c); }
                    }
                    row_hit[best_c] = true;
                }
                for (size_t c = 0; c < cols.size(); ++c) if (row_hit[c]) ++col_hits[c];
            }
            float cx1 = 1e9f, cy1 = 1e9f, cx2 = -1e9f, cy2 = -1e9f;
            for (size_t k = bi; k < bj; ++k) {
                for (const auto& s : bands[k].segs) {
                    cx1 = std::min(cx1, s.x1);
                    cy1 = std::min(cy1, s.y1);
                    cx2 = std::max(cx2, s.x2);
                    cy2 = std::max(cy2, s.y2);
                }
            }
            bool ai_has_table = false;
            bool ai_strong_table = false;
            for (const auto& d : ai_dets) {
                if (d.cls_id == doc_cls::TABLE && d.score >= 0.45f) {
                    const float cov = ai_cov_of_box(cx1, cy1, cx2, cy2, d);
                    if (cov >= 0.30f) ai_has_table = true;
                    if (d.score >= 0.50f && cov >= 0.40f) ai_strong_table = true;
                }
            }

            bool clean_gutters = (cols.size() >= 2);
            const float min_gutter_req = ai_strong_table ? 0.006f : 0.012f;
            for (size_t c = 1; c < cols.size(); ++c) {
                if (cols[c].x1 - cols[c - 1].x2 < min_gutter_req) {
                    clean_gutters = false;
                    break;
                }
            }
            if (!clean_gutters && cols.size() >= 2 &&
                (ai_strong_table || (cols.size() == 2 && run_len >= 8 && multi_seg_rows >= 7))) {
                bool tiny_drift_ok = true;
                for (size_t c = 1; c < cols.size(); ++c) {
                    if (cols[c].x1 - cols[c - 1].x2 < -0.012f) {
                        tiny_drift_ok = false;
                        break;
                    }
                }
                if (tiny_drift_ok) {
                    bool no_heavy_overlap = true;
                    size_t total_gaps = 0, clean_gaps = 0;
                    for (size_t k = bi; k < bj; ++k) {
                        for (size_t si = 1; si < bands[k].segs.size(); ++si) {
                            const float g = bands[k].segs[si].x1 - bands[k].segs[si - 1].x2;
                            if (g < -0.003f) {
                                no_heavy_overlap = false;
                                break;
                            }
                            ++total_gaps;
                            if (g >= 0.006f) ++clean_gaps;
                        }
                        if (!no_heavy_overlap) break;
                    }
                    if (no_heavy_overlap && total_gaps > 0 && clean_gaps * 5 >= total_gaps * 4) {
                        clean_gutters = true;
                    }
                }
            }
            bool accept = false;
            if (!has_frac && clean_gutters) {
                if (cols.size() >= 3 && run_len >= 3 && rows_with_3plus >= 3) {
                    bool dense_cols = true;
                    for (size_t c = 0; c < cols.size(); ++c) {
                        if (col_hits[c] * 2 < run_len) { dense_cols = false; break; }
                    }
                    if (dense_cols) accept = true;
                } else if (cols.size() == 2 && run_len >= 5) {
                    // Guard against 2-column flowing prose or sparse math alignments
                    const float col0_w = cols[0].x2 - cols[0].x1;
                    if (col0_w <= 0.30f && multi_seg_rows * 5 >= run_len * 3) accept = true;
                } else if (ai_strong_table && cols.size() >= 2 && run_len >= 2 && multi_seg_rows * 2 >= run_len) {
                    accept = true;
                }
            }
            if (accept && !ai_dets.empty()) {
                bool strong_geo_2col = false;
                if (cols.size() == 2 && run_len >= 8 && multi_seg_rows >= 7 && (cols[0].x2 - cols[0].x1) <= 0.28f) {
                    std::vector<float> rx1s;
                    rx1s.reserve(multi_seg_rows);
                    for (size_t k = bi; k < bj; ++k) {
                        if (bands[k].segs.size() >= 2) rx1s.push_back(bands[k].segs[1].x1);
                    }
                    if (!rx1s.empty()) {
                        std::vector<float> tmp = rx1s;
                        std::nth_element(tmp.begin(), tmp.begin() + tmp.size() / 2, tmp.end());
                        const float med_rx1 = tmp[tmp.size() / 2];
                        size_t aligned = 0;
                        for (float rx1 : rx1s) {
                            if (std::fabs(rx1 - med_rx1) <= 0.025f) ++aligned;
                        }
                        if (aligned * 4 >= rx1s.size() * 3) strong_geo_2col = true;
                    }
                }
                if (!ai_has_table && !strong_geo_2col) {
                    size_t non_table_rows = 0;
                    for (size_t k = bi; k < bj; ++k) {
                        bool row_covered = false;
                        for (const auto& d : ai_dets) {
                            const bool is_non_tbl =
                                (d.cls_id == doc_cls::PARAGRAPH_TITLE || d.cls_id == doc_cls::TEXT ||
                                 d.cls_id == doc_cls::ABSTRACT || d.cls_id == doc_cls::FORMULA ||
                                 d.cls_id == doc_cls::REFERENCE || d.cls_id == doc_cls::DOC_TITLE ||
                                 d.cls_id == doc_cls::FOOTNOTE || d.cls_id == doc_cls::HEADER ||
                                 d.cls_id == doc_cls::FOOTER || d.cls_id == doc_cls::ASIDE_TEXT);
                            if (!is_non_tbl || d.score < 0.40f) continue;
                            for (const auto& s : bands[k].segs) {
                                if (ai_cov_of_box(s.x1, s.y1, s.x2, s.y2, d) >= 0.45f) {
                                    row_covered = true;
                                    break;
                                }
                            }
                            if (row_covered) break;
                        }
                        if (row_covered) ++non_table_rows;
                    }
                    if (non_table_rows * 2 >= run_len) {
                        accept = false;
                    }
                }
            }
            if (!accept) {
                ++bi;
                continue;
            }

            // Absorb leading 1-column section header immediately above a 2-column table with internal section subheaders
            if (cols.size() == 2 && bi > 0 && !bands[bi - 1].consumed && bands[bi - 1].segs.size() == 1) {
                bool has_internal_subhdr = false;
                for (size_t k = bi + 1; k < bj; ++k) {
                    if (bands[k].segs.size() == 1) {
                        has_internal_subhdr = true;
                        break;
                    }
                }
                if (has_internal_subhdr && (bands[bi].y1 - bands[bi - 1].y2 <= 1.25f * hmed)) {
                    const auto& s = bands[bi - 1].segs[0];
                    if (std::fabs(s.x1 - cols[0].x1) <= 0.025f && s.x2 <= cols[0].x2 + 0.05f) {
                        --bi;
                    }
                }
            }
            const size_t final_run_len = bj - bi;

            float tx1 = 1e9f, ty1 = 1e9f, tx2 = -1e9f, ty2 = -1e9f;
            std::vector<std::vector<std::string>> raw_rows;
            raw_rows.reserve(final_run_len);
            for (size_t k = bi; k < bj; ++k) {
                bands[k].consumed = true;
                std::vector<std::string> row_cells(cols.size());
                for (const auto& s : bands[k].segs) {
                    tx1 = std::min(tx1, s.x1);
                    ty1 = std::min(ty1, s.y1);
                    tx2 = std::max(tx2, s.x2);
                    ty2 = std::max(ty2, s.y2);
                    int best_c = 0;
                    float best_ov = -1.0f;
                    for (size_t c = 0; c < cols.size(); ++c) {
                        float ov = std::min(s.x2, cols[c].x2) - std::max(s.x1, cols[c].x1);
                        if (ov > best_ov) {
                            best_ov = ov;
                            best_c = static_cast<int>(c);
                        }
                    }
                    if (!row_cells[best_c].empty()) row_cells[best_c] += " ";
                    row_cells[best_c] += s.text;
                }
                raw_rows.push_back(std::move(row_cells));
            }

            // Coalesce repeated 2-line cells (top row left-label/unit only, bottom row completes right values)
            std::vector<std::vector<std::string>> final_rows;
            const size_t C = cols.size();
            if (C >= 3 && raw_rows.size() >= 4) {
                auto is_left_only = [&](const std::vector<std::string>& r) {
                    bool any_left = false;
                    for (size_t c = 0; c < C / 2; ++c) {
                        if (!r[c].empty()) any_left = true;
                    }
                    for (size_t c = C / 2; c < C; ++c) {
                        if (!r[c].empty()) return false;
                    }
                    return any_left;
                };
                auto has_right = [&](const std::vector<std::string>& r) {
                    for (size_t c = C / 2; c < C; ++c) {
                        if (!r[c].empty()) return true;
                    }
                    return false;
                };
                int merge_pairs = 0;
                for (size_t r = 0; r + 1 < raw_rows.size(); ++r) {
                    if (is_left_only(raw_rows[r]) && has_right(raw_rows[r + 1]) &&
                        bands[bi + r + 1].y1 - bands[bi + r].y2 <= 2.2f * hmed) {
                        ++merge_pairs;
                        ++r;
                    }
                }
                if (merge_pairs >= 2) {
                    for (size_t r = 0; r < raw_rows.size(); ++r) {
                        if (r + 1 < raw_rows.size() &&
                            is_left_only(raw_rows[r]) && has_right(raw_rows[r + 1]) &&
                            bands[bi + r + 1].y1 - bands[bi + r].y2 <= 2.2f * hmed) {
                            std::vector<std::string> merged(C);
                            for (size_t c = 0; c < C; ++c) {
                                if (!raw_rows[r][c].empty() && !raw_rows[r + 1][c].empty()) {
                                    merged[c] = raw_rows[r][c] + " " + raw_rows[r + 1][c];
                                } else {
                                    merged[c] = !raw_rows[r][c].empty() ? raw_rows[r][c] : raw_rows[r + 1][c];
                                }
                            }
                            final_rows.push_back(std::move(merged));
                            ++r;
                        } else {
                            final_rows.push_back(std::move(raw_rows[r]));
                        }
                    }
                } else {
                    final_rows = std::move(raw_rows);
                }
            } else if (C == 2 && raw_rows.size() >= 3) {
                // Gestalt-proximity wrapped continuation merge for 2-column tables (e.g. idiom/glossary wrap)
                for (size_t r = 0; r < raw_rows.size(); ++r) {
                    if (r + 1 < raw_rows.size() &&
                        !raw_rows[r][0].empty() && !raw_rows[r][1].empty() &&
                        !raw_rows[r + 1][0].empty() && raw_rows[r + 1][1].empty() &&
                        raw_rows[r + 1][0].rfind("หมวด", 0) != 0) {
                        const float gap_above = bands[bi + r + 1].y1 - bands[bi + r].y2;
                        const float gap_below = (r + 2 < raw_rows.size())
                                ? (bands[bi + r + 2].y1 - bands[bi + r + 1].y2)
                                : (2.0f * hmed);
                        if (gap_above <= 0.95f * hmed && gap_above < 0.85f * std::max(0.002f, gap_below)) {
                            raw_rows[r][0] += " " + raw_rows[r + 1][0];
                            final_rows.push_back(std::move(raw_rows[r]));
                            ++r;
                            continue;
                        }
                    }
                    final_rows.push_back(std::move(raw_rows[r]));
                }
            } else {
                final_rows = std::move(raw_rows);
            }

            const bool use_th = (C >= 3);
            std::string html = "<table>\n";
            for (size_t r = 0; r < final_rows.size(); ++r) {
                const char* tag = (use_th && r == 0) ? "th" : "td";
                html += "<tr>";
                if (C == 2 && !final_rows[r][0].empty() && final_rows[r][1].empty()) {
                    html += "<td colspan=\"2\">";
                    html += fast_detail::html_escape(final_rows[r][0]);
                    html += "</td>";
                } else {
                    for (size_t c = 0; c < C; ++c) {
                        html += "<";
                        html += tag;
                        html += ">";
                        html += fast_detail::html_escape(final_rows[r][c]);
                        html += "</";
                        html += tag;
                        html += ">";
                    }
                }
                html += "</tr>\n";
            }
            html += "</table>";
            chunks.push_back({ty1, tx1, {tx1, ty1, tx2, ty2}, "Table", std::move(html)});
            bi = bj;
        }

        // 2b) Flatten remaining unconsumed row bands with Row-Pairing Guard:
        // Multi-segment rows become atomic TabRow chunks (preserving exact tab stops and preventing
        // greedy vertical merge from pulling left labels away from their right-hand equations/values).
        std::vector<LineSegBlock> hsegs;
        for (size_t ui = 0; ui < bands.size(); ++ui) {
            const auto& rb = bands[ui];
            if (rb.consumed || rb.segs.empty()) continue;
            std::vector<LineSegBlock> row_segs;
            LineSegBlock cur = rb.segs[0];
            for (size_t si = 1; si < rb.segs.size(); ++si) {
                const auto& nxt = rb.segs[si];
                const float gap_w = nxt.x1 - cur.x2;
                const bool choice_gap = (rb.line_idxs.size() >= 4) ||
                                        (fast_detail::starts_choice_marker(cur.text) &&
                                         fast_detail::starts_choice_marker(nxt.text));
                bool is_blank = (!choice_gap && !cur.is_frac && !nxt.is_frac &&
                                 (nxt.raw_x1 - cur.raw_x2) >= 0.032f && (nxt.raw_x1 - cur.raw_x2) <= 0.22f &&
                                 fast_detail::detect_gap_underline(upright_img, cur.raw_x2, nxt.raw_x1,
                                                                   std::min(cur.raw_y1, nxt.raw_y1),
                                                                   std::max(cur.raw_y2, nxt.raw_y2)));
                bool should_split = !is_blank && (gap_w >= 2.2f * hmed);
                if (should_split && gap_w < 6.0f * hmed) {
                    const float gx = 0.5f * (cur.x2 + nxt.x1);
                    const size_t b_start = (ui >= 2) ? (ui - 2) : 0;
                    const size_t b_end = std::min(bands.size(), ui + 3);
                    for (size_t bj = b_start; bj < b_end; ++bj) {
                        if (bj == ui || bands[bj].consumed) continue;
                        const float vgap = (bj < ui) ? (rb.y1 - bands[bj].y2) : (bands[bj].y1 - rb.y2);
                        if (vgap > 2.5f * hmed) continue;
                        for (const auto& adj : bands[bj].segs) {
                            if (adj.x1 < gx - 0.01f && adj.x2 > gx + 0.01f) {
                                should_split = false;
                                break;
                            }
                        }
                        if (!should_split) break;
                    }
                }
                if (should_split) {
                    row_segs.push_back(std::move(cur));
                    cur = nxt;
                } else {
                    cur.x2 = std::max(cur.x2, nxt.x2);
                    cur.y1 = std::min(cur.y1, nxt.y1);
                    cur.y2 = std::max(cur.y2, nxt.y2);
                    cur.raw_x2 = std::max(cur.raw_x2, nxt.raw_x2);
                    cur.raw_y1 = std::min(cur.raw_y1, nxt.raw_y1);
                    cur.raw_y2 = std::max(cur.raw_y2, nxt.raw_y2);
                    cur.avg_h = 0.5f * (cur.avg_h + nxt.avg_h);
                    cur.is_frac = cur.is_frac || nxt.is_frac;
                    cur.text += (is_blank ? " ______ " : " ") + nxt.text;
                }
            }
            row_segs.push_back(std::move(cur));

            if (row_segs.size() >= 2) {
                std::string tbody;
                float rx1 = row_segs.front().x1, ry1 = rb.y1, rx2 = row_segs.back().x2, ry2 = rb.y2;
                for (size_t si = 0; si < row_segs.size(); ++si) {
                    rx1 = std::min(rx1, row_segs[si].x1);
                    rx2 = std::max(rx2, row_segs[si].x2);
                    ry1 = std::min(ry1, row_segs[si].y1);
                    ry2 = std::max(ry2, row_segs[si].y2);
                    char tbuf[48];
                    std::snprintf(tbuf, sizeof(tbuf), "<!-- TABSEG:%.3f -->", row_segs[si].x1);
                    if (si > 0) tbody.push_back('\t');
                    tbody += tbuf;
                    tbody += row_segs[si].text;
                }
                chunks.push_back({ry1, rx1, {rx1, ry1, rx2, ry2}, "TabRow", std::move(tbody)});
            } else {
                hsegs.push_back(std::move(row_segs[0]));
            }
        }

        // Prevent vertical paragraph merging from jumping over any already-emitted Table, Callout, or TabRow chunk
        auto has_barrier_between = [&](float y_top, float y_bot) {
            for (const auto& ch : chunks) {
                const float cy_mid = 0.5f * (ch.bbox[1] + ch.bbox[3]);
                if (cy_mid >= y_top - 0.1f * hmed && cy_mid <= y_bot + 0.1f * hmed) {
                    return true;
                }
            }
            return false;
        };

        // Merge consecutive lines belonging to the same paragraph/column
        float prose_hmed = hmed;
        if (!hsegs.empty()) {
            std::vector<float> ph;
            ph.reserve(hsegs.size());
            for (const auto& s : hsegs) ph.push_back(s.avg_h);
            std::sort(ph.begin(), ph.end());
            prose_hmed = std::max(0.004f, ph[ph.size() / 2]);
        }
        auto is_heading_seg = [&](size_t idx, const LineSegBlock& s) {
            if (s.text.size() > 140) return false;
            if (s.is_frac || s.text.find("<frac>") != std::string::npos) return false;
            if (s.y1 > 0.80f) return false;
            if (fast_detail::starts_list_marker(s.text)) return false;
            if (s.text.find(" = ") != std::string::npos ||
                s.text.find(" \xE2\x80\x93 ") != std::string::npos ||
                s.text.find(" - ") != std::string::npos ||
                s.text.find("______") != std::string::npos) {
                return false;
            }
            if (s.text.find(", ") != std::string::npos) return false;
            if (!s.text.empty() && s.text.back() == '.') {
                int spaces = 0;
                for (char ch : s.text) if (ch == ' ') ++spaces;
                if (spaces >= 3) return false;
            }
            const float w = s.x2 - s.x1;
            if (!ai_dets.empty()) {
                bool ai_doc_title = false, ai_sec_title = false, ai_prose = false;
                for (const auto& d : ai_dets) {
                    if (d.cls_id == doc_cls::DOC_TITLE && d.score >= 0.42f &&
                        ai_cov_of_box(s.x1, s.y1, s.x2, s.y2, d) >= 0.40f) {
                        ai_doc_title = true;
                    } else if ((d.cls_id == doc_cls::PARAGRAPH_TITLE || d.cls_id == doc_cls::TABLE_TITLE) &&
                               d.score >= 0.42f && ai_cov_of_box(s.x1, s.y1, s.x2, s.y2, d) >= 0.45f) {
                        ai_sec_title = true;
                    } else if ((d.cls_id == doc_cls::TEXT || d.cls_id == doc_cls::HEADER || d.cls_id == doc_cls::FOOTER) &&
                               d.score >= 0.55f && ai_cov_of_box(s.x1, s.y1, s.x2, s.y2, d) >= 0.65f) {
                        ai_prose = true;
                    }
                }
                if (ai_doc_title && !ai_prose && s.text.size() <= 110 && s.avg_h >= 0.85f * prose_hmed) {
                    return true;
                }
                if (ai_sec_title && !ai_prose && s.y1 >= 0.08f && s.y1 <= 0.85f &&
                    s.text.size() <= 96 && s.avg_h >= 0.85f * prose_hmed) {
                    return true;
                }
                if (ai_prose && !ai_doc_title && !ai_sec_title && s.avg_h < 1.48f * prose_hmed) {
                    return false;
                }
            }
            const bool centered_top = (w <= 0.45f &&
                                       std::fabs(0.5f * (s.x1 + s.x2) - 0.5f) <= 0.12f &&
                                       s.y1 < 0.22f);
            const bool isolated_top = (centered_top && idx == 0 && s.text.size() <= 80 &&
                                       (hsegs.size() <= 1 || (hsegs[1].y1 - s.y2) >= 0.5f * prose_hmed));
            const bool is_centered_title = (centered_top && s.avg_h >= 1.05f * prose_hmed) ||
                                           (isolated_top && s.avg_h >= 0.90f * prose_hmed);
            return is_centered_title || s.avg_h >= 1.48f * prose_hmed || (s.avg_h >= 1.32f * prose_hmed && w <= 0.58f);
        };
        float page_left = 0.08f, page_right = 0.90f;
        {
            std::vector<float> xs_left, xs_right;
            for (const auto& s : hsegs) {
                if ((s.x2 - s.x1) >= 0.25f) {
                    xs_left.push_back(s.x1);
                    xs_right.push_back(s.x2);
                }
            }
            if (!xs_left.empty()) {
                std::sort(xs_left.begin(), xs_left.end());
                std::sort(xs_right.begin(), xs_right.end());
                page_left = xs_left[xs_left.size() / 10];
                page_right = xs_right[(xs_right.size() * 9) / 10];
            }
        }
        auto is_ai_edge_role = [&](const LineSegBlock& s) {
            for (const auto& d : ai_dets) {
                if (d.cls_id == doc_cls::HEADER && d.score >= 0.42f &&
                    s.y1 < 0.14f && ai_cov_of_box(s.x1, s.y1, s.x2, s.y2, d) >= 0.50f) {
                    return static_cast<int>(doc_cls::HEADER);
                }
                if (((d.cls_id == doc_cls::FOOTER && d.score >= 0.42f) ||
                     (d.cls_id == doc_cls::NUMBER && d.score >= 0.38f && s.y1 > 0.82f)) &&
                    ai_cov_of_box(s.x1, s.y1, s.x2, s.y2, d) >= 0.50f) {
                    return static_cast<int>(doc_cls::FOOTER);
                }
            }
            return -1;
        };
        bool first_heading = true;
        for (size_t i = 0; i < hsegs.size(); ++i) {
            if (hsegs[i].merged) continue;
            LineSegBlock cur = hsegs[i];
            float last_x2 = cur.x2;
            const bool is_head = is_heading_seg(i, cur);
            const int cur_edge = ai_dets.empty() ? -1 : is_ai_edge_role(cur);
            if (!is_head && !fast_detail::starts_list_marker(cur.text)) {
                for (size_t j = i + 1; j < hsegs.size(); ++j) {
                    if (hsegs[j].merged) continue;
                    const float dy = hsegs[j].y1 - cur.y2;
                    if (dy > 1.35f * hmed) break;
                    if (dy < -0.5f * hmed) continue;
                    if (cur.ai_col_id >= 0 && hsegs[j].ai_col_id >= 0 && cur.ai_col_id != hsegs[j].ai_col_id) {
                        continue;
                    }
                    if (!ai_dets.empty() && cur_edge != is_ai_edge_role(hsegs[j])) {
                        if (dy >= -0.2f * hmed) break;
                        continue;
                    }
                    const float ov = std::min(cur.x2, hsegs[j].x2) - std::max(cur.x1, hsegs[j].x1);
                    const float mw = std::max(1e-4f, std::min(cur.x2 - cur.x1, hsegs[j].x2 - hsegs[j].x1));
                    const bool j_head = is_heading_seg(j, hsegs[j]);
                    if (j_head || fast_detail::starts_list_marker(hsegs[j].text)) {
                        if (ov >= 0.35f * mw && dy >= -0.2f * hmed) break;
                        continue;
                    }
                    const float dx1 = std::fabs(cur.x1 - hsegs[j].x1);
                    const bool left_aligned = (dx1 <= 0.04f);
                    const bool center_aligned = (dx1 <= 0.08f) &&
                                                (std::fabs(0.5f * (cur.x1 + cur.x2) - 0.5f * (hsegs[j].x1 + hsegs[j].x2)) <= 0.04f);
                    const bool cur_indented = (cur.x1 >= page_left + 0.045f);
                    const bool j_indented = (hsegs[j].x1 >= page_left + 0.045f);
                    const bool cur_short_end = (last_x2 < page_right - 0.14f);
                    const bool para_break = !center_aligned &&
                                            ((cur_indented && j_indented && ((cur.x2 - cur.x1) >= 0.22f || cur_short_end)) ||
                                             (cur_short_end && j_indented));
                    if (ov >= 0.35f * mw) {
                        if ((left_aligned || center_aligned) && !para_break && !has_barrier_between(cur.y2, hsegs[j].y1)) {
                            cur.x1 = std::min(cur.x1, hsegs[j].x1);
                            cur.x2 = std::max(cur.x2, hsegs[j].x2);
                            cur.y2 = std::max(cur.y2, hsegs[j].y2);
                            last_x2 = hsegs[j].x2;
                            cur.text += "\n" + hsegs[j].text;
                            hsegs[j].merged = true;
                        } else if ((hsegs[j].y1 + hsegs[j].y2) > (cur.y1 + cur.y2)) {
                            break;
                        }
                    }
                }
            }

            std::string cls = "Text";
            std::string body = cur.text;
            if (is_head) {
                for (char& ch : body) if (ch == '\n') ch = ' ';
                bool ai_is_doc_title = false;
                for (const auto& d : ai_dets) {
                    if (d.cls_id == doc_cls::DOC_TITLE && d.score >= 0.42f &&
                        ai_cov_of_box(cur.x1, cur.y1, cur.x2, cur.y2, d) >= 0.40f) {
                        ai_is_doc_title = true;
                        break;
                    }
                }
                if (ai_is_doc_title || (first_heading && cur.y1 < 0.25f)) {
                    cls = "Title";
                    body = "# " + body;
                    first_heading = false;
                } else {
                    cls = "Section-header";
                    body = "## " + body;
                }
            } else if (cur_edge == doc_cls::HEADER) {
                cls = "Page-header";
            } else if (cur_edge == doc_cls::FOOTER) {
                cls = "Page-footer";
            } else if (fast_detail::starts_list_marker(body)) {
                cls = "List-item";
            }
            chunks.push_back({cur.y1, cur.x1, {cur.x1, cur.y1, cur.x2, cur.y2}, cls, std::move(body), cur.ai_col_id});
        }

        // Order blocks top-to-bottom strictly (transitive), reading full left AI columns before right columns
        std::sort(chunks.begin(), chunks.end(), [](const BlockChunk& a, const BlockChunk& b) {
            if (a.y1 != b.y1) return a.y1 < b.y1;
            return a.x1 < b.x1;
        });
        for (size_t ci = 0; ci < chunks.size(); ) {
            if (chunks[ci].ai_col_id < 0) { ++ci; continue; }
            size_t cj = ci + 1;
            while (cj < chunks.size() && chunks[cj].ai_col_id >= 0) ++cj;
            if (cj - ci >= 2) {
                std::sort(chunks.begin() + static_cast<std::ptrdiff_t>(ci),
                          chunks.begin() + static_cast<std::ptrdiff_t>(cj),
                          [](const BlockChunk& a, const BlockChunk& b) {
                              if (a.ai_col_id != b.ai_col_id) return a.ai_col_id < b.ai_col_id;
                              if (a.y1 != b.y1) return a.y1 < b.y1;
                              return a.x1 < b.x1;
                          });
            }
            ci = cj;
        }
        for (size_t i = 0; i < chunks.size(); ) {
            if (chunks[i].ai_col_id >= 0) { ++i; continue; }
            float band_y1 = chunks[i].bbox[1];
            float band_y2 = chunks[i].bbox[3];
            size_t j = i + 1;
            while (j < chunks.size()) {
                if (chunks[j].ai_col_id >= 0) break;
                const float ovY = std::min(band_y2, chunks[j].bbox[3]) - std::max(band_y1, chunks[j].bbox[1]);
                const float minH = std::min(band_y2 - band_y1, chunks[j].bbox[3] - chunks[j].bbox[1]);
                if (ovY < 0.35f * std::max(0.01f, minH)) break;
                bool disjoint = true;
                for (size_t k = i; k < j; ++k) {
                    const float ovX = std::min(chunks[k].bbox[2], chunks[j].bbox[2]) -
                                      std::max(chunks[k].bbox[0], chunks[j].bbox[0]);
                    if (ovX > 0.02f) {
                        disjoint = false;
                        break;
                    }
                }
                if (!disjoint) break;
                band_y1 = std::min(band_y1, chunks[j].bbox[1]);
                band_y2 = std::max(band_y2, chunks[j].bbox[3]);
                ++j;
            }
            if (j - i >= 2) {
                std::sort(chunks.begin() + static_cast<std::ptrdiff_t>(i),
                          chunks.begin() + static_cast<std::ptrdiff_t>(j),
                          [](const BlockChunk& a, const BlockChunk& b) {
                              if (a.ai_col_id >= 0 && b.ai_col_id >= 0 && a.ai_col_id != b.ai_col_id) {
                                  return a.ai_col_id < b.ai_col_id;
                              }
                              return a.x1 < b.x1;
                          });
            }
            i = j;
        }

        std::string fused;
        for (size_t i = 0; i < chunks.size(); ++i) {
            if (chunks[i].body.empty()) continue;
            char bbox_buf[128];
            std::snprintf(bbox_buf, sizeof(bbox_buf), "<!-- BBOX:%.3f,%.3f,%.3f,%.3f,%s -->\n",
                          chunks[i].bbox[0], chunks[i].bbox[1], chunks[i].bbox[2], chunks[i].bbox[3],
                          chunks[i].cls.c_str());
            if (!fused.empty()) fused += "\n\n";
            fused += bbox_buf;
            fused += chunks[i].body;
        }

        if (out_blocks) *out_blocks = static_cast<int>(chunks.size());
        return fused.empty() ? text_res.markdown : fused;
    }

    template <typename ResultT>
    static ResultT run(
            const img::ImageRGB& orig_img,
            text::TextOcrEngine& text_engine,
            qtensor::PersistentThreadPool& pool,
            const std::function<void(int, const char*)>& progress_cb = nullptr,
            const std::function<void(int, const std::string&)>& partial_cb = nullptr,
            const std::atomic<bool>* cancel_flag = nullptr,
            const DocLayoutEngine* layout_engine = nullptr,
            const TableStructureEngine* table_engine = nullptr) {
        const auto t_start = std::chrono::steady_clock::now();
        ResultT res;

        if (progress_cb) progress_cb(10, "OCR-Text 2K (Turbo)...");
        auto text_res = text_engine.run(orig_img, pool);
        const auto t_text = std::chrono::steady_clock::now();
        res.text_ms = std::chrono::duration<double, std::milli>(t_text - t_start).count();
        res.text_only = text_res.full_text;
        res.text_lines = static_cast<int>(text_res.lines.size());

        if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
            res.markdown = text_res.markdown;
            res.cancelled = true;
            res.total_ms = res.text_ms;
            return res;
        }
        if (text_res.lines.empty()) {
            res.markdown = text_res.markdown;
            res.total_ms = res.text_ms;
            return res;
        }

        if (progress_cb) progress_cb(70, "AI Layout & Table Refine...");
        const auto t_lay0 = std::chrono::steady_clock::now();

        std::vector<LayoutDet> ai_dets;
        const std::vector<LayoutDet>* ai_ptr = nullptr;
        if (layout_engine && layout_engine->is_loaded()) {
            img::ImageRGB upright_img = (text_res.rotation_deg != 0)
                    ? img::rotate_cw(orig_img, text_res.rotation_deg)
                    : orig_img;
            img::ImageRGB ai_img = text::TextOcrEngine::preprocess_for_layout(upright_img, pool);
            ai_dets = layout_engine->detect(ai_img, pool);
            ai_ptr = &ai_dets;

            // Closed-loop Targeted Re-OCR on dense/low-conf AI TABLE regions on high-res pages
            const int up_w = std::max(1, upright_img.width);
            const int up_h = std::max(1, upright_img.height);
            const int max_up = std::max(up_w, up_h);
            const float up_wf = static_cast<float>(up_w);
            const float up_hf = static_cast<float>(up_h);
            const float orig_wf = static_cast<float>(std::max(1, orig_img.width));
            const float orig_hf = static_cast<float>(std::max(1, orig_img.height));

            auto to_upright_pt = [&](float ox, float oy, float& ux, float& uy) {
                ux = ox; uy = oy;
                if (text_res.rotation_deg == 90) { ux = (orig_hf - 1.0f) - oy; uy = ox; }
                else if (text_res.rotation_deg == 180) { ux = (orig_wf - 1.0f) - ox; uy = (orig_hf - 1.0f) - oy; }
                else if (text_res.rotation_deg == 270) { ux = oy; uy = (orig_wf - 1.0f) - ox; }
            };
            auto count_ns = [](const std::string& s) {
                size_t c = 0;
                for (unsigned char ch : s) if (ch > ' ') ++c;
                return c;
            };

            if (max_up >= 1200) {
                int reocr_count = 0;
                for (const auto& d : ai_dets) {
                    if (reocr_count >= 1) break;
                    if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) break;
                    const float da = std::max(0.0f, d.x2 - d.x1) * std::max(0.0f, d.y2 - d.y1);
                    if (d.cls_id != doc_cls::TABLE || d.score < 0.45f || da < 0.02f) continue;

                    std::vector<size_t> old_idxs;
                    double conf_sum = 0.0;
                    size_t orig_chars = 0;
                    std::vector<float> px_hs;
                    for (size_t li = 0; li < text_res.lines.size(); ++li) {
                        const auto& ln = text_res.lines[li];
                        float min_x = 1e9f, min_y = 1e9f, max_x = -1e9f, max_y = -1e9f;
                        for (int k = 0; k < 4; ++k) {
                            float ux, uy;
                            to_upright_pt(ln.box[k].x, ln.box[k].y, ux, uy);
                            min_x = std::min(min_x, ux);
                            max_x = std::max(max_x, ux);
                            min_y = std::min(min_y, uy);
                            max_y = std::max(max_y, uy);
                        }
                        const float lcx = 0.5f * (min_x + max_x) / up_wf;
                        const float lcy = 0.5f * (min_y + max_y) / up_hf;
                        if (lcx >= d.x1 - 0.008f && lcx <= d.x2 + 0.008f &&
                            lcy >= d.y1 - 0.008f && lcy <= d.y2 + 0.008f) {
                            old_idxs.push_back(li);
                            conf_sum += ln.confidence;
                            orig_chars += count_ns(ln.text);
                            px_hs.push_back(max_y - min_y);
                        }
                    }
                    if (old_idxs.size() < 3) continue;
                    std::sort(px_hs.begin(), px_hs.end());
                    const float mean_conf = static_cast<float>(conf_sum / old_idxs.size());
                    const float med_h_px = px_hs[px_hs.size() / 2];
                    const bool needs_reocr = (mean_conf < 0.78f && med_h_px < 16.0f);
                    if (!needs_reocr) continue;

                    const int pad_px = 12;
                    const int px1 = std::max(0, static_cast<int>(std::floor(d.x1 * up_wf)) - pad_px);
                    const int py1 = std::max(0, static_cast<int>(std::floor(d.y1 * up_hf)) - pad_px);
                    const int px2 = std::min(up_w, static_cast<int>(std::ceil(d.x2 * up_wf)) + pad_px);
                    const int py2 = std::min(up_h, static_cast<int>(std::ceil(d.y2 * up_hf)) + pad_px);
                    if (px2 - px1 < 48 || py2 - py1 < 48) continue;

                    ++reocr_count;
                    img::ImageRGB tcrop = fast_detail::crop_rgb_subimage(upright_img, px1, py1, px2, py2);
                    auto crop_res = text_engine.run_crop(tcrop, pool, 1024);

                    std::vector<text::OcrLineResult> kept_crop;
                    double crop_conf_sum = 0.0;
                    size_t crop_chars = 0;
                    for (auto& cl : crop_res.lines) {
                        text::QuadBox up_box = cl.box;
                        float cx_sum = 0.0f, cy_sum = 0.0f;
                        for (int k = 0; k < 4; ++k) {
                            up_box[k].x += static_cast<float>(px1);
                            up_box[k].y += static_cast<float>(py1);
                            cx_sum += up_box[k].x;
                            cy_sum += up_box[k].y;
                        }
                        const float lcx = (0.25f * cx_sum) / up_wf;
                        const float lcy = (0.25f * cy_sum) / up_hf;
                        if (lcx >= d.x1 - 0.008f && lcx <= d.x2 + 0.008f &&
                            lcy >= d.y1 - 0.008f && lcy <= d.y2 + 0.008f) {
                            cl.box = text::TextOcrEngine::unrotate_box(up_box, text_res.rotation_deg, orig_img.width, orig_img.height);
                            crop_conf_sum += cl.confidence;
                            crop_chars += count_ns(cl.text);
                            kept_crop.push_back(std::move(cl));
                        }
                    }
                    if (kept_crop.empty()) continue;
                    const float crop_mean_conf = static_cast<float>(crop_conf_sum / kept_crop.size());
                    if (kept_crop.size() * 100 >= old_idxs.size() * 85 &&
                        (crop_mean_conf > mean_conf + 0.01f || crop_chars > orig_chars + 4)) {
                        std::vector<bool> drop_old(text_res.lines.size(), false);
                        int max_row = 0;
                        for (const auto& ln : text_res.lines) max_row = std::max(max_row, ln.row);
                        for (size_t idx : old_idxs) drop_old[idx] = true;

                        std::vector<text::OcrLineResult> merged;
                        merged.reserve(text_res.lines.size() - old_idxs.size() + kept_crop.size());
                        for (size_t li = 0; li < text_res.lines.size(); ++li) {
                            if (!drop_old[li]) merged.push_back(std::move(text_res.lines[li]));
                        }
                        const int row_base = max_row + 10;
                        for (auto& kc : kept_crop) {
                            kc.row += row_base;
                            merged.push_back(std::move(kc));
                        }
                        text_res.lines = std::move(merged);
                        res.text_lines = static_cast<int>(text_res.lines.size());
                    }
                }
            }
        }

        if (progress_cb) progress_cb(85, "Pixel Grid Table & Layout...");
        int layout_blocks = 0;
        std::string md = format_from_text_result(orig_img, text_res, &layout_blocks, layout_engine, &pool, table_engine, ai_ptr);
        const auto t_end = std::chrono::steady_clock::now();

        res.layout_vision_ms = 0.0;
        res.layout_total_ms = std::chrono::duration<double, std::milli>(t_end - t_lay0).count();
        res.layout_tokens = 0;
        res.layout_blocks = layout_blocks;
        res.markdown = std::move(md);
        res.total_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();

        if (partial_cb) partial_cb(0, res.markdown);
        if (progress_cb) progress_cb(100, "Turbo Hybrid Done");
        return res;
    }
};

}  // namespace qtensor::ocr::hybrid
