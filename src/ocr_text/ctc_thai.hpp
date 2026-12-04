#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace qtensor::ocr::text {

struct CtcChar {
    std::string ch;
    float x0 = 0.0f;
    float x1 = 0.0f;
    float prob = 0.0f;
};

struct RecOutput {
    std::string text;
    float confidence = 0.0f;
    std::vector<CtcChar> chars;
};

namespace utf8 {

inline std::vector<char32_t> decode(const std::string& s) {
    std::vector<char32_t> out;
    out.reserve(s.size());
    const uint8_t* p = reinterpret_cast<const uint8_t*>(s.data());
    size_t i = 0, n = s.size();
    while (i < n) {
        uint8_t c = p[i];
        char32_t cp = 0;
        if (c < 0x80) {
            cp = c;
            i += 1;
        } else if ((c & 0xE0) == 0xC0 && i + 1 < n) {
            cp = ((c & 0x1F) << 6) | (p[i + 1] & 0x3F);
            i += 2;
        } else if ((c & 0xF0) == 0xE0 && i + 2 < n) {
            cp = ((c & 0x0F) << 12) | ((p[i + 1] & 0x3F) << 6) | (p[i + 2] & 0x3F);
            i += 3;
        } else if ((c & 0xF8) == 0xF0 && i + 3 < n) {
            cp = ((c & 0x07) << 18) | ((p[i + 1] & 0x3F) << 12) | ((p[i + 2] & 0x3F) << 6) | (p[i + 3] & 0x3F);
            i += 4;
        } else {
            ++i;
            continue;
        }
        out.push_back(cp);
    }
    return out;
}

inline void append_cp(std::string& out, char32_t cp) {
    if (cp < 0x80) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

inline std::string encode(const std::vector<char32_t>& cps) {
    std::string out;
    out.reserve(cps.size() * 3);
    for (char32_t cp : cps) append_cp(out, cp);
    return out;
}

}  // namespace utf8

namespace thai_norm {

inline bool is_vowel_mark(char32_t c) {
    return c == 0x0E31 || (c >= 0x0E34 && c <= 0x0E3A) || c == 0x0E47;
}
inline bool is_tone_mark(char32_t c) {
    return (c >= 0x0E48 && c <= 0x0E4C) || c == 0x0E4E;
}
inline bool is_nikhahit(char32_t c) {
    return c == 0x0E4D;
}
inline bool is_mark(char32_t c) {
    return is_vowel_mark(c) || is_tone_mark(c) || is_nikhahit(c);
}
inline int mark_rank(char32_t c) {
    return is_vowel_mark(c) ? 0 : (is_tone_mark(c) ? 1 : 2);
}
inline bool is_thai_cons(char32_t c) {
    return c >= 0x0E01 && c <= 0x0E2E;
}
inline bool is_thai_char(char32_t c) {
    return c >= 0x0E00 && c <= 0x0E7F;
}
inline bool is_thai_leading_vowel(char32_t c) {
    return c >= 0x0E40 && c <= 0x0E44;
}
inline bool is_digit(char32_t c) {
    return (c >= U'0' && c <= U'9') || (c >= 0x0E50 && c <= 0x0E59);
}
inline bool is_latin(char32_t c) {
    return (c >= U'A' && c <= U'Z') || (c >= U'a' && c <= U'z');
}

inline char32_t map_pua(char32_t c) {
    switch (c) {
        case 0xF700: return 0x0E10;
        case 0xF701: return 0x0E34;
        case 0xF702: return 0x0E35;
        case 0xF703: return 0x0E36;
        case 0xF704: return 0x0E37;
        case 0xF705: case 0xF70A: case 0xF713: return 0x0E48;
        case 0xF706: case 0xF70B: case 0xF714: return 0x0E49;
        case 0xF707: case 0xF70C: case 0xF715: return 0x0E4A;
        case 0xF708: case 0xF70D: case 0xF716: return 0x0E4B;
        case 0xF709: case 0xF70E: case 0xF717: return 0x0E4C;
        case 0xF70F: return 0x0E0D;
        case 0xF710: return 0x0E31;
        case 0xF711: return 0x0E4D;
        case 0xF712: return 0x0E47;
        case 0xF718: return 0x0E38;
        case 0xF719: return 0x0E39;
        case 0xF71A: return 0x0E3A;
        case 0x00A0: return U' ';
        default: return c;
    }
}

inline std::string canonical(const std::string& input) {
    auto raw = utf8::decode(input);
    std::vector<char32_t> cps;
    cps.reserve(raw.size());
    for (char32_t c : raw) {
        if (c == 0x200B || c == 0x200C || c == 0x200D || c == 0x2060 || c == 0x00AD || c == 0xFEFF) {
            continue;
        }
        cps.push_back(map_pua(c));
    }

    // Order runs of >=2 marks & deduplicate
    for (size_t i = 0; i < cps.size();) {
        if (!is_mark(cps[i])) { ++i; continue; }
        size_t j = i + 1;
        while (j < cps.size() && is_mark(cps[j])) ++j;
        if (j - i >= 2) {
            std::stable_sort(cps.begin() + i, cps.begin() + j, [](char32_t a, char32_t b) {
                return mark_rank(a) < mark_rank(b);
            });
            std::vector<char32_t> uniq;
            for (size_t k = i; k < j; ++k) {
                if (uniq.empty() || uniq.back() != cps[k]) uniq.push_back(cps[k]);
            }
            cps.erase(cps.begin() + i, cps.begin() + j);
            cps.insert(cps.begin() + i, uniq.begin(), uniq.end());
            i += uniq.size();
        } else {
            i = j;
        }
    }

    // Compose sara am: ([่-๋]?)ํ([่-๋]?)า -> \1\2ำ
    std::vector<char32_t> out;
    out.reserve(cps.size());
    for (size_t i = 0; i < cps.size(); ++i) {
        if (cps[i] == 0x0E4D) {
            char32_t t1 = 0, t2 = 0;
            size_t next_i = i + 1;
            if (!out.empty() && out.back() >= 0x0E48 && out.back() <= 0x0E4B) {
                t1 = out.back();
            }
            if (next_i < cps.size() && cps[next_i] >= 0x0E48 && cps[next_i] <= 0x0E4B) {
                t2 = cps[next_i];
                ++next_i;
            }
            if (next_i < cps.size() && cps[next_i] == 0x0E32) {
                if (t1) out.pop_back();
                if (t1) out.push_back(t1);
                if (t2) out.push_back(t2);
                out.push_back(0x0E33);
                i = next_i;
                continue;
            }
        }
        out.push_back(cps[i]);
    }

    // เเ -> แ and ำำ -> ำ
    std::vector<char32_t> out2;
    out2.reserve(out.size());
    for (size_t i = 0; i < out.size(); ++i) {
        if (i + 1 < out.size() && out[i] == 0x0E40 && out[i + 1] == 0x0E40) {
            out2.push_back(0x0E41);
            ++i;
        } else if (i + 1 < out.size() && out[i] == 0x0E33 && out[i + 1] == 0x0E33) {
            out2.push_back(0x0E33);
            ++i;
        } else {
            out2.push_back(out[i]);
        }
    }

    // Collapse horizontal whitespace & trim
    std::vector<char32_t> trimmed;
    trimmed.reserve(out2.size());
    bool prev_sp = true;
    for (char32_t c : out2) {
        if (c == U' ' || c == U'\t' || c == U'\f' || c == U'\v') {
            if (!prev_sp) trimmed.push_back(U' ');
            prev_sp = true;
        } else {
            trimmed.push_back(c);
            prev_sp = false;
        }
    }
    while (!trimmed.empty() && trimmed.back() == U' ') trimmed.pop_back();
    return utf8::encode(trimmed);
}

inline std::string fix_scripts(const std::string& input) {
    auto cps = utf8::decode(input);
    for (size_t i = 0; i < cps.size(); ++i) {
        if ((cps[i] == U'W' || cps[i] == U'w') &&
            (i == 0 || !is_latin(cps[i - 1]))) {
            size_t j = i + 1;
            if (j < cps.size() && cps[j] == U'.') ++j;
            if (j < cps.size() && ((cps[j] >= 0x0E01 && cps[j] <= 0x0E2E) || (cps[j] >= 0x0E40 && cps[j] <= 0x0E44))) {
                cps[i] = 0x0E1E;  // พ
            }
        }
        if (cps[i] == U'O' || cps[i] == U'o' || cps[i] == U'0') {
            bool prev_td = (i > 0 && cps[i - 1] >= 0x0E50 && cps[i - 1] <= 0x0E59);
            bool next_td = (i + 1 < cps.size() && cps[i + 1] >= 0x0E50 && cps[i + 1] <= 0x0E59);
            if (prev_td || next_td) {
                cps[i] = 0x0E50;  // ๐
            } else if (cps[i] == U'O' || cps[i] == U'o') {
                const bool prev_lat = (i > 0 && is_latin(cps[i - 1]));
                const bool next_lat = (i + 1 < cps.size() && is_latin(cps[i + 1]));
                const bool prev_ad = (i > 0 && is_digit(cps[i - 1]));
                const bool next_ad = (i + 1 < cps.size() && is_digit(cps[i + 1]));
                // e.g. O.00 -> 0.00
                const bool lead_dec = !prev_lat && (i + 2 < cps.size() && cps[i + 1] == U'.' && is_digit(cps[i + 2]));
                // e.g. O6:53 -> 06:53
                const bool lead_time = !prev_lat && (i + 2 < cps.size() && is_digit(cps[i + 1]) && cps[i + 2] == U':');
                // e.g. 134.O0 -> 134.00 or 10O.00 -> 100.00
                const bool after_dec = (i >= 2 && cps[i - 1] == U'.' && is_digit(cps[i - 2]) && !next_lat);
                const bool mid_digits = !next_lat && prev_ad &&
                        (next_ad || (i + 2 < cps.size() && cps[i + 1] == U'.' && is_digit(cps[i + 2])));
                if (lead_dec || lead_time || after_dec || mid_digits) {
                    cps[i] = U'0';
                }
            }
        }
    }
    // Strip impossible Thai CTC diacritic hallucinations (e.g. ต๋ำ->ตำ, อ๋ำ->อำ, ตั้อง->ต้อง)
    std::vector<char32_t> cleaned;
    cleaned.reserve(cps.size());
    auto is_sara_am_chattawa_base = [](char32_t c) {
        return c == 0x0E15 /* ต */ || c == 0x0E2D /* อ */ ||
               c == 0x0E01 /* ก */ || c == 0x0E08 /* จ */ ||
               c == 0x0E14 /* ด */ || c == 0x0E1A /* บ */ ||
               c == 0x0E1B /* ป */;
    };
    for (size_t i = 0; i < cps.size(); ++i) {
        // C + ๋ (U+0E4B) + ำ (U+0E33) -> C + ำ
        if (cps[i] == 0x0E4B && i > 0 && is_sara_am_chattawa_base(cps[i - 1]) &&
            i + 1 < cps.size() && cps[i + 1] == 0x0E33) {
            continue;
        }
        // ต + ั (U+0E31) + ้ (U+0E49) + อ (U+0E2D) -> ต้อง (e.g. ถูกตั้อง -> ถูกต้อง)
        if (cps[i] == 0x0E31 && i > 0 && cps[i - 1] == 0x0E15 &&
            i + 2 < cps.size() && cps[i + 1] == 0x0E49 && cps[i + 2] == 0x0E2D) {
            continue;
        }
        // Collapse impossible consecutive Thai tone marks (U+0E48..U+0E4B)
        if (cps[i] >= 0x0E48 && cps[i] <= 0x0E4B && !cleaned.empty() &&
            cleaned.back() >= 0x0E48 && cleaned.back() <= 0x0E4B) {
            continue;
        }
        // Impossible tone in "ปร่ะ" -> "ประ" (e.g. "ปร่ะกาศ" -> "ประกาศ")
        if (cps[i] == 0x0E48 && i >= 2 && cps[i - 2] == 0x0E1B && cps[i - 1] == 0x0E23 &&
            i + 1 < cps.size() && cps[i + 1] == 0x0E30) {
            continue;
        }
        // ั (U+0E31) immediately before า (U+0E32) is impossible -> ้ (U+0E49), e.g. ลูกคัา -> ลูกค้า
        if (cps[i] == 0x0E31 && i + 1 < cps.size() && cps[i + 1] == 0x0E32) {
            cleaned.push_back(0x0E49);
            continue;
        }
        cleaned.push_back(cps[i]);
    }
    auto replace_seq = [&](const std::vector<char32_t>& from, const std::vector<char32_t>& to) {
        if (cleaned.size() < from.size()) return;
        for (size_t i = 0; i + from.size() <= cleaned.size(); ++i) {
            bool match = true;
            for (size_t j = 0; j < from.size(); ++j) {
                if (cleaned[i + j] != from[j]) { match = false; break; }
            }
            if (match) {
                for (size_t j = 0; j < from.size(); ++j) cleaned[i + j] = to[j];
            }
        }
    };
    // เสรีจ -> เสร็จ
    replace_seq({0x0E40, 0x0E2A, 0x0E23, 0x0E35, 0x0E08},
                {0x0E40, 0x0E2A, 0x0E23, 0x0E47, 0x0E08});
    // ราขละเอีขด -> รายละเอียด
    replace_seq({0x0E23, 0x0E32, 0x0E02, 0x0E25, 0x0E30, 0x0E40, 0x0E2D, 0x0E35, 0x0E02, 0x0E14},
                {0x0E23, 0x0E32, 0x0E22, 0x0E25, 0x0E30, 0x0E40, 0x0E2D, 0x0E35, 0x0E22, 0x0E14});
    // ค่ำธรรมเนียม -> ค่าธรรมเนียม
    replace_seq({0x0E04, 0x0E48, 0x0E33, 0x0E18, 0x0E23, 0x0E23, 0x0E21, 0x0E40, 0x0E19, 0x0E35, 0x0E22, 0x0E21},
                {0x0E04, 0x0E48, 0x0E32, 0x0E18, 0x0E23, 0x0E23, 0x0E21, 0x0E40, 0x0E19, 0x0E35, 0x0E22, 0x0E21});
    // Fix clipped " าท" after a digit at word end -> " บาท" (e.g. 134.00 าท -> 134.00 บาท)
    for (size_t i = 0; i + 3 < cleaned.size(); ++i) {
        if (is_digit(cleaned[i]) && cleaned[i + 1] == U' ' &&
            cleaned[i + 2] == 0x0E32 && cleaned[i + 3] == 0x0E17 &&
            (i + 4 == cleaned.size() || cleaned[i + 4] == U' ')) {
            cleaned.insert(cleaned.begin() + static_cast<std::ptrdiff_t>(i + 2), 0x0E1A);
            break;
        }
    }
    std::string out = utf8::encode(cleaned);

    // Fix handwritten-font URL confusions ("พพพ.facebook,com" -> "www.facebook.com")
    for (size_t pos = 0; (pos = out.find("\xE0\xB8\x9E\xE0\xB8\x9E\xE0\xB8\x9E.", pos)) != std::string::npos; ) {
        size_t after = pos + 10;
        if (after < out.size() && is_latin(static_cast<unsigned char>(out[after]))) {
            out.replace(pos, 10, "www.");
            pos += 4;
        } else {
            pos += 10;
        }
    }
    static const char* kTlds[] = {",com", ",co.th", ",net", ",org"};
    for (const char* tld : kTlds) {
        const size_t tlen = std::strlen(tld);
        for (size_t pos = 0; (pos = out.find(tld, pos)) != std::string::npos; ) {
            if (pos > 0 && (is_latin(static_cast<unsigned char>(out[pos - 1])) ||
                            is_digit(static_cast<unsigned char>(out[pos - 1])))) {
                out[pos] = '.';
            }
            pos += tlen;
        }
    }

    // Trim isolated watermark edge ghost tokens on aged paper ("๘l", "๘f", "๐/", "๘ ๘")
    static const char* kEdgeGhosts[] = {"\xE0\xB9\x98l", "\xE0\xB9\x98" "f", "\xE0\xB9\x90/", "\xE0\xB9\x98 \xE0\xB9\x98"};
    bool trimmed_ghost = true;
    while (trimmed_ghost) {
        trimmed_ghost = false;
        for (const char* g : kEdgeGhosts) {
            const size_t glen = std::strlen(g);
            if (out.size() > glen + 1 && out.compare(0, glen, g) == 0 && out[glen] == ' ') {
                out.erase(0, glen + 1);
                trimmed_ghost = true;
            }
            if (out.size() > glen + 1 && out.compare(out.size() - glen, glen, g) == 0 &&
                out[out.size() - glen - 1] == ' ') {
                out.erase(out.size() - glen - 1);
                trimmed_ghost = true;
            }
        }
    }
    return out;
}

inline int count_mixed_latin_in_thai(const std::string& s) {
    int count = 0;
    size_t i = 0;
    while (i < s.size()) {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n')) ++i;
        size_t j = i;
        while (j < s.size() && s[j] != ' ' && s[j] != '\t' && s[j] != '\n') ++j;
        if (j > i) {
            auto tok = utf8::decode(s.substr(i, j - i));
            bool has_thai = false;
            int lat = 0;
            for (char32_t c : tok) {
                if (c >= 0x0E01 && c <= 0x0E4E) has_thai = true;
                if (is_latin(c)) ++lat;
            }
            if (has_thai) count += lat;
        }
        i = j;
    }
    return count;
}

inline float invalid_share(const std::string& s) {
    auto cps = utf8::decode(s);
    int thai = 0, bad = 0;
    for (size_t i = 0; i < cps.size(); ++i) {
        char32_t ch = cps[i];
        if (!is_thai_char(ch)) continue;
        ++thai;
        char32_t prev = (i > 0) ? cps[i - 1] : U' ';
        if (is_mark(ch)) {
            bool ok = is_thai_cons(prev) || (is_mark(prev) && i >= 2 && is_thai_cons(cps[i - 2]));
            if (!ok) ++bad;
        } else if (is_thai_leading_vowel(ch)) {
            if (!(i + 1 < cps.size() && is_thai_cons(cps[i + 1]))) ++bad;
        }
    }
    return thai > 0 ? static_cast<float>(bad) / static_cast<float>(thai) : 0.0f;
}

inline bool should_drop(const std::string& text, float conf, float hratio,
                        float drop_below = 0.8f, int min_chars = 2,
                        int min_chars_digits = 1, float min_chars_digits_height = 0.62f,
                        bool min_chars_latin = true, float junk_below = 0.9f, float junk_invalid = 0.05f) {
    if (text.empty()) return true;
    if (conf < 0.68f) return true;
    auto cps = utf8::decode(text);
    std::vector<char32_t> bare;
    for (char32_t c : cps) if (c != U' ') bare.push_back(c);
    if (conf < drop_below) {
        if (bare.size() < 3 || hratio < 0.45f || invalid_share(text) > 0.0f || bare[0] == 0x0E46) {
            return true;
        }
        int n_thai_letter = 0, n_latin = 0, n_digit = 0;
        for (char32_t c : bare) {
            if (is_digit(c)) ++n_digit;
            else if (is_latin(c)) ++n_latin;
            else if (is_thai_char(c)) ++n_thai_letter;
        }
        if ((n_digit > 0 && (n_thai_letter > 0 || n_latin > 0)) ||
            (n_thai_letter == 0 && n_latin == 0 && n_digit == 0)) {
            return true;
        }
    }
    int req = min_chars;
    if (min_chars_digits >= 0 && !bare.empty()) {
        bool all_ok = true;
        for (char32_t c : bare) {
            if (!(is_digit(c) || (min_chars_latin && is_latin(c)))) {
                all_ok = false;
                break;
            }
        }
        const float eff_digit_h = (conf >= 0.88f) ? std::min(min_chars_digits_height, 0.42f) : min_chars_digits_height;
        if (all_ok && (min_chars_digits_height <= 0.0f || hratio >= eff_digit_h)) {
            req = min_chars_digits;
        }
        if (bare.size() == 1 && is_thai_cons(bare[0]) && conf >= 0.90f && hratio >= 0.45f) {
            req = 1;
        }
    }
    if (static_cast<int>(bare.size()) < req) return true;
    if (conf < junk_below && invalid_share(text) > junk_invalid) return true;
    return false;
}

}  // namespace thai_norm

inline RecOutput ctc_decode_detail(const float* probs, int T, int V,
                                   const std::vector<std::string>& dict_chars,
                                   float stride, int crop_width) {
    std::vector<int> ids(T);
    std::vector<float> confs(T);
    std::vector<int> ids2(T, -1);
    std::vector<float> confs2(T, -1.0f);
    for (int t = 0; t < T; ++t) {
        const float* row = probs + static_cast<size_t>(t) * V;
        int best_id = 0, second_id = -1;
        float best_p = row[0], second_p = -1.0f;
        for (int v = 1; v < V; ++v) {
            const float p = row[v];
            if (p > best_p) {
                second_p = best_p;
                second_id = best_id;
                best_p = p;
                best_id = v;
            } else if (p > second_p) {
                second_p = p;
                second_id = v;
            }
        }
        ids[t] = best_id;
        confs[t] = best_p;
        ids2[t] = second_id;
        confs2[t] = second_p;
    }

    auto first_cp = [](const std::string& s) -> char32_t {
        if (s.empty()) return 0;
        auto cps = utf8::decode(s);
        return cps.empty() ? 0 : cps[0];
    };

    struct LatticeSym {
        std::string ch1;
        std::string ch2;
        char32_t cp1 = 0;
        char32_t cp2 = 0;
        float p1 = 0.0f;
        float p2 = 0.0f;
        float x0 = 0.0f;
        float x1 = 0.0f;
    };
    std::vector<LatticeSym> syms;
    syms.reserve(static_cast<size_t>(T));

    const int dict_n = static_cast<int>(dict_chars.size());
    int t = 0;
    while (t < T) {
        int end = t + 1;
        while (end < T && ids[end] == ids[t]) ++end;
        if (ids[t] != 0) {
            int alt_id = -1;
            float alt_p = -1.0f;
            for (int k = t; k < end; ++k) {
                if (ids2[k] > 0 && ids2[k] != ids[t] && confs2[k] > alt_p) {
                    alt_p = confs2[k];
                    alt_id = ids2[k];
                }
            }
            LatticeSym sym;
            sym.ch1 = (ids[t] < dict_n) ? dict_chars[ids[t]] : "";
            sym.cp1 = first_cp(sym.ch1);
            sym.p1 = confs[t];
            if (alt_id > 0 && alt_id < dict_n) {
                sym.ch2 = dict_chars[alt_id];
                sym.cp2 = first_cp(sym.ch2);
                sym.p2 = alt_p;
            }
            sym.x0 = std::min(1.0f, (t * stride) / std::max(1, crop_width));
            sym.x1 = std::min(1.0f, (end * stride) / std::max(1, crop_width));
            syms.push_back(std::move(sym));
        }
        t = end;
    }

    auto is_latin_digit_lookalike = [](char32_t c) {
        return c == U'O' || c == U'o' || c == U'I' || c == U'l' ||
               c == U'S' || c == U's' || c == U'B' || c == U'Z' || c == U'z';
    };
    auto is_num_sep = [](char32_t c) {
        return c == U'.' || c == U',' || c == U'-' || c == U':' || c == U'/';
    };

    // Conservative CTC Top-2 orthographic & script-continuity lattice rescoring
    for (size_t i = 0; i < syms.size(); ++i) {
        auto& s = syms[i];
        if (s.p1 >= 0.85f || s.p2 < 0.08f || s.ch2.empty() || s.cp2 == 0) continue;
        const char32_t prev = (i > 0) ? syms[i - 1].cp1 : 0;
        const char32_t next = (i + 1 < syms.size()) ? syms[i + 1].cp1 : 0;
        bool swap = false;

        // Rule A: Illegal floating Thai combining mark -> non-mark runner-up
        if (thai_norm::is_mark(s.cp1)) {
            const bool valid_host = thai_norm::is_thai_cons(prev) ||
                (thai_norm::is_mark(prev) && thai_norm::mark_rank(prev) < thai_norm::mark_rank(s.cp1));
            if (!valid_host && !thai_norm::is_mark(s.cp2) && s.p2 >= 0.10f) {
                swap = true;
            }
        }
        // Rule B: Common Thai karan confusion ข์ -> ย์
        if (!swap && s.cp1 == 0x0E02 && next == 0x0E4C && s.cp2 == 0x0E22 && s.p2 >= 0.08f) {
            swap = true;
        }
        // Rule C: Word-final ั (U+0E31) followed by boundary/punctuation -> top-2 vowel/tone mark
        if (!swap && s.cp1 == 0x0E31) {
            const bool next_boundary = (next == 0 || next == U' ' || next == U'\t' || is_num_sep(next) ||
                                        next == U')' || next == U']' || next == U';');
            if (next_boundary && thai_norm::is_mark(s.cp2) && s.cp2 != 0x0E31 && s.p2 >= 0.10f) {
                swap = true;
            }
        }
        // Rule D: Script-continuity (single foreign char trapped inside Thai / Latin / number run)
        if (!swap && s.p2 >= 0.12f) {
            if (thai_norm::is_latin(s.cp1) && thai_norm::is_thai_char(prev) && thai_norm::is_thai_char(next) &&
                thai_norm::is_thai_char(s.cp2)) {
                swap = true;
            } else if (thai_norm::is_thai_char(s.cp1) && thai_norm::is_latin(prev) && thai_norm::is_latin(next) &&
                       thai_norm::is_latin(s.cp2)) {
                swap = true;
            } else if (is_latin_digit_lookalike(s.cp1) && (s.cp2 >= U'0' && s.cp2 <= U'9') &&
                       (thai_norm::is_digit(prev) || is_num_sep(prev)) &&
                       (thai_norm::is_digit(next) || is_num_sep(next)) &&
                       (thai_norm::is_digit(prev) || thai_norm::is_digit(next))) {
                swap = true;
            }
        }

        if (swap) {
            s.ch1 = s.ch2;
            s.cp1 = s.cp2;
            s.p1 = s.p2;
        }
    }

    RecOutput out;
    out.chars.reserve(syms.size());
    double psum = 0.0;
    for (const auto& s : syms) {
        out.chars.push_back({s.ch1, s.x0, s.x1, s.p1});
        out.text += s.ch1;
        psum += s.p1;
    }
    out.confidence = !syms.empty() ? static_cast<float>(psum / static_cast<double>(syms.size())) : 0.0f;
    return out;
}

}  // namespace qtensor::ocr::text
