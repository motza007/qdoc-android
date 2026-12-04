#pragma once

#include <algorithm>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace qtensor::ocr::md {

struct ParsedBlock {
    std::string cls;
    float bbox[4] = {0.0f, 0.0f, 0.0f, 0.0f};  // normalized x1, y1, x2, y2
    std::string body;
};

class QTokLite {
public:
    uint32_t vocab_size = 0;
    int32_t bos_id = 0;
    int32_t eos_id = 2;
    int32_t pad_id = 1;
    std::vector<int32_t> prompt_ids;
    std::vector<std::string> pieces;
    std::vector<uint8_t> is_special;

    void load(const std::string& path) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) throw std::runtime_error("Cannot open qtok file: " + path);
        char magic[4]{};
        ifs.read(magic, 4);
        if (std::memcmp(magic, "QMDT", 4) != 0) throw std::runtime_error("Invalid QMDT magic in " + path);

        uint32_t ver = 0, reserved = 0, nprompt = 0;
        ifs.read(reinterpret_cast<char*>(&ver), 4);
        ifs.read(reinterpret_cast<char*>(&vocab_size), 4);
        ifs.read(reinterpret_cast<char*>(&reserved), 4);
        ifs.read(reinterpret_cast<char*>(&nprompt), 4);
        ifs.read(reinterpret_cast<char*>(&bos_id), 4);
        ifs.read(reinterpret_cast<char*>(&eos_id), 4);
        ifs.read(reinterpret_cast<char*>(&pad_id), 4);

        prompt_ids.resize(nprompt);
        if (nprompt) ifs.read(reinterpret_cast<char*>(prompt_ids.data()), nprompt * 4);

        pieces.resize(vocab_size);
        is_special.resize(vocab_size);
        for (uint32_t i = 0; i < vocab_size; ++i) {
            uint16_t len = 0;
            uint8_t sp = 0;
            ifs.read(reinterpret_cast<char*>(&len), 2);
            ifs.read(reinterpret_cast<char*>(&sp), 1);
            pieces[i].resize(len);
            if (len) ifs.read(pieces[i].data(), len);
            is_special[i] = sp;
        }
        if (!ifs) throw std::runtime_error("Truncated QMDT file: " + path);
    }

    std::string decode_ids(const std::vector<int32_t>& ids, bool skip_special = false) const {
        std::string out;
        for (int32_t id : ids) {
            if (id < 0 || static_cast<uint32_t>(id) >= vocab_size) continue;
            if (skip_special && is_special[id]) continue;
            out += pieces[id];
        }
        return out;
    }
};

namespace postproc {

inline void replace_all(std::string& s, const std::string& from, const std::string& to) {
    if (from.empty()) return;
    size_t pos = 0;
    while ((pos = s.find(from, pos)) != std::string::npos) {
        s.replace(pos, from.size(), to);
        pos += to.size();
    }
}

inline std::string trim(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && (s[a] == ' ' || s[a] == '\t' || s[a] == '\n' || s[a] == '\r')) ++a;
    size_t b = s.size();
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\n' || s[b - 1] == '\r')) --b;
    return s.substr(a, b - a);
}

inline std::string standard_thai_text(std::string s) {
    // Compose U+0E4D U+0E32 -> U+0E33 (ำ)
    replace_all(s, "\xE0\xB9\x8D\xE0\xB8\xB2", "\xE0\xB8\xB3");
    replace_all(s, "<tbc>", "");
    replace_all(s, " colspan=\"1\"", "");
    replace_all(s, " rowspan=\"1\"", "");
    return s;
}

inline bool parse_tag_float(const std::string& s, size_t pos, const char* prefix, float& val, size_t& end_pos) {
    const size_t plen = std::strlen(prefix);
    if (pos + plen >= s.size() || s.compare(pos, plen, prefix) != 0) return false;
    size_t gt = s.find('>', pos + plen);
    if (gt == std::string::npos) return false;
    try {
        val = std::stof(s.substr(pos + plen, gt - (pos + plen)));
    } catch (...) {
        return false;
    }
    end_pos = gt + 1;
    return true;
}

inline std::vector<ParsedBlock> extract_blocks(const std::string& raw) {
    std::vector<ParsedBlock> blocks;
    size_t pos = 0;
    while (pos < raw.size()) {
        size_t x1_pos = raw.find("<x_", pos);
        if (x1_pos == std::string::npos) break;
        float x1 = 0, y1 = 0, x2 = 0, y2 = 0;
        size_t p1 = 0, p2 = 0;
        if (!parse_tag_float(raw, x1_pos, "<x_", x1, p1) ||
            !parse_tag_float(raw, p1, "<y_", y1, p2)) {
            pos = x1_pos + 3;
            continue;
        }
        size_t end_x2 = raw.find("<x_", p2);
        if (end_x2 == std::string::npos) break;
        size_t p3 = 0, p4 = 0;
        if (!parse_tag_float(raw, end_x2, "<x_", x2, p3) ||
            !parse_tag_float(raw, p3, "<y_", y2, p4)) {
            pos = end_x2 + 3;
            continue;
        }
        if (raw.compare(p4, 7, "<class_") != 0) {
            pos = p4;
            continue;
        }
        size_t cls_end = raw.find('>', p4 + 7);
        if (cls_end == std::string::npos) break;
        std::string cls = raw.substr(p4 + 7, cls_end - (p4 + 7));
        std::string body = raw.substr(p2, end_x2 - p2);
        blocks.push_back({cls, {x1, y1, x2, y2}, standard_thai_text(trim(body))});
        pos = cls_end + 1;
    }
    return blocks;
}

inline std::string format_blocks_markdown(const std::vector<ParsedBlock>& blocks) {
    std::string md;
    for (const auto& b : blocks) {
        if (b.body.empty()) continue;
        if (b.cls == "Page-header" || b.cls == "Page-footer") continue;
        std::string text = b.body;
        if (b.cls == "Title" && text[0] != '#') {
            text = "# " + text;
        } else if (b.cls == "Section-header" && text[0] != '#') {
            text = "## " + text;
        } else if (b.cls == "Formula" && text.rfind("$$", 0) != 0) {
            text = "$$\n" + text + "\n$$";
        }
        const bool thousand = (b.bbox[2] > 1.5f || b.bbox[3] > 1.5f);
        const float inv = thousand ? 0.001f : 1.0f;
        const float bx1 = std::clamp(std::min(b.bbox[0], b.bbox[2]) * inv, 0.0f, 1.0f);
        const float by1 = std::clamp(std::min(b.bbox[1], b.bbox[3]) * inv, 0.0f, 1.0f);
        const float bx2 = std::clamp(std::max(b.bbox[0], b.bbox[2]) * inv, 0.0f, 1.0f);
        const float by2 = std::clamp(std::max(b.bbox[1], b.bbox[3]) * inv, 0.0f, 1.0f);
        char bbox_buf[128];
        std::snprintf(bbox_buf, sizeof(bbox_buf), "<!-- BBOX:%.3f,%.3f,%.3f,%.3f,%s -->\n",
                      bx1, by1, bx2, by2, b.cls.c_str());
        if (!md.empty()) md += "\n\n";
        md += bbox_buf;
        md += text;
    }
    return trim(md);
}

inline std::string render_markdown(const std::string& raw, std::vector<ParsedBlock>* out_blocks = nullptr) {
    auto blocks = extract_blocks(raw);
    if (out_blocks) *out_blocks = blocks;

    if (blocks.empty()) {
        // Strip any stray <x_...>, <y_...>, <class_...> tags
        std::string cleaned = raw;
        for (const char* pfx : {"<x_", "<y_", "<class_"}) {
            size_t p = 0;
            while ((p = cleaned.find(pfx, p)) != std::string::npos) {
                size_t gt = cleaned.find('>', p);
                if (gt == std::string::npos) break;
                cleaned.erase(p, gt - p + 1);
            }
        }
        replace_all(cleaned, "<s>", "");
        replace_all(cleaned, "</s>", "");
        replace_all(cleaned, "<pad>", "");
        return trim(standard_thai_text(cleaned));
    }

    return format_blocks_markdown(blocks);
}

}  // namespace postproc

}  // namespace qtensor::ocr::md
