#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <queue>
#include <string>
#include <vector>

#include "../image/image_io.hpp"

namespace qtensor::ocr::text {

struct Point2f {
    float x = 0.0f;
    float y = 0.0f;
};

using QuadBox = std::array<Point2f, 4>;  // TL, TR, BR, BL

struct DetConfig {
    float limit = 1280.0f;
    float thresh = 0.2f;       // from det.yml
    float box_thresh = 0.4f;   // from det.yml
    float unclip = 1.4f;       // from det.yml
    int min_size = 3;
    int max_candidates = 3000;
    float v_pad = 0.0f;
    float short_pad = 0.0f;
    float split_gap = 1.2f;
};

namespace db_detail {

inline float dist2(Point2f a, Point2f b) {
    const float dx = a.x - b.x, dy = a.y - b.y;
    return std::sqrt(dx * dx + dy * dy);
}

inline double cross2(Point2f o, Point2f a, Point2f b) {
    return static_cast<double>(a.x - o.x) * (b.y - o.y) -
           static_cast<double>(a.y - o.y) * (b.x - o.x);
}

inline std::vector<Point2f> convex_hull(std::vector<Point2f> pts) {
    if (pts.size() <= 2) return pts;
    std::sort(pts.begin(), pts.end(), [](Point2f a, Point2f b) {
        return a.x < b.x || (a.x == b.x && a.y < b.y);
    });
    std::vector<Point2f> h;
    h.reserve(pts.size() + 1);
    for (const auto& p : pts) {
        while (h.size() >= 2 && cross2(h[h.size() - 2], h.back(), p) <= 0.0) h.pop_back();
        h.push_back(p);
    }
    const size_t lower_sz = h.size() + 1;
    for (int i = static_cast<int>(pts.size()) - 2; i >= 0; --i) {
        while (h.size() >= lower_sz && cross2(h[h.size() - 2], h.back(), pts[i]) <= 0.0) h.pop_back();
        h.push_back(pts[i]);
    }
    if (h.size() > 1) h.pop_back();
    return h;
}

inline QuadBox order_points(QuadBox pts) {
    std::sort(pts.begin(), pts.end(), [](Point2f a, Point2f b) {
        return a.x < b.x || (a.x == b.x && a.y < b.y);
    });
    if (pts[0].y > pts[1].y) std::swap(pts[0], pts[1]);
    if (pts[2].y > pts[3].y) std::swap(pts[2], pts[3]);
    // TL=pts[0], TR=pts[2], BR=pts[3], BL=pts[1]
    return {pts[0], pts[2], pts[3], pts[1]};
}

// Minimum-area bounding rectangle of a point set (rotating calipers over convex hull).
inline std::pair<QuadBox, float> min_area_rect(const std::vector<Point2f>& raw_pts) {
    auto hull = convex_hull(raw_pts);
    if (hull.empty()) return {{}, 0.0f};
    if (hull.size() == 1) {
        Point2f p = hull[0];
        return {{p, p, p, p}, 0.0f};
    }
    if (hull.size() == 2) {
        Point2f a = hull[0], b = hull[1];
        return {order_points({a, b, b, a}), 0.0f};
    }

    double best_area = 1e30;
    QuadBox best_box{};
    float best_min_side = 0.0f;
    const size_t n = hull.size();
    for (size_t i = 0; i < n; ++i) {
        Point2f p0 = hull[i];
        Point2f p1 = hull[(i + 1) % n];
        double dx = p1.x - p0.x, dy = p1.y - p0.y;
        double len = std::hypot(dx, dy);
        if (len < 1e-9) continue;
        double ux = dx / len, uy = dy / len;
        double vx = -uy, vy = ux;

        double min_u = 1e30, max_u = -1e30, min_v = 1e30, max_v = -1e30;
        for (const auto& q : hull) {
            double u = q.x * ux + q.y * uy;
            double v = q.x * vx + q.y * vy;
            if (u < min_u) min_u = u;
            if (u > max_u) max_u = u;
            if (v < min_v) min_v = v;
            if (v > max_v) max_v = v;
        }
        double w = max_u - min_u;
        double h = max_v - min_v;
        double area = w * h;
        if (area < best_area) {
            best_area = area;
            best_min_side = static_cast<float>(std::min(w, h));
            auto make_pt = [&](double u, double v) -> Point2f {
                return {static_cast<float>(u * ux + v * vx),
                        static_cast<float>(u * uy + v * vy)};
            };
            best_box = order_points({
                make_pt(min_u, min_v),
                make_pt(max_u, min_v),
                make_pt(max_u, max_v),
                make_pt(min_u, max_v),
            });
        }
    }
    return {best_box, best_min_side};
}

// Fast exact quad mean score on probability map [H, W]
inline float box_score(const float* prob, int W, int H, const QuadBox& box) {
    float minx = box[0].x, maxx = box[0].x;
    float miny = box[0].y, maxy = box[0].y;
    for (int i = 1; i < 4; ++i) {
        minx = std::min(minx, box[i].x);
        maxx = std::max(maxx, box[i].x);
        miny = std::min(miny, box[i].y);
        maxy = std::max(maxy, box[i].y);
    }
    const int x0 = std::clamp(static_cast<int>(std::floor(minx)), 0, W - 1);
    const int x1 = std::clamp(static_cast<int>(std::ceil(maxx)), 0, W - 1);
    const int y0 = std::clamp(static_cast<int>(std::floor(miny)), 0, H - 1);
    const int y1 = std::clamp(static_cast<int>(std::ceil(maxy)), 0, H - 1);

    double sum = 0.0;
    int cnt = 0;
    for (int y = y0; y <= y1; ++y) {
        const float py = static_cast<float>(y);
        for (int x = x0; x <= x1; ++x) {
            const float px = static_cast<float>(x);
            // Point-in-convex-quad check via consistent edge cross signs
            int pos = 0, neg = 0;
            for (int k = 0; k < 4; ++k) {
                const Point2f a = box[k];
                const Point2f b = box[(k + 1) & 3];
                const float c = (b.x - a.x) * (py - a.y) - (b.y - a.y) * (px - a.x);
                if (c >= 0.0f) ++pos;
                if (c <= 0.0f) ++neg;
            }
            if (pos == 4 || neg == 4) {
                sum += prob[static_cast<size_t>(y) * W + x];
                ++cnt;
            }
        }
    }
    return cnt > 0 ? static_cast<float>(sum / cnt) : 0.0f;
}

inline bool unclip_box(const QuadBox& box, float ratio, QuadBox& out_box, float& out_min_side) {
    const float w = (dist2(box[0], box[1]) + dist2(box[3], box[2])) * 0.5f;
    const float h = (dist2(box[0], box[3]) + dist2(box[1], box[2])) * 0.5f;
    const float length = 2.0f * (w + h);
    if (length <= 1e-4f) return false;
    const float d = (w * h) * ratio / length;

    Point2f u{box[1].x - box[0].x, box[1].y - box[0].y};
    float lu = std::hypot(u.x, u.y);
    if (lu < 1e-5f) return false;
    u.x /= lu; u.y /= lu;

    Point2f v{box[3].x - box[0].x, box[3].y - box[0].y};
    float lv = std::hypot(v.x, v.y);
    if (lv < 1e-5f) return false;
    v.x /= lv; v.y /= lv;

    out_box[0] = {box[0].x - d * u.x - d * v.x, box[0].y - d * u.y - d * v.y};
    out_box[1] = {box[1].x + d * u.x - d * v.x, box[1].y + d * u.y - d * v.y};
    out_box[2] = {box[2].x + d * u.x + d * v.x, box[2].y + d * u.y + d * v.y};
    out_box[3] = {box[3].x - d * u.x + d * v.x, box[3].y - d * u.y + d * v.y};
    out_box = order_points(out_box);
    out_min_side = std::min(w + 2.0f * d, h + 2.0f * d);
    return true;
}

}  // namespace db_detail

inline std::vector<QuadBox> db_extract_boxes(const float* prob, int prob_w, int prob_h,
                                             int padded_w, int padded_h,
                                             int orig_w, int orig_h, int pad,
                                             const DetConfig& cfg) {
    const size_t total = static_cast<size_t>(prob_w) * prob_h;
    std::vector<uint8_t> visited(total, 0);
    std::vector<std::pair<int, int>> queue_pts;
    std::vector<Point2f> comp_pts;

    const float sx = static_cast<float>(padded_w) / static_cast<float>(prob_w);
    const float sy = static_cast<float>(padded_h) / static_cast<float>(prob_h);

    std::vector<QuadBox> boxes;
    int candidates = 0;

    static constexpr int dx8[8] = {-1, 0, 1, -1, 1, -1, 0, 1};
    static constexpr int dy8[8] = {-1, -1, -1, 0, 0, 1, 1, 1};

    for (int y = 0; y < prob_h && candidates < cfg.max_candidates; ++y) {
        for (int x = 0; x < prob_w && candidates < cfg.max_candidates; ++x) {
            const size_t idx = static_cast<size_t>(y) * prob_w + x;
            if (visited[idx] || prob[idx] <= cfg.thresh) continue;

            visited[idx] = 1;
            queue_pts.clear();
            comp_pts.clear();
            queue_pts.emplace_back(x, y);

            size_t head = 0;
            while (head < queue_pts.size()) {
                auto [cx, cy] = queue_pts[head++];
                bool is_border = false;
                for (int k = 0; k < 8; ++k) {
                    const int nx = cx + dx8[k];
                    const int ny = cy + dy8[k];
                    if (static_cast<unsigned>(nx) >= static_cast<unsigned>(prob_w) ||
                        static_cast<unsigned>(ny) >= static_cast<unsigned>(prob_h)) {
                        is_border = true;
                        continue;
                    }
                    const size_t nidx = static_cast<size_t>(ny) * prob_w + nx;
                    if (prob[nidx] <= cfg.thresh) {
                        is_border = true;
                    } else if (!visited[nidx]) {
                        visited[nidx] = 1;
                        queue_pts.emplace_back(nx, ny);
                    }
                }
                if (is_border) {
                    comp_pts.push_back({static_cast<float>(cx), static_cast<float>(cy)});
                }
            }

            if (comp_pts.size() < 3) continue;
            ++candidates;

            auto [box, side] = db_detail::min_area_rect(comp_pts);
            if (side < static_cast<float>(cfg.min_size)) continue;
            if (db_detail::box_score(prob, prob_w, prob_h, box) < cfg.box_thresh) continue;

            const float core = side;
            QuadBox ubox{};
            float uside = 0.0f;
            if (!db_detail::unclip_box(box, cfg.unclip, ubox, uside)) continue;
            if (uside < static_cast<float>(cfg.min_size + 2)) continue;

            float grow = 0.0f;
            if (cfg.short_pad > 0.0f &&
                db_detail::dist2(ubox[0], ubox[1]) >= db_detail::dist2(ubox[0], ubox[3])) {
                grow = std::max(0.0f, cfg.short_pad * (1.0f + cfg.unclip) * core - uside) * 0.5f;
            }

            for (int k = 0; k < 4; ++k) {
                ubox[k].x = std::clamp(ubox[k].x * sx - static_cast<float>(pad), 0.0f, static_cast<float>(orig_w - 1));
                ubox[k].y = std::clamp(ubox[k].y * sy - static_cast<float>(pad), 0.0f, static_cast<float>(orig_h - 1));
            }
            if (grow > 0.0f) {
                Point2f v{ubox[3].x - ubox[0].x, ubox[3].y - ubox[0].y};
                float lv = std::max(std::hypot(v.x, v.y), 1e-6f);
                v.x = v.x / lv * grow * sy;
                v.y = v.y / lv * grow * sy;
                ubox[0].x -= v.x; ubox[0].y -= v.y;
                ubox[1].x -= v.x; ubox[1].y -= v.y;
                ubox[2].x += v.x; ubox[2].y += v.y;
                ubox[3].x += v.x; ubox[3].y += v.y;
                for (int k = 0; k < 4; ++k) {
                    ubox[k].x = std::clamp(ubox[k].x, 0.0f, static_cast<float>(orig_w - 1));
                    ubox[k].y = std::clamp(ubox[k].y, 0.0f, static_cast<float>(orig_h - 1));
                }
            }
            if (cfg.v_pad > 0.0f) {
                float hh = std::max(db_detail::dist2(ubox[0], ubox[3]), 1.0f) * cfg.v_pad * 0.5f;
                ubox[0].y = std::clamp(ubox[0].y - hh, 0.0f, static_cast<float>(orig_h - 1));
                ubox[1].y = std::clamp(ubox[1].y - hh, 0.0f, static_cast<float>(orig_h - 1));
                ubox[2].y = std::clamp(ubox[2].y + hh, 0.0f, static_cast<float>(orig_h - 1));
                ubox[3].y = std::clamp(ubox[3].y + hh, 0.0f, static_cast<float>(orig_h - 1));
            }

            float minx = ubox[0].x, maxx = ubox[0].x, miny = ubox[0].y, maxy = ubox[0].y;
            for (int k = 1; k < 4; ++k) {
                minx = std::min(minx, ubox[k].x); maxx = std::max(maxx, ubox[k].x);
                miny = std::min(miny, ubox[k].y); maxy = std::max(maxy, ubox[k].y);
            }
            if (maxx - minx >= 2.0f && maxy - miny >= 2.0f) {
                boxes.push_back(ubox);
            }
        }
    }
    return boxes;
}

// Bilinear quad crop (maps unit square [0..w] x [0..h] to quad [TL, TR, BR, BL])
inline img::ImageRGB crop_quad(const img::ImageRGB& src, const QuadBox& box) {
    const int w = std::max(1, static_cast<int>(std::max(db_detail::dist2(box[0], box[1]), db_detail::dist2(box[3], box[2]))));
    const int h = std::max(1, static_cast<int>(std::max(db_detail::dist2(box[0], box[3]), db_detail::dist2(box[1], box[2]))));

    img::ImageRGB out;
    out.width = w;
    out.height = h;
    out.data.resize(static_cast<size_t>(w) * h * 3);

    const float inv_w = 1.0f / static_cast<float>(std::max(1, w));
    const float inv_h = 1.0f / static_cast<float>(std::max(1, h));

    for (int y = 0; y < h; ++y) {
        const float v = (static_cast<float>(y) + 0.5f) * inv_h;
        const float lx = box[0].x + v * (box[3].x - box[0].x);
        const float ly = box[0].y + v * (box[3].y - box[0].y);
        const float rx = box[1].x + v * (box[2].x - box[1].x);
        const float ry = box[1].y + v * (box[2].y - box[1].y);

        for (int x = 0; x < w; ++x) {
            const float u = (static_cast<float>(x) + 0.5f) * inv_w;
            const float sx = std::clamp(lx + u * (rx - lx), 0.0f, static_cast<float>(src.width - 1));
            const float sy = std::clamp(ly + u * (ry - ly), 0.0f, static_cast<float>(src.height - 1));
            const int x0 = static_cast<int>(std::floor(sx));
            const int y0 = static_cast<int>(std::floor(sy));
            const int x1 = std::min(x0 + 1, src.width - 1);
            const int y1 = std::min(y0 + 1, src.height - 1);
            const float fx = sx - x0, fy = sy - y0;

            const size_t i00 = (static_cast<size_t>(y0) * src.width + x0) * 3;
            const size_t i10 = (static_cast<size_t>(y0) * src.width + x1) * 3;
            const size_t i01 = (static_cast<size_t>(y1) * src.width + x0) * 3;
            const size_t i11 = (static_cast<size_t>(y1) * src.width + x1) * 3;
            const size_t di = (static_cast<size_t>(y) * w + x) * 3;

            for (int c = 0; c < 3; ++c) {
                const float val = (1 - fx) * (1 - fy) * src.data[i00 + c] +
                                  fx * (1 - fy) * src.data[i10 + c] +
                                  (1 - fx) * fy * src.data[i01 + c] +
                                  fx * fy * src.data[i11 + c];
                out.data[di + c] = static_cast<uint8_t>(std::clamp(std::lround(val), 0L, 255L));
            }
        }
    }
    return out;
}

// Column-wise background flattening matching line_engine._flatten(gray)
inline std::vector<uint8_t> flatten_gray(const img::ImageRGB& bgr_or_rgb, bool is_bgr = false) {
    const int W = bgr_or_rgb.width, H = bgr_or_rgb.height;
    std::vector<uint8_t> g(static_cast<size_t>(W) * H);
    for (int i = 0; i < W * H; ++i) {
        const float r = bgr_or_rgb.data[i * 3 + (is_bgr ? 2 : 0)];
        const float gr = bgr_or_rgb.data[i * 3 + 1];
        const float b = bgr_or_rgb.data[i * 3 + (is_bgr ? 0 : 2)];
        g[i] = static_cast<uint8_t>(std::clamp(std::lround(0.299f * r + 0.587f * gr + 0.114f * b), 0L, 255L));
    }
    if (H < 4 || W < 1) return g;

    const int k = std::max(2, H / 6);
    std::vector<uint8_t> bg_col(W);
    std::vector<uint8_t> col_samples;
    col_samples.reserve(static_cast<size_t>(k) * 2);
    for (int x = 0; x < W; ++x) {
        col_samples.clear();
        for (int y = 0; y < std::min(k, H); ++y) col_samples.push_back(g[static_cast<size_t>(y) * W + x]);
        for (int y = std::max(0, H - k); y < H; ++y) col_samples.push_back(g[static_cast<size_t>(y) * W + x]);
        std::nth_element(col_samples.begin(), col_samples.begin() + col_samples.size() / 2, col_samples.end());
        bg_col[x] = col_samples[col_samples.size() / 2];
    }

    const int win = std::max(3, std::min(H | 1, 255));
    const int half = win / 2;
    std::vector<float> bg_smooth(W);
    std::vector<uint8_t> wbuf;
    wbuf.reserve(win);
    for (int x = 0; x < W; ++x) {
        wbuf.clear();
        for (int dx = -half; dx <= half; ++dx) {
            const int sx = std::clamp(x + dx, 0, W - 1);
            wbuf.push_back(bg_col[sx]);
        }
        std::nth_element(wbuf.begin(), wbuf.begin() + wbuf.size() / 2, wbuf.end());
        bg_smooth[x] = static_cast<float>(wbuf[wbuf.size() / 2]);
    }

    std::vector<float> diff(static_cast<size_t>(W) * H);
    uint32_t hist[256]{};
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const size_t idx = static_cast<size_t>(y) * W + x;
            const float d = std::fabs(static_cast<float>(g[idx]) - bg_smooth[x]);
            diff[idx] = d;
            hist[std::min(255, static_cast<int>(d))]++;
        }
    }
    const uint64_t target = static_cast<uint64_t>(0.98 * static_cast<double>(W) * H);
    uint64_t cum = 0;
    float hi = 24.0f;
    for (int v = 0; v < 256; ++v) {
        cum += hist[v];
        if (cum >= target) {
            hi = std::max(static_cast<float>(v), 24.0f);
            break;
        }
    }
    const float scale = 255.0f / hi;
    std::vector<uint8_t> out(static_cast<size_t>(W) * H);
    for (size_t i = 0; i < out.size(); ++i) {
        out[i] = static_cast<uint8_t>(255 - std::clamp(std::lround(diff[i] * scale), 0L, 255L));
    }
    return out;
}

inline float median_vec(std::vector<float> v) {
    if (v.empty()) return 0.0f;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n % 2 == 1) ? v[n / 2] : 0.5f * (v[n / 2 - 1] + v[n / 2]);
}

inline float median_line_height(const std::vector<QuadBox>& boxes) {
    if (boxes.empty()) return 1.0f;
    std::vector<float> hs, lines;
    for (const auto& b : boxes) {
        float h = std::max(db_detail::dist2(b[0], b[3]), 1.0f);
        float w = db_detail::dist2(b[0], b[1]);
        hs.push_back(h);
        if (w >= 2.0f * h) lines.push_back(h);
    }
    return median_vec(lines.size() >= 3 ? lines : hs);
}

inline float page_skew_deg(const std::vector<QuadBox>& boxes) {
    std::vector<float> angles;
    for (const auto& b : boxes) {
        float dx = b[1].x - b[0].x;
        float dy = b[1].y - b[0].y;
        float h = std::max(db_detail::dist2(b[0], b[3]), 1.0f);
        if (std::hypot(dx, dy) >= 3.0f * h) {
            angles.push_back(std::atan2(dy, dx) * 180.0f / 3.14159265f);
        }
    }
    return median_vec(angles);
}

inline std::vector<QuadBox> split_one_box(const img::ImageRGB& img, const QuadBox& b, float ratio) {
    if (ratio <= 0.0f) return {b};
    img::ImageRGB c = crop_quad(img, b);
    const int h = c.height, w = c.width;
    if (w < 4 * h || h < 4) return {b};

    auto flat = flatten_gray(c, false);
    std::vector<uint8_t> ink(w, 0);
    for (int x = 0; x < w; ++x) {
        for (int y = 0; y < h; ++y) {
            if (flat[static_cast<size_t>(y) * w + x] < 128) {
                ink[x] = 1;
                break;
            }
        }
    }

    std::vector<std::pair<int, int>> segs;
    int start = -1, blank = 0;
    for (int x = 0; x < w; ++x) {
        if (ink[x]) {
            if (start < 0) start = x;
            else if (blank >= ratio * h) {
                segs.emplace_back(start, x - blank);
                start = x;
            }
            blank = 0;
        } else if (start >= 0) {
            ++blank;
        }
    }
    if (start >= 0) segs.emplace_back(start, w - blank);
    if (segs.empty() || (segs.size() == 1 && segs[0].first < ratio * h && w - segs[0].second < ratio * h)) {
        return {b};
    }

    const Point2f top{b[1].x - b[0].x, b[1].y - b[0].y};
    const Point2f bot{b[2].x - b[3].x, b[2].y - b[3].y};
    const float pad = 0.15f * h;
    std::vector<QuadBox> out;
    for (auto [x0, x1] : segs) {
        float t0 = std::max(0.0f, (x0 - pad) / w);
        float t1 = std::min(1.0f, (x1 + pad) / w);
        out.push_back({
            Point2f{b[0].x + t0 * top.x, b[0].y + t0 * top.y},
            Point2f{b[0].x + t1 * top.x, b[0].y + t1 * top.y},
            Point2f{b[3].x + t1 * bot.x, b[3].y + t1 * bot.y},
            Point2f{b[3].x + t0 * bot.x, b[3].y + t0 * bot.y},
        });
    }
    return out;
}

inline std::vector<std::vector<int>> compute_reading_order(const std::vector<QuadBox>& boxes, float angle_deg) {
    if (boxes.empty()) return {};
    const float rad = -angle_deg * 3.14159265f / 180.0f;
    const float cs = std::cos(rad), sn = std::sin(rad);

    struct Ext { float x0, x1, y0, y1, cx, cy, h; };
    std::vector<Ext> exts(boxes.size());
    for (size_t i = 0; i < boxes.size(); ++i) {
        float x0 = 1e30f, x1 = -1e30f, y0 = 1e30f, y1 = -1e30f;
        for (int k = 0; k < 4; ++k) {
            float rx = boxes[i][k].x * cs - boxes[i][k].y * sn;
            float ry = boxes[i][k].x * sn + boxes[i][k].y * cs;
            x0 = std::min(x0, rx); x1 = std::max(x1, rx);
            y0 = std::min(y0, ry); y1 = std::max(y1, ry);
        }
        exts[i] = {x0, x1, y0, y1, 0.5f * (x0 + x1), 0.5f * (y0 + y1),
                   std::max(db_detail::dist2(boxes[i][0], boxes[i][3]), 1.0f)};
    }

    const float hmed = median_line_height(boxes);
    const float tol = 0.5f * hmed;

    std::vector<int> full, small;
    for (int i = 0; i < static_cast<int>(boxes.size()); ++i) {
        if (exts[i].h >= 0.6f * hmed) full.push_back(i);
        else small.push_back(i);
    }
    if (full.empty()) {
        for (int i = 0; i < static_cast<int>(boxes.size()); ++i) full.push_back(i);
        small.clear();
    }

    std::sort(full.begin(), full.end(), [&](int a, int b) { return exts[a].cy < exts[b].cy; });
    std::vector<std::vector<int>> brows;
    for (int i : full) {
        if (!brows.empty()) {
            double mean_y = 0.0;
            for (int j : brows.back()) mean_y += exts[j].cy;
            mean_y /= brows.back().size();
            if (std::fabs(exts[i].cy - mean_y) <= tol) {
                brows.back().push_back(i);
                continue;
            }
        }
        brows.push_back({i});
    }

    std::vector<float> centers(brows.size());
    for (size_t r = 0; r < brows.size(); ++r) {
        double mean_y = 0.0;
        for (int j : brows[r]) mean_y += exts[j].cy;
        centers[r] = static_cast<float>(mean_y / brows[r].size());
    }
    for (int i : small) {
        int best_r = -1;
        float best_d = 1e30f;
        for (size_t r = 0; r < brows.size(); ++r) {
            float d = std::fabs(exts[i].cy - centers[r]);
            if (d < best_d) { best_d = d; best_r = static_cast<int>(r); }
        }
        if (best_r >= 0 && best_d <= tol + 0.5f * exts[i].h) {
            brows[best_r].push_back(i);
        } else {
            brows.push_back({i});
            centers.push_back(exts[i].cy);
        }
    }

    std::vector<int> r_order(brows.size());
    std::iota(r_order.begin(), r_order.end(), 0);
    std::sort(r_order.begin(), r_order.end(), [&](int a, int b) { return centers[a] < centers[b]; });

    std::vector<std::vector<int>> rows;
    rows.reserve(brows.size());
    for (int r : r_order) {
        auto row = std::move(brows[r]);
        std::sort(row.begin(), row.end(), [&](int a, int b) { return exts[a].cx < exts[b].cx; });
        rows.push_back(std::move(row));
    }
    return rows;
}

}  // namespace qtensor::ocr::text
