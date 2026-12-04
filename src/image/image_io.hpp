#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef STB_IMAGE_IMPLEMENTATION_INCLUDED
#define STB_IMAGE_IMPLEMENTATION_INCLUDED
#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_HDR
#define STBI_NO_PIC
#define STBI_NO_PNM
#include "stb_image.h"
#endif

namespace qtensor::ocr::img {

struct ImageRGB {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> data;  // H * W * 3, RGB order

    bool empty() const { return width <= 0 || height <= 0 || data.empty(); }
};

inline ImageRGB load_image_file(const std::string& path) {
    int w = 0, h = 0, c = 0;
    unsigned char* raw = stbi_load(path.c_str(), &w, &h, &c, 3);
    if (!raw) {
        throw std::runtime_error("Failed to load image '" + path + "': " +
                                 (stbi_failure_reason() ? stbi_failure_reason() : "unknown"));
    }
    ImageRGB out;
    out.width = w;
    out.height = h;
    out.data.assign(raw, raw + static_cast<size_t>(w) * h * 3);
    stbi_image_free(raw);
    return out;
}

inline ImageRGB load_image_memory(const uint8_t* bytes, size_t len) {
    if (!bytes || len == 0) {
        throw std::runtime_error("Empty image buffer");
    }
    int w = 0, h = 0, c = 0;
    unsigned char* raw = stbi_load_from_memory(bytes, static_cast<int>(len), &w, &h, &c, 3);
    if (!raw) {
        throw std::runtime_error(std::string("Failed to decode image buffer: ") +
                                 (stbi_failure_reason() ? stbi_failure_reason() : "unknown"));
    }
    ImageRGB out;
    out.width = w;
    out.height = h;
    out.data.assign(raw, raw + static_cast<size_t>(w) * h * 3);
    stbi_image_free(raw);
    return out;
}

inline ImageRGB rotate_cw(const ImageRGB& src, int deg) {
    deg = ((deg % 360) + 360) % 360;
    if (deg == 0) return src;
    ImageRGB dst;
    const int W = src.width;
    const int H = src.height;
    if (deg == 90) {
        dst.width = H;
        dst.height = W;
        dst.data.resize(src.data.size());
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const int nx = H - 1 - y;
                const int ny = x;
                const size_t si = (static_cast<size_t>(y) * W + x) * 3;
                const size_t di = (static_cast<size_t>(ny) * dst.width + nx) * 3;
                dst.data[di + 0] = src.data[si + 0];
                dst.data[di + 1] = src.data[si + 1];
                dst.data[di + 2] = src.data[si + 2];
            }
        }
    } else if (deg == 180) {
        dst.width = W;
        dst.height = H;
        dst.data.resize(src.data.size());
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const int nx = W - 1 - x;
                const int ny = H - 1 - y;
                const size_t si = (static_cast<size_t>(y) * W + x) * 3;
                const size_t di = (static_cast<size_t>(ny) * W + nx) * 3;
                dst.data[di + 0] = src.data[si + 0];
                dst.data[di + 1] = src.data[si + 1];
                dst.data[di + 2] = src.data[si + 2];
            }
        }
    } else if (deg == 270) {
        dst.width = H;
        dst.height = W;
        dst.data.resize(src.data.size());
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const int nx = y;
                const int ny = W - 1 - x;
                const size_t si = (static_cast<size_t>(y) * W + x) * 3;
                const size_t di = (static_cast<size_t>(ny) * dst.width + nx) * 3;
                dst.data[di + 0] = src.data[si + 0];
                dst.data[di + 1] = src.data[si + 1];
                dst.data[di + 2] = src.data[si + 2];
            }
        }
    } else {
        throw std::runtime_error("Unsupported rotation angle: " + std::to_string(deg));
    }
    return dst;
}

inline ImageRGB resize_bilinear(const ImageRGB& src, int dst_w, int dst_h) {
    if (dst_w == src.width && dst_h == src.height) return src;
    ImageRGB dst;
    dst.width = dst_w;
    dst.height = dst_h;
    dst.data.resize(static_cast<size_t>(dst_w) * dst_h * 3);

    const float scale_x = static_cast<float>(src.width) / static_cast<float>(dst_w);
    const float scale_y = static_cast<float>(src.height) / static_cast<float>(dst_h);

    for (int y = 0; y < dst_h; ++y) {
        float sy = (static_cast<float>(y) + 0.5f) * scale_y - 0.5f;
        sy = std::clamp(sy, 0.0f, static_cast<float>(src.height - 1));
        const int y0 = static_cast<int>(std::floor(sy));
        const int y1 = std::min(y0 + 1, src.height - 1);
        const float fy = sy - static_cast<float>(y0);

        for (int x = 0; x < dst_w; ++x) {
            float sx = (static_cast<float>(x) + 0.5f) * scale_x - 0.5f;
            sx = std::clamp(sx, 0.0f, static_cast<float>(src.width - 1));
            const int x0 = static_cast<int>(std::floor(sx));
            const int x1 = std::min(x0 + 1, src.width - 1);
            const float fx = sx - static_cast<float>(x0);

            const float w00 = (1.0f - fx) * (1.0f - fy);
            const float w10 = fx * (1.0f - fy);
            const float w01 = (1.0f - fx) * fy;
            const float w11 = fx * fy;

            const size_t i00 = (static_cast<size_t>(y0) * src.width + x0) * 3;
            const size_t i10 = (static_cast<size_t>(y0) * src.width + x1) * 3;
            const size_t i01 = (static_cast<size_t>(y1) * src.width + x0) * 3;
            const size_t i11 = (static_cast<size_t>(y1) * src.width + x1) * 3;
            const size_t di = (static_cast<size_t>(y) * dst_w + x) * 3;

            for (int c = 0; c < 3; ++c) {
                const float v = w00 * src.data[i00 + c] + w10 * src.data[i10 + c] +
                                w01 * src.data[i01 + c] + w11 * src.data[i11 + c];
                dst.data[di + c] = static_cast<uint8_t>(std::clamp(std::lround(v), 0L, 255L));
            }
        }
    }
    return dst;
}

// Normalize RGB image to CHW float32. If bgr=true, outputs channels in B, G, R order.
// mean and std are indexed in output channel order (e.g., BGR if bgr=true).
inline std::vector<float> to_chw_norm(const ImageRGB& img, bool bgr,
                                      const float mean[3], const float std_v[3]) {
    const int W = img.width;
    const int H = img.height;
    const size_t plane = static_cast<size_t>(W) * H;
    std::vector<float> out(plane * 3);
    const int c_map[3] = {bgr ? 2 : 0, 1, bgr ? 0 : 2};
    const float inv255 = 1.0f / 255.0f;

    for (size_t i = 0; i < plane; ++i) {
        const size_t si = i * 3;
        out[0 * plane + i] = (static_cast<float>(img.data[si + c_map[0]]) * inv255 - mean[0]) / std_v[0];
        out[1 * plane + i] = (static_cast<float>(img.data[si + c_map[1]]) * inv255 - mean[1]) / std_v[1];
        out[2 * plane + i] = (static_cast<float>(img.data[si + c_map[2]]) * inv255 - mean[2]) / std_v[2];
    }
    return out;
}

}  // namespace qtensor::ocr::img
