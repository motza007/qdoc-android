#pragma once

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__linux__) || defined(__ANDROID__)
#include <sys/mman.h>
#endif

namespace qtensor {

constexpr int QK = 32;
constexpr size_t Q4_1X_BLOCK_BYTES = 2 + 16;  // 1x FP16 scale (2B) + 16B nibbles (16B) = 18B
constexpr size_t Q4_4X_BLOCK_BYTES = 8 + 64;     // 4x FP16 scales (8B) + 4x 16B nibbles (64B) = 72B
constexpr size_t Q8_4X_BLOCK_BYTES = 8 + 128;    // 4x FP16 scales (8B) + 4x 32B int8 weights (128B) = 136B (8.50 bpw)
constexpr size_t Q4_K_4X_BLOCK_BYTES = 16 + 64;  // 4x FP16 scales (8B) + 4x FP16 mins (8B) + 4x 16B nibbles (64B) = 80B (5.00 bpw)
constexpr size_t Q3_4X_BLOCK_BYTES = 8 + 48;     // 4x FP16 scales (8B) + 32B low2 + 16B hi1 (48B) = 56B (3.5 bpw)
constexpr size_t Q2_64_4X_BLOCK_BYTES = 16 + 64; // 4x FP16 scales (8B) + 4x FP16 mins (8B) + 4x 16B packed 2-bit weights (64B) = 80B (2.50 bpw for 4x64)
constexpr size_t Q2_LUT_16X64_BLOCK_BYTES = 32 + 32 + 256; // 16x FP16 scales + 16x FP16 mins + 16x16B nibble LUT indices = 320B (2.50 bpw for 16x64)

inline uint16_t f32_to_f16(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant = (mant | 0x00800000u) >> (1 - exp);
        return static_cast<uint16_t>(sign | ((mant + 0x00001000u) >> 13));
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7BFFu);
    }
    mant += 0x00001000u;
    if (mant & 0x00800000u) {
        mant = 0;
        ++exp;
        if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

inline float f16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            uint32_t m = mant;
            uint32_t e = 127 - 14;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            out = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

enum class QuantMode : uint32_t {
    FP32 = 0,
    Q4_0 = 1,
    TERNARY_158 = 2,
};

inline const char* quant_mode_name(QuantMode mode) {
    switch (mode) {
        case QuantMode::FP32: return "FP32";
        case QuantMode::Q4_0: return "Q4_0 (4-bit)";
        case QuantMode::TERNARY_158: return "TERNARY_158 (1.58-bit BitNet)";
        default: return "UNKNOWN";
    }
}

inline size_t row_bytes_for_cols(int cols, QuantMode mode) {
    const int blocks = (cols + QK - 1) / QK;
    switch (mode) {
        case QuantMode::FP32:
            return static_cast<size_t>(blocks) * QK * sizeof(float);
        case QuantMode::Q4_0:
            // 4 bytes float32 scale + 16 bytes packed nibbles
            return static_cast<size_t>(blocks) * (sizeof(float) + QK / 2);
        case QuantMode::TERNARY_158:
            // 4 bytes float32 scale + 8 bytes packed 2-bit trits
            return static_cast<size_t>(blocks) * (sizeof(float) + QK / 4);
        default:
            throw std::runtime_error("Unsupported quant mode");
    }
}

struct AlignedDeleter {
    size_t mmap_bytes = 0;
    void operator()(uint8_t* ptr) const noexcept {
        if (!ptr) return;
#if defined(_WIN32)
        _aligned_free(ptr);
#else
        if (mmap_bytes > 0) {
            ::munmap(ptr, mmap_bytes);
        } else {
            std::free(ptr);
        }
#endif
    }
};

using AlignedBuffer = std::unique_ptr<uint8_t[], AlignedDeleter>;

inline AlignedBuffer make_aligned_buffer(size_t size) {
    const size_t aligned_size = ((size + 63) / 64) * 64;
    const size_t alloc_size = aligned_size == 0 ? 64 : aligned_size;
#if defined(_WIN32)
    void* ptr = _aligned_malloc(alloc_size, 64);
    if (!ptr) {
        throw std::bad_alloc();
    }
    return AlignedBuffer(static_cast<uint8_t*>(ptr), AlignedDeleter{0});
#else
    constexpr size_t kHugeAlign = 2ULL * 1024ULL * 1024ULL;
    if (size >= kHugeAlign) {
        const size_t hp_size = ((size + kHugeAlign - 1) / kHugeAlign) * kHugeAlign;
        const size_t reserve_size = hp_size + kHugeAlign;
        void* raw = ::mmap(nullptr, reserve_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (raw != MAP_FAILED) {
            const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(raw);
            const uintptr_t aligned_addr = (raw_addr + kHugeAlign - 1) & ~(kHugeAlign - 1);
            const size_t head = static_cast<size_t>(aligned_addr - raw_addr);
            const size_t tail = (raw_addr + reserve_size) - (aligned_addr + hp_size);
            if (head > 0) ::munmap(raw, head);
            if (tail > 0) ::munmap(reinterpret_cast<void*>(aligned_addr + hp_size), tail);
            void* aligned_ptr = reinterpret_cast<void*>(aligned_addr);
#if defined(MADV_HUGEPAGE)
            ::madvise(aligned_ptr, hp_size, MADV_HUGEPAGE);
#endif
            return AlignedBuffer(static_cast<uint8_t*>(aligned_ptr), AlignedDeleter{hp_size});
        }
    }
    void* ptr = nullptr;
    if (posix_memalign(&ptr, 64, alloc_size) != 0 || !ptr) {
        throw std::bad_alloc();
    }
    return AlignedBuffer(static_cast<uint8_t*>(ptr), AlignedDeleter{0});
#endif
}

struct QTMLayer {
    uint32_t m1 = 0;
    uint32_t m2 = 0;
    uint32_t n1 = 0;
    uint32_t n2 = 0;
    uint32_t chi = 0;
    uint64_t g1_bytes = 0;
    uint64_t g2_bytes = 0;

    AlignedBuffer g1_data;
    AlignedBuffer g2_data;
    AlignedBuffer g1_q4_4x;
    AlignedBuffer g2_q4_4x;
    size_t g1_4x_bytes = 0;
    size_t g2_4x_bytes = 0;

    int in_dim() const { return static_cast<int>(n1 * n2); }
    int out_dim() const { return static_cast<int>(m1 * m2); }
    int g1_cols() const { return static_cast<int>(chi * n1); }
    int g2_cols() const { return static_cast<int>(n2); }
};

// Repacks standard Split-Half Q4_0 rows into 4-row interleaved sequential Q4_0_4x_FP16
// blocks (72 bytes = 4x FP16 scale [8B] + 4x 16B nibbles [64B]) for single-pointer LDP streaming.
inline AlignedBuffer repack_q4_0_to_4x_fp16(const uint8_t* src, int rows, int cols, size_t& out_bytes) {
    const int num_blocks = (cols + QK - 1) / QK;
    const size_t src_stride = static_cast<size_t>(num_blocks) * 20;
    const int num_groups = rows / 4;
    out_bytes = static_cast<size_t>(num_groups) * static_cast<size_t>(num_blocks) * Q4_4X_BLOCK_BYTES;
    AlignedBuffer dst = make_aligned_buffer(out_bytes);
    uint8_t* out = dst.get();

    for (int g = 0; g < num_groups; ++g) {
        const uint8_t* r0 = src + static_cast<size_t>(g * 4 + 0) * src_stride;
        const uint8_t* r1 = src + static_cast<size_t>(g * 4 + 1) * src_stride;
        const uint8_t* r2 = src + static_cast<size_t>(g * 4 + 2) * src_stride;
        const uint8_t* r3 = src + static_cast<size_t>(g * 4 + 3) * src_stride;

        for (int b = 0; b < num_blocks; ++b) {
            const size_t src_off = static_cast<size_t>(b) * 20;
            uint8_t* blk = out + (static_cast<size_t>(g) * num_blocks + b) * Q4_4X_BLOCK_BYTES;

            float s[4]{};
            std::memcpy(&s[0], r0 + src_off, sizeof(float));
            std::memcpy(&s[1], r1 + src_off, sizeof(float));
            std::memcpy(&s[2], r2 + src_off, sizeof(float));
            std::memcpy(&s[3], r3 + src_off, sizeof(float));

            uint16_t hs[4] = {f32_to_f16(s[0]), f32_to_f16(s[1]), f32_to_f16(s[2]), f32_to_f16(s[3])};
            std::memcpy(blk, hs, sizeof(hs));
            std::memcpy(blk + 8, r0 + src_off + 4, 16);
            std::memcpy(blk + 24, r1 + src_off + 4, 16);
            std::memcpy(blk + 40, r2 + src_off + 4, 16);
            std::memcpy(blk + 56, r3 + src_off + 4, 16);
        }
    }
    return dst;
}

struct QTMModel {
    uint32_t version = 1;
    QuantMode quant_mode = QuantMode::FP32;
    std::vector<QTMLayer> layers;

    int input_dim() const { return layers.empty() ? 0 : layers.front().in_dim(); }
    int output_dim() const { return layers.empty() ? 0 : layers.back().out_dim(); }
    size_t total_model_bytes() const {
        size_t total = 0;
        for (const auto& l : layers) {
            total += static_cast<size_t>(l.g1_bytes + l.g2_bytes);
        }
        return total;
    }
    size_t total_dense_fp32_bytes() const {
        size_t total = 0;
        for (const auto& l : layers) {
            total += static_cast<size_t>(l.out_dim()) * static_cast<size_t>(l.in_dim()) * sizeof(float);
        }
        return total;
    }
};

namespace detail {

template <typename T>
inline T read_le(std::istream& ifs) {
    T val{};
    ifs.read(reinterpret_cast<char*>(&val), sizeof(T));
    if (!ifs) {
        throw std::runtime_error("Unexpected EOF while reading binary file");
    }
    return val;
}

}  // namespace detail

inline QTMModel load_qtm_model(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        throw std::runtime_error("Cannot open model file: " + path);
    }

    char magic[4] = {};
    ifs.read(magic, 4);
    if (!ifs || std::memcmp(magic, "QTM1", 4) != 0) {
        throw std::runtime_error("Invalid QTM magic header in: " + path);
    }

    QTMModel model;
    model.version = detail::read_le<uint32_t>(ifs);
    if (model.version != 1) {
        throw std::runtime_error("Unsupported QTM version");
    }
    model.quant_mode = static_cast<QuantMode>(detail::read_le<uint32_t>(ifs));
    const uint32_t num_layers = detail::read_le<uint32_t>(ifs);

    model.layers.reserve(num_layers);
    for (uint32_t i = 0; i < num_layers; ++i) {
        QTMLayer layer;
        layer.m1 = detail::read_le<uint32_t>(ifs);
        layer.m2 = detail::read_le<uint32_t>(ifs);
        layer.n1 = detail::read_le<uint32_t>(ifs);
        layer.n2 = detail::read_le<uint32_t>(ifs);
        layer.chi = detail::read_le<uint32_t>(ifs);
        layer.g1_bytes = detail::read_le<uint64_t>(ifs);
        layer.g2_bytes = detail::read_le<uint64_t>(ifs);

        layer.g1_data = make_aligned_buffer(static_cast<size_t>(layer.g1_bytes));
        layer.g2_data = make_aligned_buffer(static_cast<size_t>(layer.g2_bytes));

        ifs.read(reinterpret_cast<char*>(layer.g1_data.get()), static_cast<std::streamsize>(layer.g1_bytes));
        ifs.read(reinterpret_cast<char*>(layer.g2_data.get()), static_cast<std::streamsize>(layer.g2_bytes));
        if (!ifs) {
            throw std::runtime_error("Truncated layer payload in: " + path);
        }
        if (model.quant_mode == QuantMode::Q4_0 && layer.m2 == 1 && layer.n1 == 1 &&
            (layer.m1 % 4 == 0) && (layer.chi % 4 == 0)) {
            layer.g1_q4_4x = repack_q4_0_to_4x_fp16(
                layer.g1_data.get(), static_cast<int>(layer.m1), layer.g1_cols(), layer.g1_4x_bytes);
            layer.g2_q4_4x = repack_q4_0_to_4x_fp16(
                layer.g2_data.get(), static_cast<int>(layer.chi), layer.g2_cols(), layer.g2_4x_bytes);
        }
        model.layers.push_back(std::move(layer));
    }
    return model;
}

struct DemoTestIO {
    std::vector<float> x;
    std::vector<float> y_dense;
    std::vector<float> y_mpo;
};

inline DemoTestIO load_demo_test_io(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        throw std::runtime_error("Cannot open test IO file: " + path);
    }
    char magic[4] = {};
    ifs.read(magic, 4);
    if (!ifs || std::memcmp(magic, "QTIO", 4) != 0) {
        throw std::runtime_error("Invalid QTIO magic header in: " + path);
    }
    const uint32_t version = detail::read_le<uint32_t>(ifs);
    if (version != 1) {
        throw std::runtime_error("Unsupported QTIO version");
    }
    const uint32_t in_dim = detail::read_le<uint32_t>(ifs);
    const uint32_t out_dim = detail::read_le<uint32_t>(ifs);

    DemoTestIO io;
    io.x.resize(in_dim);
    io.y_dense.resize(out_dim);
    io.y_mpo.resize(out_dim);

    ifs.read(reinterpret_cast<char*>(io.x.data()), static_cast<std::streamsize>(in_dim * sizeof(float)));
    ifs.read(reinterpret_cast<char*>(io.y_dense.data()), static_cast<std::streamsize>(out_dim * sizeof(float)));
    ifs.read(reinterpret_cast<char*>(io.y_mpo.data()), static_cast<std::streamsize>(out_dim * sizeof(float)));
    if (!ifs) {
        throw std::runtime_error("Truncated QTIO payload in: " + path);
    }
    return io;
}

inline void rmsnorm(float* out, const float* in, int n, float eps = 1e-5f) {
    float ss = 0.0f;
    for (int i = 0; i < n; ++i) {
        ss += in[i] * in[i];
    }
    const float ms = ss / static_cast<float>(n);
    const float inv = 1.0f / std::sqrt(ms + eps);
    for (int i = 0; i < n; ++i) {
        out[i] = in[i] * inv;
    }
}

}  // namespace qtensor
