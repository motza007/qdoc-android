#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include "../core/hybrid_scheduler.hpp"
#include "../core/neon_kernels.hpp"
#include "../core/qtensor_format.hpp"
#include "../image/image_io.hpp"

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace qtensor::ocr::md {

struct QmdHeader {
    uint32_t version = 0;
    uint32_t quant_vit = 0;
    uint32_t quant_dec = 0;
    uint32_t vit_layers = 0;
    uint32_t vit_dim = 0;
    uint32_t vit_heads = 0;
    uint32_t vit_mlp = 0;
    uint32_t dec_layers = 0;
    uint32_t dec_dim = 0;
    uint32_t dec_ffn = 0;
    uint32_t dec_q_heads = 0;
    uint32_t dec_kv_heads = 0;
    uint32_t vocab_size = 0;
    uint32_t eos_id = 2;
    uint32_t pad_id = 1;
};

class QmdFileStore {
public:
    QmdHeader hdr{};
    const uint8_t* base_ptr = nullptr;
    size_t file_size = 0;

    ~QmdFileStore() { close(); }

    void close() {
#if !defined(_WIN32)
        if (mapped_ptr_ && mapped_ptr_ != MAP_FAILED) {
            ::munmap(mapped_ptr_, file_size);
        }
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
        mapped_ptr_ = nullptr;
#endif
        owned_buf_.reset();
        base_ptr = nullptr;
        file_size = 0;
    }

    size_t open_and_read_header(const std::string& path) {
        close();
#if !defined(_WIN32)
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) throw std::runtime_error("Cannot open QMD1 model: " + path);
        struct stat st{};
        if (::fstat(fd_, &st) != 0) throw std::runtime_error("fstat failed: " + path);
        file_size = static_cast<size_t>(st.st_size);
        mapped_ptr_ = ::mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd_, 0);
        if (mapped_ptr_ == MAP_FAILED) throw std::runtime_error("mmap failed: " + path);
#if defined(MADV_WILLNEED)
        ::madvise(mapped_ptr_, file_size, MADV_WILLNEED);
#endif
        base_ptr = static_cast<const uint8_t*>(mapped_ptr_);
#else
        std::ifstream ifs(path, std::ios::binary | std::ios::ate);
        if (!ifs) throw std::runtime_error("Cannot open QMD1 model: " + path);
        file_size = static_cast<size_t>(ifs.tellg());
        ifs.seekg(0, std::ios::beg);
        owned_buf_ = qtensor::make_aligned_buffer(file_size);
        ifs.read(reinterpret_cast<char*>(owned_buf_.get()), static_cast<std::streamsize>(file_size));
        if (!ifs) throw std::runtime_error("Failed reading QMD1 model: " + path);
        base_ptr = owned_buf_.get();
#endif
        if (file_size < 8 + sizeof(QmdHeader) || std::memcmp(base_ptr, "QMD1\0\0\0\0", 8) != 0) {
            throw std::runtime_error("Invalid QMD1 header in " + path);
        }
        std::memcpy(&hdr, base_ptr + 8, sizeof(QmdHeader));
        return 8 + sizeof(QmdHeader);
    }

    const uint8_t* next_blob(size_t& cursor, size_t* out_bytes = nullptr) const {
        if (cursor + 8 > file_size) throw std::runtime_error("Unexpected EOF in QMD1");
        uint64_t sz = 0;
        std::memcpy(&sz, base_ptr + cursor, 8);
        cursor += 8;
        const size_t pad = (64 - (cursor % 64)) % 64;
        cursor += pad;
        if (cursor + sz > file_size) throw std::runtime_error("Truncated blob in QMD1");
        const uint8_t* p = base_ptr + cursor;
        cursor += static_cast<size_t>(sz);
        if (out_bytes) *out_bytes = static_cast<size_t>(sz);
        return p;
    }

    template <typename T>
    const T* next_typed(size_t& cursor, size_t count) const {
        size_t sz = 0;
        const uint8_t* p = next_blob(cursor, &sz);
        if (sz != count * sizeof(T)) {
            throw std::runtime_error("Blob size mismatch in QMD1");
        }
        return reinterpret_cast<const T*>(p);
    }

private:
#if !defined(_WIN32)
    int fd_ = -1;
    void* mapped_ptr_ = nullptr;
#endif
    qtensor::AlignedBuffer owned_buf_;
};

namespace md_ops {

inline void layer_norm(const float* x, const float* w, const float* b, float* y,
                       int rows, int dim, float eps,
                       qtensor::PersistentThreadPool* pool = nullptr) {
    auto run_rows = [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            const float* xr = x + static_cast<size_t>(r) * dim;
            float* yr = y + static_cast<size_t>(r) * dim;
            double mean = 0.0;
            for (int i = 0; i < dim; ++i) mean += xr[i];
            mean /= dim;
            double var = 0.0;
            for (int i = 0; i < dim; ++i) {
                const double d = xr[i] - mean;
                var += d * d;
            }
            const float inv = static_cast<float>(1.0 / std::sqrt(var / dim + eps));
            const float mf = static_cast<float>(mean);
            for (int i = 0; i < dim; ++i) {
                yr[i] = ((xr[i] - mf) * inv) * w[i] + b[i];
            }
        }
    };
    if (pool && rows >= 8 && pool->size() > 1) {
        pool->parallel_for(0, rows, run_rows);
    } else {
        run_rows(0, rows);
    }
}

inline void gelu_inplace(float* x, size_t n, qtensor::PersistentThreadPool* pool = nullptr) {
    constexpr float kInvSqrt2 = 0.7071067811865475f;
    auto run_range = [&](int c0, int c1) {
        const size_t i0 = static_cast<size_t>(c0) * 1024;
        const size_t i1 = std::min(n, static_cast<size_t>(c1) * 1024);
        for (size_t i = i0; i < i1; ++i) {
            const float v = x[i];
            x[i] = 0.5f * v * (1.0f + std::erff(v * kInvSqrt2));
        }
    };
    const int chunks = static_cast<int>((n + 1023) / 1024);
    if (pool && n >= 4096 && chunks >= 4 && pool->size() > 1) {
        pool->parallel_for(0, chunks, run_range);
    } else {
        for (size_t i = 0; i < n; ++i) {
            const float v = x[i];
            x[i] = 0.5f * v * (1.0f + std::erff(v * kInvSqrt2));
        }
    }
}

inline void prequantize_rows_parallel(const float* src, int rows, int cols,
                                      std::vector<qtensor::kernels::Q8Block>& dst,
                                      qtensor::PersistentThreadPool& pool) {
    const int blocks_per_row = (cols + qtensor::QK - 1) / qtensor::QK;
    dst.resize(static_cast<size_t>(rows) * blocks_per_row);
    auto run_rows = [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            const float* row = src + static_cast<size_t>(r) * cols;
            qtensor::kernels::Q8Block* out_row = dst.data() + static_cast<size_t>(r) * blocks_per_row;
            for (int b = 0; b < blocks_per_row; ++b) {
                const int valid = std::min(qtensor::QK, cols - b * qtensor::QK);
                qtensor::kernels::quantize_block_q8_0(
                    row + b * qtensor::QK, valid, out_row[b].qs, out_row[b].scale, &out_row[b].sum_x);
            }
        }
    };
    if (rows >= 8 && pool.size() > 1) {
        pool.parallel_for(0, rows, run_rows);
    } else {
        run_rows(0, rows);
    }
}

inline void add_bias_rows(float* y, const float* bias, int rows, int dim) {
    if (!bias) return;
    for (int r = 0; r < rows; ++r) {
        float* yr = y + static_cast<size_t>(r) * dim;
        for (int i = 0; i < dim; ++i) yr[i] += bias[i];
    }
}

inline void linear_q4_batch(const uint8_t* packed_w, const float* bias,
                            const std::vector<qtensor::kernels::Q8Block>& x_q8,
                            int cols, int out_dim, int batch, float* y,
                            qtensor::PersistentThreadPool& pool) {
    const int groups = out_dim / 4;
    if (batch > 1 && groups >= 8 && pool.size() > 1) {
        pool.parallel_for(0, groups, [&](int g0, int g1) {
            qtensor::kernels::gemm_q4_0_4x_q8_batch(packed_w, x_q8.data(), y, cols, out_dim, batch, g0, g1);
        });
    } else if (batch == 1 && groups >= 8 && pool.size() > 1) {
        pool.parallel_for(0, groups, [&](int g0, int g1) {
            qtensor::kernels::gemv_q4_0_4x_q8(packed_w, x_q8.data(), y, cols, g0, g1);
        });
    } else {
        qtensor::kernels::gemm_q4_0_4x_q8_batch(packed_w, x_q8.data(), y, cols, out_dim, batch, 0, groups);
    }
    add_bias_rows(y, bias, batch, out_dim);
}

inline void linear_q8_w_fp32_x(const uint8_t* packed_w, const float* x,
                                 int cols, int out_dim, int batch, float* y,
                                 qtensor::PersistentThreadPool& pool) {
    const int num_blocks = (cols + qtensor::QK - 1) / qtensor::QK;
    const size_t group_stride = static_cast<size_t>(num_blocks) * qtensor::Q8_4X_BLOCK_BYTES;
    const int groups = out_dim / 4;

    auto run_groups = [&](int g0, int g1) {
        for (int g = g0; g < g1; ++g) {
            const uint8_t* wp = packed_w + static_cast<size_t>(g) * group_stride;
            for (int t = 0; t < batch; ++t) {
                const float* xt = x + static_cast<size_t>(t) * cols;
                float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (int b = 0; b < num_blocks; ++b) {
                    const uint8_t* blk = wp + static_cast<size_t>(b) * qtensor::Q8_4X_BLOCK_BYTES;
                    uint16_t hs[4]{};
                    std::memcpy(hs, blk, 8);
                    const float* xb = xt + b * qtensor::QK;
#if defined(__aarch64__)
                    const float32x4_t x0 = vld1q_f32(xb + 0);
                    const float32x4_t x1 = vld1q_f32(xb + 4);
                    const float32x4_t x2 = vld1q_f32(xb + 8);
                    const float32x4_t x3 = vld1q_f32(xb + 12);
                    const float32x4_t x4 = vld1q_f32(xb + 16);
                    const float32x4_t x5 = vld1q_f32(xb + 20);
                    const float32x4_t x6 = vld1q_f32(xb + 24);
                    const float32x4_t x7 = vld1q_f32(xb + 28);
                    for (int r = 0; r < 4; ++r) {
                        const int8_t* wq = reinterpret_cast<const int8_t*>(blk + 8 + r * 32);
                        const int8x16_t wlo = vld1q_s8(wq);
                        const int8x16_t whi = vld1q_s8(wq + 16);
                        const int16x8_t q0 = vmovl_s8(vget_low_s8(wlo));
                        const int16x8_t q1 = vmovl_high_s8(wlo);
                        const int16x8_t q2 = vmovl_s8(vget_low_s8(whi));
                        const int16x8_t q3 = vmovl_high_s8(whi);
                        float32x4_t sumv = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q0))), x0);
                        sumv = vfmaq_f32(sumv, vcvtq_f32_s32(vmovl_high_s16(q0)), x1);
                        sumv = vfmaq_f32(sumv, vcvtq_f32_s32(vmovl_s16(vget_low_s16(q1))), x2);
                        sumv = vfmaq_f32(sumv, vcvtq_f32_s32(vmovl_high_s16(q1)), x3);
                        sumv = vfmaq_f32(sumv, vcvtq_f32_s32(vmovl_s16(vget_low_s16(q2))), x4);
                        sumv = vfmaq_f32(sumv, vcvtq_f32_s32(vmovl_high_s16(q2)), x5);
                        sumv = vfmaq_f32(sumv, vcvtq_f32_s32(vmovl_s16(vget_low_s16(q3))), x6);
                        sumv = vfmaq_f32(sumv, vcvtq_f32_s32(vmovl_high_s16(q3)), x7);
                        acc[r] += vaddvq_f32(sumv) * qtensor::f16_to_f32(hs[r]);
                    }
#else
                    for (int r = 0; r < 4; ++r) {
                        const int8_t* wq = reinterpret_cast<const int8_t*>(blk + 8 + r * 32);
                        float s = 0.0f;
                        for (int j = 0; j < 32; ++j) s += static_cast<float>(wq[j]) * xb[j];
                        acc[r] += s * qtensor::f16_to_f32(hs[r]);
                    }
#endif
                }
                std::memcpy(y + static_cast<size_t>(t) * out_dim + g * 4, acc, 16);
            }
        }
    };
    if (groups >= 8 && pool.size() > 1) pool.parallel_for(0, groups, run_groups);
    else run_groups(0, groups);
}

#if defined(__aarch64__)
inline float32x4_t fast_exp_vec(float32x4_t x) {
    x = vmaxq_f32(x, vdupq_n_f32(-87.3f));
    x = vminq_f32(x, vdupq_n_f32(88.3f));
    const float32x4_t log2ef = vdupq_n_f32(1.4426950408889634f);
    const float32x4_t c1 = vdupq_n_f32(0.693359375f);
    const float32x4_t c2 = vdupq_n_f32(-2.12194440e-4f);
    const float32x4_t fx = vrndnq_f32(vmulq_f32(x, log2ef));
    const int32x4_t n = vcvtq_s32_f32(fx);
    float32x4_t r = vfmsq_f32(x, fx, c1);
    r = vfmsq_f32(r, fx, c2);
    float32x4_t y = vdupq_n_f32(1.9875691500e-4f);
    y = vfmaq_f32(vdupq_n_f32(1.3981999507e-3f), y, r);
    y = vfmaq_f32(vdupq_n_f32(8.3334519073e-3f), y, r);
    y = vfmaq_f32(vdupq_n_f32(4.1665795894e-2f), y, r);
    y = vfmaq_f32(vdupq_n_f32(1.6666665459e-1f), y, r);
    y = vfmaq_f32(vdupq_n_f32(5.0000001201e-1f), y, r);
    y = vfmaq_f32(r, vmulq_f32(r, r), y);
    y = vaddq_f32(y, vdupq_n_f32(1.0f));
    const int32x4_t pow2n = vshlq_n_s32(vaddq_s32(n, vdupq_n_s32(127)), 23);
    return vmulq_f32(y, vreinterpretq_f32_s32(pow2n));
}
#endif

inline void linear_q8_batch(const uint8_t* packed_w, const float* bias,
                            const std::vector<qtensor::kernels::Q8Block>& x_q8,
                            int cols, int out_dim, int batch, float* y,
                            qtensor::PersistentThreadPool& pool) {
    const int groups = out_dim / 4;
    if (batch > 1 && groups >= 8 && pool.size() > 1) {
        pool.parallel_for(0, groups, [&](int g0, int g1) {
            qtensor::kernels::gemm_q8_0_4x_q8_batch(packed_w, x_q8.data(), y, cols, out_dim, batch, g0, g1);
        });
    } else if (batch == 1 && groups >= 8 && pool.size() > 1) {
        pool.parallel_for(0, groups, [&](int g0, int g1) {
            qtensor::kernels::gemv_q8_0_4x_q8(packed_w, x_q8.data(), y, cols, g0, g1);
        });
    } else {
        qtensor::kernels::gemm_q8_0_4x_q8_batch(packed_w, x_q8.data(), y, cols, out_dim, batch, 0, groups);
    }
    add_bias_rows(y, bias, batch, out_dim);
}

}  // namespace md_ops

struct VitBlockWeights {
    const float* norm1_w = nullptr;
    const float* norm1_b = nullptr;
    const uint8_t* qkv_w = nullptr;
    const float* qkv_b = nullptr;
    const uint8_t* proj_w = nullptr;
    const float* proj_b = nullptr;
    const float* norm2_w = nullptr;
    const float* norm2_b = nullptr;
    const uint8_t* fc1_w = nullptr;
    const float* fc1_b = nullptr;
    const uint8_t* fc2_w = nullptr;
    const float* fc2_b = nullptr;
};

struct PreprocessedPages {
    int padded_h = 0;
    int padded_w = 0;
    int content_h = 0;
    int content_w = 0;
    int num_patches = 0;
    std::vector<float> patches;  // [num_patches, 768]
};

class RadioVisionModel {
public:
    int vit_layers = 27;
    int vit_dim = 1152;
    int vit_heads = 16;
    int vit_mlp = 4304;
    uint32_t quant_vit = 0;

    const float* cls_token = nullptr;       // [10, 1152]
    const uint16_t* pos_embed_f16 = nullptr;// [128*128, 1152]
    const uint8_t* embedder_w = nullptr;    // Q8 [1152, 768]
    std::vector<VitBlockWeights> blocks;

    const uint8_t* conv1_w = nullptr;       // Q8 [1024, 1152]
    const float* conv1_b = nullptr;
    const float* ln1_w = nullptr;
    const float* ln1_b = nullptr;
    const uint8_t* conv2_w = nullptr;       // Q8 [1024, 4096]
    const float* ln2_w = nullptr;
    const float* ln2_b = nullptr;
    const uint8_t* sum_proj_w = nullptr;    // Q8 [1024, 2304]
    const float* sum_proj_b = nullptr;
    const float* ln3_w = nullptr;
    const float* ln3_b = nullptr;

    void load_from_store(const QmdFileStore& store, size_t& cursor) {
        const auto& h = store.hdr;
        vit_layers = static_cast<int>(h.vit_layers);
        vit_dim = static_cast<int>(h.vit_dim);
        vit_heads = static_cast<int>(h.vit_heads);
        vit_mlp = static_cast<int>(h.vit_mlp);
        quant_vit = h.quant_vit;

        cls_token = store.next_typed<float>(cursor, 10ULL * vit_dim);
        pos_embed_f16 = store.next_typed<uint16_t>(cursor, 16384ULL * vit_dim);
        embedder_w = store.next_blob(cursor);

        blocks.resize(vit_layers);
        for (int i = 0; i < vit_layers; ++i) {
            auto& b = blocks[i];
            b.norm1_w = store.next_typed<float>(cursor, vit_dim);
            b.norm1_b = store.next_typed<float>(cursor, vit_dim);
            b.qkv_w = store.next_blob(cursor);
            b.qkv_b = store.next_typed<float>(cursor, 3ULL * vit_dim);
            b.proj_w = store.next_blob(cursor);
            b.proj_b = store.next_typed<float>(cursor, vit_dim);
            b.norm2_w = store.next_typed<float>(cursor, vit_dim);
            b.norm2_b = store.next_typed<float>(cursor, vit_dim);
            b.fc1_w = store.next_blob(cursor);
            b.fc1_b = store.next_typed<float>(cursor, vit_mlp);
            b.fc2_w = store.next_blob(cursor);
            b.fc2_b = store.next_typed<float>(cursor, vit_dim);
        }

        conv1_w = store.next_blob(cursor);
        conv1_b = store.next_typed<float>(cursor, 1024);
        ln1_w = store.next_typed<float>(cursor, 1024);
        ln1_b = store.next_typed<float>(cursor, 1024);
        conv2_w = store.next_blob(cursor);
        ln2_w = store.next_typed<float>(cursor, 1024);
        ln2_b = store.next_typed<float>(cursor, 1024);
        sum_proj_w = store.next_blob(cursor);
        sum_proj_b = store.next_typed<float>(cursor, 1024);
        ln3_w = store.next_typed<float>(cursor, 1024);
        ln3_b = store.next_typed<float>(cursor, 1024);
    }

    static PreprocessedPages preprocess_image(const img::ImageRGB& orig, int max_h = 2048, int max_w = 1664) {
        const float aspect = static_cast<float>(orig.width) / static_cast<float>(std::max(1, orig.height));
        int nh = orig.height;
        int nw = orig.width;
        if (nh > max_h) {
            nh = max_h;
            nw = static_cast<int>(nh * aspect);
        }
        if (nw > max_w) {
            nw = max_w;
            nh = static_cast<int>(nw / aspect);
        }
        nh = std::max(1, nh);
        nw = std::max(1, nw);

        img::ImageRGB resized = img::resize_bilinear(orig, nw, nh);
        const int ph = ((nh + 15) / 16) * 16;
        const int pw = ((nw + 63) / 64) * 64;

        // Top-left white canvas
        std::vector<uint8_t> canvas(static_cast<size_t>(ph) * pw * 3, 255);
        for (int y = 0; y < nh; ++y) {
            std::memcpy(canvas.data() + static_cast<size_t>(y) * pw * 3,
                        resized.data.data() + static_cast<size_t>(y) * nw * 3,
                        static_cast<size_t>(nw) * 3);
        }

        static constexpr float mean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
        static constexpr float stdv[3] = {0.26862954f, 0.26130258f, 0.27577711f};
        const int rows = ph / 16;
        const int cols = pw / 16;

        PreprocessedPages pp;
        pp.padded_h = ph;
        pp.padded_w = pw;
        pp.content_h = nh;
        pp.content_w = nw;
        pp.num_patches = rows * cols;
        pp.patches.resize(static_cast<size_t>(pp.num_patches) * 768);

        // Patch layout: [row, col, channel(3), py(16), px(16)]
        for (int pr = 0; pr < rows; ++pr) {
            for (int pc = 0; pc < cols; ++pc) {
                float* dst = pp.patches.data() + (static_cast<size_t>(pr) * cols + pc) * 768;
                for (int c = 0; c < 3; ++c) {
                    const float m = mean[c], inv_s = 1.0f / stdv[c], inv255 = 1.0f / 255.0f;
                    for (int py = 0; py < 16; ++py) {
                        const int iy = pr * 16 + py;
                        for (int px = 0; px < 16; ++px) {
                            const int ix = pc * 16 + px;
                            const uint8_t pix = canvas[(static_cast<size_t>(iy) * pw + ix) * 3 + c];
                            dst[c * 256 + py * 16 + px] = (static_cast<float>(pix) * inv255 - m) * inv_s;
                        }
                    }
                }
            }
        }
        return pp;
    }

    // Exact match to hf_prefix_geometry._normalized_2d_position_pages(content_normalized=True)
    void add_normalized_2d_pos(float* patches_emb, int ph, int pw, int ch, int cw,
                               qtensor::PersistentThreadPool& pool) const {
        constexpr int SR = 128, SC = 128;
        const int rows = ph / 16, cols = pw / 16;
        const int crows = (ch + 15) / 16;
        const int ccols = (cw + 15) / 16;
        const int D = vit_dim;

        // 1. Dequantize pos_embed [128, 128, D] & resize to [crows, ccols, D]
        std::vector<float> tmp_row(static_cast<size_t>(SR) * ccols * D, 0.0f);
        auto filter_1d_weights = [](int src_sz, int dst_sz, int dst_i, int& j0, int& j1, std::vector<float>& w) {
            w.clear();
            if (dst_sz == 1) {
                j0 = 0; j1 = src_sz - 1;
                w.assign(src_sz, 1.0f / src_sz);
                return;
            }
            const float scale = static_cast<float>(src_sz) / static_cast<float>(dst_sz);
            const float support = std::max(1.0f, scale);
            const float center = (static_cast<float>(dst_i) + 0.5f) * scale - 0.5f;
            j0 = std::max(0, static_cast<int>(std::ceil(center - support)));
            j1 = std::min(src_sz - 1, static_cast<int>(std::floor(center + support)));
            float sum = 0.0f;
            for (int j = j0; j <= j1; ++j) {
                const float d = std::fabs((static_cast<float>(j) - center) / support);
                const float wt = std::max(0.0f, 1.0f - d);
                w.push_back(wt);
                sum += wt;
            }
            if (sum > 0.0f) for (float& wt : w) wt /= sum;
        };

        auto step1 = [&](int dc0, int dc1) {
            std::vector<float> wx;
            for (int dc = dc0; dc < dc1; ++dc) {
                int j0 = 0, j1 = 0;
                filter_1d_weights(SC, ccols, dc, j0, j1, wx);
                for (int sr = 0; sr < SR; ++sr) {
                    float* dst = tmp_row.data() + (static_cast<size_t>(sr) * ccols + dc) * D;
                    for (int j = j0; j <= j1; ++j) {
                        const float wt = wx[j - j0];
                        const uint16_t* src = pos_embed_f16 + (static_cast<size_t>(sr) * SC + j) * D;
                        int d = 0;
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
                        const float32x4_t vwt = vdupq_n_f32(wt);
                        const __fp16* src_h = reinterpret_cast<const __fp16*>(src);
                        for (; d + 4 <= D; d += 4) {
                            const float32x4_t fv = vcvt_f32_f16(vld1_f16(src_h + d));
                            vst1q_f32(dst + d, vfmaq_f32(vld1q_f32(dst + d), vwt, fv));
                        }
#endif
                        for (; d < D; ++d) dst[d] += wt * qtensor::f16_to_f32(src[d]);
                    }
                }
            }
        };
        if (ccols >= 4 && pool.size() > 1) pool.parallel_for(0, ccols, step1);
        else step1(0, ccols);

        std::vector<float> content_pos(static_cast<size_t>(crows) * ccols * D, 0.0f);
        auto step2 = [&](int dr0, int dr1) {
            std::vector<float> wy;
            for (int dr = dr0; dr < dr1; ++dr) {
                int j0 = 0, j1 = 0;
                filter_1d_weights(SR, crows, dr, j0, j1, wy);
                for (int dc = 0; dc < ccols; ++dc) {
                    float* dst = content_pos.data() + (static_cast<size_t>(dr) * ccols + dc) * D;
                    for (int j = j0; j <= j1; ++j) {
                        const float wt = wy[j - j0];
                        const float* src = tmp_row.data() + (static_cast<size_t>(j) * ccols + dc) * D;
                        int d = 0;
#if defined(__aarch64__)
                        const float32x4_t vwt = vdupq_n_f32(wt);
                        for (; d + 4 <= D; d += 4) {
                            vst1q_f32(dst + d, vfmaq_f32(vld1q_f32(dst + d), vwt, vld1q_f32(src + d)));
                        }
#endif
                        for (; d < D; ++d) dst[d] += wt * src[d];
                    }
                }
            }
        };
        if (crows >= 4 && pool.size() > 1) pool.parallel_for(0, crows, step2);
        else step2(0, crows);

        // 2. grid_sample(align_corners=False, padding_mode="border")
        auto step3 = [&](int r0, int r1) {
            for (int r = r0; r < r1; ++r) {
                const float rs = static_cast<float>(r * 16);
                const float re = std::clamp(static_cast<float>(ch) - rs, 0.0f, 16.0f);
                const float ny = std::min(rs + 0.5f * re, static_cast<float>(ch)) / static_cast<float>(ch);
                const float gy = 2.0f * ny - 1.0f;
                const float iy = std::clamp(((gy + 1.0f) * crows - 1.0f) * 0.5f, 0.0f, static_cast<float>(crows - 1));
                const int y0 = static_cast<int>(std::floor(iy));
                const int y1 = std::min(y0 + 1, crows - 1);
                const float fy = iy - y0;

                for (int c = 0; c < cols; ++c) {
                    const float cs_f = static_cast<float>(c * 16);
                    const float ce = std::clamp(static_cast<float>(cw) - cs_f, 0.0f, 16.0f);
                    const float nx = std::min(cs_f + 0.5f * ce, static_cast<float>(cw)) / static_cast<float>(cw);
                    const float gx = 2.0f * nx - 1.0f;
                    const float ix = std::clamp(((gx + 1.0f) * ccols - 1.0f) * 0.5f, 0.0f, static_cast<float>(ccols - 1));
                    const int x0 = static_cast<int>(std::floor(ix));
                    const int x1 = std::min(x0 + 1, ccols - 1);
                    const float fx = ix - x0;

                    const float w00 = (1 - fx) * (1 - fy);
                    const float w10 = fx * (1 - fy);
                    const float w01 = (1 - fx) * fy;
                    const float w11 = fx * fy;

                    const float* p00 = content_pos.data() + (static_cast<size_t>(y0) * ccols + x0) * D;
                    const float* p10 = content_pos.data() + (static_cast<size_t>(y0) * ccols + x1) * D;
                    const float* p01 = content_pos.data() + (static_cast<size_t>(y1) * ccols + x0) * D;
                    const float* p11 = content_pos.data() + (static_cast<size_t>(y1) * ccols + x1) * D;
                    float* out = patches_emb + (static_cast<size_t>(r) * cols + c) * D;
                    int d = 0;
#if defined(__aarch64__)
                    const float32x4_t vw00 = vdupq_n_f32(w00);
                    const float32x4_t vw10 = vdupq_n_f32(w10);
                    const float32x4_t vw01 = vdupq_n_f32(w01);
                    const float32x4_t vw11 = vdupq_n_f32(w11);
                    for (; d + 4 <= D; d += 4) {
                        float32x4_t sumv = vld1q_f32(out + d);
                        sumv = vfmaq_f32(sumv, vw00, vld1q_f32(p00 + d));
                        sumv = vfmaq_f32(sumv, vw10, vld1q_f32(p10 + d));
                        sumv = vfmaq_f32(sumv, vw01, vld1q_f32(p01 + d));
                        sumv = vfmaq_f32(sumv, vw11, vld1q_f32(p11 + d));
                        vst1q_f32(out + d, sumv);
                    }
#endif
                    for (; d < D; ++d) {
                        out[d] += w00 * p00[d] + w10 * p10[d] + w01 * p01[d] + w11 * p11[d];
                    }
                }
            }
        };
        if (rows >= 4 && pool.size() > 1) pool.parallel_for(0, rows, step3);
        else step3(0, rows);
    }

    // Runs C-RADIOv4 + Neck -> returns [V, 1024] visual prefix tokens
    std::vector<float> encode(const PreprocessedPages& pp, qtensor::PersistentThreadPool& pool,
                              int* out_vtokens = nullptr,
                              const std::function<void(int, const char*)>& progress_cb = nullptr,
                              const std::atomic<bool>* cancel_flag = nullptr) const {
        if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) return {};
        const int P = pp.num_patches;
        const int S = 10 + P;
        const int D = vit_dim;
        const int H = vit_heads;
        const int hd = D / H;  // 72
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));

        std::vector<float> hidden(static_cast<size_t>(S) * D);
        std::memcpy(hidden.data(), cls_token, static_cast<size_t>(10) * D * sizeof(float));

        // Patch embedding (Q8 weights x FP32 patches for lossless input encoding)
        std::vector<qtensor::kernels::Q8Block> x_q8;
        md_ops::linear_q8_w_fp32_x(embedder_w, pp.patches.data(), 768, D, P, hidden.data() + static_cast<size_t>(10) * D, pool);
        add_normalized_2d_pos(hidden.data() + static_cast<size_t>(10) * D, pp.padded_h, pp.padded_w, pp.content_h, pp.content_w, pool);

        std::vector<float> norm_buf(static_cast<size_t>(S) * D);
        std::vector<float> qkv_buf(static_cast<size_t>(S) * 3 * D);
        std::vector<float> q_pack(static_cast<size_t>(H) * S * hd);
        std::vector<float> k_pack(static_cast<size_t>(H) * S * hd);
        std::vector<float> v_pack(static_cast<size_t>(H) * S * hd);
        std::vector<float> attn_out(static_cast<size_t>(S) * D);
        std::vector<float> proj_out(static_cast<size_t>(S) * D);
        std::vector<float> mlp_mid(static_cast<size_t>(S) * vit_mlp);

        auto linear_vit = [&](const uint8_t* w, const float* b, const std::vector<qtensor::kernels::Q8Block>& xq,
                              int cols, int out_dim, int batch, float* y) {
            if (quant_vit == 1) md_ops::linear_q8_batch(w, b, xq, cols, out_dim, batch, y, pool);
            else md_ops::linear_q4_batch(w, b, xq, cols, out_dim, batch, y, pool);
        };

        for (int li = 0; li < vit_layers; ++li) {
            if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) return {};
            if (progress_cb) {
                const int pct = 2 + (li * 62) / std::max(1, vit_layers);
                const std::string msg = "Vision " + std::to_string(li + 1) + "/" + std::to_string(vit_layers);
                progress_cb(pct, msg.c_str());
            }
            const auto& blk = blocks[li];
            md_ops::layer_norm(hidden.data(), blk.norm1_w, blk.norm1_b, norm_buf.data(), S, D, 1e-6f, &pool);
            md_ops::prequantize_rows_parallel(norm_buf.data(), S, D, x_q8, pool);
            linear_vit(blk.qkv_w, blk.qkv_b, x_q8, D, 3 * D, S, qkv_buf.data());

            // Repack [S, 3*D] -> head-major contiguous [H, S, hd] to eliminate strided DRAM/TLB thrashing
            auto transpose_qkv = [&](int s0, int s1) {
                for (int s = s0; s < s1; ++s) {
                    const float* qs = qkv_buf.data() + static_cast<size_t>(s) * 3 * D;
                    const float* ks = qs + D;
                    const float* vs = ks + D;
                    for (int h = 0; h < H; ++h) {
                        const size_t dst_off = (static_cast<size_t>(h) * S + s) * hd;
                        std::memcpy(q_pack.data() + dst_off, qs + h * hd, static_cast<size_t>(hd) * sizeof(float));
                        std::memcpy(k_pack.data() + dst_off, ks + h * hd, static_cast<size_t>(hd) * sizeof(float));
                        std::memcpy(v_pack.data() + dst_off, vs + h * hd, static_cast<size_t>(hd) * sizeof(float));
                    }
                }
            };
            if (S >= 16 && pool.size() > 1) pool.parallel_for(0, S, transpose_qkv);
            else transpose_qkv(0, S);

            // Multi-head self-attention tiled 4 queries at a time per contiguous head buffer
            const int q_blocks = (S + 3) / 4;
            const int total_tasks = H * q_blocks;
            auto run_attn = [&](int t0, int t1) {
                std::vector<float> scores(static_cast<size_t>(4) * S);
                std::vector<float> out_blk(static_cast<size_t>(4) * hd);
                for (int ht = t0; ht < t1; ++ht) {
                    const int h = ht / q_blocks;
                    const int qi = (ht % q_blocks) * 4;
                    const int qn = std::min(4, S - qi);
                    const size_t head_base = static_cast<size_t>(h) * S * hd;
                    const float* qh = q_pack.data() + head_base + static_cast<size_t>(qi) * hd;
                    const float* kh = k_pack.data() + head_base;
                    const float* vh = v_pack.data() + head_base;

#if defined(__aarch64__)
                    if (qn == 4 && hd >= 8 && (hd % 8) == 0) {
                        const float* q0 = qh + 0 * hd;
                        const float* q1 = qh + 1 * hd;
                        const float* q2 = qh + 2 * hd;
                        const float* q3 = qh + 3 * hd;
                        float mx0 = -1e30f, mx1 = -1e30f, mx2 = -1e30f, mx3 = -1e30f;
                        float* sc0 = scores.data() + 0 * S;
                        float* sc1 = scores.data() + 1 * S;
                        float* sc2 = scores.data() + 2 * S;
                        float* sc3 = scores.data() + 3 * S;

                        for (int ki = 0; ki < S; ++ki) {
                            const float* k = kh + static_cast<size_t>(ki) * hd;
                            float32x4_t a00 = vdupq_n_f32(0.0f), a01 = vdupq_n_f32(0.0f);
                            float32x4_t a10 = vdupq_n_f32(0.0f), a11 = vdupq_n_f32(0.0f);
                            float32x4_t a20 = vdupq_n_f32(0.0f), a21 = vdupq_n_f32(0.0f);
                            float32x4_t a30 = vdupq_n_f32(0.0f), a31 = vdupq_n_f32(0.0f);
                            for (int d = 0; d < hd; d += 8) {
                                const float32x4_t vk0 = vld1q_f32(k + d);
                                const float32x4_t vk1 = vld1q_f32(k + d + 4);
                                a00 = vfmaq_f32(a00, vld1q_f32(q0 + d), vk0);
                                a01 = vfmaq_f32(a01, vld1q_f32(q0 + d + 4), vk1);
                                a10 = vfmaq_f32(a10, vld1q_f32(q1 + d), vk0);
                                a11 = vfmaq_f32(a11, vld1q_f32(q1 + d + 4), vk1);
                                a20 = vfmaq_f32(a20, vld1q_f32(q2 + d), vk0);
                                a21 = vfmaq_f32(a21, vld1q_f32(q2 + d + 4), vk1);
                                a30 = vfmaq_f32(a30, vld1q_f32(q3 + d), vk0);
                                a31 = vfmaq_f32(a31, vld1q_f32(q3 + d + 4), vk1);
                            }
                            const float d0 = vaddvq_f32(vaddq_f32(a00, a01)) * attn_scale;
                            const float d1 = vaddvq_f32(vaddq_f32(a10, a11)) * attn_scale;
                            const float d2 = vaddvq_f32(vaddq_f32(a20, a21)) * attn_scale;
                            const float d3 = vaddvq_f32(vaddq_f32(a30, a31)) * attn_scale;
                            sc0[ki] = d0; if (d0 > mx0) mx0 = d0;
                            sc1[ki] = d1; if (d1 > mx1) mx1 = d1;
                            sc2[ki] = d2; if (d2 > mx2) mx2 = d2;
                            sc3[ki] = d3; if (d3 > mx3) mx3 = d3;
                        }

                        auto exp_norm_row = [&](float* sc, float mx) {
                            const float32x4_t vmx = vdupq_n_f32(mx);
                            float32x4_t vsum = vdupq_n_f32(0.0f);
                            int ki = 0;
                            for (; ki + 4 <= S; ki += 4) {
                                const float32x4_t e = md_ops::fast_exp_vec(vsubq_f32(vld1q_f32(sc + ki), vmx));
                                vst1q_f32(sc + ki, e);
                                vsum = vaddq_f32(vsum, e);
                            }
                            float sum = vaddvq_f32(vsum);
                            for (; ki < S; ++ki) {
                                const float e = std::exp(sc[ki] - mx);
                                sc[ki] = e;
                                sum += e;
                            }
                            const float inv_s = 1.0f / sum;
                            const float32x4_t vinv = vdupq_n_f32(inv_s);
                            for (ki = 0; ki + 4 <= S; ki += 4) {
                                vst1q_f32(sc + ki, vmulq_f32(vld1q_f32(sc + ki), vinv));
                            }
                            for (; ki < S; ++ki) sc[ki] *= inv_s;
                        };
                        exp_norm_row(sc0, mx0);
                        exp_norm_row(sc1, mx1);
                        exp_norm_row(sc2, mx2);
                        exp_norm_row(sc3, mx3);

                        float* o0 = out_blk.data() + 0 * hd;
                        float* o1 = out_blk.data() + 1 * hd;
                        float* o2 = out_blk.data() + 2 * hd;
                        float* o3 = out_blk.data() + 3 * hd;
                        std::memset(out_blk.data(), 0, static_cast<size_t>(4) * hd * sizeof(float));

                        for (int ki = 0; ki < S; ++ki) {
                            const float32x4_t vw0 = vdupq_n_f32(sc0[ki]);
                            const float32x4_t vw1 = vdupq_n_f32(sc1[ki]);
                            const float32x4_t vw2 = vdupq_n_f32(sc2[ki]);
                            const float32x4_t vw3 = vdupq_n_f32(sc3[ki]);
                            const float* v = vh + static_cast<size_t>(ki) * hd;
                            for (int d = 0; d < hd; d += 8) {
                                const float32x4_t vv0 = vld1q_f32(v + d);
                                const float32x4_t vv1 = vld1q_f32(v + d + 4);
                                vst1q_f32(o0 + d, vfmaq_f32(vld1q_f32(o0 + d), vw0, vv0));
                                vst1q_f32(o0 + d + 4, vfmaq_f32(vld1q_f32(o0 + d + 4), vw0, vv1));
                                vst1q_f32(o1 + d, vfmaq_f32(vld1q_f32(o1 + d), vw1, vv0));
                                vst1q_f32(o1 + d + 4, vfmaq_f32(vld1q_f32(o1 + d + 4), vw1, vv1));
                                vst1q_f32(o2 + d, vfmaq_f32(vld1q_f32(o2 + d), vw2, vv0));
                                vst1q_f32(o2 + d + 4, vfmaq_f32(vld1q_f32(o2 + d + 4), vw2, vv1));
                                vst1q_f32(o3 + d, vfmaq_f32(vld1q_f32(o3 + d), vw3, vv0));
                                vst1q_f32(o3 + d + 4, vfmaq_f32(vld1q_f32(o3 + d + 4), vw3, vv1));
                            }
                        }
                        for (int q = 0; q < 4; ++q) {
                            std::memcpy(attn_out.data() + static_cast<size_t>(qi + q) * D + h * hd,
                                        out_blk.data() + static_cast<size_t>(q) * hd,
                                        static_cast<size_t>(hd) * sizeof(float));
                        }
                        continue;
                    }
#endif
                    for (int q = 0; q < qn; ++q) {
                        const float* qvec = qh + static_cast<size_t>(q) * hd;
                        float* sc = scores.data();
                        float mx = -1e30f;
                        for (int ki = 0; ki < S; ++ki) {
                            const float* k = kh + static_cast<size_t>(ki) * hd;
                            float dot = 0.0f;
                            for (int d = 0; d < hd; ++d) dot += qvec[d] * k[d];
                            const float vsc = dot * attn_scale;
                            sc[ki] = vsc;
                            if (vsc > mx) mx = vsc;
                        }
                        double sum = 0.0;
                        for (int ki = 0; ki < S; ++ki) {
                            const float e = std::exp(sc[ki] - mx);
                            sc[ki] = e;
                            sum += e;
                        }
                        const float inv_s = static_cast<float>(1.0 / sum);
                        float* out_h = attn_out.data() + static_cast<size_t>(qi + q) * D + h * hd;
                        std::memset(out_h, 0, static_cast<size_t>(hd) * sizeof(float));
                        for (int ki = 0; ki < S; ++ki) {
                            const float w = sc[ki] * inv_s;
                            const float* v = vh + static_cast<size_t>(ki) * hd;
                            for (int d = 0; d < hd; ++d) out_h[d] += w * v[d];
                        }
                    }
                }
            };
            if (total_tasks >= 16 && pool.size() > 1) pool.parallel_for(0, total_tasks, run_attn);
            else run_attn(0, total_tasks);

            md_ops::prequantize_rows_parallel(attn_out.data(), S, D, x_q8, pool);
            linear_vit(blk.proj_w, blk.proj_b, x_q8, D, D, S, proj_out.data());
            for (size_t i = 0; i < hidden.size(); ++i) hidden[i] += proj_out[i];

            md_ops::layer_norm(hidden.data(), blk.norm2_w, blk.norm2_b, norm_buf.data(), S, D, 1e-6f, &pool);
            md_ops::prequantize_rows_parallel(norm_buf.data(), S, D, x_q8, pool);
            linear_vit(blk.fc1_w, blk.fc1_b, x_q8, D, vit_mlp, S, mlp_mid.data());
            md_ops::gelu_inplace(mlp_mid.data(), mlp_mid.size(), &pool);

            // fc2 cols=4304 -> padded to 4320 in prequantize_rows_parallel automatically!
            md_ops::prequantize_rows_parallel(mlp_mid.data(), S, vit_mlp, x_q8, pool);
            linear_vit(blk.fc2_w, blk.fc2_b, x_q8, 4320, D, S, proj_out.data());
            for (size_t i = 0; i < hidden.size(); ++i) hidden[i] += proj_out[i];
        }

        // Neck:
        // 1) features = hidden[10:] -> conv1 [P, 1152 -> 1024] -> ln1
        std::vector<float> feat1(static_cast<size_t>(P) * 1024);
        md_ops::prequantize_rows_parallel(hidden.data() + static_cast<size_t>(10) * D, P, D, x_q8, pool);
        md_ops::linear_q8_batch(conv1_w, conv1_b, x_q8, D, 1024, P, feat1.data(), pool);
        md_ops::layer_norm(feat1.data(), ln1_w, ln1_b, feat1.data(), P, 1024, 1e-6f, &pool);

        // 2) conv2 (1, 4) stride (1, 4) -> groups every 4 consecutive patches into [P/4, 4096] -> [P/4, 1024] -> ln2
        const int V_feats = P / 4;
        const int V_total = V_feats + 1;
        std::vector<float> vprefix(static_cast<size_t>(V_total) * 1024);
        md_ops::prequantize_rows_parallel(feat1.data(), V_feats, 4096, x_q8, pool);
        md_ops::linear_q8_batch(conv2_w, nullptr, x_q8, 4096, 1024, V_feats, vprefix.data(), pool);
        md_ops::layer_norm(vprefix.data(), ln2_w, ln2_b, vprefix.data(), V_feats, 1024, 1e-6f, &pool);

        // 3) summary = hidden[0..1] flattened [1, 2304] -> sum_proj -> ln3
        qtensor::kernels::prequantize_rows_to_q8(hidden.data(), 1, 2304, x_q8);
        float* sum_out = vprefix.data() + static_cast<size_t>(V_feats) * 1024;
        md_ops::linear_q8_batch(sum_proj_w, sum_proj_b, x_q8, 2304, 1024, 1, sum_out, pool);
        md_ops::layer_norm(sum_out, ln3_w, ln3_b, sum_out, 1, 1024, 1e-6f);

        if (progress_cb) progress_cb(66, "Vision Done");
        if (out_vtokens) *out_vtokens = V_total;
        return vprefix;
    }
};

}  // namespace qtensor::ocr::md
