#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#include "core/attention_kernels.hpp"
#include "core/device_caps.hpp"
#include "core/hybrid_scheduler.hpp"
#include "core/neon_kernels.hpp"
#include "core/qtensor_format.hpp"
#include "image/image_io.hpp"
#include "nlp_thai/qnlp_engine.hpp"
#include "ocr_hybrid/doc_layout_engine.hpp"
#include "ocr_hybrid/hybrid_ocr_pipeline.hpp"
#include "ocr_hybrid/table_structure_engine.hpp"
#include "ocr_markdown/ocr_markdown_pipeline.hpp"
#include "ocr_text/ocr_text_pipeline.hpp"

namespace {

double compute_cos_sim(const float* a, const float* b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na += static_cast<double>(a[i]) * a[i];
        nb += static_cast<double>(b[i]) * b[i];
    }
    return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
}

int verify_text_models(const std::string& qocr_path, const std::string& ref_path, int threads) {
    qtensor::PersistentThreadPool pool(threads);
    qtensor::ocr::text::QOcrBundle bundle;
    bundle.load(qocr_path);
    qtensor::ocr::text::QOcrExecutor exec;

    std::ifstream ifs(ref_path, std::ios::binary);
    if (!ifs) {
        std::cerr << "Cannot open ref file: " << ref_path << "\n";
        return 1;
    }
    char magic[8]{};
    ifs.read(magic, 8);
    if (std::memcmp(magic, "QREF1\0\0\0", 8) != 0) {
        std::cerr << "Invalid QREF1 magic\n";
        return 1;
    }
    uint32_t count = 0;
    ifs.read(reinterpret_cast<char*>(&count), 4);

    bool all_ok = true;
    for (uint32_t i = 0; i < count; ++i) {
        char name_buf[32]{};
        ifs.read(name_buf, 32);
        std::string gname(name_buf);

        uint32_t in_ndim = 0, out_ndim = 0;
        uint32_t in_d[4]{}, out_d[4]{};
        ifs.read(reinterpret_cast<char*>(&in_ndim), 4);
        ifs.read(reinterpret_cast<char*>(in_d), 16);
        ifs.read(reinterpret_cast<char*>(&out_ndim), 4);
        ifs.read(reinterpret_cast<char*>(out_d), 16);

        qtensor::ocr::text::RuntimeTensor inp;
        inp.dtype = 1;
        size_t in_numel = 1;
        for (uint32_t k = 0; k < in_ndim; ++k) {
            inp.dims.push_back(in_d[k]);
            in_numel *= in_d[k];
        }
        inp.f32.resize(in_numel);
        ifs.read(reinterpret_cast<char*>(inp.f32.data()), static_cast<std::streamsize>(in_numel * 4));

        size_t out_numel = 1;
        std::vector<int64_t> expected_dims;
        for (uint32_t k = 0; k < out_ndim; ++k) {
            expected_dims.push_back(out_d[k]);
            out_numel *= out_d[k];
        }
        std::vector<float> expected(out_numel);
        ifs.read(reinterpret_cast<char*>(expected.data()), static_cast<std::streamsize>(out_numel * 4));

        auto t0 = std::chrono::steady_clock::now();
        auto outs = exec.run(bundle.graph(gname), {inp}, pool);
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        const auto& got = outs[0];
        if (got.dims != expected_dims || got.f32.size() != expected.size()) {
            std::cerr << "[FAIL] " << gname << " shape mismatch!\n";
            all_ok = false;
            continue;
        }

        float max_abs = 0.0f;
        for (size_t k = 0; k < expected.size(); ++k) {
            max_abs = std::max(max_abs, std::fabs(got.f32[k] - expected[k]));
        }
        const double cos_sim = compute_cos_sim(got.f32.data(), expected.data(), expected.size());
        const bool pass = (cos_sim >= 0.999) && (max_abs < 1e-3f);
        if (!pass) all_ok = false;
        std::cout << (pass ? "[PASS] " : "[FAIL] ") << std::setw(8) << std::left << gname
                  << " CosSim=" << std::fixed << std::setprecision(6) << cos_sim
                  << " MaxAbsDiff=" << std::scientific << std::setprecision(3) << max_abs
                  << " Time=" << std::fixed << std::setprecision(1) << ms << " ms\n";
    }
    return all_ok ? 0 : 2;
}

int verify_md_model(const std::string& qocrmd_path, const std::string& qtok_path,
                    const std::string& ref_path, int threads) {
    qtensor::PersistentThreadPool pool(threads);
    qtensor::ocr::md::MarkdownOcrEngine engine;
    engine.load(qocrmd_path, qtok_path);

    std::ifstream ifs(ref_path, std::ios::binary);
    if (!ifs) {
        std::cerr << "Cannot open MD ref file: " << ref_path << "\n";
        return 1;
    }
    char magic[8]{};
    ifs.read(magic, 8);
    if (std::memcmp(magic, "QMR1\0\0\0\0", 8) != 0) {
        std::cerr << "Invalid QMR1 magic\n";
        return 1;
    }

    uint32_t ph = 0, pw = 0, ch = 0, cw = 0, npatches = 0, vtokens = 0, nprompt = 0;
    ifs.read(reinterpret_cast<char*>(&ph), 4);
    ifs.read(reinterpret_cast<char*>(&pw), 4);
    ifs.read(reinterpret_cast<char*>(&ch), 4);
    ifs.read(reinterpret_cast<char*>(&cw), 4);
    ifs.read(reinterpret_cast<char*>(&npatches), 4);
    ifs.read(reinterpret_cast<char*>(&vtokens), 4);
    ifs.read(reinterpret_cast<char*>(&nprompt), 4);

    std::vector<int32_t> prompt_ids(nprompt);
    ifs.read(reinterpret_cast<char*>(prompt_ids.data()), nprompt * 4);

    qtensor::ocr::md::PreprocessedPages pp;
    pp.padded_h = static_cast<int>(ph);
    pp.padded_w = static_cast<int>(pw);
    pp.content_h = static_cast<int>(ch);
    pp.content_w = static_cast<int>(cw);
    pp.num_patches = static_cast<int>(npatches);
    pp.patches.resize(static_cast<size_t>(npatches) * 768);
    ifs.read(reinterpret_cast<char*>(pp.patches.data()), pp.patches.size() * 4);

    std::vector<float> ref_vprefix(static_cast<size_t>(vtokens) * 1024);
    ifs.read(reinterpret_cast<char*>(ref_vprefix.data()), ref_vprefix.size() * 4);

    std::vector<float> ref_logits(engine.decoder.vocab_size);
    ifs.read(reinterpret_cast<char*>(ref_logits.data()), ref_logits.size() * 4);

    auto t0 = std::chrono::steady_clock::now();
    int got_vtokens = 0;
    auto got_vprefix = engine.vision.encode(pp, pool, &got_vtokens);
    auto t1 = std::chrono::steady_clock::now();

    double vis_cos = compute_cos_sim(got_vprefix.data(), ref_vprefix.data(), ref_vprefix.size());
    bool vis_ok = (got_vtokens == static_cast<int>(vtokens)) && (vis_cos >= 0.98);
    std::cout << (vis_ok ? "[PASS] " : "[FAIL] ") << "vision   CosSim=" << std::fixed << std::setprecision(6) << vis_cos
              << " vtokens=" << got_vtokens << " Time=" << std::setprecision(1)
              << std::chrono::duration<double, std::milli>(t1 - t0).count() << " ms\n";

    qtensor::ocr::md::NemotronParseDecoderModel::KVCache cache;
    cache.init(engine.decoder.dec_layers, got_vtokens + static_cast<int>(prompt_ids.size()) + 16,
               engine.decoder.kv_heads * engine.decoder.head_dim);
    auto t2 = std::chrono::steady_clock::now();
    auto got_logits = engine.decoder.prefill_and_logits(got_vprefix.data(), got_vtokens, prompt_ids, cache, pool);
    auto t3 = std::chrono::steady_clock::now();

    double dec_cos = compute_cos_sim(got_logits.data(), ref_logits.data(), ref_logits.size());
    int got_top1 = static_cast<int>(std::max_element(got_logits.begin(), got_logits.end()) - got_logits.begin());
    int ref_top1 = static_cast<int>(std::max_element(ref_logits.begin(), ref_logits.end()) - ref_logits.begin());
    bool dec_ok = (dec_cos >= 0.98) && (got_top1 == ref_top1);
    std::cout << (dec_ok ? "[PASS] " : "[FAIL] ") << "decoder  CosSim=" << std::fixed << std::setprecision(6) << dec_cos
              << " top1=" << got_top1 << " (ref=" << ref_top1 << ") Time=" << std::setprecision(1)
              << std::chrono::duration<double, std::milli>(t3 - t2).count() << " ms\n";

    return (vis_ok && dec_ok) ? 0 : 2;
}

int verify_nlp_model(const std::string& qnlp_path, const std::string& ref_path) {
    qtensor::nlp::QNlpEngine engine;
    const auto tl0 = std::chrono::steady_clock::now();
    engine.load(qnlp_path);
    const auto tl1 = std::chrono::steady_clock::now();
    std::cout << "Loaded QNLP in " << std::fixed << std::setprecision(1)
              << std::chrono::duration<double, std::milli>(tl1 - tl0).count() << " ms\n";

    std::ifstream ifs(ref_path, std::ios::binary);
    if (!ifs) {
        std::cerr << "Cannot open NLP ref file: " << ref_path << "\n";
        return 1;
    }
    char magic[4]{};
    ifs.read(magic, 4);
    if (std::memcmp(magic, "NLPR", 4) != 0) {
        std::cerr << "Invalid NLPR magic\n";
        return 1;
    }
    uint32_t ver = 0, count = 0;
    ifs.read(reinterpret_cast<char*>(&ver), 4);
    ifs.read(reinterpret_cast<char*>(&count), 4);

    bool all_ok = true;
    for (uint32_t idx = 0; idx < count; ++idx) {
        uint32_t tlen = 0, ref_chars = 0, ref_words = 0;
        ifs.read(reinterpret_cast<char*>(&tlen), 4);
        std::string text(tlen, '\0');
        ifs.read(&text[0], tlen);
        ifs.read(reinterpret_cast<char*>(&ref_chars), 4);
        ifs.read(reinterpret_cast<char*>(&ref_words), 4);

        auto read_fvec = [&]() {
            uint32_t sz = 0;
            ifs.read(reinterpret_cast<char*>(&sz), 4);
            std::vector<float> v(sz);
            if (sz > 0) ifs.read(reinterpret_cast<char*>(v.data()), sz * sizeof(float));
            return v;
        };
        auto ref_lower = read_fvec();
        auto ref_states = read_fvec();
        auto ref_u = read_fvec();
        auto ref_ner = read_fvec();
        auto ref_upos = read_fvec();

        uint32_t n_words = 0;
        ifs.read(reinterpret_cast<char*>(&n_words), 4);
        std::vector<std::string> ref_word_list(n_words);
        for (uint32_t k = 0; k < n_words; ++k) {
            uint16_t wl = 0;
            ifs.read(reinterpret_cast<char*>(&wl), 2);
            ref_word_list[k].resize(wl);
            if (wl > 0) ifs.read(&ref_word_list[k][0], wl);
        }

        uint32_t n_ents = 0;
        ifs.read(reinterpret_cast<char*>(&n_ents), 4);
        std::vector<std::pair<std::string, std::string>> ref_ents(n_ents);
        for (uint32_t k = 0; k < n_ents; ++k) {
            uint16_t ll = 0, el = 0;
            ifs.read(reinterpret_cast<char*>(&ll), 2);
            ifs.read(reinterpret_cast<char*>(&el), 2);
            ref_ents[k].first.resize(ll);
            ref_ents[k].second.resize(el);
            if (ll > 0) ifs.read(&ref_ents[k].first[0], ll);
            if (el > 0) ifs.read(&ref_ents[k].second[0], el);
        }

        const auto t0 = std::chrono::steady_clock::now();
        auto got = engine.analyze_line(text);
        const auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        double c_low = (got.lower.size() == ref_lower.size()) ? compute_cos_sim(got.lower.data(), ref_lower.data(), ref_lower.size()) : 0.0;
        double c_st = (got.states.size() == ref_states.size()) ? compute_cos_sim(got.states.data(), ref_states.data(), ref_states.size()) : 0.0;
        double c_u = (got.u.size() == ref_u.size()) ? compute_cos_sim(got.u.data(), ref_u.data(), ref_u.size()) : 0.0;
        double c_ner = (got.ner_logits.size() == ref_ner.size()) ? compute_cos_sim(got.ner_logits.data(), ref_ner.data(), ref_ner.size()) : 0.0;
        double c_upos = (got.upos_logits.size() == ref_upos.size()) ? compute_cos_sim(got.upos_logits.data(), ref_upos.data(), ref_upos.size()) : 0.0;

        bool words_ok = (got.words == ref_word_list);
        bool ents_ok = (got.entities.size() == ref_ents.size());
        if (ents_ok) {
            for (size_t k = 0; k < ref_ents.size(); ++k) {
                if (got.entities[k].label != ref_ents[k].first || got.entities[k].text != ref_ents[k].second) {
                    ents_ok = false;
                    break;
                }
            }
        }
        bool ok = (c_low >= 0.985 && c_st >= 0.985 && c_u >= 0.985 && c_ner >= 0.985 && c_upos >= 0.985 && words_ok && ents_ok);
        if (!ok) all_ok = false;

        std::cout << (ok ? "[PASS] " : "[FAIL] ") << "case#" << idx
                  << " chars=" << got.num_chars << " words=" << got.num_words << "/" << ref_words
                  << " low=" << std::setprecision(5) << c_low
                  << " st=" << c_st
                  << " u=" << c_u
                  << " ner=" << c_ner
                  << " upos=" << c_upos
                  << " wordsMatch=" << (words_ok ? 1 : 0)
                  << " entsMatch=" << (ents_ok ? 1 : 0)
                  << " (" << std::setprecision(1) << ms << " ms)\n";
        if (!ents_ok) {
            std::cout << "  Got ents: ";
            for (const auto& e : got.entities) std::cout << "[" << e.label << ":" << e.text << "] ";
            std::cout << "\n  Ref ents: ";
            for (const auto& e : ref_ents) std::cout << "[" << e.first << ":" << e.second << "] ";
            std::cout << "\n";
        }
    }
    return all_ok ? 0 : 2;
}

int verify_layout_model(const std::string& qlayout_path, const std::string& ref_path, int threads) {
    qtensor::PersistentThreadPool pool(threads);
    qtensor::ocr::hybrid::DocLayoutEngine engine;
    const auto tl0 = std::chrono::steady_clock::now();
    engine.load(qlayout_path);
    const auto tl1 = std::chrono::steady_clock::now();
    std::cout << "Loaded QLAYOUT in " << std::fixed << std::setprecision(1)
              << std::chrono::duration<double, std::milli>(tl1 - tl0).count() << " ms\n";

    std::ifstream ifs(ref_path, std::ios::binary);
    if (!ifs) {
        std::cerr << "Cannot open layout ref file: " << ref_path << "\n";
        return 1;
    }
    char magic[8]{};
    ifs.read(magic, 8);
    if (std::memcmp(magic, "QREF1\0\0\0", 8) != 0) {
        std::cerr << "Invalid QREF1 magic\n";
        return 1;
    }
    uint32_t count = 0;
    ifs.read(reinterpret_cast<char*>(&count), 4);
    if (count < 2) {
        std::cerr << "Expected 2 layout records in ref file\n";
        return 1;
    }

    qtensor::ocr::text::RuntimeTensor inp;
    std::vector<std::vector<float>> expected_vecs(count);
    std::vector<std::vector<int64_t>> expected_dims(count);
    std::vector<std::string> names(count);
    for (uint32_t i = 0; i < count; ++i) {
        char name_buf[32]{};
        ifs.read(name_buf, 32);
        names[i] = std::string(name_buf);
        uint32_t in_ndim = 0, out_ndim = 0;
        uint32_t in_d[4]{}, out_d[4]{};
        ifs.read(reinterpret_cast<char*>(&in_ndim), 4);
        ifs.read(reinterpret_cast<char*>(in_d), 16);
        ifs.read(reinterpret_cast<char*>(&out_ndim), 4);
        ifs.read(reinterpret_cast<char*>(out_d), 16);
        size_t in_numel = 1;
        std::vector<int64_t> cur_in_dims;
        for (uint32_t k = 0; k < in_ndim; ++k) {
            cur_in_dims.push_back(in_d[k]);
            in_numel *= in_d[k];
        }
        std::vector<float> in_buf(in_numel);
        ifs.read(reinterpret_cast<char*>(in_buf.data()), static_cast<std::streamsize>(in_numel * 4));
        if (i == 0) {
            inp.dtype = 1;
            inp.dims = std::move(cur_in_dims);
            inp.f32 = std::move(in_buf);
        }
        size_t out_numel = 1;
        for (uint32_t k = 0; k < out_ndim; ++k) {
            expected_dims[i].push_back(out_d[k]);
            out_numel *= out_d[k];
        }
        expected_vecs[i].resize(out_numel);
        ifs.read(reinterpret_cast<char*>(expected_vecs[i].data()), static_cast<std::streamsize>(out_numel * 4));
    }

    const auto t0 = std::chrono::steady_clock::now();
    auto outs = engine.run_raw(inp, pool);
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    bool all_ok = (outs.size() == count);
    for (uint32_t i = 0; i < count && i < outs.size(); ++i) {
        const auto& got = outs[i];
        const auto& exp = expected_vecs[i];
        if (got.dims != expected_dims[i] || got.f32.size() != exp.size()) {
            std::cerr << "[FAIL] " << names[i] << " shape mismatch!\n";
            all_ok = false;
            continue;
        }
        float max_abs = 0.0f;
        for (size_t k = 0; k < exp.size(); ++k) {
            max_abs = std::max(max_abs, std::fabs(got.f32[k] - exp[k]));
        }
        const double cos_sim = compute_cos_sim(got.f32.data(), exp.data(), exp.size());
        const bool pass = (cos_sim >= 0.999);
        if (!pass) all_ok = false;
        std::cout << (pass ? "[PASS] " : "[FAIL] ") << std::setw(14) << std::left << names[i]
                  << " CosSim=" << std::fixed << std::setprecision(6) << cos_sim
                  << " MaxAbsDiff=" << std::scientific << std::setprecision(3) << max_abs
                  << " Time=" << std::fixed << std::setprecision(1) << ms << " ms\n";
    }
    return all_ok ? 0 : 2;
}

int verify_table_model(const std::string& qtable_path, const std::string& ref_path, int threads) {
    qtensor::PersistentThreadPool pool(threads);
    qtensor::ocr::hybrid::TableStructureEngine engine;
    const auto tl0 = std::chrono::steady_clock::now();
    engine.load(qtable_path);
    const auto tl1 = std::chrono::steady_clock::now();
    std::cout << "Loaded QTABLE in " << std::fixed << std::setprecision(1)
              << std::chrono::duration<double, std::milli>(tl1 - tl0).count() << " ms\n";

    std::ifstream ifs(ref_path, std::ios::binary);
    if (!ifs) {
        std::cerr << "Cannot open table ref file: " << ref_path << "\n";
        return 1;
    }
    char magic[8]{};
    ifs.read(magic, 8);
    if (std::memcmp(magic, "QREF1\0\0\0", 8) != 0) {
        std::cerr << "Invalid QREF1 magic\n";
        return 1;
    }
    uint32_t count = 0;
    ifs.read(reinterpret_cast<char*>(&count), 4);
    if (count < 3) {
        std::cerr << "Expected 3 table records in ref file\n";
        return 1;
    }

    qtensor::ocr::text::RuntimeTensor inp;
    std::vector<std::vector<float>> expected_vecs(count);
    std::vector<std::vector<int64_t>> expected_dims(count);
    std::vector<std::string> names(count);
    for (uint32_t i = 0; i < count; ++i) {
        char name_buf[32]{};
        ifs.read(name_buf, 32);
        names[i] = std::string(name_buf);
        uint32_t in_ndim = 0, out_ndim = 0;
        uint32_t in_d[4]{}, out_d[4]{};
        ifs.read(reinterpret_cast<char*>(&in_ndim), 4);
        ifs.read(reinterpret_cast<char*>(in_d), 16);
        ifs.read(reinterpret_cast<char*>(&out_ndim), 4);
        ifs.read(reinterpret_cast<char*>(out_d), 16);
        size_t in_numel = 1;
        std::vector<int64_t> cur_in_dims;
        for (uint32_t k = 0; k < in_ndim; ++k) {
            cur_in_dims.push_back(in_d[k]);
            in_numel *= in_d[k];
        }
        std::vector<float> in_buf(in_numel);
        ifs.read(reinterpret_cast<char*>(in_buf.data()), static_cast<std::streamsize>(in_numel * 4));
        if (i == 0) {
            inp.dtype = 1;
            inp.dims = std::move(cur_in_dims);
            inp.f32 = std::move(in_buf);
        }
        size_t out_numel = 1;
        for (uint32_t k = 0; k < out_ndim; ++k) {
            expected_dims[i].push_back(out_d[k]);
            out_numel *= out_d[k];
        }
        expected_vecs[i].resize(out_numel);
        ifs.read(reinterpret_cast<char*>(expected_vecs[i].data()), static_cast<std::streamsize>(out_numel * 4));
    }

    const int ref_steps = static_cast<int>(expected_dims[1][1]);
    std::vector<float> got_fea, got_struct, got_loc;
    int got_steps = 0;
    const auto t0 = std::chrono::steady_clock::now();
    engine.run_raw(inp, pool, got_fea, got_struct, got_loc, got_steps, ref_steps);
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    const std::vector<float>* got_ptrs[3] = {&got_fea, &got_struct, &got_loc};
    bool all_ok = (got_steps == ref_steps);
    for (uint32_t i = 0; i < 3; ++i) {
        const auto& exp = expected_vecs[i];
        const auto& got = *got_ptrs[i];
        const size_t cmp_n = std::min(exp.size(), got.size());
        if (cmp_n != exp.size()) {
            std::cerr << "[FAIL] " << names[i] << " size mismatch got=" << got.size() << " exp=" << exp.size() << "\n";
            all_ok = false;
            continue;
        }
        float max_abs = 0.0f;
        for (size_t k = 0; k < cmp_n; ++k) {
            max_abs = std::max(max_abs, std::fabs(got[k] - exp[k]));
        }
        const double cos_sim = compute_cos_sim(got.data(), exp.data(), cmp_n);
        const bool pass = (cos_sim >= 0.999);
        if (!pass) all_ok = false;
        std::cout << (pass ? "[PASS] " : "[FAIL] ") << std::setw(14) << std::left << names[i]
                  << " CosSim=" << std::fixed << std::setprecision(6) << cos_sim
                  << " MaxAbsDiff=" << std::scientific << std::setprecision(3) << max_abs
                  << " Steps=" << got_steps << "/" << ref_steps
                  << " Time=" << std::fixed << std::setprecision(1) << ms << " ms\n";
    }
    int first_mm = -1, match_cnt = 0;
    for (int t = 0; t < std::min(got_steps, ref_steps); ++t) {
        int gb = 0, rb = 0;
        for (int v = 1; v < 50; ++v) {
            if (got_struct[t * 50 + v] > got_struct[t * 50 + gb]) gb = v;
            if (expected_vecs[1][t * 50 + v] > expected_vecs[1][t * 50 + rb]) rb = v;
        }
        if (gb == rb) ++match_cnt;
        else if (first_mm < 0) first_mm = t;
    }
    std::cout << "  token_matches=" << match_cnt << "/" << ref_steps << " first_mismatch=" << first_mm << "\n";
    return all_ok ? 0 : 2;
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else out.push_back(static_cast<char>(c));
    }
    return out;
}

}  // namespace

int main(int argc, char** argv) {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
#endif
    try {
        int threads = 4;
        int max_side = 1024;
        int max_tokens = 2048;
        std::string mode, model_path, md_model_path, layout_model_path, table_model_path, tok_path, image_path, text_arg, text_file_path;
        bool bench = false, as_json = false, tiled_a4 = false;

        for (int i = 1; i < argc; ++i) {
            std::string arg = argv[i];
            if (arg == "--threads" && i + 1 < argc) threads = std::max(1, std::atoi(argv[++i]));
            else if (arg == "--mode" && i + 1 < argc) mode = argv[++i];
            else if (arg == "--model" && i + 1 < argc) model_path = argv[++i];
            else if (arg == "--md-model" && i + 1 < argc) md_model_path = argv[++i];
            else if (arg == "--layout-model" && i + 1 < argc) layout_model_path = argv[++i];
            else if (arg == "--table-model" && i + 1 < argc) table_model_path = argv[++i];
            else if (arg == "--tok" && i + 1 < argc) tok_path = argv[++i];
            else if (arg == "--image" && i + 1 < argc) image_path = argv[++i];
            else if (arg == "--text" && i + 1 < argc) text_arg = argv[++i];
            else if (arg == "--text-file" && i + 1 < argc) text_file_path = argv[++i];
            else if (arg == "--max-side" && i + 1 < argc) {
                int v = std::atoi(argv[++i]);
                max_side = (v == 0) ? 0 : std::max(128, v);
            }
            else if (arg == "--max-tokens" && i + 1 < argc) max_tokens = std::max(16, std::atoi(argv[++i]));
            else if (arg == "--tiled") tiled_a4 = true;
            else if (arg == "--bench") bench = true;
            else if (arg == "--json") as_json = true;
            else if (arg == "--verify-text" && i + 2 < argc) {
                std::cout << "QTensor OCR Engine (Pure C++20 / Zero-ONNXRuntime / Zero-llama.cpp)\n";
                std::cout << "ISA: " << qtensor::format_arm64_isa(qtensor::detect_arm64_isa()) << "\n";
                return verify_text_models(argv[i + 1], argv[i + 2], threads);
            } else if (arg == "--verify-md" && i + 3 < argc) {
                std::cout << "QTensor OCR Engine (Pure C++20 / Zero-ONNXRuntime / Zero-llama.cpp)\n";
                std::cout << "ISA: " << qtensor::format_arm64_isa(qtensor::detect_arm64_isa()) << "\n";
                return verify_md_model(argv[i + 1], argv[i + 2], argv[i + 3], threads);
            } else if (arg == "--verify-nlp" && i + 2 < argc) {
                std::cout << "QTensor OCR Engine (Pure C++20 / Zero-ONNXRuntime / Zero-llama.cpp)\n";
                std::cout << "ISA: " << qtensor::format_arm64_isa(qtensor::detect_arm64_isa()) << "\n";
                return verify_nlp_model(argv[i + 1], argv[i + 2]);
            } else if (arg == "--verify-layout" && i + 2 < argc) {
                std::cout << "QTensor OCR Engine (Pure C++20 / Zero-ONNXRuntime / Zero-llama.cpp)\n";
                std::cout << "ISA: " << qtensor::format_arm64_isa(qtensor::detect_arm64_isa()) << "\n";
                return verify_layout_model(argv[i + 1], argv[i + 2], threads);
            } else if (arg == "--verify-table" && i + 2 < argc) {
                std::cout << "QTensor OCR Engine (Pure C++20 / Zero-ONNXRuntime / Zero-llama.cpp)\n";
                std::cout << "ISA: " << qtensor::format_arm64_isa(qtensor::detect_arm64_isa()) << "\n";
                return verify_table_model(argv[i + 1], argv[i + 2], threads);
            }
        }

        if (mode == "nlp" && !model_path.empty() && (!text_arg.empty() || !text_file_path.empty())) {
            std::string input_text = text_arg;
            if (!text_file_path.empty()) {
                std::ifstream tf(text_file_path, std::ios::binary);
                if (!tf) throw std::runtime_error("Cannot open text file: " + text_file_path);
                input_text.assign((std::istreambuf_iterator<char>(tf)), std::istreambuf_iterator<char>());
            }
            qtensor::PersistentThreadPool pool(threads);
            qtensor::nlp::QNlpEngine nlp_engine;
            nlp_engine.load(model_path);
            auto doc = nlp_engine.analyze_document(input_text, &pool);
            std::cout << "{\"entities\":[";
            for (size_t i = 0; i < doc.entities.size(); ++i) {
                if (i > 0) std::cout << ",";
                std::cout << "{\"label\":\"" << json_escape(doc.entities[i].label)
                          << "\",\"text\":\"" << json_escape(doc.entities[i].text) << "\"}";
            }
            std::cout << "],\"masked_markdown\":\"" << json_escape(doc.masked_markdown)
                      << "\",\"suggested_name\":\"" << json_escape(doc.suggested_name)
                      << "\",\"nlp_ms\":" << std::fixed << std::setprecision(1) << doc.nlp_ms << "}\n";
            return 0;
        }

        if (mode == "text" && !model_path.empty() && !image_path.empty()) {
            qtensor::PersistentThreadPool pool(threads);
            qtensor::ocr::text::TextOcrEngine engine;
            engine.load(model_path);
            qtensor::ocr::hybrid::DocLayoutEngine layout_engine;
            if (!layout_model_path.empty()) {
                layout_engine.load(layout_model_path);
            }
            qtensor::ocr::hybrid::TableStructureEngine table_engine;
            if (!table_model_path.empty()) {
                table_engine.load(table_model_path);
            }
            auto img = qtensor::ocr::img::load_image_file(image_path);
            auto res = engine.run(img, pool);
            if (!res.lines.empty()) {
                const auto t_lay0 = std::chrono::steady_clock::now();
                res.markdown = qtensor::ocr::hybrid::FastLayoutEngine::format_from_text_result(
                        img, res, nullptr,
                        layout_engine.is_loaded() ? &layout_engine : nullptr,
                        &pool,
                        table_engine.is_loaded() ? &table_engine : nullptr);
                const auto t_lay1 = std::chrono::steady_clock::now();
                res.total_ms += std::chrono::duration<double, std::milli>(t_lay1 - t_lay0).count();
            }

            if (as_json) {
                std::cout << "{\"text\":\"" << json_escape(res.full_text) << "\","
                          << "\"markdown\":\"" << json_escape(res.markdown) << "\","
                          << "\"rotation\":" << res.rotation_deg << ","
                          << "\"det_ms\":" << std::fixed << std::setprecision(1) << res.det_ms << ","
                          << "\"rec_ms\":" << res.rec_ms << ","
                          << "\"total_ms\":" << res.total_ms << ","
                          << "\"lines\":[";
                for (size_t i = 0; i < res.lines.size(); ++i) {
                    const auto& l = res.lines[i];
                    if (i > 0) std::cout << ",";
                    std::cout << "{\"text\":\"" << json_escape(l.text) << "\","
                              << "\"confidence\":" << std::setprecision(4) << l.confidence << ","
                              << "\"row\":" << l.row << "}";
                }
                std::cout << "]}\n";
            } else {
                if (bench) {
                    std::cerr << "[QTensor OCR-Text] ISA=" << qtensor::format_arm64_isa(qtensor::detect_arm64_isa())
                              << " threads=" << threads
                              << " image=" << img.width << "x" << img.height
                              << " lines=" << res.lines.size()
                              << " rot=" << res.rotation_deg
                              << " det=" << std::fixed << std::setprecision(1) << res.det_ms << "ms"
                              << " rec=" << res.rec_ms << "ms"
                              << " total=" << res.total_ms << "ms\n";
                }
                std::cout << res.full_text << "\n";
            }
            return 0;
        }

        if (mode == "markdown" && !model_path.empty() && !tok_path.empty() && !image_path.empty()) {
            qtensor::PersistentThreadPool pool(threads);
            qtensor::ocr::md::MarkdownOcrEngine engine;
            engine.load(model_path, tok_path);
            auto img = qtensor::ocr::img::load_image_file(image_path);
            const int max_h = max_side;
            const int max_w = std::max(128, (max_side * 1664) / 2048);
            auto res = tiled_a4
                    ? engine.run_tiled_a4(img, pool, max_h, max_tokens)
                    : engine.run(img, pool, max_h, max_w, max_tokens);

            if (as_json) {
                std::cout << "{\"markdown\":\"" << json_escape(res.markdown) << "\","
                          << "\"vtokens\":" << res.vtokens << ","
                          << "\"tokens\":" << res.generated_tokens << ","
                          << "\"vision_ms\":" << std::fixed << std::setprecision(1) << res.vision_ms << ","
                          << "\"prefill_ms\":" << res.prefill_ms << ","
                          << "\"decode_ms\":" << res.decode_ms << ","
                          << "\"total_ms\":" << res.total_ms << "}\n";
            } else {
                if (bench) {
                    const double tok_s = res.decode_ms > 0.0 ? (res.generated_tokens * 1000.0 / res.decode_ms) : 0.0;
                    std::cerr << "[QTensor OCR-Markdown] ISA=" << qtensor::format_arm64_isa(qtensor::detect_arm64_isa())
                              << " threads=" << threads
                              << " image=" << img.width << "x" << img.height
                              << " vtokens=" << res.vtokens
                              << " gen=" << res.generated_tokens
                              << " vision=" << std::fixed << std::setprecision(1) << res.vision_ms << "ms"
                              << " prefill=" << res.prefill_ms << "ms"
                              << " decode=" << res.decode_ms << "ms (" << std::setprecision(2) << tok_s << " tok/s)"
                              << " total=" << std::setprecision(1) << res.total_ms << "ms\n";
                }
                std::cout << res.markdown << "\n";
            }
            return 0;
        }

        if (mode == "hybrid" && !model_path.empty() && !image_path.empty() &&
            (max_side == 0 || (!md_model_path.empty() && !tok_path.empty()))) {
            qtensor::PersistentThreadPool pool(threads);
            qtensor::ocr::text::TextOcrEngine text_engine;
            text_engine.load(model_path);
            qtensor::ocr::md::MarkdownOcrEngine md_engine;
            if (max_side != 0) {
                md_engine.load(md_model_path, tok_path);
            }
            qtensor::ocr::hybrid::DocLayoutEngine layout_engine;
            if (!layout_model_path.empty()) {
                layout_engine.load(layout_model_path);
            }
            qtensor::ocr::hybrid::TableStructureEngine table_engine;
            if (!table_model_path.empty()) {
                table_engine.load(table_model_path);
            }
            auto img = qtensor::ocr::img::load_image_file(image_path);
            const int layout_side = (max_side == 1024) ? 768 : max_side;
            const int layout_toks = std::max(256, max_tokens);
            auto res = qtensor::ocr::hybrid::HybridOcrEngine::run(
                    img, text_engine, md_engine, pool, layout_side, layout_toks,
                    nullptr, nullptr, nullptr, tiled_a4,
                    layout_engine.is_loaded() ? &layout_engine : nullptr,
                    table_engine.is_loaded() ? &table_engine : nullptr);

            if (as_json) {
                std::cout << "{\"markdown\":\"" << json_escape(res.markdown) << "\","
                          << "\"lines\":" << res.text_lines << ","
                          << "\"blocks\":" << res.layout_blocks << ","
                          << "\"tokens\":" << res.layout_tokens << ","
                          << "\"text_ms\":" << std::fixed << std::setprecision(1) << res.text_ms << ","
                          << "\"layout_vision_ms\":" << res.layout_vision_ms << ","
                          << "\"layout_total_ms\":" << res.layout_total_ms << ","
                          << "\"total_ms\":" << res.total_ms << "}\n";
            } else {
                if (bench) {
                    std::cerr << "[QTensor OCR-Hybrid] ISA=" << qtensor::format_arm64_isa(qtensor::detect_arm64_isa())
                              << " threads=" << threads
                              << " image=" << img.width << "x" << img.height
                              << " layout_side=" << layout_side
                              << " lines=" << res.text_lines
                              << " blocks=" << res.layout_blocks
                              << " tokens=" << res.layout_tokens
                              << " text=" << std::fixed << std::setprecision(1) << res.text_ms << "ms"
                              << " layout_vis=" << res.layout_vision_ms << "ms"
                              << " layout_all=" << res.layout_total_ms << "ms"
                              << " total=" << res.total_ms << "ms\n";
                }
                std::cout << res.markdown << "\n";
            }
            return 0;
        }

        std::cout << "QTensor OCR Engine (Pure C++20 / Zero-ONNXRuntime / Zero-llama.cpp)\n"
                  << "ISA: " << qtensor::format_arm64_isa(qtensor::detect_arm64_isa()) << "\n"
                  << "Usage:\n"
                  << "  " << argv[0] << " --verify-text <model.qocr> <verify_text_ref.bin> [--threads 4]\n"
                  << "  " << argv[0] << " --verify-md <model.qocrmd> <model.qtok> <verify_md_ref.bin> [--threads 4]\n"
                  << "  " << argv[0] << " --mode text --model <openthai22_text.qocr> --image <page.png> [--threads 4] [--bench] [--json]\n"
                  << "  " << argv[0] << " --mode markdown --model <openthai22_markdown_q4.qocrmd> --tok <openthai22_markdown.qtok> --image <page.png> [--max-side 1024] [--max-tokens 2048] [--threads 4] [--bench] [--json]\n"
                  << "  " << argv[0] << " --mode hybrid --model <openthai22_text.qocr> --md-model <openthai22_markdown_q4.qocrmd> --tok <openthai22_markdown.qtok> --image <page.png> [--max-side 384] [--threads 4] [--bench] [--json]\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
}
