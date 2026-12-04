#pragma once

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__) || defined(__ANDROID__)
#include <sys/vfs.h>
#endif
#if defined(__aarch64__) && (defined(__linux__) || defined(__ANDROID__))
#include <asm/hwcap.h>
#include <sys/auxv.h>
#endif

namespace qtensor {

struct Arm64IsaCaps {
    bool has_fp16 = false;
    bool has_dotprod = false;
    bool has_i8mm = false;
    bool has_bf16 = false;
    bool has_sme = false;
};

inline Arm64IsaCaps detect_arm64_isa() {
    Arm64IsaCaps c{};
#if defined(__aarch64__) && (defined(__linux__) || defined(__ANDROID__))
    const unsigned long hwcap = ::getauxval(AT_HWCAP);
    const unsigned long hwcap2 = ::getauxval(AT_HWCAP2);
#ifndef HWCAP_FPHP
#define QTENSOR_HWCAP_FPHP (1UL << 9)
#else
#define QTENSOR_HWCAP_FPHP HWCAP_FPHP
#endif
#ifndef HWCAP_ASIMDHP
#define QTENSOR_HWCAP_ASIMDHP (1UL << 10)
#else
#define QTENSOR_HWCAP_ASIMDHP HWCAP_ASIMDHP
#endif
#ifndef HWCAP_ASIMDDP
#define QTENSOR_HWCAP_ASIMDDP (1UL << 20)
#else
#define QTENSOR_HWCAP_ASIMDDP HWCAP_ASIMDDP
#endif
#ifndef HWCAP2_I8MM
#define QTENSOR_HWCAP2_I8MM (1UL << 13)
#else
#define QTENSOR_HWCAP2_I8MM HWCAP2_I8MM
#endif
#ifndef HWCAP2_BF16
#define QTENSOR_HWCAP2_BF16 (1UL << 14)
#else
#define QTENSOR_HWCAP2_BF16 HWCAP2_BF16
#endif
#ifndef HWCAP2_SME
#define QTENSOR_HWCAP2_SME (1UL << 23)
#else
#define QTENSOR_HWCAP2_SME HWCAP2_SME
#endif
    c.has_fp16 = ((hwcap & (QTENSOR_HWCAP_FPHP | QTENSOR_HWCAP_ASIMDHP)) != 0);
    c.has_dotprod = ((hwcap & QTENSOR_HWCAP_ASIMDDP) != 0);
    c.has_i8mm = ((hwcap2 & QTENSOR_HWCAP2_I8MM) != 0);
    c.has_bf16 = ((hwcap2 & QTENSOR_HWCAP2_BF16) != 0);
    c.has_sme = ((hwcap2 & QTENSOR_HWCAP2_SME) != 0);
#endif
    return c;
}

inline std::string format_arm64_isa(const Arm64IsaCaps& c) {
#if defined(__aarch64__) && (defined(__linux__) || defined(__ANDROID__))
    std::string s = c.has_sme ? "ARMv9.2" : (c.has_i8mm ? "ARMv9" : (c.has_dotprod ? "ARMv8.2" : "ARMv8.0"));
    if (c.has_i8mm) s += "+I8MM";
    if (c.has_bf16) s += "+BF16";
    if (c.has_sme) s += "+SME";
    if (c.has_dotprod) s += "+DOTPROD";
    if (c.has_fp16) s += "+FP16";
    return s;
#else
    (void)c;
    return "Non-ARM64";
#endif
}

struct CpuTopoInfo {
    int cpu = -1;
    long long max_freq = 0;
    long long capacity = 0;
};

inline std::vector<CpuTopoInfo> detect_cpu_topology() {
    std::vector<CpuTopoInfo> topo;
#if defined(__linux__) || defined(__ANDROID__)
    bool has_any_capacity = false;
    for (int cpu = 0; cpu < 32; ++cpu) {
        const std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(cpu);
        {
            std::ifstream online_ifs(base + "/online");
            int online = 1;
            if (online_ifs && (online_ifs >> online) && online == 0) {
                continue;
            }
        }
        long long freq = 0;
        {
            std::ifstream f_ifs(base + "/cpufreq/cpuinfo_max_freq");
            if (f_ifs) f_ifs >> freq;
        }
        long long cap = 0;
        {
            std::ifstream c_ifs(base + "/cpu_capacity");
            if (c_ifs) c_ifs >> cap;
        }
        if (freq > 0 || cap > 0) {
            if (cap > 0) has_any_capacity = true;
            topo.push_back(CpuTopoInfo{cpu, freq, cap});
        }
    }
    std::sort(topo.begin(), topo.end(), [has_any_capacity](const CpuTopoInfo& a, const CpuTopoInfo& b) {
        if (has_any_capacity && a.capacity != b.capacity) {
            return a.capacity > b.capacity;
        }
        if (a.max_freq != b.max_freq) {
            return a.max_freq > b.max_freq;
        }
        return a.cpu < b.cpu;
    });
#endif
    return topo;
}

inline std::vector<int> detect_fastest_cpu_ids() {
    const auto topo = detect_cpu_topology();
    std::vector<int> ids;
    ids.reserve(topo.size());
    for (const auto& t : topo) ids.push_back(t.cpu);
    return ids;
}

inline int detect_optimal_big_core_count() {
    const auto topo = detect_cpu_topology();
    if (topo.empty()) {
        const unsigned hw = std::thread::hardware_concurrency();
        return std::clamp<int>(hw > 0 ? static_cast<int>(hw) : 4, 1, 4);
    }

    long long max_cap = 0;
    long long min_cap = 0;
    for (const auto& t : topo) {
        if (t.capacity > 0) {
            max_cap = (max_cap == 0) ? t.capacity : std::max(max_cap, t.capacity);
            min_cap = (min_cap == 0) ? t.capacity : std::min(min_cap, t.capacity);
        }
    }

    int big_count = 0;
    if (max_cap > 0 && min_cap > 0 && min_cap * 100 < max_cap * 75) {
        for (const auto& t : topo) {
            if (t.capacity * 100 >= max_cap * 60) {
                ++big_count;
            }
        }
    } else {
        long long max_f = 0;
        long long min_f = 0;
        for (const auto& t : topo) {
            if (t.max_freq > 0) {
                max_f = (max_f == 0) ? t.max_freq : std::max(max_f, t.max_freq);
                min_f = (min_f == 0) ? t.max_freq : std::min(min_f, t.max_freq);
            }
        }
        if (max_f > 0 && min_f > 0 && min_f * 100 < max_f * 92) {
            for (const auto& t : topo) {
                if (t.max_freq > min_f) {
                    ++big_count;
                }
            }
        } else {
            big_count = static_cast<int>(topo.size());
        }
    }

    const int n_total = static_cast<int>(topo.size());
    const int min_bound = std::min(2, n_total);
    return std::clamp(big_count, min_bound, std::min(6, n_total));
}

inline size_t detect_available_ram_bytes() {
#if defined(__linux__) || defined(__ANDROID__)
    std::ifstream ifs("/proc/meminfo");
    if (!ifs) return 0;
    std::string line;
    size_t mem_avail_kb = 0;
    size_t mem_free_kb = 0;
    size_t cached_kb = 0;
    while (std::getline(ifs, line)) {
        std::istringstream iss(line);
        std::string key;
        size_t val_kb = 0;
        if (!(iss >> key >> val_kb)) continue;
        if (key == "MemAvailable:") {
            mem_avail_kb = val_kb;
            break;
        } else if (key == "MemFree:") {
            mem_free_kb = val_kb;
        } else if (key == "Cached:") {
            cached_kb = val_kb;
        }
    }
    if (mem_avail_kb > 0) return mem_avail_kb * 1024ULL;
    if (mem_free_kb + cached_kb > 0) return (mem_free_kb + cached_kb) * 1024ULL;
#endif
    return 0;
}

inline size_t detect_total_ram_bytes() {
#if defined(__linux__) || defined(__ANDROID__)
    std::ifstream ifs("/proc/meminfo");
    if (!ifs) return 0;
    std::string line;
    while (std::getline(ifs, line)) {
        std::istringstream iss(line);
        std::string key;
        size_t val_kb = 0;
        if (iss >> key >> val_kb && key == "MemTotal:") {
            return val_kb * 1024ULL;
        }
    }
#endif
    return 0;
}

inline bool is_fuse_or_sdcardfs(const std::string& path) {
#if defined(__linux__) || defined(__ANDROID__)
    if (path.empty()) return false;
    struct statfs sfs{};
    if (::statfs(path.c_str(), &sfs) != 0) return false;
    const uint64_t ftype = static_cast<uint64_t>(sfs.f_type);
    return ftype == 0x65735546ULL ||  // FUSE_SUPER_MAGIC
           ftype == 0x5DCA2DF5ULL;    // SDCARDFS_SUPER_MAGIC
#else
    (void)path;
    return false;
#endif
}

inline float read_soc_temp_celsius() {
#if defined(__linux__) || defined(__ANDROID__)
    float best_temp = -1.0f;
    float preferred_temp = -1.0f;
    for (int z = 0; z <= 24; ++z) {
        const std::string base = "/sys/class/thermal/thermal_zone" + std::to_string(z);
        std::ifstream tfs(base + "/temp");
        if (!tfs) continue;
        long long raw = 0;
        if (!(tfs >> raw)) continue;
        float c = (std::llabs(raw) >= 1000) ? (static_cast<float>(raw) / 1000.0f) : static_cast<float>(raw);
        if (c < 15.0f || c > 115.0f) continue;
        best_temp = std::max(best_temp, c);
        std::ifstream tyfs(base + "/type");
        std::string ztype;
        if (tyfs && (tyfs >> ztype)) {
            if (ztype.find("cpu") != std::string::npos ||
                ztype.find("soc") != std::string::npos ||
                ztype.find("tsens") != std::string::npos ||
                ztype.find("skin") != std::string::npos ||
                ztype.find("ap") != std::string::npos) {
                preferred_temp = std::max(preferred_temp, c);
            }
        }
    }
    return (preferred_temp > 0.0f) ? preferred_temp : best_temp;
#else
    return -1.0f;
#endif
}

inline bool should_use_hugepages(size_t model_file_bytes, const std::string& path = "") {
    (void)model_file_bytes;
    (void)path;
    // Zero-Copy File mmap (with MADV_WILLNEED + MADV_HUGEPAGE) outperformed anon 2MB-HugePages
    // on load (196ms vs 2459ms), decode (10.45 vs 9.57 tok/s), and RssAnon (32MB vs 2293MB).
    return false;
}

}  // namespace qtensor
