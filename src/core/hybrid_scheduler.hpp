#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <fstream>
#include <future>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

#if defined(__linux__) || defined(__ANDROID__)
#include <sched.h>
#endif

#include "device_caps.hpp"
#include "neon_kernels.hpp"
#include "qtensor_format.hpp"

namespace qtensor {

inline void pin_current_thread_to_cpu(int cpu_id) {
#if defined(__linux__) || defined(__ANDROID__)
    if (cpu_id < 0) return;
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(cpu_id, &cpuset);
    sched_setaffinity(0, sizeof(cpuset), &cpuset);
#else
    (void)cpu_id;
#endif
}

inline void pin_current_thread_to_cpus(const std::vector<int>& cpu_ids) {
#if defined(__linux__) || defined(__ANDROID__)
    if (cpu_ids.empty()) return;
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    for (int cpu_id : cpu_ids) {
        if (cpu_id >= 0) CPU_SET(cpu_id, &cpuset);
    }
    sched_setaffinity(0, sizeof(cpuset), &cpuset);
#else
    (void)cpu_ids;
#endif
}

inline void cpu_relax() {
#if defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#endif
}

// Zero-allocation Lock-Free Atomic Spin-Barrier Thread Pool
// Pins main thread + workers onto the highest-frequency Cortex-A76 big cores.
class PersistentThreadPool {
public:
    explicit PersistentThreadPool(int num_threads)
        : count_(std::max(1, num_threads)), stop_(false), epoch_(0), done_count_(0) {
        cpu_ids_ = detect_fastest_cpu_ids();
        const int n_cluster = std::min<int>(count_, static_cast<int>(cpu_ids_.size()));
        cluster_cpus_.assign(cpu_ids_.begin(), cpu_ids_.begin() + n_cluster);
        if (!cluster_cpus_.empty()) {
            pin_current_thread_to_cpus(cluster_cpus_);  // Cluster mask avoids permanent reset to 0-7 on single-core hotplug
        }
        workers_.reserve(static_cast<size_t>(count_ - 1));
        for (int tid = 1; tid < count_; ++tid) {
            workers_.emplace_back([this, tid]() { worker_loop(tid); });
        }
    }

    ~PersistentThreadPool() {
        {
            std::lock_guard<std::mutex> lk(wake_mu_);
            stop_.store(true, std::memory_order_seq_cst);
            epoch_.fetch_add(1, std::memory_order_seq_cst);
        }
        wake_cv_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
    }

    int size() const { return count_; }

    void set_spin_limit(int spins) {
        spin_limit_.store(std::max(0, spins), std::memory_order_relaxed);
    }

    int spin_limit() const {
        return spin_limit_.load(std::memory_order_relaxed);
    }

    void repin_threads() {
        pin_current_thread_to_cpus(cluster_cpus_);
        repin_epoch_.fetch_add(1, std::memory_order_release);
    }

    template <typename Fn>
    void parallel_for(int start, int end, Fn&& fn) {
        const int total = end - start;
        if (total <= 0) return;
        const int n_threads = std::min(count_, total);
        if (n_threads <= 1) {
            fn(start, end);
            return;
        }

        using FnType = std::remove_reference_t<Fn>;
        fn_ptr_ = [](void* ctx, int s, int e) { (*static_cast<FnType*>(ctx))(s, e); };
        fn_ctx_ = const_cast<void*>(static_cast<const void*>(&fn));
        end_ = end;
        guided_ = false;
        chunk_ = (total <= n_threads * 2) ? 1 : std::max(1, total / (n_threads * 12));
        n_active_ = n_threads;
        next_idx_.store(start, std::memory_order_relaxed);

        done_count_.store(0, std::memory_order_relaxed);
        epoch_.fetch_add(1, std::memory_order_seq_cst);
        if (sleeping_.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(wake_mu_);
            wake_cv_.notify_all();
        }

        // Main thread (tid = 0) steals contiguous chunks immediately with zero wakeup latency
        run_work_steal();

        const int target_done = count_ - 1;
        const int main_spin = spin_limit_.load(std::memory_order_relaxed);
        int wait_spin = 0;
        while (done_count_.load(std::memory_order_acquire) < target_done) {
            if (wait_spin < main_spin) {
                cpu_relax();
                ++wait_spin;
            } else {
                std::this_thread::yield();
            }
        }
    }

    // Coarse-first guided dynamic scheduling: eliminates atomic contention early and prevents tail stragglers.
    template <typename Fn>
    void parallel_for_guided(int start, int end, Fn&& fn) {
        const int total = end - start;
        if (total <= 0) return;
        const int n_threads = std::min(count_, total);
        if (n_threads <= 1) {
            fn(start, end);
            return;
        }

        using FnType = std::remove_reference_t<Fn>;
        fn_ptr_ = [](void* ctx, int s, int e) { (*static_cast<FnType*>(ctx))(s, e); };
        fn_ctx_ = const_cast<void*>(static_cast<const void*>(&fn));
        end_ = end;
        guided_ = true;
        min_chunk_ = (total <= n_threads * 4) ? 1 : std::max(1, total / (n_threads * 16));
        n_active_ = n_threads;
        next_idx_.store(start, std::memory_order_relaxed);

        done_count_.store(0, std::memory_order_relaxed);
        epoch_.fetch_add(1, std::memory_order_seq_cst);
        if (sleeping_.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(wake_mu_);
            wake_cv_.notify_all();
        }

        run_work_steal();

        const int target_done = count_ - 1;
        const int main_spin = spin_limit_.load(std::memory_order_relaxed);
        int wait_spin = 0;
        while (done_count_.load(std::memory_order_acquire) < target_done) {
            if (wait_spin < main_spin) {
                cpu_relax();
                ++wait_spin;
            } else {
                std::this_thread::yield();
            }
        }
    }

private:
    void run_work_steal() {
        const int end = end_;
        if (guided_) {
            const int min_c = min_chunk_;
            const int div = std::max(2, n_active_ * 2);
            const int tail_thresh = min_c * div;
            while (true) {
                int cur = next_idx_.load(std::memory_order_relaxed);
                if (cur >= end) break;
                const int rem = end - cur;
                if (rem <= tail_thresh) {
                    const int s = next_idx_.fetch_add(min_c, std::memory_order_relaxed);
                    if (s >= end) break;
                    const int e = (s + min_c < end) ? (s + min_c) : end;
                    fn_ptr_(fn_ctx_, s, e);
                    continue;
                }
                const int take = std::max(min_c, rem / div);
                const int nxt = (cur + take < end) ? (cur + take) : end;
                if (next_idx_.compare_exchange_weak(
                        cur, nxt, std::memory_order_relaxed, std::memory_order_relaxed)) {
                    fn_ptr_(fn_ctx_, cur, nxt);
                }
            }
            return;
        }
        const int chunk = chunk_;
        while (true) {
            const int s = next_idx_.fetch_add(chunk, std::memory_order_relaxed);
            if (s >= end) break;
            const int e = (s + chunk < end) ? (s + chunk) : end;
            fn_ptr_(fn_ctx_, s, e);
        }
    }

    void worker_loop(int tid) {
        pin_current_thread_to_cpus(cluster_cpus_);
        uint64_t local_epoch = 1;
        uint64_t local_repin = repin_epoch_.load(std::memory_order_acquire);
        while (true) {
            const int slim = spin_limit_.load(std::memory_order_relaxed);
            int spin = 0;
            while (epoch_.load(std::memory_order_acquire) < local_epoch) {
                if (stop_.load(std::memory_order_acquire)) return;
                if (spin < slim) {
                    // Hot spin bridges mid-token PreQ/norm/sampling with zero futex wakeups
                    cpu_relax();
                    ++spin;
                } else if (spin < slim + 200) {
                    // Brief yield stage before futex sleep reduces thermal heat between turns
                    std::this_thread::yield();
                    ++spin;
                } else {
                    // Zero-CPU sleep when idle between turns -> prevents Samsung thermal throttling!
                    std::unique_lock<std::mutex> lk(wake_mu_);
                    sleeping_.fetch_add(1, std::memory_order_seq_cst);
                    wake_cv_.wait(lk, [&]() {
                        return epoch_.load(std::memory_order_seq_cst) >= local_epoch ||
                               stop_.load(std::memory_order_acquire);
                    });
                    sleeping_.fetch_sub(1, std::memory_order_relaxed);
                    pin_current_thread_to_cpus(cluster_cpus_);
                    spin = 0;
                }
            }
            if (stop_.load(std::memory_order_acquire)) return;

            const uint64_t cur_repin = repin_epoch_.load(std::memory_order_acquire);
            if (cur_repin != local_repin) {
                pin_current_thread_to_cpus(cluster_cpus_);
                local_repin = cur_repin;
            }

            if (tid < n_active_) {
                run_work_steal();
            }
            done_count_.fetch_add(1, std::memory_order_release);
            ++local_epoch;
        }
    }

    int count_;
    std::vector<int> cpu_ids_;
    std::vector<int> cluster_cpus_;
    std::vector<std::thread> workers_;
    std::atomic<bool> stop_;
    alignas(64) std::atomic<uint64_t> epoch_;
    alignas(64) std::atomic<uint64_t> repin_epoch_{0};
    alignas(64) std::atomic<int> done_count_;
    alignas(64) std::atomic<int> sleeping_{0};
    alignas(64) std::atomic<int> next_idx_{0};
    std::atomic<int> spin_limit_{800000};
    std::mutex wake_mu_;
    std::condition_variable wake_cv_;

    void (*fn_ptr_)(void*, int, int) = nullptr;
    void* fn_ctx_ = nullptr;
    int end_ = 0;
    int chunk_ = 1;
    int min_chunk_ = 1;
    bool guided_ = false;
    int n_active_ = 1;
};

struct SchedulerTelemetry {
    double cpu_ms_ewma = 0.0;
    double gpu_ms_ewma = 0.0;
    double gpu_ratio = 0.0;
    bool gpu_active = false;
    int cpu_threads = 4;
    std::string gpu_device = "None";
};

// Closed-Loop Thermal & DVFS Governor: polls thermal zones & big-core freq at most once every 2s
// to dynamically trade burst spin-wait vs cooldown yield, sustaining peak decode without throttling.
class ThermalGovernor {
public:
    int recommended_spin_iters() {
        sample_if_due();
        return last_spin_;
    }

    double last_temp_c() {
        sample_if_due();
        return last_temp_c_;
    }

    int last_freq_mhz() {
        sample_if_due();
        return last_freq_mhz_;
    }

private:
    void sample_if_due() {
        const auto now = std::chrono::steady_clock::now();
        if (has_sampled_ &&
            std::chrono::duration_cast<std::chrono::milliseconds>(now - last_sample_).count() < 2000) {
            return;
        }
        has_sampled_ = true;
        last_sample_ = now;
#if defined(__ANDROID__) || defined(__linux__)
        double max_c = -1.0;
        for (int z = 0; z < 24; ++z) {
            std::ifstream tf("/sys/class/thermal/thermal_zone" + std::to_string(z) + "/temp");
            long long raw = 0;
            if (tf && (tf >> raw)) {
                const double c = (raw > 1000) ? (static_cast<double>(raw) / 1000.0) : static_cast<double>(raw);
                if (c > 10.0 && c < 120.0 && c > max_c) max_c = c;
            }
        }
        if (max_c > 0.0) last_temp_c_ = max_c;

        if (cpu7_cmax_khz_ < 0) {
            std::ifstream cf("/sys/devices/system/cpu/cpu7/cpufreq/cpuinfo_max_freq");
            long long cmax = 0;
            if (cf && (cf >> cmax) && cmax > 0) cpu7_cmax_khz_ = cmax;
            else cpu7_cmax_khz_ = 0;
        }

        std::ifstream ff("/sys/devices/system/cpu/cpu7/cpufreq/scaling_cur_freq");
        long long khz = 0;
        if (ff && (ff >> khz) && khz > 0) {
            last_freq_mhz_ = static_cast<int>(khz / 1000);
        }

        std::ifstream mf("/sys/devices/system/cpu/cpu7/cpufreq/scaling_max_freq");
        long long smax_khz = 0;
        if (!(mf && (mf >> smax_khz) && smax_khz > 0)) smax_khz = 0;

        const bool clock_throttled =
            (cpu7_cmax_khz_ > 0 && smax_khz > 0 && smax_khz * 100 < cpu7_cmax_khz_ * 85);

        if (last_temp_c_ > 68.0) last_spin_ = 40000;
        else if (last_temp_c_ >= 56.0 || clock_throttled) last_spin_ = 150000;
        else if (last_temp_c_ >= 50.0) last_spin_ = 400000;
        else last_spin_ = 800000;
#else
        last_temp_c_ = 40.0;
        last_freq_mhz_ = -1;
        last_spin_ = 800000;
#endif
    }

    bool has_sampled_ = false;
    std::chrono::steady_clock::time_point last_sample_{};
    double last_temp_c_ = 40.0;
    int last_freq_mhz_ = -1;
    long long cpu7_cmax_khz_ = -1;
    int last_spin_ = 800000;
};
}
