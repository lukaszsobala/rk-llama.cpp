#include "ggml-rknpu2.h"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"
#include "ggml-quants.h"

#include "rknpu2-quantization.h"
#include "rknpu2-calibration.h"
#include "rknpu2-configuration.h"

#include <rknn_api.h>
#include <rknn_matmul_api.h>

#include <omp.h>

#ifdef __ARM_NEON
#include <arm_neon.h>
#endif

#include <cassert>
#include <cstring>
#include <mutex>
#include <atomic>
#include <condition_variable>
#include <thread>
#include <chrono>
#include <map>
#include <string>
#include <vector>
#include <tuple>
#include <algorithm>
#include <memory>
#include <unordered_map>
#include <random>
#include <limits>
#include <sys/mman.h>
#include <sstream>

#define UNUSED(x) (void)(x)

// Phase timer for graph_compute, enabled with RKNPU_PROFILE=1
struct rknpu_profiler {
    enum phase { SETUP, PREP_A, RUN, COLLECT, N_PHASES };
    bool enabled = false;
    double t[N_PHASES] = {};
    double t_outside = 0, t_inside = 0;
    long n_mm = 0, n_runs = 0, n_graphs = 0, n_graphs_m1 = 0;
    std::chrono::steady_clock::time_point last_end{};
    struct shape_stat { long n = 0; double t_run = 0, t_core_sum = 0, t_core_max = 0; double bytes = 0; };
    std::map<std::tuple<int,int,int>, shape_stat> shapes;
    bool has_last = false;

    rknpu_profiler() { const char * e = std::getenv("RKNPU_PROFILE"); enabled = e && atoi(e) > 0; }
    static double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
    ~rknpu_profiler() {
        if (!enabled || n_graphs == 0) return;
        static const char * names[N_PHASES] = {"setup", "prep_a", "run", "collect"};
        fprintf(stderr, "RKNPU_PROFILE: graphs %ld (M=1: %ld), matmuls %ld, runs %ld\n", n_graphs, n_graphs_m1, n_mm, n_runs);
        fprintf(stderr, "RKNPU_PROFILE: inside %.1f ms, outside (between graphs) %.1f ms\n", t_inside, t_outside);
        for (int i = 0; i < N_PHASES; i++) {
            fprintf(stderr, "RKNPU_PROFILE:   %-8s %10.1f ms  %5.1f%%  %8.1f us/matmul\n", names[i], t[i], 100.0 * t[i] / t_inside, 1000.0 * t[i] / std::max(1L, n_mm));
        }
        fprintf(stderr, "RKNPU_PROFILE: %6s %6s %6s %8s %10s %10s %10s %8s\n", "M", "K", "N", "count", "run us", "core avg", "core max", "GB/s");
        for (auto & kv : shapes) {
            auto & st = kv.second;
            fprintf(stderr, "RKNPU_PROFILE: %6d %6d %6d %8ld %10.1f %10.1f %10.1f %8.2f\n", std::get<0>(kv.first), std::get<1>(kv.first), std::get<2>(kv.first), st.n,
                1000.0 * st.t_run / st.n, 1000.0 * st.t_core_sum / st.n, 1000.0 * st.t_core_max / st.n, st.bytes / (st.t_run * 1e6));
        }
    }
};
static rknpu_profiler g_prof;

// --- IOMMU Domain Manager ---

// Helper function for parsing complex integer lists
static std::vector<int32_t> parse_domain_list(const std::string& str) {
    std::vector<int32_t> result;
    if (str.empty()) return result;
    std::stringstream ss(str);
    std::string token;
    while (std::getline(ss, token, ',')) {
        if (token.empty()) continue;
        auto dash_pos = token.find('-');
        if (dash_pos != std::string::npos) {
            int start = std::strtol(token.substr(0, dash_pos).c_str(), nullptr, 10);
            int end = std::strtol(token.substr(dash_pos + 1).c_str(), nullptr, 10);
            for (int i = start; i <= end; ++i) result.push_back(i);
        } else {
            result.push_back(std::strtol(token.c_str(), nullptr, 10));
        }
    }
    std::sort(result.begin(), result.end());
    result.erase(std::unique(result.begin(), result.end()), result.end());
    return result;
}

struct IOMMUDomainManager {
    std::mutex mutex;

    // Max domain size for assigning
    const size_t max_domain_size = ((size_t) std::numeric_limits<int32_t>::max() - 65536);

    // Storage for domains and their sizes
    std::unordered_map<int32_t, size_t> domain_sizes;
    std::unordered_map<int32_t, rknn_matmul_ctx> allocator_contexts;

    // Allowed domain IDs defined by the user
    std::vector<int32_t> allowed_domains;

    IOMMUDomainManager() {
        // Read restricted domains from ENV variable
        const char* env_domains = std::getenv("RKNPU_DOMAINS");
        if (env_domains != nullptr) {
            allowed_domains = parse_domain_list(env_domains);

            if (!allowed_domains.empty()) {
                fprintf(stderr, "\n"
                    "RKNPU WARNING: Custom IOMMU domains detected via RKNPU_DOMAINS.\n"
                    "Due to Rockchip library limitations, concurrent execution of\n"
                    "multiple processes accessing the NPU simultaneously WILL LEAD\n"
                    "to a SYSTEM KERNEL PANIC and WILL FREEZE YOUR OPERATING SYSTEM.\n"
                    "Execute models SEQUENTIALLY if using multiple independent processes.\n");
            }
        }
    }

    // Function for assigning the domain for the tensor of given size
    int32_t assign_domain_memory(size_t size) {
        std::lock_guard<std::mutex> lock(mutex);

        // Allocate strictly within the allowed domains
        if (!allowed_domains.empty()) {
            for (int32_t d : allowed_domains) {
                if (domain_sizes[d] + size <= max_domain_size) {
                    domain_sizes[d] += size;
                    ensure_allocator_context(d);
                    return d;
                }
            }

            fprintf(stderr, "RKNPU ERROR: Out of memory in allowed IOMMU domains!\n");
            assert(false);
            return -1;
        // Allocate dynamically
        } else {
            for (int32_t i = 0; i <= 15; ++i) {
                if (domain_sizes[i] + size <= max_domain_size) {
                    domain_sizes[i] += size;
                    ensure_allocator_context(i);
                    return i;
                }
            }
            fprintf(stderr, "RKNPU ERROR: Out of memory in all IOMMU domains!\n");
            assert(false);
            return -1;
        }
    }

    // Function for releasing the given size of the domain memory
    void release_domain_memory(int32_t domain_id, size_t size) {
        std::lock_guard<std::mutex> lock(mutex);
        auto it = domain_sizes.find(domain_id);
        if (it != domain_sizes.end()) {
            if (it->second >= size) {
                it->second -= size;
            } else {
                it->second = 0;
            }
        }
    }

    // Function for getting a new dummy context in the required domain
    rknn_matmul_ctx get_allocator_context(int32_t domain_id) {
        std::lock_guard<std::mutex> lock(mutex);
        ensure_allocator_context(domain_id);
        return allocator_contexts[domain_id];
    }

private:
    // Function for ensuring a dummy context existence in the required domain
    void ensure_allocator_context(int32_t domain_id) {
        if (allocator_contexts.find(domain_id) == allocator_contexts.end()) {
            rknn_matmul_info info;
            memset(&info, 0, sizeof(info));
            info.M = 32; info.K = 32; info.N = 32;
            info.type = RKNN_FLOAT16_MM_FLOAT16_TO_FLOAT32;
            info.iommu_domain_id = domain_id;

            rknn_matmul_io_attr io_attr;
            rknn_matmul_ctx ctx = 0;
            rknn_matmul_create(&ctx, &info, &io_attr);
            allocator_contexts[domain_id] = ctx;
        }
    }
};
static IOMMUDomainManager g_domain_manager;

// Macro for RKNN API calls
#define RKNN_CHECK(stmt, msg)                                           \
    do {                                                                \
        int ret = (stmt);                                               \
        if (ret < 0) {                                                  \
            fprintf(stderr,"RKNN error %d at %s:%d: %s\n", ret,         \
                __FILE__, __LINE__, msg);                               \
            assert(false);                                              \
        }                                                               \
    } while (0)

// --- Hashers ---

// Function for hash combinations
template <class T>
inline void hash_combine(std::size_t& seed, const T& v) {
    std::hash<T> hasher;
    seed ^= hasher(v) + 0x9e3779b9 + (seed << 6) + (seed >> 2);
}

// Hasher for std::pair
struct PairHasher {
    template <class T1, class T2>
    std::size_t operator()(const std::pair<T1, T2>& p) const {
        std::size_t seed = 0;
        hash_combine(seed, p.first);
        hash_combine(seed, p.second);
        return seed;
    }
};

// Hasher for std::tuple
struct TupleHasher {
    template <typename... Ts>
    std::size_t operator()(const std::tuple<Ts...>& t) const {
        std::size_t seed = 0;
        std::apply([&](const auto&... args) {
            (hash_combine(seed, args), ...);
        }, t);
        return seed;
    }
};

// --- Segmenters ---

// Matrix segment information for N dimension
struct MatrixSegmentN {
    int offset_n;
    int size_n;
    int core_id;
};

// Matrix segment information for K dimension
struct MatrixSegmentK {
    int offset_k;
    int size_k;
};

// Split B-matrix into N-segments for cores
static std::vector<MatrixSegmentN> compute_n_segments(int N, const std::vector<int>& active_cores, int alignment) {
    std::vector<MatrixSegmentN> segments;
    int num_cores = active_cores.size();

    if (num_cores == 0) return segments;

    int base_segment_size = (N / num_cores / alignment) * alignment;
    int remaining = N - (base_segment_size * num_cores);

    int offset = 0;
    for (int i = 0; i < num_cores; i++) {
        MatrixSegmentN seg;
        seg.offset_n = offset;
        seg.size_n = base_segment_size;
        seg.core_id = active_cores[i];

        if (i < remaining / alignment) {
            seg.size_n += alignment;
        }

        offset += seg.size_n;
        segments.push_back(seg);
    }
    return segments;
}

// Split B-matrix into K-segments for hardware limit
static std::vector<MatrixSegmentK> compute_k_segments(int K_op, int k_limit, int alignment) {
    std::vector<MatrixSegmentK> segments;

    if (k_limit <= 0 || K_op <= k_limit) {
        segments.push_back({0, K_op});
        return segments;
    }

    // Equal segments: a short tail segment costs almost as much as a full one
    int k_limit_aligned = (k_limit / alignment) * alignment;
    int n_segs = (K_op + k_limit_aligned - 1) / k_limit_aligned;
    int seg_size = ((K_op + n_segs - 1) / n_segs + alignment - 1) / alignment * alignment;
    int offset = 0;
    while (offset < K_op) {
        int size = std::min(seg_size, K_op - offset);
        segments.push_back({offset, size});
        offset += size;
    }
    return segments;
}

// --- Structs ---

// low-Rank Approximation factors
struct LowRankSegmentFactors {
    std::vector<float> v; // K-dimension factors
    std::vector<float> u; // N-dimension factors
};

// RKNN buffer context
struct ggml_backend_rknpu_buffer_context {
    void* virtual_base;
    size_t total_size;
    std::string name;

    // RKNN buffers allocations for each tensor
    struct TensorAllocation {
        rknn_tensor_mem* mem = nullptr;
        size_t size = 0;
        int32_t iommu_domain_id = 0;
    };
    std::unordered_map<size_t, TensorAllocation> tensor_allocs;

    // Per-block scaling factors for quantized weights
    std::unordered_map<const struct ggml_tensor *, std::vector<float>> quantized_tensor_scales;

    // Per-tensor random sign vector for Hadamard Transform
    std::unordered_map<const struct ggml_tensor *, std::vector<float>> hadamard_s_vectors;

    // Per-tensor low-Rank Approximation factors
    std::unordered_map<const struct ggml_tensor *, std::vector<LowRankSegmentFactors>> lowrank_segment_factors;

    std::mutex mutex;

    // Function for the allocation of a RKNN buffer for the individual tensor
    TensorAllocation get_tensor_allocation(size_t tensor_offset, size_t size) {
        std::lock_guard<std::mutex> lock(mutex);

        // Trying to find an existing buffer
        auto it = tensor_allocs.find(tensor_offset);
        if (it != tensor_allocs.end()) {
            if (it->second.size < size) {
                rknn_matmul_ctx old_ctx = g_domain_manager.get_allocator_context(it->second.iommu_domain_id);
                rknn_destroy_mem(old_ctx, it->second.mem);
                g_domain_manager.release_domain_memory(it->second.iommu_domain_id, it->second.size);

                it->second.iommu_domain_id = g_domain_manager.assign_domain_memory(size);
                rknn_matmul_ctx new_ctx = g_domain_manager.get_allocator_context(it->second.iommu_domain_id);
                it->second.mem = rknn_create_mem(new_ctx, size);
                it->second.size = size;
            }
            return it->second;
        }

        // Acquiring a domain for allocation
        int32_t domain_id = g_domain_manager.assign_domain_memory(size);
        rknn_matmul_ctx alloc_ctx = g_domain_manager.get_allocator_context(domain_id);

        // Allocating a new buffer for the tensor
        TensorAllocation alloc;
        alloc.mem = rknn_create_mem(alloc_ctx, size);
        alloc.size = size;
        alloc.iommu_domain_id = domain_id;

        GGML_ASSERT(alloc.mem != nullptr && "Failed to allocate tensor memory via RKNN API");
        tensor_allocs[tensor_offset] = alloc;

        return alloc;
    }
};


// RKNN matmul operation context
struct rknpu_matmul_context {
    rknn_matmul_info info;
    rknn_matmul_io_attr io_attr;
    rknn_matmul_ctx ctx = 0;

    bool b_bound = false;
    std::shared_ptr<rknn_tensor_mem> mem_B;

    // Currently bound A and C buffers, to skip redundant rknn_matmul_set_io_mem calls
    std::shared_ptr<rknn_tensor_mem> bound_A;
    std::shared_ptr<rknn_tensor_mem> bound_C;

    rknpu_matmul_context(int M, int K, int N, rknn_matmul_type type, int32_t domain_id) {
        memset(&info, 0, sizeof(info));
        info.M = M;
        info.K = K;
        info.N = N;
        info.type = type;
        info.B_layout = RKNN_MM_LAYOUT_NATIVE;
        info.AC_layout = RKNN_MM_LAYOUT_NORM;
        info.iommu_domain_id = domain_id;

        int ret = rknn_matmul_create(&ctx, &info, &io_attr);
        if (ret < 0) ctx = 0;
    }

    ~rknpu_matmul_context() {
        mem_B.reset();

        if (ctx != 0) {
            rknn_matmul_destroy(ctx);
        }
    }
};

// Runs one rknn_matmul_run per NPU core at the same time, on persistent threads outside the OpenMP pool.
// Only the threads that get a job wake up, and the OpenMP pool of the CPU backend stays untouched.
// Workers sleep while they wait: a spinning worker takes a CPU away from the busy-waiting CPU backend threads.
// The calling thread spins while the other jobs finish, because no other work can use its CPU then.
struct rknpu_run_pool {
    struct slot {
        std::mutex mu;
        std::condition_variable cv;
        std::atomic<bool> has_job{false};
        std::atomic<bool> stop{false};
        rknn_matmul_ctx job = 0;
        double * time_ms = nullptr;
        std::thread thread;
    };

    std::vector<std::unique_ptr<slot>> slots;
    std::atomic<int> n_pending{0};
    std::mutex done_mu;
    std::condition_variable done_cv;
    static constexpr int64_t spin_us = 200;

    static void cpu_relax() {
#if defined(__aarch64__)
        __asm__ __volatile__("yield");
#endif
    }

    // Spin until pred() is true or spin_us has passed; return pred()
    template <typename P>
    bool spin_wait(const P & pred) const {
        if (pred()) return true;
        const auto t_end = std::chrono::steady_clock::now() + std::chrono::microseconds(spin_us);
        for (int i = 1; ; i++) {
            if (pred()) return true;
            if ((i & 63) == 0 && std::chrono::steady_clock::now() > t_end) return pred();
            cpu_relax();
        }
    }

    static void run_one(rknn_matmul_ctx ctx, double * time_ms) {
        const double t0 = time_ms ? rknpu_profiler::now_ms() : 0;
        int ret = rknn_matmul_run(ctx);
        if (ret != RKNN_SUCC) {
            fprintf(stderr, "RKNN error %d in rknn_matmul_run\n", ret);
        }
        if (time_ms) *time_ms = rknpu_profiler::now_ms() - t0;
    }

    void worker(slot * sl) {
        auto ready = [sl] { return sl->has_job.load(std::memory_order_acquire) || sl->stop.load(std::memory_order_acquire); };
        while (true) {
            {
                std::unique_lock<std::mutex> lock(sl->mu);
                sl->cv.wait(lock, ready);
            }
            if (sl->stop.load(std::memory_order_acquire)) return;
            sl->has_job.store(false, std::memory_order_relaxed);
            run_one(sl->job, sl->time_ms);
            if (n_pending.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                std::lock_guard<std::mutex> lock(done_mu);
                done_cv.notify_one();
            }
        }
    }

    // ctxs[0] runs on the calling thread, the others on the workers
    void run(const std::vector<rknn_matmul_ctx> & ctxs, double * times_ms) {
        const int n = (int)ctxs.size();
        while ((int)slots.size() < n - 1) {
            slots.push_back(std::make_unique<slot>());
            slot * sl = slots.back().get();
            sl->thread = std::thread([this, sl] { worker(sl); });
        }
        n_pending.store(n - 1, std::memory_order_release);
        for (int i = 1; i < n; i++) {
            slot * sl = slots[i - 1].get();
            sl->job = ctxs[i];
            sl->time_ms = times_ms ? &times_ms[i] : nullptr;
            {
                std::lock_guard<std::mutex> lock(sl->mu);
                sl->has_job.store(true, std::memory_order_release);
            }
            sl->cv.notify_one();
        }
        if (n > 0) run_one(ctxs[0], times_ms ? &times_ms[0] : nullptr);
        auto done = [this] { return n_pending.load(std::memory_order_acquire) == 0; };
        if (!spin_wait(done)) {
            std::unique_lock<std::mutex> lock(done_mu);
            done_cv.wait(lock, done);
        }
    }

    ~rknpu_run_pool() {
        for (auto & sl : slots) {
            {
                std::lock_guard<std::mutex> lock(sl->mu);
                sl->stop.store(true, std::memory_order_release);
            }
            sl->cv.notify_one();
            sl->thread.join();
        }
    }
};

// Backend main context
struct ggml_backend_rknpu_context {
    std::string name;
    std::mutex mutex;

    rknpu_run_pool run_pool;

    // A and C buffers must be freed before the contexts that created them
    ~ggml_backend_rknpu_context() {
        for (auto & kv : matmul_ctx_cache) {
            kv.second->bound_A.reset();
            kv.second->bound_C.reset();
        }
        a_buffer_cache.clear();
        c_buffer_cache.clear();
    }

    // RKNN matmul contexts cache (tensor_fd, offset, M, K, N, core_id, type, domain_id)
    std::unordered_map<std::tuple<uintptr_t, size_t, int, int, int, int, int, int>, std::shared_ptr<rknpu_matmul_context>, TupleHasher> matmul_ctx_cache;

    // A-matrices cache (M, K, n_offset, npu_type_a, domain_id)
    std::unordered_map<std::tuple<int, int, int, int, int>, std::shared_ptr<rknn_tensor_mem>, TupleHasher> a_buffer_cache;

    // C-matrices cache (M, N, core_id, npu_type_c, domain_id)
    std::unordered_map<std::tuple<int, int, int, int, int>, std::shared_ptr<rknn_tensor_mem>, TupleHasher> c_buffer_cache;

    std::shared_ptr<rknpu_matmul_context> get_matmul_ctx(uintptr_t tensor_id, size_t offset, int M, int K, int N, int core_id, rknn_matmul_type type, int32_t domain_id) {
        std::lock_guard<std::mutex> lock(mutex);

        auto key = std::make_tuple(tensor_id, offset, M, K, N, core_id, (int)type, (int)domain_id);
        auto it = matmul_ctx_cache.find(key);
        if (it != matmul_ctx_cache.end()) {
            return it->second;
        }

        auto ctx = std::make_shared<rknpu_matmul_context>(M, K, N, type, domain_id);
        if (ctx->ctx == 0) {
            return nullptr;
        }

        rknn_core_mask core_mask;
        switch(core_id) {
            case 0: core_mask = RKNN_NPU_CORE_0; break;
            case 1: core_mask = RKNN_NPU_CORE_1; break;
            case 2: core_mask = RKNN_NPU_CORE_2; break;
            default: core_mask = RKNN_NPU_CORE_AUTO; break;
        }

        int ret = rknn_matmul_set_core_mask(ctx->ctx, core_mask);
        if (ret != RKNN_SUCC) {
            // Handle error
        }

        matmul_ctx_cache[key] = ctx;
        return ctx;
    }
};


//
// Backend
//

static const char * ggml_backend_rknpu_name(ggml_backend_t backend) {
    UNUSED(backend);
    return "RKNPU";
}

static void ggml_backend_rknpu_free(ggml_backend_t backend) {
    ggml_backend_rknpu_context * ctx = (ggml_backend_rknpu_context *)backend->context;
    delete ctx;
    delete backend;
}

static float row_amax(const float * x, int n) {
    float amax = 0.0f;
    int k = 0;
#ifdef __ARM_NEON
    float32x4_t vmax = vdupq_n_f32(0.0f);
    for (; k + 3 < n; k += 4) {
        vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(x + k)));
    }
    amax = vmaxvq_f32(vmax);
#endif
    for (; k < n; ++k) {
        amax = std::max(amax, std::abs(x[k]));
    }
    return amax;
}

// Function for acquiring a pointer for tensor data
static void* get_tensor_real_ptr(const struct ggml_tensor* tensor) {
    if (!tensor || !tensor->data) return nullptr;

    const auto& config = rknpu2_configuration::Rknpu2ConfigManager::get_instance().get_current_config();
    const auto* pipeline = config.resolve_op_support(tensor);

    if (pipeline) {
        auto* ctx = (ggml_backend_rknpu_buffer_context*)tensor->buffer->context;
        size_t offset = (uintptr_t)tensor->data - (uintptr_t)ctx->virtual_base;

        std::lock_guard<std::mutex> lock(ctx->mutex);
        auto it = ctx->tensor_allocs.find(offset);
        if (it != ctx->tensor_allocs.end()) {
            return it->second.mem->virt_addr;
        }
    }

    return tensor->data;
}

// Function for getting buffer from cache or creating new one
template <typename CacheKeyType>
static std::shared_ptr<rknn_tensor_mem> get_tensor_buffer(
    ggml_backend_rknpu_context* backend_ctx,
    rknn_matmul_ctx matmul_ctx,
    size_t size,
    const CacheKeyType& key,
    std::unordered_map<CacheKeyType, std::shared_ptr<rknn_tensor_mem>, TupleHasher>& cache
) {
    std::lock_guard<std::mutex> lock(backend_ctx->mutex);
    auto it = cache.find(key);
    if (it != cache.end()) {
        if (it->second->size >= size) {
            return it->second;
        }
    }

    rknn_tensor_mem* mem = rknn_create_mem(matmul_ctx, size);
    if (!mem) { return nullptr; }

    auto deleter = [matmul_ctx](rknn_tensor_mem* m) {
        if (m != 0) {
            rknn_destroy_mem(matmul_ctx, m);
        }
    };

    std::shared_ptr<rknn_tensor_mem> mem_shared(mem, deleter);
    cache[key] = mem_shared;
    return mem_shared;
}

// Run fn(m) for all rows; small batches stay on the calling thread
template <typename F>
static void rknpu_parallel_rows(int M, const F & fn) {
    if (M < 8) {
        for (int m = 0; m < M; ++m) fn(m);
        return;
    }
    #pragma omp parallel for
    for (int m = 0; m < M; ++m) fn(m);
}

static enum ggml_status ggml_backend_rknpu_graph_compute(ggml_backend_t backend, struct ggml_cgraph* cgraph) {
    auto* backend_ctx = (ggml_backend_rknpu_context*)backend->context;

    // Getting the current device configuration once
    const auto& config = rknpu2_configuration::Rknpu2ConfigManager::get_instance().get_current_config();

    double prof_t = 0, prof_graph_t0 = 0;
#define PROF_MARK(ph) if (g_prof.enabled) { double _n = rknpu_profiler::now_ms(); g_prof.t[rknpu_profiler::ph] += _n - prof_t; prof_t = _n; }
    if (g_prof.enabled) {
        auto now = std::chrono::steady_clock::now();
        if (g_prof.has_last) g_prof.t_outside += std::chrono::duration<double, std::milli>(now - g_prof.last_end).count();
        prof_graph_t0 = rknpu_profiler::now_ms();
        g_prof.n_graphs++;
        bool m1 = false;
        for (int i = 0; i < cgraph->n_nodes; i++) if (cgraph->nodes[i]->op == GGML_OP_MUL_MAT && cgraph->nodes[i]->src[1]->ne[1] == 1) { m1 = true; break; }
        g_prof.n_graphs_m1 += m1;
    }

    for (int node_i = 0; node_i < cgraph->n_nodes; node_i++) {
        struct ggml_tensor* node = cgraph->nodes[node_i];
        if (node->op != GGML_OP_MUL_MAT) continue;
        if (g_prof.enabled) { prof_t = rknpu_profiler::now_ms(); g_prof.n_mm++; }

        const struct ggml_tensor* src0 = node->src[0]; // Weights      :  (K x N)
        const struct ggml_tensor* src1 = node->src[1]; // Activations  :  (M x K)
        struct ggml_tensor* dst = node;

        const int M = (int)src1->ne[1];
        const int K = (int)src0->ne[0];
        const int N = (int)src0->ne[1];

        // Skipping zero-dimension matmuls
        if (M == 0 || K == 0 || N == 0) {
            continue;
        }

        // Using next power of two for M for efficient caching
        int M_op = M;
        if (M > 1) {
            M_op = rknpu2_calibration::next_power_of_two(M);
        }

        const auto* pipeline = config.resolve_op_support(src0);
        if (!pipeline) continue;

        // Initializing Hadamard Transform Logic
        const bool is_hadamard = (pipeline->use_hadamard);
        const int K_op = is_hadamard ? rknpu2_calibration::next_power_of_two(K) : K;

        // Initializing Low-Rank Approximation logic
        const bool is_lowrank = pipeline->use_lowrank &&
            (pipeline->npu_type_b == rknpu2_configuration::NPU_TYPE_INT8 ||
             pipeline->npu_type_b == rknpu2_configuration::NPU_TYPE_INT4);

        const rknn_matmul_type matmul_type = pipeline->mm_type;
        const int alignment = pipeline->n_align;

        // Computing specific hardware segments
        int k_limit = config.max_k_limit;
        if (pipeline->effective_k > 0) {
            k_limit = (k_limit > 0) ? std::min(k_limit, pipeline->effective_k) : pipeline->effective_k;
        }
        auto all_k_segments = compute_k_segments(K_op, k_limit, pipeline->k_align);
        auto all_n_segments = compute_n_segments(N, config.active_cores, alignment);

        std::vector<MatrixSegmentN> active_n_segments;
        for (const auto& seg : all_n_segments) {
            if (seg.size_n > 0) active_n_segments.push_back(seg);
        }

        if (active_n_segments.empty()) continue;

        // Initializing variables
        const size_t num_active_segments = active_n_segments.size();
        std::vector<std::shared_ptr<rknpu_matmul_context>> matmul_ctxs(num_active_segments);
        std::vector<std::shared_ptr<rknn_tensor_mem>> mem_C_segments(num_active_segments);

        // Acquiring the B-matrix buffer
        ggml_backend_buffer_t src0_buffer = src0->buffer;
        auto* src0_buf_ctx = (ggml_backend_rknpu_buffer_context*)src0_buffer->context;
        size_t tensor_offset_in_virtual = (uintptr_t)src0->data - (uintptr_t)src0_buf_ctx->virtual_base;

        int32_t b_domain_id = 0;
        int tensor_fd = -1;
        void* tensor_virt_addr = nullptr;
        {
            std::lock_guard<std::mutex> lock(src0_buf_ctx->mutex);
            auto it = src0_buf_ctx->tensor_allocs.find(tensor_offset_in_virtual);
            GGML_ASSERT(it != src0_buf_ctx->tensor_allocs.end() && "B-matrix RKNN buffer not found");

            tensor_fd = it->second.mem->fd;
            tensor_virt_addr = it->second.mem->virt_addr;
            b_domain_id = it->second.iommu_domain_id;
        }

        // Cleaning the C-matrix buffer
        float* dst_data = (float*)get_tensor_real_ptr(dst);
        memset(dst_data, 0, (size_t)M * N * sizeof(float));

        // Map values are not copied: unordered_map keeps element addresses stable until erase
        static const std::vector<float> empty_floats;
        static const std::vector<LowRankSegmentFactors> empty_factors;

        // Acquiring the Hadamard vector
        const std::vector<float> * s_vec_p = &empty_floats;
        if (is_hadamard) {
            std::lock_guard<std::mutex> lock(src0_buf_ctx->mutex);
            auto it = src0_buf_ctx->hadamard_s_vectors.find(src0);
            GGML_ASSERT(it != src0_buf_ctx->hadamard_s_vectors.end() && "Hadamard 's' vector not found");
            s_vec_p = &it->second;
        }
        const std::vector<float> & s_vec = *s_vec_p;

        // Acquiring the Low-Rank Approximation factors
        const std::vector<LowRankSegmentFactors> * lowrank_factors_p = &empty_factors;
        if (is_lowrank) {
            std::lock_guard<std::mutex> lock(src0_buf_ctx->mutex);
            auto it = src0_buf_ctx->lowrank_segment_factors.find(src0);
            GGML_ASSERT(it != src0_buf_ctx->lowrank_segment_factors.end() && "Low-Rank Approximation factors not found");
            lowrank_factors_p = &it->second;
        }
        const std::vector<LowRankSegmentFactors> & lowrank_factors = *lowrank_factors_p;

        // Calculating the B-matrix scale
        const std::vector<float> * scales_B_grid_p = &empty_floats;
        if (pipeline->npu_type_b == rknpu2_configuration::NPU_TYPE_INT8 || pipeline->npu_type_b == rknpu2_configuration::NPU_TYPE_INT4) {
            std::lock_guard<std::mutex> lock(src0_buf_ctx->mutex);
            auto it = src0_buf_ctx->quantized_tensor_scales.find(src0);
            GGML_ASSERT(it != src0_buf_ctx->quantized_tensor_scales.end() && "Quantized scales grid not found");
            scales_B_grid_p = &it->second;
        }
        const std::vector<float> & scales_B_grid = *scales_B_grid_p;

        // Calculating tensor packed size
        size_t type_size_packed = 0;
        if (pipeline->npu_type_b == rknpu2_configuration::NPU_TYPE_FP16) type_size_packed = 2;
        else if (pipeline->npu_type_b == rknpu2_configuration::NPU_TYPE_INT8) type_size_packed = 1;

        // Computing K dimensions segments
        size_t current_offset_in_tensor = 0;
        for (size_t k_idx = 0; k_idx < all_k_segments.size(); ++k_idx) {
            const auto& k_seg = all_k_segments[k_idx];
            const int K_seg_op = k_seg.size_k;

            // ===========================================
            // ========== 1. Preparing Contexts ==========
            // ===========================================
            for (const auto& n_seg : all_n_segments) {
                for (size_t idx = 0; idx < num_active_segments; ++idx) {
                    if (active_n_segments[idx].offset_n == n_seg.offset_n) {
                        size_t offset_in_dma = current_offset_in_tensor;

                        // Getting matmul context from cache
                        matmul_ctxs[idx] = backend_ctx->get_matmul_ctx(
                            (uintptr_t)tensor_virt_addr, offset_in_dma, M_op, K_seg_op, n_seg.size_n,
                            n_seg.core_id, matmul_type, b_domain_id
                        );
                        if (!matmul_ctxs[idx] || matmul_ctxs[idx]->ctx == 0) return GGML_STATUS_FAILED;

                        auto& matmul_ctx = matmul_ctxs[idx];

                        // Assigning B-matrix only once to reduce computation overhead
                        if (!matmul_ctx->b_bound) {
                            size_t segment_size_bytes = matmul_ctx->io_attr.B.size;

                            rknn_tensor_mem* mem = rknn_create_mem_from_fd(
                                matmul_ctx->ctx,
                                tensor_fd,
                                tensor_virt_addr,
                                segment_size_bytes,
                                offset_in_dma
                            );
                            if (!mem) return GGML_STATUS_FAILED;

                            auto deleter = [ctx = matmul_ctx->ctx](rknn_tensor_mem* m) { if (m) rknn_destroy_mem(ctx, m); };
                            matmul_ctx->mem_B = std::shared_ptr<rknn_tensor_mem>(mem, deleter);

                            RKNN_CHECK(rknn_matmul_set_io_mem(matmul_ctx->ctx, matmul_ctx->mem_B.get(), &matmul_ctx->io_attr.B), "set_io_mem B segment");

                            matmul_ctx->b_bound = true;
                        }
                        break;
                    }
                }

                if (n_seg.size_n > 0) {
                    current_offset_in_tensor += type_size_packed > 0 ? (size_t)n_seg.size_n * K_seg_op * type_size_packed : (size_t)n_seg.size_n * K_seg_op / 2;
                }
            }

            PROF_MARK(SETUP);
            // ===========================================
            // ========== 2. Preparing A-matrix ==========
            // ===========================================
            const size_t num_a_matrices = is_lowrank ? num_active_segments : 1;
            std::vector<std::vector<float>> scales_A_per_segment(num_a_matrices, std::vector<float>(M, 1.0f));
            {
                // Resolving the A-buffers
                std::vector<std::shared_ptr<rknn_tensor_mem>> mem_A_segments(num_a_matrices);
                for (size_t idx = 0; idx < num_a_matrices; ++idx) {
                    auto& matmul_ctx = matmul_ctxs[idx];
                    auto cache_key = std::make_tuple(M_op, K_seg_op, is_lowrank ? active_n_segments[idx].offset_n : 0, (int)pipeline->npu_type_a, b_domain_id);
                    mem_A_segments[idx] = get_tensor_buffer(backend_ctx, matmul_ctx->ctx, matmul_ctx->io_attr.A.size, cache_key, backend_ctx->a_buffer_cache);
                    if (!mem_A_segments[idx]) return GGML_STATUS_FAILED;
                }

                const float* x = (const float*)get_tensor_real_ptr(src1);
                const int row_stride = (int)(src1->nb[1] / sizeof(float));

                auto prep_row = [&](int m) {
                    const float* src_row = x + (size_t)m * row_stride;

                    // Thread-local reusable buffers
                    thread_local static std::vector<float> tl_hadamard_row;
                    thread_local static std::vector<float> tl_signed_row;
                    thread_local static std::vector<float> tl_ready_row;
                    if ((int)tl_hadamard_row.size() < K_op) tl_hadamard_row.resize(K_op);
                    if ((int)tl_signed_row.size() < K)      tl_signed_row.resize(K);
                    if ((int)tl_ready_row.size() < K_seg_op) tl_ready_row.resize(K_seg_op);

                    float* hadamard_row = tl_hadamard_row.data();
                    float* signed_row   = tl_signed_row.data();
                    float* ready_row    = tl_ready_row.data();

                    // Applying Hadamard Transform
                    if (is_hadamard) {
                        for (int k = 0; k < K; ++k) signed_row[k] = src_row[k] * s_vec[k];
                        rknpu2_calibration::hadamard_transform(hadamard_row, signed_row, K, K_op);
                    } else {
                        memcpy(hadamard_row, src_row, K * sizeof(float));
                        if (K_op > K) {
                            memset(hadamard_row + K, 0, (K_op - K) * sizeof(float));
                        }
                    }

                    // Extracting and processing the segment
                    for (size_t idx = 0; idx < num_a_matrices; ++idx) {
                        if (is_lowrank) {
                            const float* v_seg = lowrank_factors[k_idx * num_a_matrices + idx].v.data();
                            const float* h_seg = hadamard_row + k_seg.offset_k;
                            int k = 0;
#ifdef __ARM_NEON
                            for (; k + 3 < K_seg_op; k += 4) {
                                vst1q_f32(ready_row + k, vmulq_f32(vld1q_f32(h_seg + k), vld1q_f32(v_seg + k)));
                            }
#endif
                            for (; k < K_seg_op; ++k) {
                                ready_row[k] = h_seg[k] * v_seg[k];
                            }
                        } else {
                            memcpy(ready_row, hadamard_row + k_seg.offset_k, K_seg_op * sizeof(float));
                        }

                        void* dst_base = mem_A_segments[idx]->virt_addr;
                        float& scale_m = scales_A_per_segment[idx][m];

                        // Handling types and quantizations
                        if (pipeline->npu_type_a == rknpu2_configuration::NPU_TYPE_FP16) {
                            uint16_t* dst_ptr = (uint16_t*)dst_base;
                            uint16_t* dst_row = dst_ptr + (size_t)m * K_seg_op;
                            rknpu2_quantization::convert_fp32_to_fp16(ready_row, dst_row, K_seg_op);
                        }
                        else if (pipeline->npu_type_a == rknpu2_configuration::NPU_TYPE_INT8) {
                            float amax_m = row_amax(ready_row, K_seg_op);
                            scale_m = amax_m / 127.0f;

                            int8_t* dst_ptr = (int8_t*)dst_base;
                            int8_t* dst_row = dst_ptr + (size_t)m * K_seg_op;
                            rknpu2_quantization::quantize_fp32_to_int8(ready_row, dst_row, K_seg_op, &scale_m, 1);
                        }
                        else if (pipeline->npu_type_a == rknpu2_configuration::NPU_TYPE_INT4) {
                            float amax_m = 0.0f;
                            for (int k = 0; k < K_seg_op; ++k) amax_m = std::max(amax_m, std::abs(ready_row[k]));
                            scale_m = amax_m / 7.0f;

                            uint8_t* dst_ptr = (uint8_t*)dst_base;
                            uint8_t* dst_row = dst_ptr + (size_t)m * (K_seg_op / 2);
                            rknpu2_quantization::quantize_fp32_to_int4_packed(ready_row, dst_row, K_seg_op, &scale_m, 1);
                        }
                    }
                };
                rknpu_parallel_rows(M, prep_row);

                // Assigning A-matrices to the contexts for the parallel execution
                for (size_t idx = 0; idx < num_active_segments; idx++) {
                    auto& mem_a = mem_A_segments[is_lowrank ? idx : 0];
                    if (matmul_ctxs[idx]->bound_A != mem_a) {
                        RKNN_CHECK(rknn_matmul_set_io_mem(matmul_ctxs[idx]->ctx, mem_a.get(), &matmul_ctxs[idx]->io_attr.A), "set_io_mem A for core");
                        matmul_ctxs[idx]->bound_A = mem_a;
                    }
                }

                PROF_MARK(PREP_A);
                // No rknn_mem_sync here: rknn_matmul_run flushes the bound A buffer and invalidates the bound C buffer itself
            }

            // ===========================================
            // ========== 3. Preparing C-matrix ==========
            // ===========================================
            {
                for (size_t idx = 0; idx < num_active_segments; idx++) {
                    auto& matmul_ctx = matmul_ctxs[idx];
                    auto cache_key = std::make_tuple(M_op, active_n_segments[idx].size_n, active_n_segments[idx].core_id, (int)pipeline->npu_type_c, b_domain_id);

                    // Getting C-buffer from cache
                    mem_C_segments[idx] = get_tensor_buffer(backend_ctx, matmul_ctx->ctx, matmul_ctx->io_attr.C.size, cache_key, backend_ctx->c_buffer_cache);
                    if (!mem_C_segments[idx]) return GGML_STATUS_FAILED;

                    // Assigning C-matrix to current context for the parallel execution
                    if (matmul_ctx->bound_C != mem_C_segments[idx]) {
                        RKNN_CHECK(rknn_matmul_set_io_mem(matmul_ctx->ctx, mem_C_segments[idx].get(), &matmul_ctx->io_attr.C), "set_io_mem C");
                        matmul_ctx->bound_C = mem_C_segments[idx];
                    }
                }
            }

            PROF_MARK(SETUP);
            double core_t[8] = {};
            // ==========================================
            // ========== 4. Running operation ==========
            // ==========================================
            {
                if (g_prof.enabled) g_prof.n_runs += num_active_segments;
                std::vector<rknn_matmul_ctx> run_ctxs(num_active_segments);
                for (size_t idx = 0; idx < num_active_segments; idx++) {
                    run_ctxs[idx] = matmul_ctxs[idx]->ctx;
                }
                backend_ctx->run_pool.run(run_ctxs, g_prof.enabled && num_active_segments <= 8 ? core_t : nullptr);
            }

            if (g_prof.enabled) {
                double dt = rknpu_profiler::now_ms() - prof_t;
                auto & st = g_prof.shapes[std::make_tuple(M_op, K_seg_op, N)];
                st.n++; st.t_run += dt; st.bytes += (double)K_seg_op * N;
                double mx = 0;
                for (size_t i = 0; i < num_active_segments && i < 8; i++) { st.t_core_sum += core_t[i] / num_active_segments; mx = std::max(mx, core_t[i]); }
                st.t_core_max += mx;
            }
            PROF_MARK(RUN);
            // ===========================================
            // ========== 5. Collecting results ==========
            // ===========================================
            {
                const float hadamard_divisor = pipeline->use_hadamard ? (float)K_op : 1.0f;

                auto collect_row = [&](int m) {
                    // Handling types and quantizations
                    switch (pipeline->npu_type_c) {
                        case rknpu2_configuration::NPU_TYPE_FP32: {
                            for (size_t idx = 0; idx < num_active_segments; idx++) {
                                int N_offset = active_n_segments[idx].offset_n;
                                int N_segment = active_n_segments[idx].size_n;
                                const float* wscale = scales_B_grid.empty() ? nullptr : (scales_B_grid.data() + k_idx * N + N_offset);
                                float* src_segment_base = (float*)mem_C_segments[idx]->virt_addr;
                                float* dst_ptr = dst_data + (size_t)m * N + N_offset;
                                float* src_ptr = src_segment_base + (size_t)m * N_segment;

                                const float* u_seg = is_lowrank ? lowrank_factors[k_idx * num_active_segments + idx].u.data() : nullptr;
                                const float* scales_A = is_lowrank ? scales_A_per_segment[idx].data() : scales_A_per_segment[0].data();
                                for(int n=0; n<N_segment; ++n) {
                                    float scale_B = is_lowrank ? u_seg[n] : (wscale ? wscale[n] : 1.0f);
                                    float dequant_scale = (scales_A[m] * scale_B) / hadamard_divisor;
                                    dst_ptr[n] += src_ptr[n] * dequant_scale;
                                }
                            }
                            break;
                        }

                        case rknpu2_configuration::NPU_TYPE_INT32: {
                            for (size_t idx = 0; idx < num_active_segments; idx++) {
                                int N_offset = active_n_segments[idx].offset_n;
                                int N_segment = active_n_segments[idx].size_n;
                                const float* wscale = scales_B_grid.empty() ? nullptr : (scales_B_grid.data() + k_idx * N + N_offset);
                                float* dst_ptr = dst_data + (size_t)m * N + N_offset;
                                int32_t* src_ptr = (int32_t*)mem_C_segments[idx]->virt_addr + (size_t)m * N_segment;

                                const float* u_seg = is_lowrank ? lowrank_factors[k_idx * num_active_segments + idx].u.data() : nullptr;
                                const float* scales_A = is_lowrank ? scales_A_per_segment[idx].data() : scales_A_per_segment[0].data();
                                const float* scales_B = is_lowrank ? u_seg : wscale;
                                int n = 0;
#ifdef __ARM_NEON
                                if (scales_B) {
                                    const float32x4_t sa = vdupq_n_f32(scales_A[m]);
                                    const float32x4_t hd = vdupq_n_f32(hadamard_divisor);
                                    for (; n + 3 < N_segment; n += 4) {
                                        float32x4_t ds = vmulq_f32(sa, vld1q_f32(scales_B + n));
                                        if (hadamard_divisor != 1.0f) ds = vdivq_f32(ds, hd);
                                        float32x4_t c = vcvtq_f32_s32(vld1q_s32(src_ptr + n));
                                        vst1q_f32(dst_ptr + n, vaddq_f32(vld1q_f32(dst_ptr + n), vmulq_f32(c, ds)));
                                    }
                                }
#endif
                                for(; n<N_segment; ++n) {
                                    float scale_B = scales_B ? scales_B[n] : 1.0f;
                                    float dequant_scale = (scales_A[m] * scale_B) / hadamard_divisor;
                                    dst_ptr[n] += (float)src_ptr[n] * dequant_scale;
                                }
                            }
                            break;
                        }

                        case rknpu2_configuration::NPU_TYPE_INT16: {
                            for (size_t idx = 0; idx < num_active_segments; idx++) {
                                int N_offset = active_n_segments[idx].offset_n;
                                int N_segment = active_n_segments[idx].size_n;
                                const float* wscale = scales_B_grid.empty() ? nullptr : (scales_B_grid.data() + k_idx * N + N_offset);
                                float* dst_ptr = dst_data + (size_t)m * N + N_offset;
                                int16_t* src_ptr = (int16_t*)mem_C_segments[idx]->virt_addr + (size_t)m * N_segment;

                                const float* u_seg = is_lowrank ? lowrank_factors[k_idx * num_active_segments + idx].u.data() : nullptr;
                                const float* scales_A = is_lowrank ? scales_A_per_segment[idx].data() : scales_A_per_segment[0].data();
                                for(int n=0; n<N_segment; ++n) {
                                    float scale_B = is_lowrank ? u_seg[n] : (wscale ? wscale[n] : 1.0f);
                                    float dequant_scale = (scales_A[m] * scale_B) / hadamard_divisor;
                                    dst_ptr[n] += (float)src_ptr[n] * dequant_scale;
                                }
                            }
                            break;
                        }

                        default:
                            // This should not be reached if config is correct
                            break;
                    }
                };
                rknpu_parallel_rows(M, collect_row);
            }
            PROF_MARK(COLLECT);
        }
    }

    if (g_prof.enabled) {
        g_prof.t_inside += rknpu_profiler::now_ms() - prof_graph_t0;
        g_prof.last_end = std::chrono::steady_clock::now();
        g_prof.has_last = true;
    }
#undef PROF_MARK
    return GGML_STATUS_SUCCESS;
}


//
// Buffer
//

// Function for calculating a real tensor size for the NPU
static size_t get_tensor_packed_size(const struct ggml_tensor * tensor) {
    const auto& config = rknpu2_configuration::Rknpu2ConfigManager::get_instance().get_current_config();
    const auto* pipeline = config.resolve_op_support(tensor);

    if (pipeline) {
        const int K = (int)tensor->ne[0];
        const int N = (int)tensor->ne[1];

        const int K_op = pipeline->use_hadamard ? rknpu2_calibration::next_power_of_two(K) : K;

        int k_limit = config.max_k_limit;
        if (pipeline->effective_k > 0) {
            k_limit = (k_limit > 0) ? std::min(k_limit, pipeline->effective_k) : pipeline->effective_k;
        }

        auto k_segments = compute_k_segments(K_op, k_limit, pipeline->k_align);
        auto n_segments = compute_n_segments(N, config.active_cores, pipeline->n_align);

        size_t total_size = 0;
        for (const auto& k_seg : k_segments) {
            for (const auto& seg : n_segments) {
                if (seg.size_n > 0) {
                    if (pipeline->npu_type_b == rknpu2_configuration::NPU_TYPE_INT4) {
                        total_size += (size_t)seg.size_n * k_seg.size_k / 2;
                    } else if (pipeline->npu_type_b == rknpu2_configuration::NPU_TYPE_INT8) {
                        total_size += (size_t)seg.size_n * k_seg.size_k;
                    } else if (pipeline->npu_type_b == rknpu2_configuration::NPU_TYPE_FP16) {
                        total_size += (size_t)seg.size_n * k_seg.size_k * 2;
                    }
                }
            }
        }
        return total_size;
    }
    return ggml_nbytes(tensor);
}

static void ggml_backend_rknpu_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    ggml_backend_rknpu_buffer_context * ctx = (ggml_backend_rknpu_buffer_context *)buffer->context;

    // Freeing an every individual RKNN buffer using the allocator context
    for (auto& pair : ctx->tensor_allocs) {
        if (pair.second.mem) {
            rknn_matmul_ctx alloc_ctx = g_domain_manager.get_allocator_context(pair.second.iommu_domain_id);
            rknn_destroy_mem(alloc_ctx, pair.second.mem);
            g_domain_manager.release_domain_memory(pair.second.iommu_domain_id, pair.second.size);
        }
    }

    // Freeing the virtual memory block
    munmap(ctx->virtual_base, ctx->total_size);

    delete ctx;
}

static void * ggml_backend_rknpu_buffer_get_base(ggml_backend_buffer_t buffer) {
    ggml_backend_rknpu_buffer_context * ctx = (ggml_backend_rknpu_buffer_context *)buffer->context;
    return ctx->virtual_base;
}

static enum ggml_status ggml_backend_rknpu_buffer_init_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor) {
    auto * ctx = (ggml_backend_rknpu_buffer_context *)buffer->context;

    const auto& config = rknpu2_configuration::Rknpu2ConfigManager::get_instance().get_current_config();
    const auto* pipeline = config.resolve_op_support(tensor);

    // Initialize tensor only if it is supported by the pipeline
    if (pipeline) {
        size_t offset = (uintptr_t)tensor->data - (uintptr_t)ctx->virtual_base;
        size_t size = get_tensor_packed_size(tensor);
        ctx->get_tensor_allocation(offset, size);
    }

    return GGML_STATUS_SUCCESS;
}

// Function for dequantizing a single row from GGUF format to FP32
static void dequantize_row(
    const struct ggml_tensor * tensor,
    const void * raw_data,
    int n, int K,
    float * row_out)
{
    if (tensor->type == GGML_TYPE_F32) {
        const float* src = (const float*)raw_data;
        memcpy(row_out, src + (size_t)n * K, K * sizeof(float));
    } else if (tensor->type == GGML_TYPE_F16) {
        const ggml_fp16_t* src = (const ggml_fp16_t*)raw_data;
        const ggml_fp16_t* src_row = src + (size_t)n * K;
        for (int k = 0; k < K; ++k) row_out[k] = ggml_fp16_to_fp32(src_row[k]);
    } else if (tensor->type == GGML_TYPE_Q8_0) {
        const block_q8_0* src = (const block_q8_0*)raw_data;
        dequantize_row_q8_0(src + (size_t)n * (K / QK8_0), row_out, K);
    } else if (tensor->type == GGML_TYPE_Q6_K) {
        const block_q6_K* src = (const block_q6_K*)raw_data;
        dequantize_row_q6_K(src + (size_t)n * (K / QK_K), row_out, K);
    } else if (tensor->type == GGML_TYPE_Q4_0) {
        const block_q4_0* src = (const block_q4_0*)raw_data;
        dequantize_row_q4_0(src + (size_t)n * (K / QK4_0), row_out, K);
    } else {
        GGML_ASSERT(false && "Unsupported weight type for NPU pipeline");
    }
}

// Function for extracting a specific tensor segment and converting it to FP32
static void dequantize_tensor_segment(
    std::vector<float>& out_segment,
    const struct ggml_tensor * tensor,
    ggml_backend_rknpu_buffer_context * ctx,
    const void * raw_data,
    int K, int N, int K_op,
    const MatrixSegmentK & k_seg,
    const MatrixSegmentN & n_seg,
    bool use_hadamard)
{
    size_t seg_elements = (size_t)n_seg.size_n * k_seg.size_k;
    out_segment.resize(seg_elements);

    std::vector<float> s_vec;
    if (use_hadamard) {
        std::lock_guard<std::mutex> lock(ctx->mutex);
        s_vec = ctx->hadamard_s_vectors[tensor];
    }

    #pragma omp parallel for
    for (int i = 0; i < n_seg.size_n; ++i) {
        int global_n = n_seg.offset_n + i;

        if (global_n < N) {
            std::vector<float> row_raw(K);
            std::vector<float> row_processed(K_op, 0.0f);

            dequantize_row(tensor, raw_data, global_n, K, row_raw.data());

            if (use_hadamard) {
                std::vector<float> signed_row(K);
                for (int k = 0; k < K; ++k) signed_row[k] = row_raw[k] * s_vec[k];
                rknpu2_calibration::hadamard_transform(row_processed.data(), signed_row.data(), K, K_op);
            } else {
                memcpy(row_processed.data(), row_raw.data(), K * sizeof(float));
            }

            memcpy(&out_segment[i * k_seg.size_k], &row_processed[k_seg.offset_k], k_seg.size_k * sizeof(float));
        } else {
            memset(&out_segment[i * k_seg.size_k], 0, k_seg.size_k * sizeof(float));
        }
    }
}

// Function for quantizing the FP32 segment to the target NPU format
static void quantize_tensor_segment(
    const std::vector<float>& fp32_segment,
    std::vector<uint8_t>& out_quantized,
    const MatrixSegmentK & k_seg,
    const MatrixSegmentN & n_seg,
    const std::vector<float>& scales,
    rknpu2_configuration::Rknpu2NpuType npu_type)
{
    const int K_seg = k_seg.size_k;
    const int N_seg = n_seg.size_n;
    const size_t seg_elements = (size_t)N_seg * K_seg;

    const bool is_per_element = (scales.size() == seg_elements);

    if (npu_type == rknpu2_configuration::NPU_TYPE_FP16) {
        out_quantized.resize(seg_elements * 2);
        rknpu2_quantization::convert_fp32_to_fp16(
            fp32_segment.data(),
            (uint16_t*)out_quantized.data(),
            seg_elements);
    }
    else if (npu_type == rknpu2_configuration::NPU_TYPE_INT8) {
        out_quantized.resize(seg_elements);
        int8_t* dst = (int8_t*)out_quantized.data();

        #pragma omp parallel for
        for (int i = 0; i < N_seg; ++i) {
            const float* src_row = fp32_segment.data() + (size_t)i * K_seg;
            int8_t* dst_row = dst + (size_t)i * K_seg;

            if (is_per_element) {
                rknpu2_quantization::quantize_fp32_to_int8(src_row, dst_row, K_seg, scales.data() + (size_t)i * K_seg, K_seg);
            } else {
                rknpu2_quantization::quantize_fp32_to_int8(src_row, dst_row, K_seg, &scales[i], 1);
            }
        }
    }
    else if (npu_type == rknpu2_configuration::NPU_TYPE_INT4) {
        out_quantized.resize(seg_elements / 2);
        uint8_t* dst = out_quantized.data();

        #pragma omp parallel for
        for (int i = 0; i < N_seg; ++i) {
            const float* src_row = fp32_segment.data() + (size_t)i * K_seg;
            uint8_t* dst_row = dst + (size_t)i * (K_seg / 2);

            if (is_per_element) {
                rknpu2_quantization::quantize_fp32_to_int4_packed(src_row, dst_row, K_seg, scales.data() + (size_t)i * K_seg, K_seg);
            } else {
                rknpu2_quantization::quantize_fp32_to_int4_packed(src_row, dst_row, K_seg, &scales[i], 1);
            }
        }
    }
}

// Function for packing
static void pack_native(
    uint8_t* dst, const uint8_t* src,
    int K_total, int k_offset, int k_segment, int k_align,
    int N_total, int n_offset, int n_segment, int n_align,
    int element_bits)
{
    UNUSED(N_total);

    GGML_ASSERT(k_segment % k_align == 0 && "k_segment must be aligned to k_align");
    GGML_ASSERT(n_segment % n_align == 0 && "n_segment must be aligned to n_align");

    const size_t k_sub_bytes     = (size_t)k_align * element_bits / 8;
    const size_t src_row_bytes  = (size_t)K_total * element_bits / 8;
    const size_t n_blocks       = n_segment / n_align;
    const size_t k_blocks       = k_segment / k_align;
    const size_t kblock_stride  = (size_t)n_align * k_sub_bytes;
    const size_t nblock_stride  = k_blocks * kblock_stride;

    for (size_t ni = 0; ni < n_blocks; ++ni) {
        for (size_t ki = 0; ki < k_blocks; ++ki) {
            uint8_t* dst_tile = dst + ni * nblock_stride + ki * kblock_stride;

            for (int nn = 0; nn < n_align; ++nn) {
                const size_t n_global = (size_t)n_offset + ni * n_align + nn;
                const size_t k_start  = (size_t)k_offset + ki * k_align;

                const uint8_t* src_ptr = src + n_global * src_row_bytes
                                             + k_start * element_bits / 8;
                uint8_t* dst_ptr = dst_tile + nn * k_sub_bytes;

                size_t off = 0;
                for (; off + 16 <= k_sub_bytes; off += 16) {
                    vst1q_u8(dst_ptr + off, vld1q_u8(src_ptr + off));
                }
                for (; off < k_sub_bytes; ++off) {
                    dst_ptr[off] = src_ptr[off];
                }
            }
        }
    }
}

// Function for packing the quantized segment into the native NPU layout and writing to DMA
static size_t pack_tensor_segment(
    const std::vector<uint8_t>& quantized_segment,
    uint8_t * dst_dma_ptr,
    const MatrixSegmentK & k_seg,
    const MatrixSegmentN & n_seg,
    const rknpu2_configuration::Rknpu2HardwarePipeline * pipeline)
{
    int element_bits = 0;
    size_t segment_packed_size = 0;

    if (pipeline->npu_type_b == rknpu2_configuration::NPU_TYPE_FP16) {
        element_bits = 16;
        segment_packed_size = (size_t)n_seg.size_n * k_seg.size_k * 2;
    } else if (pipeline->npu_type_b == rknpu2_configuration::NPU_TYPE_INT8) {
        element_bits = 8;
        segment_packed_size = (size_t)n_seg.size_n * k_seg.size_k;
    } else if (pipeline->npu_type_b == rknpu2_configuration::NPU_TYPE_INT4) {
        element_bits = 4;
        segment_packed_size = (size_t)n_seg.size_n * k_seg.size_k / 2;
    }

    pack_native(dst_dma_ptr, quantized_segment.data(),
                k_seg.size_k, 0, k_seg.size_k, pipeline->k_align,
                n_seg.size_n, 0, n_seg.size_n, pipeline->n_align,
                element_bits);

    return segment_packed_size;
}

static void ggml_backend_rknpu_buffer_set_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    auto * ctx = (ggml_backend_rknpu_buffer_context *) buffer->context;

    const auto& config = rknpu2_configuration::Rknpu2ConfigManager::get_instance().get_current_config();
    const auto* pipeline = config.resolve_op_support(tensor);

    size_t tensor_offset_in_virtual = (uintptr_t)tensor->data - (uintptr_t)ctx->virtual_base;

    if (pipeline) {
        const int K = (int)tensor->ne[0];
        const int N = (int)tensor->ne[1];
        const int K_op = pipeline->use_hadamard ? rknpu2_calibration::next_power_of_two(K) : K;

        // Initializing Low-Rank Approximation logic
        const bool is_lowrank = pipeline->use_lowrank &&
            (pipeline->npu_type_b == rknpu2_configuration::NPU_TYPE_INT8 ||
             pipeline->npu_type_b == rknpu2_configuration::NPU_TYPE_INT4);

        // Initializing Hadamard Transform Logic
        if (pipeline->use_hadamard) {
            std::vector<float> s_vec(K_op, 1.0f);
            std::string t_name = tensor->name;
            std::mt19937 gen(static_cast<uint32_t>(std::hash<std::string>{}(t_name)));
            std::uniform_int_distribution<int> distrib(0, 1);

            for(int k = 0; k < K_op; ++k) {
                s_vec[k] = (distrib(gen) == 0) ? -1.0f : 1.0f;
            }

            std::lock_guard<std::mutex> lock(ctx->mutex);
            ctx->hadamard_s_vectors[tensor] = s_vec;
        }

        // Computing global scale
        int k_limit = config.max_k_limit;
        if (pipeline->effective_k > 0) {
            k_limit = (k_limit > 0) ? std::min(k_limit, pipeline->effective_k) : pipeline->effective_k;
        }

        // Allocating a new buffer for a tensor
        size_t required_size = get_tensor_packed_size(tensor);
        auto alloc = ctx->get_tensor_allocation(tensor_offset_in_virtual, required_size);
        uint8_t* tensor_dma_ptr = (uint8_t*)alloc.mem->virt_addr;

        // Computing specific hardware segments
        auto k_segments = compute_k_segments(K_op, k_limit, pipeline->k_align);
        auto n_segments = compute_n_segments(N, config.active_cores, pipeline->n_align);

        std::vector<float> seg_fp32;
        std::vector<uint8_t> seg_npu;
        uint8_t* current_write_ptr = tensor_dma_ptr + offset;

        // Per-channel weight scales storage
        std::vector<float> per_channel_scales;
        if (!is_lowrank && pipeline->npu_type_b != rknpu2_configuration::NPU_TYPE_FP16) {
            per_channel_scales.resize(k_segments.size() * N, 1.0f);
        }

        std::vector<float> S_ideal;
        std::vector<float> segment_scales;

        // low-Rank Approximation factors storage
        size_t active_n_count = 0;
        for (const auto& seg : n_segments) {
            if (seg.size_n > 0) active_n_count++;
        }

        std::vector<LowRankSegmentFactors> lowrank_factors;
        if (is_lowrank) {
            lowrank_factors.resize(k_segments.size() * active_n_count);
        }

        // Processing individual segments block-by-block
        for (size_t k_idx = 0; k_idx < k_segments.size(); ++k_idx) {
            const auto& k_seg = k_segments[k_idx];

            size_t n_idx = 0;
            for (const auto& n_seg : n_segments) {
                if (n_seg.size_n == 0) continue;

                // Dequantizing the block
                dequantize_tensor_segment(seg_fp32, tensor, ctx, data, K, N, K_op, k_seg, n_seg, pipeline->use_hadamard);

                if (is_lowrank) {
                    const float qmax = (pipeline->npu_type_b == rknpu2_configuration::NPU_TYPE_INT4) ? 7.0f : 127.0f;
                    const int K_seg = k_seg.size_k;
                    const int N_seg = n_seg.size_n;

                    auto& factors = lowrank_factors[k_idx * active_n_count + n_idx];
                    factors.v.resize(K_seg);
                    factors.u.resize(N_seg);

                    // Computing the upper-bounding decomposition of the scale matrix
                    rknpu2_calibration::lowrank_decomposition(seg_fp32.data(), K_seg, N_seg, qmax, factors.u.data(), factors.v.data());

                    // Expanding the factors into per-element scales of the segment
                    segment_scales.resize((size_t)N_seg * K_seg);
                    #pragma omp parallel for
                    for (int i = 0; i < N_seg; ++i) {
                        float* row_scales_seg = segment_scales.data() + (size_t)i * K_seg;
                        const float u_i = factors.u[i];
                        for (int j = 0; j < K_seg; ++j) {
                            row_scales_seg[j] = std::max(factors.v[j] * u_i, 1e-7f);
                        }
                    }
                } else if (pipeline->npu_type_b != rknpu2_configuration::NPU_TYPE_FP16) {
                    // Calculating per-channel scales of the segment
                    const float quant_divisor = (pipeline->npu_type_b == rknpu2_configuration::NPU_TYPE_INT4) ? 7.0f : 127.0f;
                    segment_scales.resize(n_seg.size_n);

                    #pragma omp parallel for
                    for (int i = 0; i < n_seg.size_n; ++i) {
                        const float* row_fp32 = seg_fp32.data() + (size_t)i * k_seg.size_k;
                        float amax = 0.0f;
                        for (int j = 0; j < k_seg.size_k; ++j) {
                            amax = std::max(amax, std::abs(row_fp32[j]));
                        }
                        float sw = (amax == 0.0f) ? 1.0f : amax / quant_divisor;
                        segment_scales[i] = sw;

                        int global_n = n_seg.offset_n + i;
                        per_channel_scales[k_idx * N + global_n] = sw;
                    }
                } else {
                    segment_scales.assign(n_seg.size_n, 1.0f);
                }

                // Quantizing
                quantize_tensor_segment(seg_fp32, seg_npu, k_seg, n_seg, segment_scales, pipeline->npu_type_b);

                // Packing into chip native layout
                size_t bytes_written = pack_tensor_segment(seg_npu, current_write_ptr, k_seg, n_seg, pipeline);

                current_write_ptr += bytes_written;
                n_idx++;
            }
        }

        {
            std::lock_guard<std::mutex> lock(ctx->mutex);
            if (is_lowrank) {
                ctx->lowrank_segment_factors[tensor] = std::move(lowrank_factors);
                ctx->quantized_tensor_scales[tensor] = {};
            } else {
                ctx->quantized_tensor_scales[tensor] = std::move(per_channel_scales);
            }
        }

        rknn_matmul_ctx sync_ctx = g_domain_manager.get_allocator_context(alloc.iommu_domain_id);
        RKNN_CHECK(rknn_mem_sync(sync_ctx, alloc.mem, RKNN_MEMORY_SYNC_TO_DEVICE), "sync B TO_DEVICE");
    } else {
        memcpy((uint8_t*)tensor->data + offset, data, size);
    }
}

static void ggml_backend_rknpu_buffer_get_tensor(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    auto * ctx = (ggml_backend_rknpu_buffer_context*)buffer->context;
    size_t tensor_offset_in_virtual = (uintptr_t)tensor->data - (uintptr_t)ctx->virtual_base;

    std::lock_guard<std::mutex> lock(ctx->mutex);
    auto it = ctx->tensor_allocs.find(tensor_offset_in_virtual);
    if (it != ctx->tensor_allocs.end()) {
        memcpy(data, (uint8_t*)it->second.mem->virt_addr + offset, size);
    } else {
        memcpy(data, (uint8_t*)tensor->data + offset, size);
    }
}

static void ggml_backend_rknpu_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    auto * ctx = (ggml_backend_rknpu_buffer_context *)buffer->context;
    std::lock_guard<std::mutex> lock(ctx->mutex);

    for (auto& pair : ctx->tensor_allocs) {
        memset((uint8_t*)pair.second.mem->virt_addr, value, pair.second.size);
    }
}


//
// Buffer Type
//

static const char * ggml_backend_rknpu_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    UNUSED(buft);
    return "RKNPU";
}

static ggml_backend_buffer_t ggml_backend_rknpu_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    UNUSED(buft);

    // Reserving virtual memory block
    void* virtual_base = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (virtual_base == MAP_FAILED) {
        return NULL;
    }

    // Initializing buffer context
    ggml_backend_rknpu_buffer_context * ctx = new ggml_backend_rknpu_buffer_context();
    ctx->virtual_base = virtual_base;
    ctx->total_size = size;
    ctx->name = "rknpu_virtual_buffer";

    static const ggml_backend_buffer_i rknpu_buffer_interface = {
        /* .free_buffer   = */ ggml_backend_rknpu_buffer_free_buffer,
        /* .get_base      = */ ggml_backend_rknpu_buffer_get_base,
        /* .init_tensor   = */ ggml_backend_rknpu_buffer_init_tensor,
        /* .memset_tensor = */ NULL,
        /* .set_tensor    = */ ggml_backend_rknpu_buffer_set_tensor,
        /* .get_tensor    = */ ggml_backend_rknpu_buffer_get_tensor,
        /* .set_tensor_2d = */ NULL,
        /* .get_tensor_2d = */ NULL,
        /* .cpy_tensor    = */ NULL,
        /* .clear         = */ ggml_backend_rknpu_buffer_clear,
        /* .reset         = */ NULL,
        /* .set_tensor_n  = */ NULL,
        /* .get_tensor_n  = */ NULL,
        /* .cpy_tensor_n  = */ NULL,
    };

    return ggml_backend_buffer_init(buft, rknpu_buffer_interface, ctx, size);
}

static size_t ggml_backend_rknpu_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    UNUSED(buft);
    return 64;
}

static size_t ggml_backend_rknpu_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const struct ggml_tensor * tensor) {
    UNUSED(buft);
    return get_tensor_packed_size(tensor);
}


//
// Device
//

static const char * ggml_backend_rknpu_device_get_name(ggml_backend_dev_t dev) {
    UNUSED(dev);
    return "RKNPU";
}

static const char * ggml_backend_rknpu_device_get_description(ggml_backend_dev_t dev) {
    UNUSED(dev);
    return "Rockchip NPU";
}

static void ggml_backend_rknpu_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    UNUSED(dev);
    *free = 0;
    *total = 0;
}

static enum ggml_backend_dev_type ggml_backend_rknpu_device_get_type(ggml_backend_dev_t dev) {
    UNUSED(dev);
    return GGML_BACKEND_DEVICE_TYPE_ACCEL;
}

static void ggml_backend_rknpu_device_get_props(ggml_backend_dev_t dev, struct ggml_backend_dev_props * props) {
    props->name = ggml_backend_rknpu_device_get_name(dev);
    props->description = ggml_backend_rknpu_device_get_description(dev);
    props->type = ggml_backend_rknpu_device_get_type(dev);
    ggml_backend_rknpu_device_get_memory(dev, &props->memory_free, &props->memory_total);
    props->device_id = NULL;

    props->caps.async = false;
    props->caps.host_buffer = false;
    props->caps.buffer_from_host_ptr = false;
    props->caps.events = false;
}

static bool ggml_backend_rknpu_device_supports_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) {
    UNUSED(dev);

    if (ggml_get_src_scale(op, 0)) {
        return false;
    }

    // Getting the current device configuration
    const auto& config = rknpu2_configuration::Rknpu2ConfigManager::get_instance().get_current_config();

    switch (op->op) {
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
            return true;

        case GGML_OP_MUL_MAT: {
            const struct ggml_tensor * src0 = op->src[0]; // Weights
            const struct ggml_tensor * src1 = op->src[1]; // Activations

            // Searching for available hardware pipeline for this tensor
            const auto* pipeline = config.resolve_op_support(src0);
            if (!pipeline) {
                return false;
            }

            // Rejecting zero-dimension weights
            // An empty activation batch must stay here: a rejection makes the scheduler copy packed weights to the CPU
            if (src0->ne[0] == 0 || src0->ne[1] == 0) {
                return false;
            }

            // Rejecting higher-dimension ops
            if (src0->ne[2] != 1 || src0->ne[3] != 1 ||
                src1->ne[2] != 1 || src1->ne[3] != 1 ||
                op->ne[2]   != 1 || op->ne[3]   != 1) {
                return false;
            }

            // Checking if activation type matches the supported operation
            if (src1->type != GGML_TYPE_F32) {
                return false;
            }

            // The NPU path writes an F32 result
            if (op->type != GGML_TYPE_F32) {
                return false;
            }

            // Rejecting activation precision that the NPU cannot provide
            if (ggml_prec_get_src(op, 1) == GGML_PREC_BF16 || ggml_prec_get_src(op, 1) == GGML_PREC_F32) {
                return false;
            }

            // Checking for K alignment
            if (src0->ne[0] % pipeline->k_align != 0) {
                return false;
            }

            // Checking for N alignment
            if (src0->ne[1] % pipeline->n_align != 0) {
                return false;
            }

            // Checking for exact dimensions
            if (src1->ne[0] != src0->ne[0]) {
                 return false;
            }

            // Checking contiguous memory
            if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1)) {
                return false;
            }

            return true;
        }
        default:
            return false;
    }
}

static ggml_backend_t ggml_backend_rknpu_device_init_backend(ggml_backend_dev_t dev, const char * params) {
    UNUSED(dev);
    UNUSED(params);

    // Fetch device from environment variable, default to RK3588 if not set
    const char* env_device = std::getenv("RKNPU_DEVICE");
    std::string target_device = env_device ? env_device : "RK3588";
    if (!rknpu2_configuration::Rknpu2ConfigManager::get_instance().select_device(target_device)) return NULL;

    ggml_backend_rknpu_context * ctx = new ggml_backend_rknpu_context();

    static const struct ggml_backend_i rknpu_backend_interface = {
        /* .get_name           = */ ggml_backend_rknpu_name,
        /* .free               = */ ggml_backend_rknpu_free,
        /* .set_tensor_async   = */ NULL,
        /* .get_tensor_async   = */ NULL,
        /* .set_tensor_2d_async= */ NULL,
        /* .get_tensor_2d_async= */ NULL,
        /* .cpy_tensor_async   = */ NULL,
        /* .synchronize        = */ NULL,
        /* .graph_plan_create  = */ NULL,
        /* .graph_plan_free    = */ NULL,
        /* .graph_plan_update  = */ NULL,
        /* .graph_plan_compute = */ NULL,
        /* .graph_compute      = */ ggml_backend_rknpu_graph_compute,
        /* .event_record       = */ NULL,
        /* .event_wait         = */ NULL,
        /* .graph_optimize     = */ NULL,
    };

    return new ggml_backend{
        /* .guid    = */ {0},
        /* .iface   = */ rknpu_backend_interface,
        /* .device  = */ dev,
        /* .context = */ ctx,
    };
}


//
// Registry
//

static const char * ggml_backend_rknpu_reg_get_name(ggml_backend_reg_t reg) {
    UNUSED(reg);
    return "RKNPU";
}

static size_t ggml_backend_rknpu_reg_get_device_count(ggml_backend_reg_t reg) {
    UNUSED(reg);
    return 1;
}

static ggml_backend_dev_t ggml_backend_rknpu_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    if (index != 0) {
        return NULL;
    }

    static const struct ggml_backend_buffer_type_i rknpu_buffer_type_interface = {
        /* .get_name         = */ ggml_backend_rknpu_buffer_type_get_name,
        /* .alloc_buffer     = */ ggml_backend_rknpu_buffer_type_alloc_buffer,
        /* .alloc_buffer_n   = */ NULL,
        /* .get_alignment    = */ ggml_backend_rknpu_buffer_type_get_alignment,
        /* .get_max_size     = */ NULL,
        /* .get_alloc_size   = */ ggml_backend_rknpu_buffer_type_get_alloc_size,
        /* .get_alloc_size_n = */ NULL,
        /* .is_host          = */ NULL,
    };

    static struct ggml_backend_buffer_type rknpu_buffer_type = {
        /* .iface   = */ rknpu_buffer_type_interface,
        /* .device  = */ NULL,
        /* .context = */ NULL,
    };

    static const struct ggml_backend_device_i rknpu_device_interface = {
        /* .get_name             = */ ggml_backend_rknpu_device_get_name,
        /* .get_description      = */ ggml_backend_rknpu_device_get_description,
        /* .get_memory           = */ ggml_backend_rknpu_device_get_memory,
        /* .get_type             = */ ggml_backend_rknpu_device_get_type,
        /* .get_props            = */ ggml_backend_rknpu_device_get_props,
        /* .init_backend         = */ ggml_backend_rknpu_device_init_backend,
        /* .get_buffer_type      = */ [](ggml_backend_dev_t dev) { UNUSED(dev); return &rknpu_buffer_type; },
        /* .get_host_buffer_type = */ NULL,
        /* .buffer_from_host_ptr = */ NULL,
        /* .supports_op          = */ ggml_backend_rknpu_device_supports_op,
        /* .supports_buft        = */ [](ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) { UNUSED(dev); return buft == &rknpu_buffer_type; },
        /* .offload_op           = */ NULL,
        /* .event_new            = */ NULL,
        /* .event_free           = */ NULL,
        /* .event_synchronize    = */ NULL,
    };

    static struct ggml_backend_device rknpu_device = {
        /* .iface   = */ rknpu_device_interface,
        /* .reg     = */ reg,
        /* .context = */ NULL,
    };

    if (rknpu_buffer_type.device == NULL) {
        rknpu_buffer_type.device = &rknpu_device;
    }

    return &rknpu_device;
}


//
// Public API
//

GGML_API ggml_backend_reg_t ggml_backend_rknpu2_reg(void) {
    static const struct ggml_backend_reg_i rknpu_reg_interface = {
        /* .get_name         = */ ggml_backend_rknpu_reg_get_name,
        /* .get_device_count = */ ggml_backend_rknpu_reg_get_device_count,
        /* .get_device       = */ ggml_backend_rknpu_reg_get_device,
        /* .get_proc_address = */ NULL,
    };

    static struct ggml_backend_reg rknpu_backend_reg = {
        /* .api_version = */ GGML_BACKEND_API_VERSION,
        /* .iface       = */ rknpu_reg_interface,
        /* .context     = */ NULL,
    };

    return &rknpu_backend_reg;
}

#ifdef GGML_BACKEND_DL
GGML_BACKEND_DL_IMPL(ggml_backend_rknpu2_reg)
#endif