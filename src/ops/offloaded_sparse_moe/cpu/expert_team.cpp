// Adapted from Infernix a3edb450 src/ops/offloaded_sparse_moe/cpu/expert_team.{h,cpp} (Apache-2.0).
// Modified for NInfer-3090: jobs carry a GGML record format; the phases are the A8 cast of x, gate/up
// units of 32 intermediates (one A8 group of h each, so h needs no phase of its own) and down items
// of 64 rows; the A16 round and the AVX-VNNI/AVX-512 variants are not carried.
//
// A round runs phases separated by barriers, each handing out work through an atomic counter so
// faster cores take more of it. Every output is a fixed function of its job (canonical A8
// arithmetic), so the bits do not depend on the worker count, the ISA or which worker took which
// item; they equal expert_forward_cpu's.

#include "ninfer/ops/offloaded_sparse_moe.h"
#include "ops/offloaded_sparse_moe/cpu/expert_cpu.h"

#include <atomic>
#include <stdexcept>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#    include <immintrin.h>
#endif

namespace ninfer::ops::offloaded_moe {
namespace {

inline void cpu_relax() {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#endif
}

} // namespace

struct CpuExpertTeam::Impl {
    int workers;
    CpuIsa isa;
    int max_jobs;
    int spin_iterations;
    std::uint32_t* progress = nullptr;
    // Column strides: the team's largest shape (Options::shape).
    int hidden = 0, intermediate = 0, x_groups = 0, h_groups = 0;
    std::vector<std::int8_t> xq; // [job][col][hidden]
    std::vector<float> xd;       // [job][col][x_groups]
    std::vector<std::int8_t> hq; // [job][col][intermediate]
    std::vector<float> hd;       // [job][col][h_groups]
    std::vector<RecordGeometry> geometry; // [job]
    struct JobGroup {
        int first_job  = 0;
        int count      = 0;
        int total_cols = 0;
        bool q8_many   = false;
    };
    std::vector<JobGroup> groups;
    std::span<const CpuExpertJob> jobs;

    alignas(64) std::atomic<std::uint64_t> epoch{0};
    alignas(64) std::atomic<int> sleepers{0};
    alignas(64) std::atomic<int> arrived{0};
    alignas(64) std::atomic<std::uint32_t> barrier_generation{0};
    alignas(64) std::atomic<int> finished{0};
    alignas(64) std::atomic<int> next_quantize{0};
    alignas(64) std::atomic<int> next_unit{0};
    alignas(64) std::atomic<int> next_rows{0};
    alignas(64) std::atomic<bool> stop{false};
    std::vector<std::thread> threads;

    static std::size_t column(int job, int col) { return static_cast<std::size_t>(job) * kMaxColumns + col; }

    void barrier() {
        if (workers == 1) { return; }
        const std::uint32_t generation = barrier_generation.load(std::memory_order_acquire);
        if (arrived.fetch_add(1, std::memory_order_acq_rel) + 1 == workers) {
            arrived.store(0, std::memory_order_relaxed);
            barrier_generation.store(generation + 1, std::memory_order_release);
            return;
        }
        while (barrier_generation.load(std::memory_order_acquire) == generation) { cpu_relax(); }
    }

    void tick() const {
        if (progress != nullptr) { std::atomic_ref<std::uint32_t>(*progress).fetch_add(1, std::memory_order_relaxed); }
    }

    detail::A8Act x_act(int j, int c) const {
        return {xq.data() + column(j, c) * hidden, xd.data() + column(j, c) * x_groups};
    }

    void work() {
        const int n_jobs = static_cast<int>(jobs.size());
        // Phase 0: the A8 cast of every job's columns, in slices of a column's groups (groups cast
        // independently, so slicing changes no bit).
        constexpr int kSlices = 8;
        const int quantize_items = n_jobs * kMaxColumns * kSlices;
        for (int i = next_quantize.fetch_add(1, std::memory_order_relaxed); i < quantize_items;
             i = next_quantize.fetch_add(1, std::memory_order_relaxed)) {
            tick();
            const int slice = i % kSlices, c = (i / kSlices) % kMaxColumns, j = i / (kSlices * kMaxColumns);
            const CpuExpertJob& job = jobs[static_cast<std::size_t>(j)];
            if (c >= job.ncols) { continue; }
            const int slice_groups = geometry[static_cast<std::size_t>(j)].hidden / canon::kA8Values / kSlices;
            const int g0           = slice * slice_groups;
            detail::quantize_bf16(job.x[c] + static_cast<std::size_t>(g0) * canon::kA8Values,
                                  slice_groups * canon::kA8Values,
                                  xq.data() + column(j, c) * hidden + static_cast<std::size_t>(g0) * canon::kA8Values,
                                  xd.data() + column(j, c) * x_groups + g0);
        }
        barrier();
        // Phase A: gate/up units of 32 intermediates with SwiGLU and the A8 cast of their h group.
        // Consecutive jobs of the same Q8_0 expert are grouped so each weight row is read and
        // decoded once across all columns instead of once per 8-column slice.
        const int n_groups   = static_cast<int>(groups.size());
        const int max_units  = intermediate / detail::kUnitRows;
        const int unit_items = n_groups * max_units;
        for (int i = next_unit.fetch_add(1, std::memory_order_relaxed); i < unit_items;
             i = next_unit.fetch_add(1, std::memory_order_relaxed)) {
            tick();
            const int g = i / max_units, u = i % max_units;
            const JobGroup& group   = groups[static_cast<std::size_t>(g)];
            const int j0            = group.first_job;
            const auto& geom        = geometry[static_cast<std::size_t>(j0)];
            if (u >= geom.intermediate / detail::kUnitRows) { continue; }
            if (group.q8_many) {
                detail::A8Act xa[kMaxCpuSplitColumns];
                std::int8_t* hq_ptr[kMaxCpuSplitColumns];
                float* hd_ptr[kMaxCpuSplitColumns];
                int col = 0;
                for (int k = 0; k < group.count; ++k) {
                    const int j = j0 + k;
                    const CpuExpertJob& job = jobs[static_cast<std::size_t>(j)];
                    for (int c = 0; c < job.ncols; ++c, ++col) {
                        xa[col]     = x_act(j, c);
                        hq_ptr[col] = hq.data() + column(j, c) * intermediate;
                        hd_ptr[col] = hd.data() + column(j, c) * h_groups;
                    }
                }
                detail::gate_up_unit_q8_many(geom, jobs[static_cast<std::size_t>(j0)].record, xa, col, u, hq_ptr,
                                             hd_ptr);
            } else {
                const CpuExpertJob& job = jobs[static_cast<std::size_t>(j0)];
                detail::A8Act xa[kMaxColumns];
                std::int8_t* hq_ptr[kMaxColumns];
                float* hd_ptr[kMaxColumns];
                for (int c = 0; c < job.ncols; ++c) {
                    xa[c]     = x_act(j0, c);
                    hq_ptr[c] = hq.data() + column(j0, c) * intermediate;
                    hd_ptr[c] = hd.data() + column(j0, c) * h_groups;
                }
                detail::gate_up_unit(isa, geom, job.record, xa, job.ncols, u, hq_ptr, hd_ptr);
            }
        }
        barrier();
        // Phase B: down items of 64 rows, reading all of A8(h).
        const int max_items = hidden / detail::kDownRowsPerItem;
        const int row_items = n_groups * max_items;
        for (int i = next_rows.fetch_add(1, std::memory_order_relaxed); i < row_items;
             i = next_rows.fetch_add(1, std::memory_order_relaxed)) {
            tick();
            const int g = i / max_items, r0 = (i % max_items) * detail::kDownRowsPerItem;
            const JobGroup& group = groups[static_cast<std::size_t>(g)];
            const int j0          = group.first_job;
            const auto& geom      = geometry[static_cast<std::size_t>(j0)];
            if (r0 >= geom.hidden) { continue; }
            if (group.q8_many) {
                detail::A8Act ha[kMaxCpuSplitColumns];
                std::uint16_t* y_ptr[kMaxCpuSplitColumns];
                int col = 0;
                for (int k = 0; k < group.count; ++k) {
                    const int j = j0 + k;
                    const CpuExpertJob& job = jobs[static_cast<std::size_t>(j)];
                    for (int c = 0; c < job.ncols; ++c, ++col) {
                        ha[col]    = {hq.data() + column(j, c) * intermediate, hd.data() + column(j, c) * h_groups};
                        y_ptr[col] = job.y[c];
                    }
                }
                detail::down_rows_q8_many(geom, jobs[static_cast<std::size_t>(j0)].record, ha, col, r0,
                                          r0 + detail::kDownRowsPerItem, y_ptr);
            } else {
                const CpuExpertJob& job = jobs[static_cast<std::size_t>(j0)];
                detail::A8Act ha[kMaxColumns];
                for (int c = 0; c < job.ncols; ++c) {
                    ha[c] = {hq.data() + column(j0, c) * intermediate, hd.data() + column(j0, c) * h_groups};
                }
                detail::down_rows(isa, geom, job.record, ha, job.ncols, r0, r0 + detail::kDownRowsPerItem, job.y);
            }
        }
    }

    void worker_main() {
        std::uint64_t seen = 0;
        for (;;) {
            std::uint64_t now = epoch.load(std::memory_order_acquire);
            for (int i = 0; now == seen && i < spin_iterations; ++i) {
                cpu_relax();
                now = epoch.load(std::memory_order_acquire);
            }
            while (now == seen) {
                sleepers.fetch_add(1, std::memory_order_acq_rel);
                epoch.wait(seen, std::memory_order_acquire);
                sleepers.fetch_sub(1, std::memory_order_acq_rel);
                now = epoch.load(std::memory_order_acquire);
            }
            seen = now;
            if (stop.load(std::memory_order_acquire)) { return; }
            work();
            finished.fetch_add(1, std::memory_order_acq_rel);
        }
    }
};

CpuExpertTeam::CpuExpertTeam(Options options) : impl_(std::make_unique<Impl>()) {
    Impl& t           = *impl_;
    t.workers         = options.workers;
    t.isa             = options.isa;
    t.max_jobs        = options.max_jobs;
    t.spin_iterations = options.spin_iterations;
    t.progress        = options.progress;
    if (t.workers < 1 || t.workers > 64) { throw std::invalid_argument("CpuExpertTeam: workers must be in [1, 64]"); }
    if (t.max_jobs < 1) { throw std::invalid_argument("CpuExpertTeam: max_jobs must be positive"); }
    if (!cpu_isa_supported(t.isa)) { throw std::invalid_argument("CpuExpertTeam: unsupported CPU ISA"); }
    RecordGeometry largest;
    largest.hidden       = options.shape.hidden;
    largest.intermediate = options.shape.intermediate;
    detail::require_cpu_shape(largest);
    t.hidden       = largest.hidden;
    t.intermediate = largest.intermediate;
    t.x_groups     = t.hidden / canon::kA8Values;
    t.h_groups     = t.intermediate / canon::kA8Values;
    const auto columns = static_cast<std::size_t>(t.max_jobs) * kMaxColumns;
    t.xq.resize(columns * t.hidden);
    t.xd.resize(columns * t.x_groups);
    t.hq.resize(columns * t.intermediate);
    t.hd.resize(columns * t.h_groups);
    t.geometry.resize(static_cast<std::size_t>(t.max_jobs));
    t.threads.reserve(static_cast<std::size_t>(t.workers - 1));
    for (int w = 1; w < t.workers; ++w) {
        t.threads.emplace_back([&t] { t.worker_main(); });
    }
}

CpuExpertTeam::~CpuExpertTeam() {
    Impl& t = *impl_;
    t.stop.store(true, std::memory_order_release);
    t.epoch.fetch_add(1, std::memory_order_release);
    t.epoch.notify_all();
    for (auto& thread : t.threads) { thread.join(); }
}

int CpuExpertTeam::workers() const { return impl_->workers; }
CpuIsa CpuExpertTeam::isa() const { return impl_->isa; }

void CpuExpertTeam::run(std::span<const CpuExpertJob> jobs) {
    Impl& t = *impl_;
    if (jobs.empty()) { return; }
    if (static_cast<int>(jobs.size()) > t.max_jobs) { throw std::invalid_argument("CpuExpertTeam: too many jobs"); }
    for (std::size_t j = 0; j < jobs.size(); ++j) {
        const auto& job = jobs[j];
        detail::require_expert_job("CpuExpertTeam", job.record, job.ncols, job.x, job.y);
        t.geometry[j] = record_geometry(job.format, job.shape);
        if (job.shape.hidden > t.hidden || job.shape.intermediate > t.intermediate) {
            throw std::invalid_argument("CpuExpertTeam: a job's shape exceeds the team's");
        }
        detail::require_cpu_shape(t.geometry[j]);
    }
    t.groups.clear();
    t.groups.reserve(jobs.size());
    for (int j = 0; j < static_cast<int>(jobs.size());) {
        const auto& first  = jobs[static_cast<std::size_t>(j)];
        const auto& geom   = t.geometry[static_cast<std::size_t>(j)];
        const bool is_q8   = t.isa == CpuIsa::kAvx2 && geom.gate_up == QType::GGML_Q8_0 && geom.down == QType::GGML_Q8_0;
        int count          = 1;
        int total_cols     = first.ncols;
        if (is_q8) {
            while (j + count < static_cast<int>(jobs.size())) {
                const auto& next = jobs[static_cast<std::size_t>(j + count)];
                if (next.record != first.record || next.format != first.format ||
                    next.shape.hidden != first.shape.hidden || next.shape.intermediate != first.shape.intermediate ||
                    total_cols + next.ncols > kMaxCpuSplitColumns) {
                    break;
                }
                total_cols += next.ncols;
                ++count;
            }
        }
        t.groups.push_back({j, count, total_cols, is_q8 && count > 1});
        j += count;
    }
    t.jobs = jobs;
    t.finished.store(0, std::memory_order_relaxed);
    t.next_quantize.store(0, std::memory_order_relaxed);
    t.next_unit.store(0, std::memory_order_relaxed);
    t.next_rows.store(0, std::memory_order_relaxed);
    t.epoch.fetch_add(1, std::memory_order_release);
    if (t.sleepers.load(std::memory_order_acquire) > 0) { t.epoch.notify_all(); }
    t.work();
    while (t.finished.load(std::memory_order_acquire) != t.workers - 1) { cpu_relax(); }
    t.jobs = {};
}

} // namespace ninfer::ops::offloaded_moe
