#pragma once

// Feeds one model's finished requests and its running totals to a HistoryStore (--history).

#include "core/nvml.h"
#include "serve/history_store.h"
#include "serve/request_events.h"

#include <chrono>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>

namespace ninfer::serve {

class HistoryRecorder {
public:
    using Stats = std::function<ninfer::RuntimeStats()>;
    using Gpu   = std::function<ninfer::GpuSample()>;

    // `device` tells apart the energy counters of models on different cards.
    HistoryRecorder(std::shared_ptr<HistoryStore> store, std::string model, int device, Stats stats,
                    Gpu gpu);
    ~HistoryRecorder(); // stops

    HistoryRecorder(const HistoryRecorder&)            = delete;
    HistoryRecorder& operator=(const HistoryRecorder&) = delete;

    void done(const RequestLogContext& context, const GenerationOutcome& outcome);
    void failed(const RequestLogContext& context, const RequestFailure& failure);
    void rejected(const RequestRejectionLogContext& context);

    // Adds a sample every `interval` on a thread of its own from here until stop(), which adds the
    // last part interval.
    void start(std::chrono::milliseconds interval = std::chrono::seconds(kHistorySampleSeconds));
    void stop();

private:
    // Adds what changed since the last call, if the model did any work.
    void sample();
    // Takes the card's energy since the last call, if a request ran in that time.
    void meter(const ninfer::RuntimeStats& now, const ninfer::GpuSample& gpu);

    std::shared_ptr<HistoryStore> store_;
    std::string model_;
    int device_;
    Stats stats_;
    Gpu gpu_;
    ninfer::RuntimeStats last_;
    ninfer::RuntimeStats metered_;
    std::optional<double> last_energy_;
    std::optional<double> energy_; // taken, and not in a sample yet
    std::chrono::steady_clock::time_point last_time_;
    std::mutex mutex_;
    std::condition_variable changed_;
    bool stopping_ = false;
    std::thread thread_;
};

} // namespace ninfer::serve
