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

    HistoryRecorder(std::shared_ptr<HistoryStore> store, std::string model, Stats stats, Gpu gpu);
    ~HistoryRecorder(); // stops

    HistoryRecorder(const HistoryRecorder&)            = delete;
    HistoryRecorder& operator=(const HistoryRecorder&) = delete;

    void done(const RequestLogContext& context, const GenerationOutcome& outcome);
    void failed(const RequestLogContext& context, const RequestFailure& failure);
    void rejected(const RequestRejectionLogContext& context);

    // Samples on a thread of its own from here until stop(), which adds the last part interval.
    void start(std::chrono::milliseconds interval = std::chrono::seconds(kHistorySampleSeconds));
    void stop();

private:
    // Adds what changed since the last call, if the model did any work.
    void sample();

    std::shared_ptr<HistoryStore> store_;
    std::string model_;
    Stats stats_;
    Gpu gpu_;
    ninfer::RuntimeStats last_;
    std::optional<double> last_energy_;
    std::chrono::steady_clock::time_point last_time_;
    std::mutex mutex_;
    std::condition_variable changed_;
    bool stopping_ = false;
    std::thread thread_;
};

} // namespace ninfer::serve
