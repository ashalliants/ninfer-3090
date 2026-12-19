// check_preparation_control (declared in media_cache.h), in a file of its own so the chat template can be built
// and tested without the media pipeline.

#include "models/qwen3_5/frontend/media_cache.h"

#include <chrono>
#include <string>

namespace ninfer::models::qwen3_5::frontend {

void check_preparation_control(const PreparationControl& control, std::string_view stage) {
    using Clock = std::chrono::steady_clock;
    if (control.cancellation.requested()) {
        throw RequestError(RequestErrorKind::Cancelled,
                           "inference request was cancelled during " + std::string(stage));
    }
    if (control.deadline != Clock::time_point{} && Clock::now() >= control.deadline) {
        throw RequestError(RequestErrorKind::QueueTimeout,
                           "inference request expired during " + std::string(stage));
    }
}

} // namespace ninfer::models::qwen3_5::frontend
