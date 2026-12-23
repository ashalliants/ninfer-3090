#pragma once

// The RAM the context store may hold while the Engine serves, as one limit over everything that
// takes it: images copied out and queued for the writer, the one being written, stored images being
// read back, and the buffers kept for the next of either. It is ordinary memory on top of the
// pinned Host tier, and an image is gigabytes: unbounded, a burst of deep sessions had a hosted box
// killed for memory. Every buffer is charged before it is allocated and holds its Charge as long as
// it lives; what does not fit is not copied (a session is then prefilled again if it comes back).

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <utility>
#include <vector>

namespace ninfer::runtime {

inline constexpr std::uint64_t kDefaultStoreMemoryBytes = std::uint64_t{16} << 30U;
// What a charge must leave the machine, on top of the limit.
inline constexpr std::uint64_t kStoreMemoryReserve = std::uint64_t{1} << 30U;

class StoreMemory {
    struct State {
        std::mutex mutex;
        std::uint64_t limit    = 0;
        std::uint64_t held     = 0;
        std::uint64_t arriving = 0; // held, but perhaps not touched yet: still counted as available
        std::function<std::optional<std::uint64_t>()> available;
    };

public:
    // Gives its bytes back when it ends. Declare it before the buffer it stands for.
    class Charge {
    public:
        Charge() = default;
        Charge(Charge&& other) noexcept
            : state_(std::move(other.state_)), bytes_(std::exchange(other.bytes_, 0)),
              arriving_(std::exchange(other.arriving_, false)) {}
        Charge& operator=(Charge&& other) noexcept {
            Charge taken(std::move(other));
            std::swap(state_, taken.state_);
            std::swap(bytes_, taken.bytes_);
            std::swap(arriving_, taken.arriving_);
            return *this;
        }
        ~Charge() {
            if (!state_) { return; }
            std::scoped_lock lock(state_->mutex);
            state_->held -= bytes_;
            if (arriving_) { state_->arriving -= bytes_; }
        }
        [[nodiscard]] std::uint64_t bytes() const noexcept { return bytes_; }
        // The buffer is written: the machine's own figure for available memory shows it now.
        void arrived() noexcept {
            if (!state_ || !arriving_) { return; }
            std::scoped_lock lock(state_->mutex);
            state_->arriving -= bytes_;
            arriving_ = false;
        }

    private:
        friend class StoreMemory;
        Charge(std::shared_ptr<State> state, std::uint64_t bytes) noexcept
            : state_(std::move(state)), bytes_(bytes), arriving_(true) {}
        std::shared_ptr<State> state_;
        std::uint64_t bytes_ = 0;
        bool arriving_       = false;
    };

    // `available`: what the machine can still give (nullopt when unknown). Unset, only the limit
    // applies, as for a model whose RAM was planned at start-up down to its last bytes.
    explicit StoreMemory(std::uint64_t limit, std::function<std::optional<std::uint64_t>()> available = {})
        : state_(std::make_shared<State>()) {
        state_->limit     = limit;
        state_->available = std::move(available);
    }

    // Whether that many bytes could ever be charged.
    [[nodiscard]] bool admits(std::uint64_t bytes) const noexcept { return bytes <= state_->limit; }

    [[nodiscard]] std::optional<Charge> charge(std::uint64_t bytes) {
        std::scoped_lock lock(state_->mutex);
        if (bytes > state_->limit || state_->held > state_->limit - bytes) { return std::nullopt; }
        if (state_->available) {
            const auto available = state_->available();
            if (available && (*available < bytes || *available - bytes < kStoreMemoryReserve + state_->arriving)) {
                return std::nullopt;
            }
        }
        state_->held += bytes;
        state_->arriving += bytes;
        return Charge(state_, bytes);
    }

    [[nodiscard]] std::uint64_t held() const {
        std::scoped_lock lock(state_->mutex);
        return state_->held;
    }

private:
    std::shared_ptr<State> state_; // shared: a buffer may outlive the Engine's store
};

// A buffer with the charge for it.
struct ChargedBytes {
    StoreMemory::Charge charge;
    std::vector<std::uint8_t> bytes;

    [[nodiscard]] std::size_t capacity() const noexcept { return bytes.capacity(); }
};

} // namespace ninfer::runtime
