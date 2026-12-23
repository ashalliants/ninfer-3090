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
        // Takes `bytes` (at most what this one holds) out as a charge of their own.
        [[nodiscard]] Charge split(std::uint64_t bytes) noexcept {
            Charge part;
            part.state_    = state_;
            part.bytes_    = bytes;
            part.arriving_ = arriving_;
            bytes_ -= bytes;
            return part;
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
    // applies.
    explicit StoreMemory(std::uint64_t limit, std::function<std::optional<std::uint64_t>()> available = {})
        : state_(std::make_shared<State>()) {
        state_->limit     = limit;
        state_->available = std::move(available);
    }

    // Whether that many bytes could ever be charged.
    [[nodiscard]] bool admits(std::uint64_t bytes) const noexcept { return bytes <= state_->limit; }

    // `planned`: the start-up RAM plan already keeps this memory for the store, so it is taken
    // whatever the machine shows as available; the limit still applies.
    [[nodiscard]] std::optional<Charge> charge(std::uint64_t bytes, bool planned = false) {
        std::scoped_lock lock(state_->mutex);
        if (bytes > state_->limit || state_->held > state_->limit - bytes) { return std::nullopt; }
        if (state_->available && !planned) {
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

// A buffer with the charge for it. Assigning to one frees what it held, and only then gives the
// charge back: `bytes = {}` on a bare vector empties it and keeps its memory.
struct ChargedBytes {
    StoreMemory::Charge charge;
    std::vector<std::uint8_t> bytes;

    ChargedBytes()                        = default;
    ChargedBytes(ChargedBytes&&) noexcept = default;
    ChargedBytes& operator=(ChargedBytes&& other) noexcept {
        ChargedBytes taken(std::move(other));
        std::swap(charge, taken.charge);
        bytes.swap(taken.bytes);
        return *this;
    }

    [[nodiscard]] std::size_t capacity() const noexcept { return bytes.capacity(); }
};

struct ChargeHolder {
    StoreMemory::Charge charge;
};
// An image with the charge for it. The charge is the first base, so it is given back last: as a
// member it would go before the image is freed, and a read could be let in on top of both.
template <class Image>
struct ChargedImage : ChargeHolder, Image {
    explicit ChargedImage(Image&& image) : Image(std::move(image)) {}
};

// The writer's side of the memory: the buffer of the last image written, kept for the next one, and
// what the image being copied out was approved with. The caller serialises access, and frees what is
// handed back outside its lock (an image is gigabytes).
class ExportMemory {
public:
    // Approves an image of `bytes` into the spare buffer, if that is large enough.
    [[nodiscard]] bool approve_reuse(std::uint64_t bytes) noexcept {
        if (spare_.capacity() == 0 || spare_.capacity() < bytes) { return false; }
        approved_ = std::exchange(spare_, {});
        return true;
    }
    // Approves an image into memory of its own.
    void approve(StoreMemory::Charge charge) noexcept { approved_.charge = std::move(charge); }
    // Takes back an approval that came to nothing.
    [[nodiscard]] ChargedBytes withdraw() noexcept { return std::exchange(approved_, {}); }
    // The buffer to copy the approved image into: empty for a new one.
    [[nodiscard]] std::vector<std::uint8_t> take_buffer() noexcept { return std::exchange(approved_.bytes, {}); }
    // The charge of the copied image, which holds it from here.
    [[nodiscard]] StoreMemory::Charge take_charge() noexcept { return std::exchange(approved_.charge, {}); }
    [[nodiscard]] std::uint64_t approved_bytes() const noexcept { return approved_.charge.bytes(); }

    // Keeps a written image's buffer in place of the spare, which the caller gets for it.
    void keep(std::vector<std::uint8_t>& bytes, StoreMemory::Charge& charge) noexcept {
        spare_.bytes.swap(bytes);
        std::swap(spare_.charge, charge);
    }
    [[nodiscard]] ChargedBytes release_spare() noexcept { return std::exchange(spare_, {}); }
    [[nodiscard]] std::size_t spare_bytes() const noexcept { return spare_.capacity(); }

private:
    ChargedBytes spare_;
    ChargedBytes approved_;
};

} // namespace ninfer::runtime
