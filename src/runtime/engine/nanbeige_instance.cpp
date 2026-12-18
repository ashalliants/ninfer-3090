// Written for NInfer-3090.
#include "runtime/engine/nanbeige_instance.h"

#include "artifact/reader.h"
#include "models/nanbeige/model.h"

namespace ninfer::runtime {

bool artifact_is_nanbeige(const std::filesystem::path& artifact) noexcept {
    try {
        const artifact::Reader reader(artifact);
        return models::nanbeige::is_nanbeige(reader);
    } catch (...) {
        return false;
    }
}

} // namespace ninfer::runtime
