// The KV format table (ninfer/kv_format.h): every format has a unique name that parses back to it.

#include "ninfer/kv_format.h"

#include <cstdio>
#include <set>
#include <string>

namespace {
int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) { std::printf("FAIL: %s\n", what.c_str()); ++failures; }
}
} // namespace

int main() {
    using ninfer::KvCacheStorage;
    std::set<std::string> names;
    for (const ninfer::KvFormat& format : ninfer::kKvFormats) {
        const std::string name = format.name;
        check(names.insert(name).second, name + " names two formats");
        check(ninfer::parse_kv_format(name) == format.storage, name + " does not parse back");
        // 'x' marks a per-layer spec, so a name with one could never be given alone.
        check(!ninfer::is_kv_layer_spec(name), name + " reads as a per-layer spec");
    }
    // The enum is dense, so a value added without a row shows up as a missing name. RotatedLloyd4KeyInt4Value is
    // the last one; move this when adding a format.
    for (int i = 0; i <= static_cast<int>(KvCacheStorage::RotatedLloyd4KeyInt4Value); ++i) {
        check(std::string(ninfer::kv_format_name(static_cast<KvCacheStorage>(i))) != "unknown",
              "KvCacheStorage " + std::to_string(i) + " has no row");
    }
    check(ninfer::kv_format_names("|", true) == "int8|rk8v4|rk4v4", "the formats that mix per layer");
    for (const char* bad : {"", "int4", "INT8", "int8-group64"}) {
        bool threw = false;
        try { (void)ninfer::parse_kv_format(bad); } catch (const std::invalid_argument&) { threw = true; }
        check(threw, std::string("accepted '") + bad + "'");
    }
    if (failures == 0) { std::puts("OK kv format table"); }
    return failures == 0 ? 0 : 1;
}
