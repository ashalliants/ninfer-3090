#include "core/weight_view.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace ninfer {
namespace {

std::uint64_t add(std::uint64_t a, std::uint64_t b) {
    if (b > std::numeric_limits<std::uint64_t>::max() - a) {
        throw std::overflow_error("weight geometry addition overflows u64");
    }
    return a + b;
}

std::uint64_t mul(std::uint64_t a, std::uint64_t b) {
    if (a && b > std::numeric_limits<std::uint64_t>::max() / a) {
        throw std::overflow_error("weight geometry multiplication overflows u64");
    }
    return a * b;
}

std::uint64_t aligned(std::uint64_t n, std::uint64_t alignment) {
    return add(n, alignment - 1) / alignment * alignment;
}

std::int32_t dimension(std::uint64_t n) {
    if (!n || n > std::numeric_limits<std::int32_t>::max()) {
        throw std::invalid_argument("weight dimension is outside the native i32 domain");
    }
    return static_cast<std::int32_t>(n);
}

std::uint64_t word_bytes(QType format) {
    switch (format) {
    case QType::BF16:
        return 2;
    case QType::FP32:
    case QType::INT32:
        return 4;
    default:
        throw std::invalid_argument("direct weight requires BF16, FP32 or INT32");
    }
}

DType direct_dtype(QType format) {
    switch (format) {
    case QType::BF16:
        return DType::BF16;
    case QType::FP32:
        return DType::FP32;
    case QType::INT32:
        return DType::I32;
    default:
        throw std::invalid_argument("quantized weight cannot be bound as a direct tensor");
    }
}

void validate_region(const WeightRegion& region) {
    if (!region.parent || region.begin >= region.end ||
        region.end > region.parent->geometry.elements) {
        throw std::invalid_argument("weight region exceeds its parent element domain");
    }
}

// Every count here is u64: the unpaged n-gram table alone is 320 M rows x 160 = 51.2 G values.
WeightGeometry ggml_geometry(WeightGeometry out) {
    const auto block = ggml_block(out.format);
    if (!block.values) {
        throw std::invalid_argument("ggml_blocks_v1 requires a GGML block format");
    }
    if (out.shape.empty()) { throw std::invalid_argument("ggml_blocks_v1 requires rank >= 1"); }
    const auto k = out.shape.back();
    if (k % block.values) {
        throw std::invalid_argument("GGML block K must be a multiple of the block value count");
    }
    out.padded_columns     = k;
    out.group_size         = block.values;
    out.code_bytes_per_row = mul(k / block.values, block.bytes);
    out.bytes = out.code_bytes = mul(out.elements / k, out.code_bytes_per_row);
    return out;
}

// [experts, hidden, intermediate]: gate [intermediate, hidden] and up of the same shape in the
// gate/up block format, then down [hidden, intermediate] in the down format, each part on a
// 256-byte boundary and the stride rounded up to 256 bytes.
WeightGeometry ggml_record_geometry(WeightGeometry out) {
    const auto parts = ggml_record_parts(out.format);
    if (!is_ggml_block(parts.gate_up)) {
        throw std::invalid_argument("ggml_expert_record_v1 requires a GGML expert record format");
    }
    if (out.shape.size() != 3) {
        throw std::invalid_argument(
            "ggml_expert_record_v1 requires [experts, hidden, intermediate]");
    }
    const auto gate_up = ggml_block(parts.gate_up);
    const auto down    = ggml_block(parts.down);
    const auto experts = out.shape[0], hidden = out.shape[1], inter = out.shape[2];
    if (hidden % gate_up.values || inter % down.values) {
        throw std::invalid_argument(
            "expert record hidden and intermediate must be whole GGML blocks of their parts");
    }
    const auto gate_bytes  = mul(inter, mul(hidden / gate_up.values, gate_up.bytes));
    const auto down_bytes  = mul(hidden, mul(inter / down.values, down.bytes));
    out.record_up_offset   = aligned(gate_bytes, 256);
    out.record_down_offset = aligned(add(out.record_up_offset, gate_bytes), 256);
    out.record_bytes       = add(out.record_down_offset, down_bytes);
    out.record_stride      = aligned(out.record_bytes, 256);
    out.bytes = out.code_bytes = mul(experts, out.record_stride);
    return out;
}

// [experts, hidden, intermediate] in MXFP4: up codes [intermediate, hidden / 2], up scales
// [intermediate, hidden / 32], down codes [hidden, intermediate / 2], down scales
// [hidden, intermediate / 32], each part on a 256-byte boundary and the stride rounded up to 256.
WeightGeometry mxfp4_record_geometry(WeightGeometry out) {
    if (out.format != QType::MXFP4) {
        throw std::invalid_argument("mxfp4_up_down_record_v1 requires MXFP4");
    }
    if (out.shape.size() != 3) {
        throw std::invalid_argument(
            "mxfp4_up_down_record_v1 requires [experts, hidden, intermediate]");
    }
    const auto experts = out.shape[0], hidden = out.shape[1], inter = out.shape[2];
    if (hidden % kMxfp4GroupSize || inter % kMxfp4GroupSize) {
        throw std::invalid_argument("MXFP4 expert hidden and intermediate must be multiples of 32");
    }
    out.group_size                   = kMxfp4GroupSize;
    const auto up_code_bytes         = mul(inter, hidden / 2);
    const auto up_scale_bytes        = mul(inter, hidden / kMxfp4GroupSize);
    const auto down_code_bytes       = mul(hidden, inter / 2);
    const auto down_scale_bytes      = mul(hidden, inter / kMxfp4GroupSize);
    out.record_up_offset             = 0;
    out.record_up_scale_offset       = aligned(up_code_bytes, 256);
    out.record_down_offset           = aligned(add(out.record_up_scale_offset, up_scale_bytes), 256);
    out.record_down_scale_offset     = aligned(add(out.record_down_offset, down_code_bytes), 256);
    out.record_bytes                 = add(out.record_down_scale_offset, down_scale_bytes);
    out.record_stride                = aligned(out.record_bytes, 256);
    out.bytes = out.code_bytes = mul(experts, out.record_stride);
    return out;
}

} // namespace

std::uint64_t ggml_row_offset(const WeightGeometry& geometry, std::uint64_t row) {
    if (geometry.layout != QuantLayout::GgmlBlocks || !geometry.code_bytes_per_row ||
        row >= geometry.elements / geometry.padded_columns) {
        throw std::invalid_argument("GGML row coordinate exceeds its parent");
    }
    return row * geometry.code_bytes_per_row;
}

GgmlRecordPart ggml_record_part(const WeightGeometry& geometry, std::uint64_t expert,
                                ExpertPart part) {
    if (geometry.layout != QuantLayout::GgmlExpertRecord || geometry.shape.size() != 3 ||
        expert >= geometry.shape[0] || static_cast<unsigned>(part) > 2) {
        throw std::invalid_argument("expert record coordinate exceeds its parent");
    }
    const auto parts   = ggml_record_parts(geometry.format);
    const bool is_down = part == ExpertPart::Down;
    GgmlRecordPart out;
    out.format          = is_down ? parts.down : parts.gate_up;
    out.rows            = is_down ? geometry.shape[1] : geometry.shape[2];
    out.k               = is_down ? geometry.shape[2] : geometry.shape[1];
    const auto block    = ggml_block(out.format);
    out.row_bytes       = out.k / block.values * block.bytes;
    const auto in_record = part == ExpertPart::Gate ? 0
                           : is_down                ? geometry.record_down_offset
                                                    : geometry.record_up_offset;
    out.offset = expert * geometry.record_stride + in_record;
    return out;
}

Mxfp4RecordPart mxfp4_record_part(const WeightGeometry& geometry, std::uint64_t expert,
                                  ExpertPart part) {
    if (geometry.layout != QuantLayout::Mxfp4UpDownRecord || geometry.shape.size() != 3 ||
        expert >= geometry.shape[0] || (part != ExpertPart::Up && part != ExpertPart::Down)) {
        throw std::invalid_argument("MXFP4 expert record coordinate exceeds its parent");
    }
    const bool is_down = part == ExpertPart::Down;
    Mxfp4RecordPart out;
    out.rows             = is_down ? geometry.shape[1] : geometry.shape[2];
    out.k                = is_down ? geometry.shape[2] : geometry.shape[1];
    out.code_row_bytes   = out.k / 2;
    out.scale_row_bytes  = out.k / kMxfp4GroupSize;
    const auto base      = expert * geometry.record_stride;
    out.code_offset      = base + (is_down ? geometry.record_down_offset : geometry.record_up_offset);
    out.scale_offset     = base + (is_down ? geometry.record_down_scale_offset
                                           : geometry.record_up_scale_offset);
    return out;
}

std::uint64_t weight_element_count(std::span<const std::uint64_t> shape) {
    if (shape.size() > 16) { throw std::invalid_argument("weight rank exceeds 16"); }
    std::uint64_t count = 1;
    for (const auto dim : shape) {
        if (!dim) { throw std::invalid_argument("weight dimensions must be positive"); }
        count = mul(count, dim);
    }
    return count;
}

WeightGeometry weight_geometry(QType format, QuantLayout layout,
                               std::span<const std::uint64_t> shape) {
    WeightGeometry out;
    out.format = format;
    out.layout = layout;
    out.shape.assign(shape.begin(), shape.end());
    out.elements = weight_element_count(shape);
    if (layout == QuantLayout::Contiguous) {
        out.bytes = out.code_bytes = mul(out.elements, word_bytes(format));
        if (shape.size() == 2) {
            out.padded_columns     = shape[1];
            out.code_bytes_per_row = mul(shape[1], word_bytes(format));
        }
        return out;
    }
    if (layout == QuantLayout::GgmlBlocks) { return ggml_geometry(std::move(out)); }
    if (layout == QuantLayout::GgmlExpertRecord) { return ggml_record_geometry(std::move(out)); }
    if (layout == QuantLayout::Mxfp4UpDownRecord) { return mxfp4_record_geometry(std::move(out)); }
    if (format == QType::MXFP4) {
        throw std::invalid_argument("MXFP4 is stored only in mxfp4_up_down_record_v1");
    }
    if (shape.size() != 2) { throw std::invalid_argument("quantized weight must be a matrix"); }
    const auto n       = shape[0];
    const auto k       = shape[1];
    out.padded_columns = k;
    if (is_row_split(layout)) {
        std::uint64_t high_per_group = 0;
        switch (format) {
        case QType::Q4_G64_FP16:
            out.group_size = 64;
            break;
        case QType::Q5_G64_FP16:
            out.group_size = 64;
            high_per_group = 8;
            break;
        case QType::Q6_G64_FP16:
            out.group_size = 64;
            high_per_group = 16;
            break;
        case QType::Q8_G32_FP16:
            out.group_size = 32;
            break;
        case QType::T2_G128_FP16:
            out.group_size = 128;
            break;
        default:
            throw std::invalid_argument("RowSplit requires a grouped integer format");
        }
        out.padded_columns      = aligned(k, 128);
        const auto groups       = out.padded_columns / out.group_size;
        out.code_bytes_per_row  = mul(groups, 32);
        out.high_bytes_per_row  = mul(groups, high_per_group);
        out.scale_bytes_per_row = mul(groups, 2);
        out.code_bytes          = mul(n, out.code_bytes_per_row);
        out.high_offset         = aligned(out.code_bytes, 256);
        out.high_bytes          = mul(n, out.high_bytes_per_row);
        out.scale_offset        = add(out.high_offset, aligned(out.high_bytes, 256));
    } else if (layout == QuantLayout::RowScale) {
        if (format != QType::FP8_E4M3FN_ROW_BF16) {
            throw std::invalid_argument("RowScale requires row-scaled FP8");
        }
        out.group_size          = k;
        out.code_bytes_per_row  = k;
        out.scale_bytes_per_row = 2;
        out.code_bytes          = out.elements;
        out.scale_offset        = aligned(out.code_bytes, 256);
    } else if (layout == QuantLayout::BlockScaleK16M128x4) {
        if (format != QType::NVFP4 || n % 128 || k % 64) {
            throw std::invalid_argument("NVFP4 BlockScale requires N%128=0 and K%64=0");
        }
        out.group_size          = 16;
        out.code_bytes_per_row  = k / 2;
        out.scale_bytes_per_row = k / 16;
        out.code_bytes          = out.elements / 2;
        out.scale_offset        = aligned(out.code_bytes, 256);
    } else {
        throw std::invalid_argument("unknown quantized weight layout");
    }
    out.scale_bytes = mul(n, out.scale_bytes_per_row);
    out.bytes       = add(out.scale_offset, out.scale_bytes);
    if (format == QType::NVFP4) {
        out.divisor_offset = out.bytes;
        out.bytes          = add(out.bytes, 4);
    }
    return out;
}

WeightRegion contiguous_weight_region(const WeightView& view) {
    if (view.parts.empty()) { throw std::invalid_argument("weight view has no regions"); }
    WeightRegion merged = view.parts.front();
    validate_region(merged);
    for (std::size_t i = 1; i < view.parts.size(); ++i) {
        const auto& next = view.parts[i];
        validate_region(next);
        if (next.parent != merged.parent || next.begin != merged.end) {
            throw std::invalid_argument("native input requires one contiguous parent region");
        }
        merged.end = next.end;
    }
    if (merged.end - merged.begin != weight_element_count(view.shape)) {
        throw std::invalid_argument("weight view shape differs from its regions");
    }
    return merged;
}

bool is_complete_weight(const WeightView& view) {
    if (view.parts.empty()) { return false; }
    const auto* parent = view.parts.front().parent;
    if (!parent || view.shape != parent->geometry.shape) { return false; }
    std::uint64_t end = 0;
    for (const auto& part : view.parts) {
        if (part.parent != parent || part.begin != end || part.end <= part.begin) { return false; }
        end = part.end;
    }
    return end == parent->geometry.elements;
}

std::uint64_t weight_scale_offset(const WeightGeometry& geometry, std::uint64_t row,
                                  std::uint64_t group) {
    if (geometry.layout == QuantLayout::GgmlBlocks ||
        geometry.layout == QuantLayout::GgmlExpertRecord) {
        throw std::invalid_argument("GGML blocks carry their scales inside each block");
    }
    if (geometry.layout == QuantLayout::Mxfp4UpDownRecord) {
        throw std::invalid_argument("MXFP4 expert scales are addressed by mxfp4_record_part");
    }
    if (geometry.shape.size() != 2 || !geometry.group_size || row >= geometry.shape[0] ||
        group >= geometry.padded_columns / geometry.group_size) {
        throw std::invalid_argument("weight scale coordinate exceeds its parent");
    }
    if (geometry.layout == QuantLayout::BlockScaleK16M128x4) {
        const auto inner = row % 128;
        return geometry.scale_offset + (row / 128 * (geometry.shape[1] / 64) + group / 4) * 512 +
               inner % 32 * 16 + inner / 32 * 4 + group % 4;
    }
    return geometry.scale_offset + row * geometry.scale_bytes_per_row + group * 2;
}

WeightRowPlanes weight_row_planes(const WeightRegion& region) {
    validate_region(region);
    const auto& parent = *region.parent;
    const auto& g      = parent.geometry;
    if (!parent.data || g.shape.size() != 2 || region.begin % g.shape[1] ||
        region.end % g.shape[1]) {
        throw std::invalid_argument("row view requires resident complete logical rows");
    }
    WeightRowPlanes out;
    out.row_begin       = region.begin / g.shape[1];
    out.row_count       = (region.end - region.begin) / g.shape[1];
    // Slicing a row range is plain pointer arithmetic below, which stays correct under the panel
    // layout only while the slice starts on a panel boundary. Every row map in the tree splits on a
    // multiple of 64, so this never fires -- but nothing else enforces it, and a mis-sliced parent
    // would compute silently wrong rather than fail.
    if (g.layout == QuantLayout::RowSplitPanel && out.row_begin % kRowSplitPanelRows) {
        throw std::invalid_argument("panel-major row slice must begin on a panel boundary");
    }
    out.code_row_bytes  = g.code_bytes_per_row;
    out.high_row_bytes  = g.high_bytes_per_row;
    out.scale_row_bytes = g.scale_bytes_per_row;
    out.codes           = parent.data + out.row_begin * out.code_row_bytes;
    if (g.high_bytes) {
        out.high = parent.data + g.high_offset + out.row_begin * out.high_row_bytes;
    }
    out.swizzled_scales = g.layout == QuantLayout::BlockScaleK16M128x4;
    if (g.scale_bytes) {
        out.scales = parent.data + g.scale_offset +
                     (out.swizzled_scales ? 0 : out.row_begin * out.scale_row_bytes);
    }
    return out;
}

Tensor weight_tensor(const WeightView& view, std::initializer_list<std::int32_t> internal_shape) {
    const auto region = contiguous_weight_region(view);
    const auto& g     = region.parent->geometry;
    if (g.layout != QuantLayout::Contiguous || !region.parent->data) {
        throw std::invalid_argument("direct tensor requires a resident contiguous weight");
    }
    const auto offset = mul(region.begin, word_bytes(g.format));
    Tensor out(const_cast<std::byte*>(region.parent->data + offset), direct_dtype(g.format),
               internal_shape);
    if (static_cast<std::uint64_t>(out.numel()) != region.end - region.begin) {
        throw std::invalid_argument("native tensor shape differs from its logical weight");
    }
    return out;
}

Weight native_weight(const WeightView& view, float input_divisor) {
    const auto region = contiguous_weight_region(view);
    const auto& g     = region.parent->geometry;
    if (view.shape.size() != 2 || !region.parent->data) {
        throw std::invalid_argument("native Weight requires a resident logical matrix");
    }
    Weight out;
    out.payload          = region.parent->data;
    out.payload_bytes    = g.bytes;
    out.high_plane_bytes = g.high_bytes;
    out.qtype            = g.format;
    out.layout           = g.layout;
    out.ndim             = 2;
    out.n = out.shape[0] = out.padded_shape[0] = dimension(view.shape[0]);
    out.k = out.shape[1] = out.padded_shape[1] = dimension(view.shape[1]);
    if (g.layout == QuantLayout::Contiguous) {
        out.qdata = region.parent->data + mul(region.begin, word_bytes(g.format));
        return out;
    }
    if (g.shape.size() != 2 || view.shape[1] != g.shape[1]) {
        throw std::invalid_argument("quantized native Weight requires unchanged parent K");
    }
    const auto planes = weight_row_planes(region);
    if ((g.layout == QuantLayout::RowScale || g.layout == QuantLayout::BlockScaleK16M128x4) &&
        !is_complete_weight(view)) {
        throw std::invalid_argument(
            "this native Weight input requires a complete FP8/NVFP4 parent");
    }
    out.padded_shape[1]      = dimension(g.padded_columns);
    out.qdata                = planes.codes;
    out.qhigh                = planes.high;
    out.scales               = planes.scales;
    out.group_size           = static_cast<std::uint32_t>(g.group_size);
    out.group                = g.group_size ? dimension(g.group_size) : 0;
    out.weight_scale_divisor = region.parent->weight_scale_divisor;
    out.input_scale_divisor  = input_divisor;
    if (is_row_split(g.layout)) {
        out.scale_dtype = DType::FP16;
        out.scale_ne[0] = dimension(g.padded_columns / g.group_size);
        out.scale_ne[1] = out.n;
        out.scale_nb[0] = 2;
        out.scale_nb[1] = static_cast<std::int64_t>(g.scale_bytes_per_row);
        out.scale_nb[2] = out.scale_nb[3] = out.scale_nb[1] * out.n;
    } else if (g.layout == QuantLayout::RowScale) {
        out.scale_dtype = DType::BF16;
        out.scale_ne[0] = out.n;
        out.scale_nb[0] = 2;
        out.scale_nb[1] = out.scale_nb[2] = out.scale_nb[3] = static_cast<std::int64_t>(out.n) * 2;
    } else if (g.layout == QuantLayout::BlockScaleK16M128x4) {
        out.scale_dtype = DType::FP8_E4M3FN;
    }
    return out;
}

} // namespace ninfer
