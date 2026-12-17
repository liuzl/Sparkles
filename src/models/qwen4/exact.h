#pragma once
// Included by the Q4GB10 loader only. No global pool or inference-time lookup.
namespace exact {
// The native head owns a fixed-width output buffer. Check the original
// 64-bit dimensions before the generic loader narrows them to uint32_t.
inline bool clef_embedding(const q4gb10_record_t& r) {
    return r.rank == 2 && r.logical_dims[0] == 248320 && r.logical_dims[1] == 2048;
}

struct Entry {
    uint32_t crc;
    WeightTensor tensor;
};
using Index = std::unordered_map<std::string, Entry>;

static bool eligible(const q4gb10_record_t& r) {
    return r.rank == 2 && !r.flags && !r.transform_length && !r.block_scale_length && r.data_length &&
           (r.dtype == Q4GB10_DTYPE_BF16 || r.dtype == Q4GB10_DTYPE_FP8_ROW);
}

static bool layout(const Entry& ref, const q4gb10_record_t& r) {
    const auto& t = ref.tensor;
    return eligible(r) && ref.crc == r.crc32 && t.dtype == r.dtype && t.rank == r.rank &&
           t.flags == r.flags && !t.diag_scale && !t.block_scale_bytes && t.data_bytes == r.data_length &&
           t.scale_bytes == r.global_or_row_scale_length &&
           !memcmp(t.logical_dims, r.logical_dims, sizeof(t.logical_dims)) &&
           !memcmp(t.stored_dims, r.stored_dims, sizeof(t.stored_dims));
}

// CRC is a cheap rejection filter only. Compare every stored byte against the
// actual resident tensor, including row scales. A miss uses the normal loader.
template <class Equal>
static bool borrow(const Index& index, const std::string& name, const q4gb10_record_t& r, WeightTensor& dst,
                   Equal equal) {
    auto it = index.find(name);
    if (it == index.end() || !layout(it->second, r))
        return false;
    const auto& t = it->second.tensor;
    if (!t.data || !equal(t.data, r.data_offset, t.data_bytes))
        return false;
    if (t.scale_bytes && (!t.scales || !equal(t.scales, r.global_or_row_scale_offset, t.scale_bytes)))
        return false;
    dst = t;
    return true;
}
} // namespace exact
