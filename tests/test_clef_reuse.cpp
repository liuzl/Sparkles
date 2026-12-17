#include "models/qwen4/qwen4_config.h"
#include <cassert>
#include <cstring>
#include <unordered_map>
#include "models/qwen4/exact.h"

int main() {
    unsigned char data[4] = {1, 2, 3, 4};
    float scale = 0.5f;
    const unsigned char expected[4] = {1, 2, 3, 4};
    const float s = 0.5f;
    q4gb10_record_t r{};
    r.rank = 2;
    r.logical_dims[0] = 248320;
    r.logical_dims[1] = 2048;
    assert(exact::clef_embedding(r));
    r.logical_dims[1] = 4096;
    assert(!exact::clef_embedding(r));
    r.logical_dims[1] = (1ull << 32) + 2048;
    assert(!exact::clef_embedding(r));
    r.dtype = Q4GB10_DTYPE_FP8_ROW;
    r.logical_dims[0] = r.stored_dims[0] = 1;
    r.logical_dims[1] = r.stored_dims[1] = 4;
    r.data_length = 4;
    r.global_or_row_scale_length = 4;
    r.global_or_row_scale_offset = 4;
    WeightTensor t{};
    t.dtype = r.dtype;
    t.rank = 2;
    t.data = data;
    t.scales = &scale;
    t.data_bytes = t.scale_bytes = 4;
    memcpy(t.logical_dims, r.logical_dims, sizeof(t.logical_dims));
    memcpy(t.stored_dims, r.stored_dims, sizeof(t.stored_dims));
    exact::Index index{{"w", {r.crc32, t}}};
    WeightTensor dst{};
    auto match = [&](const void* ptr, size_t offset, size_t n) {
        return n == 4 && !memcmp(ptr, offset ? static_cast<const void*>(&s) : expected, n);
    };
    auto use = [&]() { return exact::borrow(index, "w", r, dst, match); };
    assert(use() && dst.data == data && dst.scales == &scale);
    dst = {};
    // The same recorded CRC must not hide a byte or scale mismatch.
    ++data[2];
    assert(!use());
    --data[2];
    scale = 1;
    assert(!use());
    scale = s;
    r.flags = 1;
    assert(!use());
    r.flags = 0;
    r.transform_length = 4;
    assert(!use());
    r.transform_length = 0;
    r.block_scale_length = 1;
    assert(!use());
    r.block_scale_length = 0;
    ++r.logical_dims[1];
    assert(!use());
    --r.logical_dims[1];
    ++r.stored_dims[0];
    assert(!use());
    --r.stored_dims[0];
    r.dtype = Q4GB10_DTYPE_BF16;
    assert(!use());
    assert(!exact::borrow(index, "missing", r, dst, match));
    assert(!dst.data && !dst.scales);
}
