#pragma once
#include "core/sparkles_types.h"
#include <memory>
#include <string>

namespace sparkles {
class SparklesBackend;
}
namespace joint {
constexpr int context = 65536;
constexpr int short_context = 1024;
// Tokenization may run concurrently on HTTP workers. Only the scheduler
// calls run/slice, with an interleaved batch of token and schema spans.
struct Head {
    virtual ~Head() = default;
    virtual int encode(const char*, int, int*, int) = 0;
    virtual int run(const int*, int, const int*, int, float*, int) = 0;
    // The GPU owner releases, then delegates restore exclusively to one
    // loader. No run/slice/release until it joins. Keep CPU encoders alive across
    // release: HTTP workers can still prepare requests while the GPU sleeps.
    virtual void release_device() noexcept = 0;
    virtual void restore_device() = 0;
    virtual bool vision() const { return false; }
    virtual bool prepare_image(const std::vector<uint8_t>&, sparkles::ImageSpanPayload&) { return false; }
    virtual int slice(const int*, int, const int*, int, float*, int, int, int,
                      const std::vector<sparkles::ImageSpanPayload>&) = 0;
};
std::unique_ptr<Head> load_head(const std::string& dir, sparkles::SparklesBackend* owner);
} // namespace joint
