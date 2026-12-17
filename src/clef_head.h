#pragma once
#include <memory>
#include <string>

namespace sparkles {
class SparklesBackend;
}
namespace joint {
// Tokenization may run concurrently on HTTP workers. Only the scheduler
// calls run/slice, with an interleaved batch of token and schema spans.
struct Head {
    virtual ~Head() = default;
    virtual int encode(const char*, int, int*, int) = 0;
    virtual int run(const int*, int, const int*, int, float*, int) = 0;
    virtual int slice(const int*, int, const int*, int, float*, int, int, int) = 0;
};
std::unique_ptr<Head> load_head(const std::string& dir, const sparkles::SparklesBackend* owner);
} // namespace joint
