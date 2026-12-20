#pragma once
/*
 * Thin coarse-grained SparklesBackend & BackendFactory adapter for the bespoke
 * Qwen/Qwen4-35B-A3B SM121 CUDA engine.
 *
 * Zero hot-path overhead: every method forwards a whole scheduler tick
 * (prefill wave, batched decode, speculative cycle, or snapshot) directly
 * into the compile-time-specialized qwen4_engine_* functions.
 */

#include "core/sparkles_backend.h"
#include "core/sparkles_registry.h"

#include <memory>

struct Qwen4Engine;
// The primary must outlive this text-only peer.
Qwen4Engine* qwen4_engine_greedy_peer(const Qwen4Engine* owner);
bool qwen4_engine_has_dflash2_tree(const Qwen4Engine* eng);

namespace qwen4 {
void     dflash2_set_default_shortlist_vocab(uint32_t vocab_limit);
uint32_t dflash2_get_default_shortlist_vocab();
} /* namespace qwen4 */

namespace sparkles {
Qwen4Engine* clef_source(SparklesBackend* backend);
bool prepare_qwen4_image(const uint8_t* raw_bytes, size_t len, ImageSpanPayload& out,
                         std::string& err, uint64_t pixel_limit);

/* Wrap an already-created Qwen4Engine* into a SparklesBackend.
 * Set owns_engine = false for non-owning test views (caller still frees eng). */
std::unique_ptr<SparklesBackend> make_qwen4_backend(Qwen4Engine* eng, bool owns_engine = true);

inline std::unique_ptr<SparklesBackend> make_qwen4_backend_view(Qwen4Engine* eng) {
    return make_qwen4_backend(eng, false);
}

/* Factory registered in BackendRegistry for --arch qwen4 (and --arch auto on .q4gb10). */
std::unique_ptr<BackendFactory> make_qwen4_backend_factory();

} /* namespace sparkles */
