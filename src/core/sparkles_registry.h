#pragma once
/*
 * Backend Registration and CLI Architecture Dispatch for Sparkles Serving Engine.
 *
 * Adding a new bespoke model backend (e.g. "inkling2"):
 *   1. Implement SparklesBackend + SparklesTokenizer + BackendFactory under src/models/<arch>/.
 *   2. Register the factory inside register_builtin_backends() under #ifdef SPARKLES_ENABLE_<ARCH>.
 *   3. Add src/models/<arch>/model.mk and include it from the root Makefile.
 *   Zero changes required in sparkles_scheduler.{h,cpp} or sparkles_server.cpp.
 */

#include "core/sparkles_backend.h"
#include "core/sparkles_tokenizer.h"

#include <cstdio>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace sparkles {

struct CommonLoadOptions {
    std::string model_path;
    std::string tokenizer_dir;
    uint32_t    max_batch      = 16u;
    uint32_t    max_ctx        = 16384u;
    uint32_t    prefill_chunk  = 4096u;
    bool        paged_kv       = true;
    uint32_t    kv_pool_pages  = 0u;
    bool        use_cuda_graph = true;
    std::vector<std::string> steering_vec_paths; /* Up to 8 preloaded .svec files */
};

class BackendFactory {
public:
    virtual ~BackendFactory() = default;

    /* CLI architecture identifier (e.g. "qwen4", "inkling2") */
    virtual const char* arch_name() const = 0;

    /* Default OpenAI /v1/models ID when --model-name is omitted */
    virtual const char* default_model_name() const = 0;

    /* Preferred solo-mode prefill chunk when --prefill-chunk is omitted on the CLI.
     * Queried BEFORE create_backend() so common.prefill_chunk sizes T_cap cleanly. */
    virtual uint32_t default_solo_prefill_chunk() const { return 4096u; }

    /* Auto-detection probe for --arch auto (inspects extension / magic header / config.json) */
    virtual bool can_load_model(const std::string& model_path) const = 0;

    /* Print backend-specific CLI flags for `sparkles_server --help` */
    virtual void print_options_help(FILE* out) const = 0;

    /* Validate backend-specific CLI flags early (before loading tokenizer/weights). */
    virtual bool validate_options(const std::vector<std::string>& backend_args,
                                  std::string& err) const = 0;

    /* Resolve default --tokenizer-dir when omitted by user */
    virtual std::string default_tokenizer_dir(const CommonLoadOptions& common,
                                              const std::vector<std::string>& backend_args) const = 0;

    /* Create and load the model's tokenizer + chat/protocol adapter */
    virtual std::unique_ptr<SparklesTokenizer> create_tokenizer(
        const std::string& tokenizer_dir,
        std::string& err) const = 0;

    /* Create and load the bespoke SM121 GPU backend */
    virtual std::unique_ptr<SparklesBackend> create_backend(
        const CommonLoadOptions& common,
        const std::vector<std::string>& backend_args,
        double* out_load_s,
        std::string& err) const = 0;
};

class BackendRegistry {
public:
    static BackendRegistry& instance();

    void register_factory(std::unique_ptr<BackendFactory> factory);
    const BackendFactory* find(const std::string& arch) const;
    const BackendFactory* resolve(const std::string& arch_arg,
                                  const std::string& model_path,
                                  std::string& err) const;
    std::string available_arches_csv() const;
    const std::vector<std::unique_ptr<BackendFactory>>& all() const { return factories_; }

private:
    std::vector<std::unique_ptr<BackendFactory>> factories_;
};

/* Idempotently register all compile-time enabled bespoke backends. */
void register_builtin_backends();

} /* namespace sparkles */
